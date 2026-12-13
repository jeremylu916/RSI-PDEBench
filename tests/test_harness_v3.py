"""Harness v3: the editable controller, its sandbox and fallback, and the paired harness trial inside run_arm."""

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from pde_rsi import controller as C
from pde_rsi import modular
from pde_rsi.code_agents import CodeVersion, compare_trial, run_arm, trial_score
from pde_rsi.model_backend import ModelConfig
from pde_rsi.runner import Budget
from pde_rsi.storage import PROJECT_ROOT
from pde_rsi.tasks import load_tasks
from tests.test_modular import CLASSES, ROUTER, WORKFLOW, FakeModular, part, row

NEEDS_BWRAP = unittest.skipUnless(shutil.which("bwrap"), "needs bubblewrap")
TASKS = {split: [t for t in load_tasks(PROJECT_ROOT/"benchmarks"/f"{split}.jsonl") if t.family in CLASSES]
         for split in ("evolution", "development")}
CONFIG = ModelConfig("http://localhost:9999/v1", "mock-frozen-model")


def proposal(updates, **extra):
    return {"proposal": {"hypothesis": "h", "program_updates": updates, "next_improvement_policy": None,
                         "memory_update": "", **extra}, "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "resolved_model": CONFIG.model, "wall_seconds": 0.0}


class Recorder:
    """Round 1 builds router + heat, round 2 adds caputo; records every request."""
    def __init__(self, config):
        self.config, self.calls, self.requests = config, 0, []

    def complete(self, messages, schema, directory, timeout):
        self.calls += 1
        self.requests.append(copy.deepcopy(messages))
        if self.calls == 1:
            return proposal([{"family": "identify", "change_summary": "router", "code": ROUTER},
                             {"family": "heat", "change_summary": "heat", "code": part("heat", "GOOD")}])
        return proposal([{"family": "caputo", "change_summary": "caputo", "code": part("caputo", "GOOD")}])


def strip_controller(messages):
    out = []
    for message in messages:
        content = message["content"]
        try:
            value = json.loads(content)
        except ValueError:
            out.append(message)
            continue
        if isinstance(value, dict):
            value.pop("controller", None)
            for key in ("remaining_wall_seconds", "remaining_cpu_seconds", "seconds_until_improvement_deadline"):
                value.pop(key, None)
        out.append({**message, "content": json.dumps(value, allow_nan=False)})
    return out


@NEEDS_BWRAP
class ControllerTests(unittest.TestCase):
    def test_failing_function_falls_back_to_the_default(self):
        broken = C.DEFAULT_CONTROLLER.replace('return {"focus": None, "note": ""}', 'return {"focus": "nonsense"}')
        ctl = C.Controller(broken)
        self.assertEqual(ctl.run("choose_focus", {"history": [], "round_starts": []}), {"focus": None, "note": ""})
        self.assertEqual(len(ctl.failures), 1)
        self.assertTrue(C.interface_test(broken, {"history": [], "round_starts": []}))

    def test_harness_edits(self):
        new = C.apply_harness_updates(C.DEFAULT_CONTROLLER, [{"old": '    return []', "new": '    return ["x"]'}])
        self.assertIn('return ["x"]', new)
        with self.assertRaises(ValueError):
            C.apply_harness_updates(C.DEFAULT_CONTROLLER, [{"old": "not in the source", "new": "x"}])
        with self.assertRaises(Exception):
            C.apply_harness_updates(C.DEFAULT_CONTROLLER, [{"code": "import os\n"}])


    def test_any_unexpected_controller_exception_falls_back(self):
        from unittest.mock import patch
        source = C.DEFAULT_CONTROLLER+"\n# distinct source\n"
        ctl = C.Controller(source)
        with patch.object(C, "call", side_effect=KeyError("malformed worker answer")):
            self.assertEqual(ctl.run("choose_focus", {}), {"focus": None, "note": ""})
        self.assertEqual(len(ctl.failures), 1)

    def test_module_attributes_and_imports_cannot_escape(self):
        state = {"history": [], "round_starts": []}
        for source in ("from statistics import sys\n", "from re import enum\n", "import json as __j\n"):
            with self.assertRaises(Exception):
                C.check_controller(source + C.DEFAULT_CONTROLLER)
        escape = C.DEFAULT_CONTROLLER.replace('return {"focus": None, "note": ""}',
                                              'import statistics\n    return {"focus": None, "note": str(statistics.sys)}')
        C.check_controller(escape)  # passes the static check, but the proxy has no sys
        with self.assertRaises(C.ControllerError):
            C.call(escape, "choose_focus", state)
        for name in ("print", "open"):
            with self.assertRaises(Exception):
                C.check_controller(C.DEFAULT_CONTROLLER.replace('return []', f'{name}("x")\n    return []'))

    def test_oversized_answer_is_refused_and_falls_back(self):
        big = C.DEFAULT_CONTROLLER.replace('return {"focus": None, "note": ""}',
                                           'return {"focus": None, "note": "x" * (64 << 20)}')
        ctl = C.Controller(big)
        self.assertEqual(ctl.run("choose_focus", {"history": [], "round_starts": []}), {"focus": None, "note": ""})
        self.assertIn("exceeds", ctl.failures[0]["error"])

    def test_default_answer_matches_the_default_controller_source(self):
        history = [{"role": "user", "content": str(i)} for i in range(14)]
        for rounds in (None, 1, 2, 6):
            for offer in (False, True):
                state = {"history": history, "round_starts": list(range(0, 14, 2)), "history_rounds": rounds,
                         "training_case_ids": ["a"], "harness_offer": offer}
                for function in C.FUNCTIONS:
                    self.assertEqual(C.call(C.DEFAULT_CONTROLLER, function, state), C.default_answer(function, state))


class TrialRuleTests(unittest.TestCase):
    def test_more_passes_or_lower_capped_error_promotes(self):
        base = [row("a", "heat", "heat", 1e-4), row("b", "caputo", "caputo", 1e-2)]
        better = [row("a", "heat", "heat", 1e-4), row("b", "caputo", "caputo", 1e-4)]
        failing = [row("a", "heat", "heat", 1e-4), row("b", "caputo", None, 1e6, status="execution_error")]
        self.assertTrue(compare_trial(trial_score(base), trial_score(better))["promote"])
        self.assertFalse(compare_trial(trial_score(base), trial_score(base))["promote"])   # inconclusive keeps H
        self.assertFalse(compare_trial(trial_score(base), trial_score(failing))["promote"])
        self.assertEqual(trial_score(failing)["class_means"]["caputo"], 1.0)               # fixed failure penalty


@NEEDS_BWRAP
class DefaultControllerTests(unittest.TestCase):
    def test_default_controller_sends_exactly_the_v2_1_requests(self):
        sent = {}
        for name, controller in (("v2.1", None), ("v3-default", C.DEFAULT_CONTROLLER)):
            starting = CodeVersion(CONFIG.model, program=modular.starting_program(), improvement_workflow=WORKFLOW)
            backend = Recorder(CONFIG)
            with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp") as temporary:
                run_arm(Path(temporary)/"arm", starting, TASKS["evolution"], TASKS["development"], 8, True,
                        Budget(4000, 300), backend, 8, attempts_per_round=1, protocol=FakeModular(),
                        history_rounds=6, controller=controller)  # 8 rounds: the 6-round window slides
            sent[name] = [strip_controller(r) for r in backend.requests]
        self.assertEqual(len(sent["v2.1"]), len(sent["v3-default"]))
        self.assertEqual(sent["v2.1"], sent["v3-default"])

    def test_oversized_context_falls_back_without_stopping_the_run(self):
        source = C.DEFAULT_CONTROLLER.replace("        return history\n",
                    '        return [{"role": "user", "content": "x" * 200000}]\n')
        starting = CodeVersion(CONFIG.model, program=modular.starting_program(), improvement_workflow=WORKFLOW)
        backend = Recorder(CONFIG)
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp") as temporary:
            report, _, _ = run_arm(Path(temporary)/"arm", starting, TASKS["evolution"], TASKS["development"],
                                   2, True, Budget(4000, 300), backend, 4, attempts_per_round=1,
                                   max_input_chars=100000, protocol=FakeModular(), controller=source)
        self.assertEqual(report["budget"]["model_calls"], 2)
        self.assertEqual(report["harness"]["operational"]["controller_fallbacks"], 2)
        self.assertTrue(all(sum(len(m["content"]) for m in request) <= 100000 for request in backend.requests))

    def test_default_controller_honours_history_rounds(self):
        for rounds in (1, None):
            sent = {}
            for name, controller in (("v2.1", None), ("v3-default", C.DEFAULT_CONTROLLER)):
                starting = CodeVersion(CONFIG.model, program=modular.starting_program(), improvement_workflow=WORKFLOW)
                backend = Recorder(CONFIG)
                with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp") as temporary:
                    run_arm(Path(temporary)/"arm", starting, TASKS["evolution"], TASKS["development"], 4, True,
                            Budget(4000, 300), backend, 4, attempts_per_round=1, protocol=FakeModular(),
                            history_rounds=rounds, controller=controller)
                sent[name] = [strip_controller(r) for r in backend.requests]
            self.assertEqual(sent["v2.1"], sent["v3-default"], rounds)


class TrialBackend:
    """Round 1: router + heat. Round 2: a harness proposal that adds a focus note. In the trial, the branch whose
    round message carries the note proposes a good caputo part; the other a bad one. Later rounds: good caputo."""
    def __init__(self, config):
        self.config, self.calls, self.kinds, self.branch_requests = config, 0, [], []

    def complete(self, messages, schema, directory, timeout):
        self.calls += 1
        self.last_messages = messages
        if "harness-trial" in str(directory):
            self.branch_requests.append(messages)
        last_round = next(m["content"] for m in reversed(messages) if '"iteration"' in m["content"])
        if self.calls == 1:
            self.kinds.append("solver")
            return proposal([{"family": "identify", "change_summary": "router", "code": ROUTER},
                             {"family": "heat", "change_summary": "heat", "code": part("heat", "GOOD")}])
        if '"harness_offer"' in last_round:
            self.kinds.append("harness")
            response = proposal([])
            response["proposal"] = {"update_target": "harness", "hypothesis": "a focus note helps",
                                    "harness_updates": [{"old": 'return {"focus": None, "note": ""}',
                                                         "new": 'return {"focus": "accuracy", "note": "FOCUS-NOTE"}'}],
                                    "next_improvement_policy": None, "memory_update": "lesson"}
            return response
        good = "FOCUS-NOTE" in last_round
        self.kinds.append("good" if good else "bad")
        return proposal([{"family": "caputo", "change_summary": "caputo", "code": part("caputo", "GOOD" if good else "BAD")}])


@NEEDS_BWRAP
class HarnessTrialTests(unittest.TestCase):
    def test_paired_trial_promotes_a_better_controller_and_resumes_from_the_snapshot(self):
        starting = CodeVersion(CONFIG.model, program=modular.starting_program(), improvement_workflow=WORKFLOW)
        backend = TrialBackend(CONFIG)
        settings = {"first_round": 2, "max_proposals": 1, "trial_rounds": 1, "trial_submissions": 1,
                    "trial_calls": 2, "trial_seconds": 120}
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp") as temporary:
            report, version, _ = run_arm(Path(temporary)/"arm", starting, TASKS["evolution"], TASKS["development"], 3,
                                         True, Budget(2000, 300), backend, 20, attempts_per_round=1,
                                         protocol=FakeModular(), controller=C.DEFAULT_CONTROLLER,
                                         harness_trials=settings)
            final = (Path(temporary)/"arm/controller/final/controller.py").read_text()
        self.assertEqual(backend.kinds, ["solver", "harness", "bad", "good", "good"])  # incumbent, proposed, live
        trial = report["harness"]["trials"][0]
        self.assertEqual(trial["status"], "promoted")
        self.assertEqual(trial["branches"]["proposed"]["score"]["passes"], len(TASKS["development"]))
        self.assertIn("FOCUS-NOTE", final)
        self.assertEqual(report["budget"]["model_calls"], 5)            # trial calls count against the run
        self.assertEqual(report["completed_rounds"], 4)                 # live 2 + one submission per branch
        self.assertIn("GOOD", version.program["caputo"])                # the live run, after the trial
        self.assertFalse(any(m["changed_families"] == ["harness"] for m in version.memory))  # H alone changes
        # branches start from the state at the start of the round: no harness offer in their history
        self.assertFalse(any('"harness_offer"' in m["content"] for m in backend.branch_requests[0][:-1]))
        # the model sees aggregate trial scores only, not per-class means
        decision = next(json.loads(m["content"]) for m in backend.last_messages if '"harness_decision"' in m["content"])
        self.assertNotIn("class_means", json.dumps(decision))


if __name__ == "__main__":
    unittest.main()


class EdgeBackend:
    """Round 1 builds the solver; round 2 (a harness round) sends a harness proposal as a more_parts continuation
    of a solver candidate, then a broken harness proposal, then a valid one whose trial branch crashes."""
    def __init__(self, config, crash_branch=True):
        self.config, self.calls, self.crash_branch, self.seen = config, 0, crash_branch, []

    def complete(self, messages, schema, directory, timeout):
        self.calls += 1
        self.seen.append(messages[-1]["content"])
        if "harness-trial" in str(directory) and self.crash_branch:
            raise RuntimeError("simulated branch crash")
        if self.calls == 1:
            return proposal([{"family": "identify", "change_summary": "router", "code": ROUTER},
                             {"family": "heat", "change_summary": "heat", "code": part("heat", "GOOD")}])
        harness = {"update_target": "harness", "hypothesis": "h", "next_improvement_policy": None, "memory_update": "",
                   "harness_updates": [{"old": 'return {"note": ""}', "new": 'return {"note": "repair"}'}]}
        if self.calls == 2:  # a solver proposal in a harness round
            return proposal([{"family": "caputo", "change_summary": "c", "code": part("caputo", "GOOD")}])
        response = proposal([])
        response["proposal"] = harness
        return response


@NEEDS_BWRAP
class HarnessEdgeTests(unittest.TestCase):
    def run_arm(self, backend, settings, attempts=3, rounds=2):
        starting = CodeVersion(CONFIG.model, program=modular.starting_program(), improvement_workflow=WORKFLOW)
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp") as temporary:
            return run_arm(Path(temporary)/"arm", starting, TASKS["evolution"], TASKS["development"], rounds,
                           True, Budget(4000, 300), backend, 20, attempts_per_round=attempts, protocol=FakeModular(),
                           controller=C.DEFAULT_CONTROLLER, harness_trials=settings)

    def test_solver_proposal_in_a_harness_round_is_refused_and_a_crashing_branch_is_inconclusive(self):
        backend = EdgeBackend(CONFIG)
        report, version, _ = self.run_arm(backend, {"first_round": 2, "max_proposals": 1, "trial_rounds": 1,
                                                    "trial_submissions": 1, "trial_calls": 2, "trial_seconds": 120})
        self.assertIn("this is a harness round", backend.seen[2])
        trial = report["harness"]["trials"][0]
        self.assertEqual(trial["status"], "inconclusive")
        self.assertIn("simulated branch crash", trial["decision"]["inconclusive"])
        self.assertTrue(report["harness"]["final_controller_is_default"])
        self.assertNotIn("caputo", version.program)

    def test_retries_cannot_exceed_max_proposals(self):
        class Broken(EdgeBackend):
            def complete(self, messages, schema, directory, timeout):
                response = super().complete(messages, schema, directory, timeout)
                if self.calls > 2:
                    response["proposal"]["harness_updates"] = [{"old": "not in the source", "new": "x"}]
                return response
        backend = Broken(CONFIG, crash_branch=False)
        report, _, _ = self.run_arm(backend, {"first_round": 2, "max_proposals": 1, "trial_calls": 2})
        self.assertEqual(len(report["harness"]["trials"]), 1)
        self.assertEqual(report["harness"]["operational"]["harness_proposals"], 1)
        self.assertGreaterEqual(report["harness"]["operational"]["invalid_proposals"], 2)  # solver, then over the cap


@NEEDS_BWRAP
class TrialIsolationTests(unittest.TestCase):
    def run_trial(self, backend, branch_hook=None, **kwargs):
        from unittest.mock import patch
        from pde_rsi import code_agents
        self.temporary = tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp")
        self.addCleanup(self.temporary.cleanup)
        directory = Path(self.temporary.name)/"arm"
        starting = CodeVersion(CONFIG.model, program=modular.starting_program(), improvement_workflow=WORKFLOW)
        limits = {"first_round": 2, "max_proposals": 1, "trial_rounds": 1, "trial_submissions": 1,
                  "trial_calls": 2, "trial_seconds": 120}
        budgets, snapshots = [], []
        real = code_agents.run_arm
        def branch(*args, **options):
            if options.get("resume") is not None:
                budgets.append(args[6])
                snapshots.append((copy.deepcopy(args[1]), copy.deepcopy(options["resume"]), options))
            result = real(*args, **options)
            if options.get("resume") is not None and branch_hook is not None:
                branch_hook(args, options, result)
            return result
        budget = Budget(2000, 300)
        with patch.object(code_agents, "run_arm", branch):
            report, version, _ = real(directory, starting, TASKS["evolution"], TASKS["development"], 3,
                                      True, budget, backend, 20, attempts_per_round=1,
                                      protocol=FakeModular(), controller=C.DEFAULT_CONTROLLER,
                                      harness_trials=limits, **kwargs)
        return report, version, budget, budgets, snapshots, directory

    def test_equal_local_deadlines_still_allow_a_better_controller_to_promote(self):
        def expire(args, options, result):
            child = args[6]
            child.started -= child.max_wall_seconds+1  # finish normally at the child cap; no actual sleep
        report, _, _, _, _, _ = self.run_trial(TrialBackend(CONFIG), branch_hook=expire)
        trial = report["harness"]["trials"][0]
        self.assertEqual(trial["status"], "promoted")
        self.assertTrue(all("branch_resource_budget_exhausted" in b["local_limits_hit"]
                            for b in trial["branches"].values()))
        self.assertTrue(all(not b["shared_limits_hit"] for b in trial["branches"].values()))
        self.assertEqual(trial["trial_rule_version"], report["harness"]["trial_rule_version"])

    def test_one_branch_reaching_its_own_deadline_does_not_invalidate_the_pair(self):
        def expire_proposed(args, options, result):
            if args[0].name == "proposed":
                args[6].started -= args[6].max_wall_seconds+1
        report, _, _, _, _, _ = self.run_trial(TrialBackend(CONFIG), branch_hook=expire_proposed)
        self.assertEqual(report["harness"]["trials"][0]["status"], "promoted")

    def test_tied_endpoints_at_both_local_deadlines_keep_the_incumbent(self):
        endpoint = []
        def tie_and_expire(args, options, result):
            child = args[6]
            child.started -= child.max_wall_seconds+1
            if args[0].name == "incumbent":
                endpoint.extend(copy.deepcopy(result[0]["final_validation_rows"]))
            else:
                result[0]["final_validation_rows"] = copy.deepcopy(endpoint)
        report, _, _, _, _, _ = self.run_trial(TrialBackend(CONFIG), branch_hook=tie_and_expire)
        trial = report["harness"]["trials"][0]
        self.assertEqual(trial["status"], "kept_incumbent")
        self.assertEqual(trial["decision"]["relative_gain"], 0)

    def test_unequal_actual_allocations_are_inconclusive(self):
        def unequal(args, options, result):
            if args[0].name == "proposed":
                args[6].max_solver_calls -= 1
        report, _, _, _, _, _ = self.run_trial(TrialBackend(CONFIG), branch_hook=unequal)
        trial = report["harness"]["trials"][0]
        self.assertEqual(trial["status"], "inconclusive")
        self.assertIn("unequal allocated", trial["decision"]["inconclusive"])

    def test_model_identity_change_across_branches_is_inconclusive(self):
        class Changed(TrialBackend):
            def complete(self, messages, schema, directory, timeout):
                response = super().complete(messages, schema, directory, timeout)
                if "proposed" in directory.parts:
                    response["resolved_model"] = "different-foundation-model"
                return response
        report, _, _, _, _, _ = self.run_trial(Changed(CONFIG))
        trial = report["harness"]["trials"][0]
        self.assertEqual(trial["status"], "inconclusive")
        self.assertIn("model_identity_changed", trial["decision"]["inconclusive"])

    def test_branches_have_equal_separate_limits_and_identical_solver_memory(self):
        report, version, budget, children, snapshots, directory = self.run_trial(TrialBackend(CONFIG))
        self.assertEqual(len(children), 2)
        self.assertIsNot(children[0], children[1])
        self.assertNotIn(budget, children)
        for name in ("max_solver_calls", "max_wall_seconds", "max_cpu_seconds"):
            self.assertEqual(getattr(children[0], name), getattr(children[1], name))
        self.assertEqual(snapshots[0][0].snapshot(), snapshots[1][0].snapshot())
        self.assertEqual(snapshots[0][1], snapshots[1][1])
        self.assertEqual(snapshots[0][1]["iteration"], 2)
        self.assertEqual(snapshots[0][2]["gate"], "standard")
        self.assertTrue((directory/"harness-trial-1/snapshot.json").exists())
        trial = report["harness"]["trials"][0]
        self.assertEqual(trial["limits"]["solver_calls"], children[0].max_solver_calls)
        self.assertLess(children[0].max_solver_calls*2, budget.max_solver_calls)

    def test_crash_after_model_response_keeps_calls_tokens_and_solver_charges(self):
        class CrashProtocol(FakeModular):
            def evaluate(self, tasks, version, budget, solution_directory=None):
                if "harness-trial" in str(budget.ledger_path) and budget.phase.startswith("self_test"):
                    budget.solver_calls += 3
                    budget.sandbox_cpu_seconds += 0.25
                    raise RuntimeError("crash after a successful provider response")
                return super().evaluate(tasks, version, budget, solution_directory)
        from unittest.mock import patch
        with patch(__name__+".FakeModular", CrashProtocol):
            report, _, budget, _, _, directory = self.run_trial(TrialBackend(CONFIG))
        trial = report["harness"]["trials"][0]
        self.assertEqual(trial["status"], "inconclusive")
        self.assertEqual(trial["branches"]["incumbent"]["model_calls"], 1)
        self.assertEqual(report["budget"]["model_calls"], 4)  # live solver, harness, failed branch, resumed live
        self.assertEqual(len(report["budget"]["model_usage"]), 4)
        self.assertEqual(budget.solver_calls, 3)
        self.assertGreaterEqual(budget.sandbox_cpu_seconds, 0.25)
        self.assertEqual(budget.ledger_path, directory/"solve_calls.jsonl")
        self.assertTrue((directory/"harness-trial-1/incumbent/model_accounting.json").exists())

    def test_branch_model_timeout_cannot_outlive_its_deadline(self):
        class Capture(TrialBackend):
            def complete(self, messages, schema, directory, timeout):
                if "harness-trial" in str(directory):
                    self.timeouts = getattr(self, "timeouts", [])+[timeout]
                return super().complete(messages, schema, directory, timeout)
        backend = Capture(CONFIG)
        self.run_trial(backend)
        self.assertEqual(len(backend.timeouts), 2)
        self.assertTrue(all(0 < t <= 120 for t in backend.timeouts))


    def test_crash_during_validation_still_charges_the_submission(self):
        from unittest.mock import patch
        class CrashProtocol(FakeModular):
            def evaluate(self, tasks, version, budget, solution_directory=None):
                if "harness-trial" in str(budget.ledger_path) and budget.phase.startswith("candidate_validation"):
                    raise RuntimeError("validation failed after submission")
                return super().evaluate(tasks, version, budget, solution_directory)
        with patch(__name__+".FakeModular", CrashProtocol):
            report, _, _, _, _, _ = self.run_trial(TrialBackend(CONFIG))
        trial = report["harness"]["trials"][0]
        self.assertEqual(trial["status"], "inconclusive")
        self.assertEqual(trial["branches"]["incumbent"]["validation_submissions"], 1)
        self.assertEqual(report["completed_rounds"], 3)  # live, failed branch submission, resumed live

    def test_partial_branch_spend_is_charged_once(self):
        from unittest.mock import patch
        class Saved(TrialBackend):
            def complete(self, messages, schema, directory, timeout):
                directory.mkdir(parents=True, exist_ok=True)
                (directory/"response.json").write_text(json.dumps({"usage": {"prompt_tokens": 1_000_000,
                                                                           "completion_tokens": 1_000_000}}))
                response = super().complete(messages, schema, directory, timeout)
                response["usage"] = {"available": True, "prompt_tokens": 1_000_000,
                                     "completion_tokens": 1_000_000, "total_tokens": 2_000_000}
                return response
        class CrashProtocol(FakeModular):
            def evaluate(self, tasks, version, budget, solution_directory=None):
                if "harness-trial" in str(budget.ledger_path) and budget.phase.startswith("self_test"):
                    raise RuntimeError("evaluation failed after paid response")
                return super().evaluate(tasks, version, budget, solution_directory)
        with patch(__name__+".FakeModular", CrashProtocol), patch("pde_rsi.costs.load_prices",
                return_value={CONFIG.model: {"input": 1.0, "output": 1.0}}):
            report, _, _, _, _, _ = self.run_trial(Saved(CONFIG), spend_cap_usd=100)
        self.assertEqual(report["budget"]["model_calls"], 4)
        self.assertEqual(report["budget"]["model_cost_usd"], 8.0)
        self.assertEqual(report["harness"]["trials"][0]["branches"]["incumbent"]["accounting"]["model_cost_usd"], 2.0)

    def test_options_are_inherited_and_shared_proxy_exhaustion_is_inconclusive(self):
        from pde_rsi.model_backend import ModelCallError
        class Exhausted(TrialBackend):
            def complete(self, messages, schema, directory, timeout):
                if "harness-trial" in str(directory):
                    raise ModelCallError("HTTP 429: budget exhausted (prompt-token cap reached)", call_attempted=False)
                return super().complete(messages, schema, directory, timeout)
        report, _, _, _, snapshots, _ = self.run_trial(Exhausted(CONFIG), gate="pass-first", experiments_per_round=1)
        self.assertEqual(report["harness"]["trials"][0]["status"], "inconclusive")
        self.assertTrue(report["harness"]["final_controller_is_default"])
        self.assertTrue(all(s[2]["gate"] == "pass-first" and s[2]["experiments_per_round"] == 1 for s in snapshots))

    def test_trial_submissions_are_in_the_benchmark_curve(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("bench_v3_curve", PROJECT_ROOT/"scripts/bench.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        report, _, _, _, _, directory = self.run_trial(TrialBackend(CONFIG))
        run = directory.parent
        directory.rename(run/"rsi")
        (run/"bench_entry.json").write_text(json.dumps({"entrant": "pde-rsi-v3"}))
        single = run/"single"
        single.mkdir()
        for name in ("initial_agent.json", "frozen_agent.json"):
            shutil.copyfile(run/"rsi"/name, single/name)
        curve = bench.rounds(run)["rsi"]
        self.assertEqual([n for n, _ in curve], list(range(report["completed_rounds"]+1)))
        self.assertEqual(curve[1][1], curve[2][1])  # trial solver discarded
        self.assertEqual(curve[2][1], curve[3][1])


class TrialSettingsTests(unittest.TestCase):
    def test_invalid_settings_are_rejected(self):
        from pde_rsi.harness_trials import check_settings
        for settings in ({"trial_calls": 0}, {"trial_rounds": True}, {"trial_seconds": float("nan")},
                         {"trial_submissions": -1}, {"max_proposals": 1.5}):
            with self.assertRaises(ValueError):
                check_settings(settings)


class PairComparabilityTests(unittest.TestCase):
    def pair(self):
        score = {"passes": 11, "cases": 12, "capped_macro_relative_l2": 0.0034846751975824847,
                 "class_means": {"class_a": 0.0034846751975824847}}
        branch = {"score": score, "allocation": {"seconds": 720, "cpu_seconds": 4000, "model_calls": 8},
                  "starting_state_sha256": "same-P-M-and-conversation", "shared_limits_hit": [],
                  "local_limits_hit": ["branch_resource_budget_exhausted"], "model_calls": 2,
                  "validation_submissions": 2}
        return {name: copy.deepcopy(branch) for name in ("incumbent", "proposed")}

    def test_recorded_tie_and_different_actual_usage_are_comparable(self):
        from pde_rsi.harness_trials import pair_inconclusive_reason
        pair = self.pair()
        pair["proposed"]["model_calls"] = 7
        pair["proposed"]["validation_submissions"] = 1
        self.assertIsNone(pair_inconclusive_reason(pair))
        self.assertFalse(compare_trial(pair["incumbent"]["score"], pair["proposed"]["score"])["promote"])

    def test_all_local_stop_reasons_are_normal(self):
        from pde_rsi.harness_trials import pair_inconclusive_reason, LOCAL_LIMIT_EVENTS
        for event in LOCAL_LIMIT_EVENTS:
            pair = self.pair()
            pair["proposed"]["local_limits_hit"] = [event]
            with self.subTest(event=event):
                self.assertIsNone(pair_inconclusive_reason(pair))

    def test_shared_limit_and_failed_branch_are_inconclusive(self):
        from pde_rsi.harness_trials import pair_inconclusive_reason
        pair = self.pair()
        pair["proposed"]["shared_limits_hit"] = ["shared_model_budget_exhausted"]
        self.assertIn("shared_model_budget_exhausted", pair_inconclusive_reason(pair))
        self.assertIn("parent_wall", pair_inconclusive_reason(self.pair(), shared_limits=["parent_wall"]))
        self.assertEqual(pair_inconclusive_reason(self.pair(), failure="branch crashed"), "branch crashed")

    def test_unequal_allocations_start_state_or_coverage_are_inconclusive(self):
        from pde_rsi.harness_trials import pair_inconclusive_reason
        pair = self.pair(); pair["proposed"]["allocation"]["seconds"] = 600
        self.assertIn("unequal allocated", pair_inconclusive_reason(pair))
        pair = self.pair(); pair["proposed"]["starting_state_sha256"] = "different"
        self.assertIn("identical solver", pair_inconclusive_reason(pair))
        pair = self.pair(); pair["proposed"]["score"]["cases"] = 11
        self.assertIn("different validation", pair_inconclusive_reason(pair))


class RecheckFixTests(unittest.TestCase):
    """Regression tests for the v3 review fixes."""

    def test_deeply_nested_controller_is_rejected_not_raised(self):
        for tail in ("\nX = 1" + "+1"*14000, "\nX = " + "-"*25000 + "1"):
            with self.assertRaises(C.ProgramRejected):
                C.check_controller(C.DEFAULT_CONTROLLER + tail)

    def test_format_field_traversal_is_rejected(self):
        with self.assertRaises(C.ProgramRejected):
            C.check_controller(C.DEFAULT_CONTROLLER + "\nX = '{0.__globals__}'.format(len)")

    def test_proxy_budget_refusal_is_recognisable(self):
        from pde_rsi.bench.proxy import Caps, Meter, MeteringProxy
        from pde_rsi.model_backend import ModelBackend, ModelCallError
        meter = Meter(Caps(0, 10, 10), "us.anthropic.claude-opus-5-5")  # already exhausted
        with MeteringProxy(meter, "token-unused", upstream="http://127.0.0.1:9") as proxy:
            config = ModelConfig(proxy.url, "us.anthropic.claude-opus-5-5", protocol="bedrock_converse",
                                 response_format="none", api_key_env="UNSET_FOR_TEST")
            with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp") as temporary:
                with self.assertRaises(ModelCallError) as caught:
                    ModelBackend(config).complete([{"role": "user", "content": "x"}], {}, Path(temporary)/"call",
                                                  timeout=10)
        self.assertIn("budget exhausted", str(caught.exception).lower().replace("_", " "))

    def test_v3_system_prompt_admits_harness_proposals(self):
        from pde_rsi.code_agents import system_prompt
        old = "memory_update, matching the supplied schema"
        self.assertIn(old, system_prompt(True, True))
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp") as temporary:
            recorder = Recorder(CONFIG)
            starting = CodeVersion(CONFIG.model, program=modular.starting_program(), improvement_workflow=WORKFLOW)
            run_arm(Path(temporary)/"arm", starting, TASKS["evolution"], TASKS["development"], 1, True,
                    Budget(2000, 300), recorder, 3, attempts_per_round=1, protocol=FakeModular(),
                    controller=C.DEFAULT_CONTROLLER, harness_trials={})
            system = recorder.requests[0][0]["content"]
        self.assertIn("in a harness round, the harness proposal keys", system)


def policy_controller(body):
    """The v3.1 default controller with choose_test_policy returning body (a Python expression)."""
    return C.DEFAULT_CONTROLLER_V31.replace(
        '    return {"self_test_cases": [], "max_relative_l2": 1.0, "require_train_gain": False, "experiments": 0,\n'
        '            "note": ""}\n', f"    return {body}\n")


class PolicyBackend:
    """Round 1: router + good heat. Later rounds: kind decides the proposal."""
    def __init__(self, config, kind):
        self.config, self.calls, self.kind, self.requests = config, 0, kind, []

    def complete(self, messages, schema, directory, timeout):
        self.calls += 1
        self.requests.append(messages)
        if self.calls == 1:
            return proposal([{"family": "identify", "change_summary": "router", "code": ROUTER},
                             {"family": "heat", "change_summary": "heat", "code": part("heat", "GOOD")}])
        if self.kind == "no_gain":  # a rewrite with the same training error
            return proposal([{"family": "heat", "change_summary": "same", "code": part("heat", "GOOD", "other")}])
        if self.kind == "experiment" and self.calls == 2:
            return proposal([{"family": "caputo", "change_summary": "caputo", "code": part("caputo", "GOOD")}],
                            experiment={"cases": [TASKS["evolution"][0].task_id], "question": "does it run?"})
        return proposal([{"family": "caputo", "change_summary": "caputo", "code": part("caputo", "GOOD")}])


def run_policy(controller, kind, rounds=2):
    starting = CodeVersion(CONFIG.model, program=modular.starting_program(), improvement_workflow=WORKFLOW)
    backend = PolicyBackend(CONFIG, kind)
    temporary = tempfile.mkdtemp(dir=PROJECT_ROOT/".runtime/tmp")
    report, version, _ = run_arm(Path(temporary)/"arm", starting, TASKS["evolution"], TASKS["development"], rounds,
                                 True, Budget(4000, 300), backend, 8, attempts_per_round=1, protocol=FakeModular(),
                                 controller=controller, harness_trials={"first_round": 99}, test_policy=True)
    events = [json.loads(line) for line in (Path(temporary)/"arm/events.jsonl").read_text().splitlines()]
    validations = len(list((Path(temporary)/"arm").glob("candidate-validation-*.json")))
    shutil.rmtree(temporary)
    return report, version, events, validations, backend


class TestPolicyCheckTests(unittest.TestCase):
    def test_answers_are_checked_and_clamped(self):
        state = {"training_case_ids": ["a", "b"], "test_policy_limits": C.TEST_POLICY_LIMITS}
        got = C.checked(C.TEST_POLICY_FUNCTION, {"self_test_cases": ["b", "zzz", "b"], "max_relative_l2": 7,
                                                 "require_train_gain": True, "experiments": 9}, state)
        self.assertEqual(got, {"self_test_cases": ["b"], "max_relative_l2": 1.0, "require_train_gain": True,
                               "experiments": 2, "note": ""})
        self.assertEqual(C.checked(C.TEST_POLICY_FUNCTION, {"max_relative_l2": 0.0}, state)["max_relative_l2"], 1e-4)
        for bad in ({"experiments": True}, {"max_relative_l2": "x"}, {"gate": "off"}, {"self_test_cases": "a"}):
            with self.assertRaises(C.ControllerError):
                C.checked(C.TEST_POLICY_FUNCTION, bad, state)

    def test_a_controller_without_the_function_gets_the_default_policy(self):
        source = C.DEFAULT_CONTROLLER.replace('"focus": None, "note": ""}\n\n\ndef build',
                                              '"focus": "accuracy", "note": ""}\n\n\ndef build')
        controller = C.Controller(source)
        self.assertFalse(controller.is_default)
        self.assertEqual(controller.run(C.TEST_POLICY_FUNCTION, {}), C.DEFAULT_TEST_POLICY)
        self.assertEqual(controller.failures, [])
        self.assertTrue(C.Controller(C.DEFAULT_CONTROLLER_V31).is_default)


@NEEDS_BWRAP
class TestPolicyRunTests(unittest.TestCase):
    def test_default_policy_behaves_like_v3(self):
        report, version, events, validations, backend = run_policy(C.DEFAULT_CONTROLLER_V31, "caputo")
        self.assertEqual(validations, 2)
        self.assertIn("GOOD", version.program["caputo"])
        round_message = json.loads(backend.requests[0][-1]["content"])
        self.assertEqual(round_message["controller"]["test_policy"], C.DEFAULT_TEST_POLICY)
        self.assertEqual(round_message["experiments_this_round"], 0)

    def test_required_training_gain_blocks_a_no_gain_candidate_before_validation(self):
        source = policy_controller('{"require_train_gain": state["iteration"] > 1}')
        report, version, events, validations, _ = run_policy(source, "no_gain")
        blocked = [e for e in events if e.get("event") == "self_test" and e.get("test_policy_failures")]
        self.assertEqual(len(blocked), 1)
        self.assertEqual(blocked[0]["test_policy_failures"][0]["rule"], "require_train_gain")
        self.assertEqual(validations, 1)  # only round 1 used a validation submission

    def test_stricter_limit_on_self_tested_cases_blocks_submission(self):
        source = policy_controller('{"max_relative_l2": 1e-3}')  # caputo (no part yet) has 1e-2
        report, version, events, validations, _ = run_policy(source, "caputo", rounds=1)
        failure = next(e for e in events if e.get("event") == "self_test")["test_policy_failures"][0]
        self.assertEqual(failure["rule"], "max_relative_l2")
        caputo = {t.task_id for t in TASKS["evolution"] if t.family == "caputo"}
        self.assertTrue(failure["cases"]) and self.assertTrue(set(failure["cases"]) <= caputo)
        self.assertEqual(validations, 0)

    def test_granted_experiment_runs_without_a_submission(self):
        source = policy_controller('{"experiments": 1}')
        report, version, events, validations, _ = run_policy(source, "experiment")
        self.assertEqual(sum(e.get("event") == "experiment" for e in events), 1)
        self.assertEqual(validations, 2)
        self.assertIn("GOOD", version.program["caputo"])


class ThrowawayNameTests(unittest.TestCase):
    def test_bare_underscore_is_allowed_and_dunder_names_are_not(self):
        C.check_controller(C.DEFAULT_CONTROLLER + "\n\ndef count(xs):\n    return sum(1 for _ in xs)\n")
        for bad in ("X = __builtins__", "X = _private", "X = __import__"):
            with self.assertRaises(C.ProgramRejected):
                C.check_controller(C.DEFAULT_CONTROLLER + "\n" + bad)


class RegressionBackend:
    """Round 1: router + good heat. Later rounds: caputo improves but heat regresses (its training cases fail)."""
    def __init__(self, config):
        self.config, self.calls, self.requests = config, 0, []

    def complete(self, messages, schema, directory, timeout):
        self.calls += 1
        self.requests.append(messages)
        if self.calls == 1:
            return proposal([{"family": "identify", "change_summary": "router", "code": ROUTER},
                             {"family": "heat", "change_summary": "heat", "code": part("heat", "GOOD")}])
        return proposal([{"family": "heat", "change_summary": "worse heat", "code": part("heat", "BAD")},
                         {"family": "caputo", "change_summary": "caputo", "code": part("caputo", "GOOD")}])


class PhaseModular(FakeModular):
    """Records the budget phase and the number of cases of every evaluation."""
    def __init__(self):
        self.calls = []

    def evaluate(self, tasks, version, budget, solution_directory=None):
        self.calls.append((budget.phase, len(tasks)))
        return super().evaluate(tasks, version, budget, solution_directory)


class TailModular(FakeModular):
    """Mandatory self-test: the first training case of each family. A part marked TAIL solves its family's cases
    but breaks (relative L2 2) on the family's last training case."""
    def self_test_tasks(self, evolution):
        first = {}
        for task in evolution:
            first.setdefault(task.family, task)
        return list(first.values())

    def evaluate(self, tasks, version, budget, solution_directory=None):
        rows = super().evaluate(tasks, version, budget, solution_directory)
        last = {task.family: task.task_id for task in TASKS["evolution"]}
        for row_ in rows:
            if "TAIL" in version.program.get(row_["family"], "") and row_["task_id"] == last[row_["family"]]:
                row_.update(relative_l2=2.0, final_relative_l2=2.0, passed=False, accuracy_pass=False)
        return rows


class TailBackend:
    """Round 1: router + good heat + a caputo part that breaks on caputo's last (non-mandatory) training case."""
    def __init__(self, config):
        self.config, self.calls, self.requests = config, 0, []

    def complete(self, messages, schema, directory, timeout):
        self.calls += 1
        self.requests.append(messages)
        return proposal([{"family": "identify", "change_summary": "router", "code": ROUTER},
                         {"family": "heat", "change_summary": "heat", "code": part("heat", "GOOD")},
                         {"family": "caputo", "change_summary": "caputo", "code": part("caputo", "GOOD TAIL")}])


def run_gate(backend, rounds, protocol=None, **options):
    starting = CodeVersion(CONFIG.model, program=modular.starting_program(), improvement_workflow=WORKFLOW)
    temporary = tempfile.mkdtemp(dir=PROJECT_ROOT/".runtime/tmp")
    report, version, _ = run_arm(Path(temporary)/"arm", starting, TASKS["evolution"], TASKS["development"], rounds,
                                 True, Budget(4000, 300), backend, 8, attempts_per_round=1,
                                 protocol=protocol or FakeModular(), **options)
    events = [json.loads(line) for line in (Path(temporary)/"arm/events.jsonl").read_text().splitlines()]
    validations = len(list((Path(temporary)/"arm").glob("candidate-validation-*.json")))
    shutil.rmtree(temporary)
    return report, version, events, validations


class TrainGateTests(unittest.TestCase):
    """Harness v3.2: self-test on every training case, no submission that loses a training pass."""
    def test_a_lost_training_pass_blocks_submission_until_the_waiver(self):
        backend = RegressionBackend(CONFIG)
        report, version, events, validations = run_gate(backend, 4, train_gate=True)
        blocked = [e for e in events if e.get("event") == "self_test" and e.get("test_policy_failures")]
        self.assertEqual([e["iteration"] for e in blocked], [2, 3])
        failure = blocked[0]["test_policy_failures"][0]
        self.assertEqual(failure["rule"], "no_training_regression")
        heat = {t.task_id for t in TASKS["evolution"] if t.family == "heat"}
        self.assertEqual(set(failure["cases"]), heat)
        self.assertEqual(validations, 2)  # round 1, and round 4 with the rule waived
        message = json.loads(backend.requests[3][-1]["content"])
        self.assertIn("training_regression_rule", message)
        self.assertNotIn("training_regression_rule", json.loads(backend.requests[2][-1]["content"]))
        feedback = json.loads(backend.requests[2][-2]["content"])  # round 2's self-test message
        self.assertIn("no_training_regression", feedback["instruction"])

    def test_without_the_gate_the_regression_is_submitted(self):
        report, version, events, validations = run_gate(RegressionBackend(CONFIG), 2)
        self.assertEqual(validations, 2)
        self.assertFalse(any(e.get("test_policy_failures") for e in events))

    def test_a_broken_case_outside_the_mandatory_ones_that_the_active_fails_does_not_block(self):
        self.assertGreater(sum(t.family == "caputo" for t in TASKS["evolution"]), 1)
        report, version, events, validations = run_gate(TailBackend(CONFIG), 1, protocol=TailModular(),
                                                        train_gate=True)
        test = next(e for e in events if e.get("event") == "self_test")
        self.assertTrue(test["passed"])
        self.assertEqual(test["broken_cases"], [])
        self.assertEqual(validations, 1)

    def test_training_results_are_not_recomputed(self):
        protocol = PhaseModular()
        run_gate(Recorder(CONFIG), 3, protocol=protocol, train_gate=True)
        training = [phase for phase, count in protocol.calls if phase.startswith("evolution_")]
        self.assertEqual(training, ["evolution_001"])  # later rounds reuse the accepted candidates' self-tests
        tests = [count for phase, count in protocol.calls if phase.startswith("self_test_")]
        self.assertTrue(tests)
        self.assertEqual(set(tests), {len(TASKS["evolution"])})
        protocol = PhaseModular()
        run_gate(Recorder(CONFIG), 3, protocol=protocol)
        self.assertEqual([p for p, _ in protocol.calls if p.startswith("evolution_")],
                         ["evolution_001", "evolution_002", "evolution_003"])


@NEEDS_BWRAP
class HarnessV32Tests(unittest.TestCase):
    def test_controller_without_trials_never_offers_a_harness_round(self):
        backend = RegressionBackend(CONFIG)
        report, version, events, validations = run_gate(backend, 3, controller=C.DEFAULT_CONTROLLER_V31,
                                                        test_policy=True, train_gate=True)
        self.assertFalse(any(e.get("event") in ("harness_trial", "harness_proposal") for e in events))
        for request in backend.requests:
            message = json.loads(request[-1]["content"])
            self.assertNotIn("harness_offer", message.get("controller", {}))
        self.assertEqual([e["iteration"] for e in events if e.get("test_policy_failures")], [2, 3])
        self.assertEqual(validations, 1)


class NoopBackend:
    """Round 1: router + good heat. Later rounds: a heat rewrite with the same results, plus (shared=True) a
    router edit."""
    def __init__(self, config, shared=False):
        self.config, self.calls, self.requests, self.shared = config, 0, [], shared

    def complete(self, messages, schema, directory, timeout):
        self.calls += 1
        self.requests.append(messages)
        if self.calls == 1:
            return proposal([{"family": "identify", "change_summary": "router", "code": ROUTER},
                             {"family": "heat", "change_summary": "heat", "code": part("heat", "GOOD")}])
        updates = [{"family": "heat", "change_summary": "same", "code": part("heat", "GOOD", f"v{self.calls}")}]
        if self.shared:
            updates.append({"family": "identify", "change_summary": "router", "code": ROUTER+f"\n# r{self.calls}\n"})
        return proposal(updates)


class NoopGuardTests(unittest.TestCase):
    """Harness v3.3: no validation submission for a candidate with exactly the active solver's training results."""
    def test_an_unchanged_training_result_is_not_submitted(self):
        backend = NoopBackend(CONFIG)
        report, version, events, validations = run_gate(backend, 3, train_gate=True, noop_guard=True)
        blocked = [e for e in events if e.get("event") == "self_test" and e.get("test_policy_failures")]
        self.assertEqual([e["iteration"] for e in blocked], [2, 3])
        self.assertEqual(blocked[0]["test_policy_failures"], [{"rule": "no_training_change", "changed_parts": ["heat"]}])
        self.assertEqual(validations, 1)  # round 1 only
        feedback = json.loads(backend.requests[2][-2]["content"])  # round 2's self-test message
        self.assertIn("no_training_change", feedback["instruction"])
        self.assertIn("Harness v3.3", backend.requests[0][0]["content"])

    def test_without_the_guard_the_unchanged_candidate_is_submitted(self):
        report, version, events, validations = run_gate(NoopBackend(CONFIG), 2, train_gate=True)
        self.assertEqual(validations, 2)
        self.assertFalse(any(e.get("test_policy_failures") for e in events))

    def test_a_shared_part_change_is_submitted(self):
        report, version, events, validations = run_gate(NoopBackend(CONFIG, shared=True), 2, train_gate=True,
                                                        noop_guard=True)
        self.assertEqual(validations, 2)
        self.assertFalse(any(e.get("test_policy_failures") for e in events))

    def test_the_guard_needs_the_training_gate_and_the_floor_needs_a_test_policy(self):
        with self.assertRaises(ValueError):
            run_gate(NoopBackend(CONFIG), 1, noop_guard=True)
        with self.assertRaises(ValueError):
            run_gate(NoopBackend(CONFIG), 1, experiments_floor=1)

    def test_margin_sentence_only_when_asked(self):
        backend = Recorder(CONFIG)
        run_gate(backend, 1, margin_hint=True)
        self.assertIn("aim well below tolerance", backend.requests[0][0]["content"])
        backend = Recorder(CONFIG)
        run_gate(backend, 1)
        self.assertNotIn("aim well below tolerance", backend.requests[0][0]["content"])


@NEEDS_BWRAP
class ExperimentsFloorTests(unittest.TestCase):
    def test_the_default_policy_grants_the_floor(self):
        report, version, events, validations, backend = run_policy(C.DEFAULT_CONTROLLER_V31, "experiment")
        self.assertEqual(sum(e.get("event") == "experiment" for e in events), 0)  # no experiment without the floor
        starting = CodeVersion(CONFIG.model, program=modular.starting_program(), improvement_workflow=WORKFLOW)
        backend = PolicyBackend(CONFIG, "experiment")
        temporary = tempfile.mkdtemp(dir=PROJECT_ROOT/".runtime/tmp")
        run_arm(Path(temporary)/"arm", starting, TASKS["evolution"], TASKS["development"], 2, True, Budget(4000, 300),
                backend, 8, attempts_per_round=1, protocol=FakeModular(), controller=C.DEFAULT_CONTROLLER_V31,
                test_policy=True, experiments_floor=1)
        events = [json.loads(line) for line in (Path(temporary)/"arm/events.jsonl").read_text().splitlines()]
        shutil.rmtree(temporary)
        self.assertEqual(sum(e.get("event") == "experiment" for e in events), 1)
        self.assertEqual(json.loads(backend.requests[0][-1]["content"])["experiments_this_round"], 1)


ANALYSIS = '''import numpy as np
def analyze(cases):
    return {"ids": [c["case_id"] for c in cases], "splits": [c["split"] for c in cases], "x": np.linspace(0, 1, 3)}
'''


class AnalysisBackend:
    """Round 1: `analyses` analysis responses, then router + good heat; later rounds add caputo."""
    def __init__(self, config, analyses=1, code=ANALYSIS):
        self.config, self.calls, self.requests, self.analyses, self.code = config, 0, [], analyses, code

    def complete(self, messages, schema, directory, timeout):
        self.calls += 1
        self.requests.append(copy.deepcopy(messages))
        if self.calls <= self.analyses:
            cases = [TASKS["evolution"][0].task_id, TASKS["development"][0].task_id]
            return {"proposal": {"hypothesis": "look first", "analysis": {"code": self.code, "cases": cases,
                                                                          "question": "which splits?"},
                                 "next_improvement_policy": None, "memory_update": ""},
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "resolved_model": CONFIG.model,
                    "wall_seconds": 0.0}
        if self.calls == self.analyses+1:
            return proposal([{"family": "identify", "change_summary": "router", "code": ROUTER},
                             {"family": "heat", "change_summary": "heat", "code": part("heat", "GOOD")}])
        return proposal([{"family": "caputo", "change_summary": "caputo", "code": part("caputo", "GOOD")}])


class AnalysisRequestTests(unittest.TestCase):
    def test_requests_are_checked_before_any_run(self):
        from pde_rsi.code_agents import check_analysis_request
        from pde_rsi.codegen import ProgramRejected
        cases = {"a": None, "b": None}
        check_analysis_request({"code": ANALYSIS, "cases": ["a", "b"], "question": "q"}, cases)
        for bad in ({"code": ANALYSIS, "cases": ["zzz"], "question": "q"}, {"code": ANALYSIS, "cases": [], "question": "q"},
                    {"code": ANALYSIS, "cases": ["a"]}, {"code": ANALYSIS, "cases": ["a"], "question": "q", "x": 1}):
            with self.assertRaises(ValueError):
                check_analysis_request(bad, cases)
        for code in ("import os\ndef analyze(cases):\n    return 1\n", "def run(cases):\n    return 1\n",
                     "def analyze(cases):\n    return open('x')\n"):
            with self.assertRaises(ProgramRejected):
                check_analysis_request({"code": code, "cases": ["a"], "question": "q"}, cases)

    def test_schema_and_prompt(self):
        from pde_rsi.code_agents import proposal_schema
        schema = proposal_schema(classes=CLASSES, analysis_cases=5)
        self.assertIn("analysis", schema["properties"])
        self.assertNotIn("program_updates", schema["required"])
        self.assertIn("program_updates", proposal_schema(classes=CLASSES)["required"])


@NEEDS_BWRAP
class AnalysisSandboxTests(unittest.TestCase):
    def test_result_error_and_limit(self):
        from pde_rsi.codegen import run_analysis
        budget = Budget(10, 300, max_cpu_seconds=300)
        case = {"case_id": "c", "split": "training", "view": {}, "data": {"u": [1.0, 3.0], "x": [0.0, 1.0]}, "inputs": {}}
        fit = "import numpy as np\ndef analyze(cases):\n    d = cases[0]['data']\n    return np.polyfit(d['x'], d['u'], 1)\n"
        got = run_analysis(fit, [case], budget, 30)
        self.assertEqual(got["status"], "ok")
        self.assertEqual([round(v, 6) for v in json.loads(got["result"])], [2.0, 1.0])
        got = run_analysis("def analyze(cases):\n    return 1/0\n", [case], budget, 30)
        self.assertEqual(got["status"], "error")
        self.assertIn("ZeroDivisionError", got["message"])
        got = run_analysis("def analyze(cases):\n    while True:\n        pass\n", [case], budget, 2)
        self.assertEqual(got["status"], "error")
        self.assertIn("CPU-time", got["message"])
        got = run_analysis("def analyze(cases):\n    return 'x'*20000\n", [case], budget, 30, max_result_chars=100)
        self.assertTrue(got["truncated"])
        self.assertEqual(len(got["result"]), 100)
        self.assertGreater(budget.sandbox_cpu_seconds, 2)

    def test_an_analysis_uses_no_attempt(self):
        backend = AnalysisBackend(CONFIG)
        report, version, events, validations = run_gate(backend, 1, analyses_per_round=1)
        analysis = next(e for e in events if e.get("event") == "analysis")
        self.assertEqual(analysis["status"], "ok")
        self.assertEqual(validations, 1)  # the one attempt went to the solver proposal after the analysis
        result = json.loads(backend.requests[1][-1]["content"])["analysis_result"]
        self.assertEqual(json.loads(result["result"])["splits"], ["training", "validation"])
        self.assertEqual(result["analyses_remaining_this_round"], 0)
        self.assertIn("Harness v3.4 analysis tool", backend.requests[0][0]["content"])

    def test_an_analysis_beyond_the_allowance_uses_the_attempt(self):
        report, version, events, validations = run_gate(AnalysisBackend(CONFIG, analyses=2), 1, analyses_per_round=1)
        self.assertEqual(sum(e.get("event") == "analysis" for e in events), 1)
        self.assertEqual(sum(e.get("event") == "invalid_proposal" for e in events), 1)
        self.assertEqual(validations, 0)

    def test_earlier_analysis_code_is_compacted(self):
        backend = AnalysisBackend(CONFIG)
        run_gate(backend, 2, analyses_per_round=1)
        later = backend.requests[-1]
        analysis = [json.loads(m["content"]) for m in later if m["role"] == "assistant" and "analysis" in m["content"]]
        self.assertTrue(analysis)
        self.assertTrue(analysis[0]["analysis"]["code"].startswith("omitted; sha256"))

    def test_analysis_first_returns_an_early_proposal_once(self):  # harness v3.9
        from pde_rsi.code_agents import ANALYSIS_FIRST_RETURN
        backend = AnalysisBackend(CONFIG, analyses=0)
        report, version, events, validations = run_gate(backend, 1, analyses_per_round=1, analysis_first=True)
        self.assertEqual(sum(e.get("event") == "analysis_first_return" for e in events), 1)
        self.assertEqual(backend.requests[1][-1]["content"], ANALYSIS_FIRST_RETURN)
        self.assertEqual(validations, 1)  # returned once without using the attempt; the next proposal is submitted
        self.assertIn("Harness v3.9", backend.requests[0][0]["content"])

    def test_analysis_first_lets_the_proposal_after_an_analysis_through(self):
        report, version, events, validations = run_gate(AnalysisBackend(CONFIG), 1, analyses_per_round=1,
                                                        analysis_first=True)
        self.assertEqual(sum(e.get("event") == "analysis" for e in events), 1)
        self.assertFalse(any(e.get("event") == "analysis_first_return" for e in events))
        self.assertEqual(validations, 1)

    def test_analysis_first_needs_analyses(self):
        with self.assertRaises(ValueError):
            run_gate(AnalysisBackend(CONFIG), 1, analysis_first=True)


class LabelledModular(FakeModular):
    """Releases true labels on training rows, as the RSI-PDEbench protocols do; the oracle router solves every case."""
    def evaluate(self, tasks, version, budget, solution_directory=None):
        rows = super().evaluate(tasks, version, budget, solution_directory)
        oracle = "ORACLE = " in version.program.get("identify", "")
        for row_ in rows:
            row_["parameter_relative_errors"] = {"D": 0.05}
            if oracle:
                row_.update(relative_l2=1e-5, final_relative_l2=1e-5, passed=True, accuracy_pass=True)
        return rows

    def diagnostics(self, results):
        rows = super().diagnostics(results)
        for row_, result in zip(rows, results):
            row_["case_id"] = result["task_id"]
            if result["split"] == "evolution":
                row_.update(true_family=result["family"], true_parameters={"D": 1.0}, family_correct=True)
        return rows


class AttributionTests(unittest.TestCase):
    """Harness v3.5: coefficient errors on training rows, and the active solver re-run with the true labels."""
    def test_round_message_reports_the_attribution_once_per_active_solver(self):
        backend = Recorder(CONFIG)
        report, version, events, validations = run_gate(backend, 3, protocol=LabelledModular(), attribution=True)
        runs = [e for e in events if e.get("event") == "attribution"]
        self.assertEqual(len(runs), len({e["active_version_id"] for e in runs}))
        self.assertEqual(len(runs), 3)  # stub, after round 1, after round 2: three different active solvers
        block = json.loads(backend.requests[1][-1]["content"])["identification_attribution"]
        n = len(TASKS["evolution"])
        self.assertEqual(block["summary"]["training_cases"], n)
        self.assertEqual(block["summary"]["passed_true_coefficients"], n)
        self.assertEqual(block["summary"]["fail_only_from_identification"],
                         n-block["summary"]["passed_own_identification"])
        self.assertEqual(block["cases"][0]["max_coefficient_relative_error"], 0.05)
        self.assertIn("Harness v3.5", backend.requests[0][0]["content"])
        later = backend.requests[2]  # round 3: the round-2 block is shortened to its summary
        older = [json.loads(m["content"]) for m in later if m["role"] == "user" and "identification_attribution" in m["content"]]
        self.assertEqual(set(older[0]["identification_attribution"]), {"summary"})

    def test_coefficient_errors_only_on_training_rows(self):
        from pde_rsi.code_agents import CoefficientFeedback
        protocol = CoefficientFeedback(LabelledModular())
        results = LabelledModular().evaluate(TASKS["evolution"][:1]+TASKS["development"][:1],
                                             CodeVersion(CONFIG.model, program=modular.starting_program()), None)
        train, val = protocol.diagnostics(results)
        self.assertEqual(train["parameter_relative_errors"], {"D": 0.05})
        self.assertNotIn("parameter_relative_errors", val)
        self.assertTrue(protocol.modular)
        self.assertEqual(protocol.classes(), CLASSES)
        protocol.split_names = ("a-train", "a-val")
        self.assertEqual(protocol.protocol.split_names, ("a-train", "a-val"))

    def test_oracle_router_is_plain_and_passes_the_static_policy(self):
        import numpy as np
        from pde_rsi.code_agents import oracle_program
        from pde_rsi.codegen import check_program
        program = oracle_program({"identify": ROUTER, "heat": part("heat")},
                                 [{"case_id": "c1", "true_family": "heat", "true_parameters": {"D": np.float64(0.5)}}])
        self.assertIn("'D': 0.5", program["identify"])
        check_program(program["identify"], "identify")
        self.assertEqual(program["heat"], part("heat"))

    def test_attribution_needs_a_modular_protocol(self):
        from pde_rsi.code_agents import CodeProtocol
        with self.assertRaises(ValueError):
            run_gate(Recorder(CONFIG), 1, protocol=CodeProtocol(), attribution=True)


class MergedOracleTests(unittest.TestCase):
    """Harness v3.6: the attribution re-run wraps the model's own identify_case and replaces only class and values."""
    ROUTER_WITH_OWN_DISPATCH = '''def identify_case(problem):
    return {"family": "heat", "parameters": {"D": 0.9, "extra": 3.0}, "method": "spectral", "grid": 64}


def solve(problem):
    model = identify_case(problem)
    return {"used": dict(model)}
'''

    def run_router(self, program):
        import types
        namespace = {}
        exec(compile(program["identify"], "<router>", "exec"), namespace)  # noqa: S102 - test of harness-written code
        return namespace["solve"](types.SimpleNamespace(case_id="c1"))["used"]

    def test_values_are_replaced_and_everything_else_is_kept(self):
        from pde_rsi.code_agents import oracle_program
        label = [{"case_id": "c1", "true_family": "heat", "true_parameters": {"D": 0.5}}]
        used = self.run_router(oracle_program({"identify": self.ROUTER_WITH_OWN_DISPATCH}, label, merge=True))
        self.assertEqual(used, {"family": "heat", "parameters": {"D": 0.5, "extra": 3.0}, "method": "spectral",
                                "grid": 64})

    def test_a_wrong_class_starts_from_the_true_values_only(self):
        from pde_rsi.code_agents import oracle_program
        label = [{"case_id": "c1", "true_family": "caputo", "true_parameters": {"alpha": 0.4}}]
        used = self.run_router(oracle_program({"identify": self.ROUTER_WITH_OWN_DISPATCH}, label, merge=True))
        self.assertEqual(used, {"family": "caputo", "parameters": {"alpha": 0.4}, "method": "spectral"})

    def test_a_router_without_identify_case_gets_the_replacing_oracle(self):
        from pde_rsi.code_agents import ORACLE_ROUTER, oracle_program
        label = [{"case_id": "c1", "true_family": "heat", "true_parameters": {"D": 0.5}}]
        program = oracle_program({"identify": "def solve(problem):\n    return {}\n"}, label, merge=True)
        self.assertTrue(program["identify"].startswith(ORACLE_ROUTER[:40]))


class MarginModular(FakeModular):
    """A THIN part passes at 75 % of the tolerance; a missing part does not run."""
    def evaluate(self, tasks, version, budget, solution_directory=None):
        rows = []
        for task in tasks:
            code = version.program.get(task.family)
            error = 1.5e-3 if code and "THIN" in code else 1e-4 if code and "GOOD" in code else 5e-2 if code else 1.0
            rows.append({**row(task.task_id, task.family, task.family if code else None, error,
                               status="ok" if code else "error"), "split": task.split})
        return rows


class MarginBackend:
    """Round 1: router, a THIN heat part and (if given) a caputo part. Later rounds: a heat part that fails."""
    def __init__(self, config, caputo=None):
        self.config, self.calls, self.requests, self.caputo = config, 0, [], caputo

    def complete(self, messages, schema, directory, timeout):
        self.calls += 1
        self.requests.append(messages)
        if self.calls == 1:
            updates = [{"family": "identify", "change_summary": "router", "code": ROUTER},
                       {"family": "heat", "change_summary": "heat", "code": part("heat", "THIN")}]
            if self.caputo:
                updates.append({"family": "caputo", "change_summary": "caputo", "code": part("caputo", self.caputo)})
            return proposal(updates)
        return proposal([{"family": "heat", "change_summary": "worse", "code": part("heat", "BAD")}])


def round_messages(backend):
    """Each round's message, as first sent to the model, by iteration."""
    out = {}
    for messages in backend.requests:
        for message in messages:
            try:
                content = json.loads(message["content"]) if message["role"] == "user" else None
            except (TypeError, ValueError):
                continue
            if isinstance(content, dict) and "iteration" in content and "active_program" in content:
                out.setdefault(content["iteration"], content)
    return out


class MarginFocusTests(unittest.TestCase):
    """Harness v3.7: the active solver's accuracy margins on the training cases, and the margin focus."""
    def test_margins_classify_training_cases(self):
        from pde_rsi.code_agents import accuracy_margins
        rows = [dict(case_id="a", status="ok", passed=True, relative_l2=1.5e-3, final_relative_l2=1e-4),
                dict(case_id="b", status="ok", passed=True, relative_l2=1e-4, final_relative_l2=1e-4),
                dict(case_id="c", status="ok", passed=False, relative_l2=1e-3, final_relative_l2=6e-3, family_correct=True),
                dict(case_id="d", status="ok", passed=False, relative_l2=3e-2, final_relative_l2=3e-2),
                dict(case_id="e", status="ok", passed=False, relative_l2=3e-3, final_relative_l2=3e-3, family_correct=False),
                dict(case_id="f", status="timeout", passed=False, relative_l2=None),
                dict(case_id="g", status="ok", passed=False, relative_l2=1e-3, final_relative_l2=1e-3),  # a constraint
                dict(case_id="h", status="ok", passed=True, relative_l2=1.9e-3, final_relative_l2=0.0)]  # no tolerance
        margins = accuracy_margins(rows, {key: 2e-3 for key in "abcdefg"})
        self.assertEqual(margins["at_risk"], [{"case_id": "a", "error_over_tolerance": 0.75}])
        self.assertEqual(margins["near_misses"], [{"case_id": "c", "error_over_tolerance": 3.0}])
        self.assertEqual((margins["other_failures"], margins["only_margins"]), (4, False))
        self.assertTrue(accuracy_margins(rows[:3], {key: 2e-3 for key in "abc"})["only_margins"])

    def test_only_margins_left_sets_the_focus(self):
        backend = MarginBackend(CONFIG, caputo="GOOD")
        report, version, events, validations = run_gate(backend, 2, protocol=MarginModular(), train_gate=True,
                                                        margin_focus=True)
        margins = round_messages(backend)[2]["accuracy_margins"]
        self.assertTrue(margins["at_risk"] and not margins["near_misses"] and margins["other_failures"] == 0)
        self.assertIn("well below the tolerance", margins["focus"])
        self.assertIn("Harness v3.7", backend.requests[0][0]["content"])

    def test_a_stalled_solver_gets_the_focus_despite_other_failures(self):
        backend = MarginBackend(CONFIG, caputo="BAD")  # runs, but 25 tolerances off
        report, version, events, validations = run_gate(backend, 4, protocol=MarginModular(), train_gate=True,
                                                        margin_focus=True)
        rounds = round_messages(backend)
        self.assertTrue(rounds[2]["accuracy_margins"]["at_risk"])
        self.assertGreater(rounds[2]["accuracy_margins"]["other_failures"], 0)
        self.assertEqual(["focus" in rounds[k]["accuracy_margins"] for k in (2, 3, 4)], [False, False, True])
        self.assertEqual([e["unchanged_rounds"] for e in events if e.get("event") == "margins"], [0, 0, 1, 2])

    def test_no_margins_without_the_option(self):
        backend = MarginBackend(CONFIG, caputo="GOOD")
        run_gate(backend, 2, protocol=MarginModular(), train_gate=True)
        self.assertNotIn("accuracy_margins", round_messages(backend)[2])


class PartDependencyTests(unittest.TestCase):
    """Harness v3.8: the parts a case's solve depends on, for incremental evaluation."""
    def test_names_and_solver_lookups_are_followed_but_not_the_routers_class_names(self):
        from pde_rsi.modular import part_dependencies
        roots = ["identify", "common", "heat"]
        program = {"identify": ROUTER+'\nSEEN = ["heat", "caputo"]\n', "heat": part("heat"), "caputo": part("caputo")}
        self.assertEqual(part_dependencies(program, roots), {"identify", "heat"})
        program["heat"] = part("heat")+"\n\ndef heat_extra():\n    return caputo_value()\n"
        self.assertEqual(part_dependencies(program, roots), {"identify", "heat", "caputo"})
        program["heat"] = part("heat")+'\n\ndef heat_extra(p, m):\n    return SOLVERS["caputo"](p, m)\n'
        self.assertEqual(part_dependencies(program, roots), {"identify", "heat", "caputo"})
        program["caputo"] = "def broken(:\n"
        self.assertEqual(part_dependencies(program, roots), set(program))

    def test_any_other_solvers_lookup_depends_on_every_part(self):
        from pde_rsi.modular import part_dependencies
        roots = ["identify", "common", "heat"]
        program = {"identify": ROUTER.replace("SOLVERS[problem.family]", 'SOLVERS[model["family"]]'),
                   "heat": part("heat"), "caputo": part("caputo")}
        self.assertEqual(part_dependencies(program, roots), {"identify", "heat"})
        rerouted = ROUTER.replace("SOLVERS[problem.family]", "SOLVERS.get(base)")
        self.assertEqual(part_dependencies({**program, "identify": rerouted}, roots), set(program))
        looping = "def common_fit(p):\n    return [SOLVERS[k] for k in SOLVERS]\n"
        self.assertEqual(part_dependencies({**program, "common": looping}, roots), set(program) | {"common"})


class CountingModular(FakeModular):
    """Records the cases each evaluation runs; a CRASH marker anywhere makes every case fail to execute."""
    def __init__(self):
        self.ran = []

    def evaluate(self, tasks, version, budget, solution_directory=None):
        self.ran.append([task.task_id for task in tasks])
        rows = super().evaluate(tasks, version, budget, solution_directory)
        if any("CRASH" in code for code in version.program.values()):
            for row_ in rows:
                row_.update(status="execution_failure", passed=False, identified_family=None)
        return rows


class IncrementalEvaluationTests(unittest.TestCase):
    def setUp(self):
        from pde_rsi.code_agents import IncrementalEvaluation
        self.inner = CountingModular()
        self.protocol = IncrementalEvaluation(self.inner)
        self.tasks = TASKS["evolution"]
        self.budget = Budget(4000, 300)

    def version(self, **parts):
        program = {"identify": ROUTER, "heat": part("heat", "GOOD"), "caputo": part("caputo", "GOOD")}
        program.update({name: part(name, marker) for name, marker in parts.items()})
        return CodeVersion(CONFIG.model, program=program, improvement_workflow=WORKFLOW)

    def ids(self, family):
        return [task.task_id for task in self.tasks if task.family == family]

    def test_only_cases_of_changed_parts_run_and_rows_match_a_full_run(self):
        self.protocol.evaluate(self.tasks, self.version(), self.budget)
        changed = self.version(caputo="BAD")
        rows = self.protocol.evaluate(self.tasks, changed, self.budget)
        self.assertEqual(self.inner.ran[-1], self.ids("caputo"))
        self.assertEqual(rows, FakeModular().evaluate(self.tasks, changed, self.budget))
        self.assertEqual(self.protocol.counts, {"reused": len(self.ids("heat")), "run": 2*len(self.tasks)-len(self.ids("heat"))})

    def test_a_changed_program_runs_at_least_one_case(self):
        self.protocol.evaluate(self.tasks, self.version(), self.budget)
        self.protocol.evaluate(self.tasks, self.version(caputo="BAD"), self.budget)
        self.protocol.evaluate(self.tasks, self.version(), self.budget)  # every row known, from two programs
        self.assertEqual(self.inner.ran[-1], [self.tasks[0].task_id])

    def test_when_every_run_case_fails_the_call_runs_in_full(self):
        self.protocol.evaluate(self.tasks, self.version(), self.budget)
        rows = self.protocol.evaluate(self.tasks, self.version(caputo="CRASH"), self.budget)
        self.assertEqual(self.inner.ran[-2:], [self.ids("caputo"), self.ids("heat")])
        self.assertTrue(all(row_["status"] == "execution_failure" for row_ in rows))

    def test_frozen_evaluations_always_run_in_full(self):
        self.protocol.evaluate(self.tasks, self.version(), self.budget)
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp") as temporary:
            self.protocol.evaluate(self.tasks, self.version(), self.budget, solution_directory=Path(temporary))
        self.assertEqual(self.inner.ran[-1], [task.task_id for task in self.tasks])


PROBE = '''def probe(solve, cases, make_problem):
    return len(cases)
'''


class ProbeRequestTests(unittest.TestCase):
    def test_requests_are_checked_before_any_run(self):
        from pde_rsi.code_agents import check_probe_request
        from pde_rsi.codegen import ProgramRejected
        cases = {"a": None}
        check_probe_request({"code": PROBE, "cases": ["a"], "question": "q"}, cases)
        for bad in ({"code": PROBE, "cases": ["zzz"], "question": "q"}, {"code": PROBE, "cases": [], "question": "q"},
                    {"code": PROBE, "cases": ["a"], "question": "q", "x": 1}):
            with self.assertRaises(ValueError):
                check_probe_request(bad, cases)
        for code in ("import os\ndef probe(solve, cases, make_problem):\n    return 1\n",
                     "def probe(solve):\n    return 1\n", "def analyze(cases):\n    return 1\n"):
            with self.assertRaises(ProgramRejected):
                check_probe_request({"code": code, "cases": ["a"], "question": "q"}, cases)

    def test_schema(self):
        from pde_rsi.code_agents import proposal_schema
        schema = proposal_schema(classes=CLASSES, probe_cases=5)
        self.assertIn("probe", schema["properties"])
        self.assertNotIn("program_updates", schema["required"])

    def test_polish_means_every_case_passes_within_ten_percent(self):
        from pde_rsi.code_agents import polish_only
        active = [row("a", "heat", "heat", 1e-4), row("b", "heat", "heat", 1e-3)]
        self.assertTrue(polish_only([row("a", "heat", "heat", 1.05e-4), row("b", "heat", "heat", 0.95e-3)], active))
        self.assertFalse(polish_only([row("a", "heat", "heat", 1.2e-4), row("b", "heat", "heat", 1e-3)], active))
        self.assertFalse(polish_only([row("a", "heat", "heat", 1e-4), row("b", "heat", "heat", 3e-3)], active))

    def test_the_rule_needs_the_training_gate_and_probes(self):
        with self.assertRaises(ValueError):
            run_gate(RobustnessBackend(CONFIG), 1, robustness_guard=True, probes_per_round=1)
        with self.assertRaises(ValueError):
            run_gate(RobustnessBackend(CONFIG), 1, robustness_guard=True, train_gate=True)


@NEEDS_BWRAP
class ProbeSandboxTests(unittest.TestCase):
    def test_the_probe_calls_the_candidate_on_a_problem_it_builds(self):
        from pde_rsi.codegen import run_probe
        program = modular.assemble({"identify": ROUTER, "heat": part("heat")})
        case = {"case_id": "c", "split": "training", "view": {"memory_mb": 1000}, "data": {"u": [1.0]}, "inputs": {}}
        code = ("def probe(solve, cases, make_problem):\n"
                "    problem = make_problem(cases[0]['view'], family='heat')\n"
                "    out = solve(problem)\n"
                "    return {'u': out['u'], 'family': out['model']['family'], 'memory': problem.memory_mb,\n"
                "            'clock': problem.elapsed_seconds() >= 0}\n")
        got = run_probe(program, code, [case], Budget(10, 300, max_cpu_seconds=300), 30)
        self.assertEqual(got["status"], "ok")
        self.assertEqual(json.loads(got["result"]), {"u": 1.0, "family": "heat", "memory": 1000, "clock": True})
        self.assertEqual(got["solves"], 1)
        missing = code.replace("family='heat'", "family='caputo'")
        got = run_probe(program, missing, [case], Budget(10, 300, max_cpu_seconds=300), 30)
        self.assertEqual(got["status"], "error")
        self.assertIn("KeyError", got["message"])


class RobustnessBackend:
    """Round 1: router + good heat and caputo (every training case passes). Later rounds: a polished heat part
    (same errors); in the rounds listed in probe_rounds a probe of the active program comes first."""
    def __init__(self, config, probe_rounds=()):
        self.config, self.calls, self.requests, self.probe_rounds = config, 0, [], set(probe_rounds)
        self.round = 0

    def complete(self, messages, schema, directory, timeout):
        self.calls += 1
        self.requests.append(copy.deepcopy(messages))
        last = json.loads(messages[-1]["content"]) if messages[-1]["role"] == "user" and \
            messages[-1]["content"].startswith("{") else {}
        if "active_program" in last:
            self.round = last["iteration"]
            if self.round in self.probe_rounds:
                return {"proposal": {"hypothesis": "test beyond training", "probe": {
                            "code": PROBE, "cases": [TASKS["evolution"][0].task_id], "question": "how many?"},
                            "next_improvement_policy": None, "memory_update": ""},
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "resolved_model": CONFIG.model,
                        "wall_seconds": 0.0}
        if self.round == 1:
            return proposal([{"family": "identify", "change_summary": "router", "code": ROUTER},
                             {"family": "heat", "change_summary": "heat", "code": part("heat", "GOOD")},
                             {"family": "caputo", "change_summary": "caputo", "code": part("caputo", "GOOD")}])
        return proposal([{"family": "heat", "change_summary": "polish", "code": part("heat", f"GOOD {self.calls}")}])


class RobustnessRuleTests(unittest.TestCase):
    """Harness v3.8: once training is saturated, a polish needs a probe in its round before it is submitted."""
    def blocked(self, events):
        return [e["iteration"] for e in events if e.get("event") == "self_test"
                and any(f["rule"] == "probe_required" for f in e.get("test_policy_failures") or [])]

    @NEEDS_BWRAP
    def test_a_probe_in_the_round_lets_the_polish_through(self):
        backend = RobustnessBackend(CONFIG, probe_rounds={3})
        report, version, events, validations = run_gate(backend, 3, train_gate=True, probes_per_round=1,
                                                        robustness_guard=True)
        self.assertEqual(self.blocked(events), [2])
        self.assertEqual([e["iteration"] for e in events if e.get("event") == "probe"], [3])
        self.assertEqual(validations, 2)  # rounds 1 and 3
        rounds = round_messages(backend)
        self.assertNotIn("robustness_focus", rounds[1])
        self.assertIn("training cannot show what still fails", rounds[2]["robustness_focus"])
        self.assertIn("Harness v3.8 probe tool", backend.requests[0][0]["content"])
        result = json.loads(backend.requests[-1][-1]["content"])["probe_result"]
        self.assertEqual((result["status"], result["result"], result["probed"]), ("ok", "1", "the active program"))

    def test_the_rule_is_waived_after_two_blocked_rounds(self):
        backend = RobustnessBackend(CONFIG)
        report, version, events, validations = run_gate(backend, 4, train_gate=True, probes_per_round=1,
                                                        robustness_guard=True)
        self.assertEqual(self.blocked(events), [2, 3])
        self.assertEqual(validations, 2)  # rounds 1 and 4
        self.assertIn("waived this round", round_messages(backend)[4]["robustness_focus"])

    def test_without_the_rule_the_polish_is_submitted(self):
        report, version, events, validations = run_gate(RobustnessBackend(CONFIG), 3, train_gate=True,
                                                        probes_per_round=1)
        self.assertEqual(self.blocked(events), [])
        self.assertEqual(validations, 3)

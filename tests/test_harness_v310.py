"""Harness v3.10: the arm's own draft (rule repairs and a completeness note, never a test result), the coverage
rule and self-test reuse."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from pde_rsi import modular
from pde_rsi.code_agents import CodeVersion, class_covered, coverage_dropped, request_draft
from pde_rsi.runner import Budget
from pde_rsi.storage import PROJECT_ROOT
from tests.test_harness_v3 import TASKS, RegressionBackend, run_gate
from tests.test_modular import CLASSES, ROUTER, WORKFLOW, FakeModular, part
from tests.test_single_v2 import CONFIG, response


class DraftBackend:
    """1: heat with a forbidden import (rejected); 2: router and heat; 3: caputo, after the completeness note."""
    def __init__(self, config):
        self.config, self.calls, self.requests = config, 0, []

    def complete(self, messages, schema, directory, timeout):
        self.calls += 1
        self.requests.append(copy.deepcopy(messages))
        if self.calls == 1:
            return response([{"family": "heat", "change_summary": "h", "code": "import os\n"+part("heat", "BAD")}], False)
        if self.calls == 2:
            return response([{"family": "identify", "change_summary": "router", "code": ROUTER},
                             {"family": "heat", "change_summary": "heat", "code": part("heat", "GOOD")}], False)
        return response([{"family": "caputo", "change_summary": "caputo", "code": part("caputo", "GOOD")}], False)


class DraftTests(unittest.TestCase):
    def test_draft_is_repaired_and_completed_without_test_results(self):
        program = {name: code for name, code in modular.starting_program().items() if name not in CLASSES}
        starting = CodeVersion(CONFIG.model, program=program, improvement_workflow=WORKFLOW)
        backend = DraftBackend(CONFIG)
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp") as temporary:
            version, record = request_draft(Path(temporary)/"draft", starting, TASKS["evolution"], TASKS["development"],
                                            backend, FakeModular(), Budget(1000, 300), 60, 500000, 3)
            saved = json.loads((Path(temporary)/"draft/one_shot.json").read_text())
        self.assertEqual((record["status"], record["repairs"], record["coverage_asks"]), ("ok", 1, 1))
        self.assertEqual(saved["status"], "ok")
        self.assertEqual(len(record["requests"]), 3)
        self.assertIn("GOOD", version.program["heat"])
        self.assertIn("GOOD", version.program["caputo"])
        repair = backend.requests[1][-1]["content"]
        self.assertIn("Rejected before execution", repair)
        completeness = json.loads(backend.requests[2][-1]["content"])
        self.assertEqual(completeness["classes_without_code"], ["caputo"])
        for messages in backend.requests[1:]:  # follow-ups carry no test result
            self.assertNotIn("diagnostics\": [{", messages[-1]["content"])

    def test_class_coverage_and_coverage_drop(self):
        program = {"identify": "if p.layout == '4d_points': return SOLVERS['elliptic_4d'](p)", "common": "",
                   "heat": part("heat")}
        self.assertTrue(class_covered(program, "heat") and class_covered(program, "elliptic_4d"))
        self.assertFalse(class_covered(program, "caputo"))
        names = ["heat", "elliptic_4d", "4d_points"]
        self.assertEqual(coverage_dropped(program, {**program, "identify": "pass"}, names), ["elliptic_4d", "4d_points"])
        self.assertEqual(coverage_dropped(program, {k: v for k, v in program.items() if k != "heat"}, names), ["heat"])
        self.assertEqual(coverage_dropped(program, program, names), [])


class ArmTests(unittest.TestCase):
    def test_arm_starts_from_its_draft_with_coverage_and_reuse(self):
        backend = RegressionBackend(CONFIG)
        report, version, events, validations = run_gate(backend, 3, train_gate=True, draft_first=True,
                                                        coverage_guard=True, selftest_reuse=True)
        draft = [e for e in events if e.get("event") == "draft"]
        self.assertEqual(len(draft), 1)
        self.assertEqual(report["budget"]["model_calls"], sum(1 for _ in backend.requests))
        rounds = [json.loads(m[-1]["content"]) for m in backend.requests if m[-1]["content"].startswith("{")
                  and "remaining_rounds_including_this_one" in m[-1]["content"]]
        self.assertTrue(rounds and all("coverage" in r for r in rounds))
        self.assertIn("Harness v3.10 coverage rule", backend.requests[-1][0]["content"])


if __name__ == "__main__":
    unittest.main()

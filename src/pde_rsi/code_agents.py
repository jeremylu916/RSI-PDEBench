"""Code-writing single-run and recursive improvement agents on public PDE tasks.

The frozen model writes complete Python solver modules, one per PDE family. The
harness checks each module against a static policy, executes it in a sandbox,
evaluates it with the unchanged independent evaluator, and applies the same
acceptance gate used by the settings agents. The single run is one model request
whose programs are frozen as returned; the RSI arm iterates with the gate.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import copy
import dataclasses
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
import re
import os
import platform
import time

from .agent_runs import METRICS, metric_summary, public_tasks
from .agent_runs import released_diagnostics as released_1d
from .codegen import (
    ALLOWED_MODULES, MAX_CODE_CHARS, MAX_OUTPUT_VALUES, ProgramRejected, agent_problem_record,
    STARTS, check_program, code_sha256, program_digest, run_program_task, sandbox_self_test, classical_program,
    starting_program,
)
from .evaluator import EVALUATOR_VERSION, acceptance_gate, failed_result
from .experiment import append_event, write_json
from .model_backend import ModelBackend, ModelCallError
from .runner import Budget, BudgetExceeded
from .storage import project_path
from .tasks import ALL_FAMILIES, FAMILIES, GROUP_FAMILIES, WAVE_FAMILIES, load_group_tasks, load_wave_tasks

PROTOCOL_VERSION = "code-agents-v2-self-test"
BROKEN_RELATIVE_L2 = 1.0
INITIAL_WORKFLOW = (
    "Inspect errors by family and instance. Identify the dominant error source: spatial or temporal "
    "truncation, initial-time singularity, transport, nonlinear coupling, interpolation onto evaluator "
    "nodes, or execution failure. Rewrite the solver programs of the families where a targeted numerical "
    "change should help, preserving exact IC/BC and resource limits. Use only the supplied task and "
    "diagnostic data."
)
SOLVER_CONTRACT_1D = f"""Each PDE family has one standalone Python module defining solve(problem). It returns
{{"x": x, "t": t, "u": u}} (or a tuple x, t, u):
- x: strictly increasing UNIFORM grid with x[0]=0 and x[-1]=problem.length, at least 3 points.
- t: Poisson returns t=[0.0]. Time-dependent families return strictly increasing t with t[0]=0 and
  t[-1]=problem.final_time, at least 3 points; nonuniform time grids are allowed.
- u: finite real array of shape (len(t), len(x)). u[0] must equal problem.initial(x) and
  u[:, 0] = u[:, -1] = 0 to within 1e-10 (Poisson: boundaries only).
problem attributes: family, equation, length, final_time, diffusivity, velocity, orders, weights,
left_boundary, right_boundary (both 0.0), relative_l2_tolerance, boundary_tolerance, initial_tolerance,
max_seconds, memory_mb, output_space_points, output_time_points.
problem.forcing(x, t) returns the source term at a NumPy array x and scalar time t. Time-dependent
families require t > 0, and fractional sources may be singular as t -> 0. Poisson ignores t.
problem.initial(x) returns u(x, 0). Forcing and initial data are black-box functions.
Caputo(alpha, u)(t) = 1/Gamma(1-alpha) * integral_0^t (t-s)^(-alpha) u_s(s) ds, history from t=0.
The evaluator linearly interpolates the returned solution onto output_space_points uniform x nodes
and output_time_points uniform t nodes (Poisson: x nodes only), then integrates squared error with
the trapezoidal rule. A returned grid containing those nodes avoids interpolation error.
Allowed imports: {", ".join(sorted(ALLOWED_MODULES))}.
Forbidden: file, network, or process access; eval, exec, compile, open, getattr, setattr, type, dir;
any name or attribute beginning with "_"; frame or code introspection. Programs run single-threaded
without a GPU in an isolated sandbox. Each solve is limited to max_seconds of wall and CPU time
(including about 0.5 s interpreter start-up), memory_mb of address space, and {MAX_OUTPUT_VALUES:,}
returned values. Each module is at most {MAX_CODE_CHARS:,} characters.
Write genuine numerical discretizations of the stated equation. Never infer, fit, or hard-code
closed-form solutions, and never branch on individual task identities or coefficients to special-case
a benchmark instance."""
SOLVER_CONTRACT_2D = """Two-dimensional families (spatial_dimension = 2, currently wave2d) differ as follows.
The domain is [0, length] x [0, length] with u = 0 on all four edges. solve(problem) returns
{"x": x, "y": y, "t": t, "u": u} (or a tuple x, y, t, u) where x and y are uniform grids from 0 to length
and u has shape (len(t), len(y), len(x)), i.e. u[n, j, i] = u(x[i], y[j], t[n]).
problem.forcing(x, y, t) and problem.initial(x, y) accept broadcastable arrays such as
numpy.meshgrid(x, y) outputs; problem.initial_velocity(x, y) returns u_t(x, y, 0).
wave2d solves u_tt - diffusivity*(u_xx + u_yy) = f with u(x,y,0) = initial and u_t(x,y,0) = initial_velocity;
wave_speed = sqrt(diffusivity). The source may be singular as t -> 0 but is integrable.
The evaluator linearly interpolates onto output_space_points uniform nodes in each of x and y and
output_time_points uniform times, so return only the time levels you need: the full array must stay
within the returned-value limit."""
SOLVER_CONTRACT_GROUP = """Group fractional families (fode, fpde_caputo, fpde_variable_order, fpde_variable_order_xt):
- All start from rest: u = 0 at t = 0, and t in [0, final_time].
- fode is a scalar problem (spatial_dimension = 0): problem.forcing(t) returns f(t), problem.initial()
  returns u(0) = 0, and solve(problem) returns {"t": t, "u": u} (or a tuple t, u) with u of shape (len(t),).
  The evaluator compares u at output_time_points uniform times.
- The fpde families live on x in [0, length] with u(0,t) = u(length,t) = 0. problem.forcing(x, t) accepts an
  array x and scalar t >= 0, problem.initial(x) returns the initial data, and solve(problem) returns
  {"x", "t", "u"} with u[t, x] as for the 1D families.
- The Caputo order: problem.alpha(t) returns orders[0] (constant order) or orders[0]*sin(t)**2
  (fpde_variable_order); for fpde_variable_order_xt, problem.alpha(x, t) returns orders[0]*sin(x)*t**2 for an
  array x. A variable order is evaluated at the current point:
  Caputo(alpha, u)(x, t) = 1/Gamma(1-alpha(x,t)) * integral_0^t (t-s)^(-alpha(x,t)) u_s(x, s) ds."""
SOLVER_CONTRACT = SOLVER_CONTRACT_1D


def solver_contract(families):
    contract = SOLVER_CONTRACT_1D
    if any(family in WAVE_FAMILIES for family in families):
        contract += "\n"+SOLVER_CONTRACT_2D
    if any(family in GROUP_FAMILIES for family in families):
        contract += "\n"+SOLVER_CONTRACT_GROUP
    return contract


def released_diagnostics(results):
    rows = released_1d(results)
    for row, result in zip(rows, results):
        if result.get("ny") is not None:
            row["ny"] = result["ny"]
    return rows


@dataclass
class CodeVersion:
    model: str
    program: dict = field(default_factory=classical_program)
    improvement_workflow: str = INITIAL_WORKFLOW
    memory: list = field(default_factory=list)
    generation: int = 0
    parent_id: str | None = None

    def to_dict(self):
        return asdict(self)

    @property
    def version_id(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:20]

    def snapshot(self):
        return {"version_id": self.version_id, "agent": self.to_dict()}

    def summary(self):
        """Snapshot with program sources replaced by hashes, for model context."""
        agent = self.to_dict()
        agent["program"] = program_digest(self.program)
        return {"version_id": self.version_id, "agent": agent}


def proposal_schema(families=FAMILIES, classes=None, experiment_cases=None, more_parts=False, harness=False,
                    analysis_cases=None, probe_cases=None):
    """classes: the library classes of a modular (harness v2) protocol; parts may then be replaced or patched.
    experiment_cases: the training case count when the experiment tool is enabled; adds an optional experiment key.
    analysis_cases: the public case count when the analysis tool (harness v3.4) is enabled; adds an analysis key,
    and program_updates becomes optional (an analysis response proposes no candidate). probe_cases: the public case
    count when the probe tool (harness v3.8) is enabled; adds a probe key, and program_updates becomes optional."""
    schema = _proposal_schema(families, classes)
    if probe_cases:
        schema["properties"]["probe"] = {
            "type": "object", "additionalProperties": False,
            "properties": {"code": {"type": "string", "minLength": 1, "maxLength": MAX_CODE_CHARS},
                           "cases": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                                     "maxItems": probe_cases},
                           "question": {"type": "string", "minLength": 1, "maxLength": 600}},
            "required": ["code", "cases", "question"]}
        schema["required"] = [key for key in schema["required"] if key != "program_updates"]
    if analysis_cases:
        schema["properties"]["analysis"] = {
            "type": "object", "additionalProperties": False,
            "properties": {"code": {"type": "string", "minLength": 1, "maxLength": MAX_CODE_CHARS},
                           "cases": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                                     "maxItems": analysis_cases},
                           "question": {"type": "string", "minLength": 1, "maxLength": 600}},
            "required": ["code", "cases", "question"]}
        schema["required"] = [key for key in schema["required"] if key != "program_updates"]
    if experiment_cases:
        schema["properties"]["experiment"] = {
            "type": "object", "additionalProperties": False,
            "properties": {"cases": {"type": "array", "items": {"type": "string"}, "maxItems": experiment_cases},
                           "question": {"type": "string", "minLength": 1, "maxLength": 600}},
            "required": ["cases", "question"]}
    if more_parts:  # harness v2.1: a candidate may span several responses
        schema["properties"]["more_parts"] = {"type": "boolean"}
    if harness:  # harness v3: a proposal targets the solver (program_updates) or the controller (harness_updates)
        schema["properties"]["update_target"] = {"type": "string", "enum": ["solver", "harness"]}
        schema["properties"]["harness_updates"] = {"type": "array", "minItems": 1, "maxItems": 20, "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"old": {"type": "string", "minLength": 1}, "new": {"type": "string"},
                           "code": {"type": "string", "minLength": 1}, "summary": {"type": "string"}}}}
        schema["required"] = [key for key in schema["required"] if key != "program_updates"]
    return schema


def _proposal_schema(families, classes):
    if classes is not None:
        from .modular import part_names, update_schema
        update, families = update_schema(classes), part_names(classes)
        return {"type": "object", "additionalProperties": False,
                "properties": {"hypothesis": {"type": "string", "minLength": 1, "maxLength": 3000},
                               "program_updates": {"type": "array", "items": update, "minItems": 1,
                                                   "maxItems": len(families)},
                               "next_improvement_policy": {"type": ["string", "null"], "minLength": 1, "maxLength": 2048},
                               "memory_update": {"type": "string", "maxLength": 1200}},
                "required": ["hypothesis", "program_updates", "next_improvement_policy", "memory_update"]}
    update = {"type": "object", "additionalProperties": False,
              "properties": {"family": {"type": "string", "enum": list(families)},
                             "change_summary": {"type": "string", "minLength": 1, "maxLength": 600},
                             "code": {"type": "string", "minLength": 1, "maxLength": MAX_CODE_CHARS}},
              "required": ["family", "change_summary", "code"]}
    return {"type": "object", "additionalProperties": False,
            "properties": {"hypothesis": {"type": "string", "minLength": 1, "maxLength": 3000},
                           "program_updates": {"type": "array", "items": update, "minItems": 1,
                                               "maxItems": len(families)},
                           "next_improvement_policy": {"type": ["string", "null"], "minLength": 1, "maxLength": 2048},
                           "memory_update": {"type": "string", "maxLength": 1200}},
            "required": ["hypothesis", "program_updates", "next_improvement_policy", "memory_update"]}


def apply_proposal(version, record, recursive, classes=None):
    """Validate a proposal and return (candidate, changed families) without executing code. With classes (a
    modular protocol), program_updates replace or patch parts (modular.apply_updates)."""
    if set(record) != {"hypothesis", "program_updates", "next_improvement_policy", "memory_update"}:
        raise ValueError("Proposal requires exactly hypothesis, program_updates, next_improvement_policy, memory_update")
    if not isinstance(record["hypothesis"], str) or not 1 <= len(record["hypothesis"]) <= 3000:
        raise ValueError("Invalid proposal hypothesis")
    if not isinstance(record["memory_update"], str) or len(record["memory_update"]) > 1200:
        raise ValueError("Invalid bounded memory update")
    policy = record["next_improvement_policy"]
    if policy is not None and (not isinstance(policy, str) or not 1 <= len(policy) <= 2048):
        raise ValueError("Improvement workflow must be null or a bounded instruction string")
    if not recursive and policy is not None:
        raise ValueError("A non-recursive arm cannot update its improvement policy")
    updates = record["program_updates"]
    if classes is not None:
        from .modular import apply_updates
        program, changed = apply_updates(version.program, updates, classes)
        updates = []
    families = list(version.program)
    if classes is None and (not isinstance(updates, list) or not 1 <= len(updates) <= len(families)):
        raise ValueError(f"program_updates must list one to {len(families)} family programs")
    if classes is None:
        program = dict(version.program)
        changed = []
    for update in updates:
        if not isinstance(update, dict) or set(update) != {"family", "change_summary", "code"}:
            raise ValueError("Each program update requires exactly family, change_summary, code")
        family = update["family"]
        if family not in families or family in changed:
            raise ValueError("Program update families must be unique benchmark families")
        if not isinstance(update["change_summary"], str) or not 1 <= len(update["change_summary"]) <= 600:
            raise ValueError(f"Invalid change_summary for {family}")
        check_program(update["code"], family)
        program[family] = update["code"]
        changed.append(family)
    if program == version.program:
        raise ValueError("Proposal leaves every solver program unchanged")
    candidate = copy.deepcopy(version)
    candidate.program = program
    if recursive:
        candidate.parent_id = version.version_id
        candidate.generation += 1
        candidate.improvement_workflow = policy if policy is not None else version.improvement_workflow
        candidate.memory.append({"generation": candidate.generation, "hypothesis": record["hypothesis"],
                                 "changed_families": changed, "lesson": record["memory_update"]})
    return candidate, changed


def evaluate_suite(tasks, version, budget, solution_directory=None):
    results = []
    if solution_directory is not None:
        project_path(solution_directory).mkdir(parents=True, exist_ok=True)
    for index, task in enumerate(tasks):
        try:
            path = solution_directory/f"{task.task_id}.npz" if solution_directory is not None else None
            results.append(run_program_task(task, version.program[task.family], budget, solution_path=path))
        except BudgetExceeded:
            results.extend(failed_result(t, "budget_exhausted", "Task was not executed; experiment allowance exhausted", 0)
                           for t in tasks[index:])
            break
    return results


def write_program(directory, program):
    directory = project_path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for family, code in program.items():
        (directory/f"{family}.py").write_text(code)


def _updates_sentence(modular):
    if modular:
        from .modular import SYSTEM_PROGRAM_SENTENCE
        return SYSTEM_PROGRAM_SENTENCE
    return ("Each program_updates item gives a family, a change_summary, and code: the COMPLETE replacement module "
            "for that family as a JSON string with escaped newlines and quotes. Families you omit keep their active program. ")


def option_sentences(best_of=1, gate="standard", experiments_per_round=0, parts_per_response=0):
    """Prompt sentences for the opt-in RSI options; empty for the defaults."""
    sentences = ""
    if gate == "pass-first":
        sentences += (" Gate variant (pass-first): a candidate that makes more validation cases pass and makes no "
                      "passing case fail is accepted even if macro relative L2 drops by less than 0.5% or a family "
                      "mean rises, provided every case executes within IC/BC and resource limits and no case that "
                      "passes in both versions has its combined or final-time relative L2 rise more than 25%.")
    if best_of > 1:
        sentences += (f" Best-of-{best_of}: each attempt draws {best_of} independent proposals from this same "
                      "context. The harness self-tests all of them and submits the one with the lowest training "
                      "macro relative L2; later context shows only the selected proposal.")
    if experiments_per_round:
        sentences += (" Experiment tool: a proposal may add the key experiment = {\"cases\": [...], \"question\": "
                      "\"...\"}. The harness then applies program_updates to the ACTIVE program, runs that candidate "
                      "on the listed TRAINING cases (ids as in evolution_diagnostics; an empty list means all "
                      "training cases), and returns its diagnostics next to the active program's on the same cases. "
                      "An experiment is not submitted to the validation gate and uses no attempt. "
                      f"Up to {experiments_per_round} experiment(s) per round; validation cases cannot be "
                      "run. Without an experiment key, or once the round's experiments are used, the proposal is "
                      "self-tested and submitted as usual.")
    if parts_per_response:
        sentences += (" Parts per response (harness v2.1): each response has an output limit, and a response cut off "
                      f"at it is discarded. Send at most {parts_per_response} parts per response. When a candidate needs more "
                      "parts, add \"more_parts\": true; the harness keeps the parts you sent and asks for the rest "
                      "(no attempt is used) before it self-tests the candidate. Omit more_parts or set it to false in "
                      "the last response of a candidate. Prefer edits to existing parts over complete rewrites.")
    return sentences


def system_prompt(recursive, modular=False, options=None):
    """options: keyword arguments of option_sentences (opt-in RSI options); None keeps the default prompt."""
    return (
        "You are a numerical PDE/FPDE agent that writes Python solver programs. "
        "Return only one JSON object with exactly the keys hypothesis, program_updates, "
        "next_improvement_policy, and memory_update, matching the supplied schema, without prose or Markdown. "
        + _updates_sentence(modular) +
        ("You cannot execute code or tools; the harness runs your programs and returns diagnostics. "
         if not (options or {}).get("experiments_per_round") else
         "You cannot execute code yourself; the harness runs your programs and returns diagnostics, including "
         "the experiments described below. ") +
        "Use only these public task specifications, the solver contract, and released numerical diagnostics. "
        "Never request references, sealed cases, external search, or evaluator changes. "
        "Minimize macro relative space-time L2 error (the mean of family means) while every case passes. "
        "The candidate is gated as a whole on the validation problems: it is rejected if any case fails to "
        "execute or violates IC/BC or resource limits, if macro relative L2 does not drop by more than 0.5%, "
        "if any family mean rises more than 5% or its pass rate drops, or if any case's combined or final-time "
        "relative L2 rises more than 25%. Prefer correct, robust code over risky rewrites of many families at once. "
        "Each round allows several attempts. The harness first runs each candidate on the training (evolution) "
        "problems. If any training case fails to execute, violates IC/BC or resource limits, or has relative L2 >= 1, "
        "you receive the training diagnostics and may revise within the same round; every revision is a new request. "
        "The first candidate that passes this self-test is submitted to the validation gate. "
        "Use the supplied active_improvement_policy as the procedure for the current round, and use inherited "
        "memory to interpret diagnostics. "
        + ("You may also propose a bounded next improvement-policy instruction and reusable memory lesson. "
           "They are inherited only if the candidate is accepted, and then drive later proposals."
           if recursive else
           "The improvement controller remains fixed throughout this session. next_improvement_policy MUST be null. "
           "Your program revisions and prior feedback may be used within this session; no new persistent policy "
           "or memory is inherited.")
        + option_sentences(**(options or {}))
    )


# v1: the program-length limit was only in the response schema.
# v2: the limit is also stated in the prompt.
ONE_SHOT_PROMPT_VERSION = "v2-stated-code-limit"
# single-v2: the one program may span several responses (at most parts_per_response parts each) with only an
# acknowledgement in between, so a model whose reasoning fills one response's output limit can still write it.
ONE_SHOT_MULTI_PROMPT_VERSION = "v3-multi-response"


def one_shot_system_prompt(modular=False, parts_per_response=0):
    single = ("This is a single run: you get exactly one request and no feedback. " if not parts_per_response else
              "This is a single run: you write one program and get no feedback. Because it may be long, you may send "
              f"it over several responses: at most {parts_per_response} parts per response, with \"more_parts\": true "
              "while more parts follow; parts already sent are kept and later responses apply on top of them. Between "
              "responses you receive only an acknowledgement, never a test result. ")
    return (
        "You are a numerical PDE/FPDE agent that writes Python solver programs. "
        "Return only one JSON object with exactly the keys hypothesis, program_updates, "
        "next_improvement_policy, and memory_update, matching the supplied schema, without prose or Markdown. "
        + _updates_sentence(modular) +
        "You cannot execute code or tools. "
        "Use only these public task specifications, the solver contract, and released numerical diagnostics. "
        "Never request references, sealed cases, external search, or evaluator changes. "
        "Minimize macro relative space-time L2 error (the mean of family means) while every case passes. "
        + single + "The programs you return are frozen "
        "and scored as they are, with no self-test, revision, or validation gate, so return your best complete, "
        "robust solver now. Use the supplied active_improvement_policy as the procedure. "
        f"Each program is rejected without being run if its code exceeds {MAX_CODE_CHARS:,} characters, so keep "
        "every module well under that limit. "
        "next_improvement_policy MUST be null; memory_update is not used."
    )


def compact_diagnostics(rows):
    """Short per-case rows for older rounds; failures keep a truncated message."""
    def identifier(row):  # identification diagnostics use anonymized case IDs
        return {"case_id": row["case_id"]} if "case_id" in row else {"task_id": row["task_id"]}
    return [{**identifier(row), "status": row["status"], "relative_l2": row["relative_l2"],
             "passed": row["passed"], **({"message": (row.get("message") or "")[:300]}
                                         if row["status"] != "ok" else {})} for row in rows]


def build_messages(transcript):
    """Compact earlier programs and per-case diagnostics; the latest round stays complete."""
    contexts = [i for i, (role, value) in enumerate(transcript)
                if role == "user" and isinstance(value, dict) and "active_program" in value]
    proposals = [i for i, (role, value) in enumerate(transcript) if role == "assistant" and isinstance(value, dict)]
    decisions = [i for i, (role, value) in enumerate(transcript)
                 if role == "user" and isinstance(value, dict) and "candidate_decision" in value]
    tests = [i for i, (role, value) in enumerate(transcript)
             if role == "user" and isinstance(value, dict) and "self_test" in value]
    experiments = [i for i, (role, value) in enumerate(transcript)
                   if role == "user" and isinstance(value, dict) and "experiment_result" in value]
    analyses = [i for i, (role, value) in enumerate(transcript)
                if role == "user" and isinstance(value, dict) and "analysis_result" in value]
    probes = [i for i, (role, value) in enumerate(transcript)
              if role == "user" and isinstance(value, dict) and "probe_result" in value]
    messages = []
    for index, (role, value) in enumerate(transcript):
        if role == "system":
            messages.append({"role": role, "content": value})
            continue
        if role == "user" and index in contexts[:-1] and "identification_attribution" in value:  # harness v3.5
            value = {**value, "identification_attribution": {"summary": value["identification_attribution"]["summary"]}}
        if role == "user" and index in contexts[:-1]:
            value = {**value, "active_program": "omitted; see the latest context",
                     "active_program_digest": program_digest(value["active_program"]),
                     "evolution_diagnostics": compact_diagnostics(value["evolution_diagnostics"]),
                     "validation_diagnostics": compact_diagnostics(value["validation_diagnostics"])}
        if role == "user" and index in tests[:-1]:
            value = {**value, "self_test": {**value["self_test"], "train_diagnostics":
                                            compact_diagnostics(value["self_test"]["train_diagnostics"])}}
        if role == "user" and index in experiments[:-1]:
            result = value["experiment_result"]
            value = {**value, "experiment_result": {
                **result, **{key: compact_diagnostics(result[key])
                             for key in ("candidate_diagnostics", "active_diagnostics") if key in result}}}
        if role == "user" and index in decisions[:-1]:
            decision = value["candidate_decision"]
            value = {"candidate_decision": {**decision, "candidate_validation_diagnostics":
                                            compact_diagnostics(decision["candidate_validation_diagnostics"])}}
        if role == "user" and index in analyses[:-1]:  # harness v3.4: earlier analysis results, shortened
            result = value["analysis_result"]
            value = {**value, "analysis_result": {**result, "result": (result.get("result") or "")[:1500]}}
        if role == "user" and index in probes[:-1]:  # harness v3.8: earlier probe results, shortened
            result = value["probe_result"]
            value = {**value, "probe_result": {**result, "result": (result.get("result") or "")[:1500]}}
        if role == "assistant" and index in proposals[:-1]:
            from .modular import compact_update
            if "program_updates" in value:
                value = {**value, "program_updates": [compact_update(u, code_sha256) for u in value["program_updates"]]}
            if isinstance(value.get("analysis"), dict):  # harness v3.4: earlier analysis code by hash
                value = {**value, "analysis": {**value["analysis"], "code": "omitted; sha256 "
                                               + code_sha256(str(value["analysis"].get("code")))[:16]}}
            if isinstance(value.get("probe"), dict):  # harness v3.8: earlier probe code by hash
                value = {**value, "probe": {**value["probe"], "code": "omitted; sha256 "
                                            + code_sha256(str(value["probe"].get("code")))[:16]}}
        messages.append({"role": role, "content": value if isinstance(value, str) else json.dumps(value, allow_nan=False)})
    return messages


def self_test_failures(results):
    """Training cases that show a candidate is broken rather than merely inaccurate."""
    return [row["task_id"] for row in results
            if row["status"] != "ok" or not row["constraints_pass"] or not row["resources_pass"]
            or row["relative_l2"] >= BROKEN_RELATIVE_L2]


def same_results(rows, reference):
    """True when every case has exactly the reference's status, pass and errors (harness v3.3 no-op check)."""
    keys = ("task_id", "status", "passed", "relative_l2", "final_relative_l2")
    return len(rows) == len(reference) and all(all(a.get(k) == b.get(k) for k in keys)
                                               for a, b in zip(rows, reference))


class CodeProtocol:
    """Task-specific parts of the improvement loop. Methods look up module functions at call time."""
    name = "code"

    def problem_records(self, tasks):
        return [agent_problem_record(task) for task in tasks]

    def contract(self, families):
        return solver_contract(families)

    def evaluate(self, tasks, version, budget, solution_directory=None):
        return evaluate_suite(tasks, version, budget, solution_directory)

    def diagnostics(self, results):
        return released_diagnostics(results)

    def reasons(self, reasons, tasks):
        return reasons

    def load_tasks(self, root, package, families):
        return load_public_tasks(root, package, families)

    def self_test_tasks(self, evolution):
        return evolution

    def starting_program(self, start, families):
        return starting_program(start, families)

    def metadata(self, tasks):
        return {}


def history_window(transcript, round_starts, history_rounds):
    """The system and task messages plus the last history_rounds rounds (all rounds when None)."""
    if not history_rounds or len(round_starts) <= history_rounds:
        return transcript
    return transcript[:2]+transcript[round_starts[-history_rounds]:]


GATES = ("standard", "pass-first")
RSI_OPTION_DEFAULTS = {"best_of": 1, "gate": "standard", "experiments_per_round": 0, "parts_per_response": 0}


def rsi_options(best_of=1, gate="standard", experiments_per_round=0, parts_per_response=0):
    """Validated opt-in RSI options that differ from the defaults ({} for a default run)."""
    if not isinstance(best_of, int) or best_of < 1:
        raise ValueError("best_of must be a positive integer")
    if gate not in GATES:
        raise ValueError(f"gate must be one of {GATES}")
    if not isinstance(experiments_per_round, int) or experiments_per_round < 0:
        raise ValueError("experiments_per_round must be a nonnegative integer")
    if best_of > 1 and experiments_per_round:
        raise ValueError("best_of and experiments_per_round cannot be combined")
    if not isinstance(parts_per_response, int) or parts_per_response < 0:
        raise ValueError("parts_per_response must be a nonnegative integer")
    if parts_per_response and best_of > 1:
        raise ValueError("parts_per_response and best_of cannot be combined")
    options = {"best_of": best_of, "gate": gate, "experiments_per_round": experiments_per_round,
               "parts_per_response": parts_per_response}
    return {key: value for key, value in options.items() if value != RSI_OPTION_DEFAULTS[key]}


def case_key(task):
    """The case identifier the model sees in diagnostics: case_id where the protocol anonymizes, else task_id."""
    return getattr(task, "case_id", None) or task.task_id


def check_analysis_request(request, cases):
    """harness v3.4: an analysis is {"code", "cases" (public case ids), "question"}; its code is checked statically."""
    if not (isinstance(request, dict) and set(request) == {"code", "cases", "question"}
            and isinstance(request["cases"], list) and request["cases"]
            and all(isinstance(c, str) for c in request["cases"])
            and isinstance(request["question"], str) and 1 <= len(request["question"]) <= 600):
        raise ValueError("analysis must be an object with exactly code, cases (a nonempty list of case ids) and a "
                         "question (1-600 characters)")
    unknown = [case for case in request["cases"] if case not in cases]
    if unknown:
        raise ValueError("Unknown case ids: "+", ".join(unknown[:20]))
    from .codegen import check_analysis
    check_analysis(request["code"])


def check_probe_request(request, cases):
    """harness v3.8: a probe is {"code", "cases" (public case ids), "question"}; its code is checked statically."""
    if not (isinstance(request, dict) and set(request) == {"code", "cases", "question"}
            and isinstance(request["cases"], list) and request["cases"]
            and all(isinstance(c, str) for c in request["cases"])
            and isinstance(request["question"], str) and 1 <= len(request["question"]) <= 600):
        raise ValueError("probe must be an object with exactly code, cases (a nonempty list of case ids) and a "
                         "question (1-600 characters)")
    unknown = [case for case in request["cases"] if case not in cases]
    if unknown:
        raise ValueError("Unknown case ids: "+", ".join(unknown[:20]))
    from .codegen import check_probe
    check_probe(request["code"])


def polish_only(rows, reference):
    """harness v3.8: every case passes in both, and each candidate error (the larger of its space-time and final-time
    relative L2) is within POLISH_FRACTION of the reference's."""
    def error(row):
        return max(row["relative_l2"], row.get("final_relative_l2") or 0.0)
    active = {row["task_id"]: row for row in reference}
    return len(rows) == len(reference) and all(
        row["passed"] and row["task_id"] in active and active[row["task_id"]]["passed"]
        and abs(error(row)-error(active[row["task_id"]])) <= POLISH_FRACTION*error(active[row["task_id"]])
        for row in rows)


def check_experiment(experiment):
    if not (isinstance(experiment, dict) and set(experiment) == {"cases", "question"}
            and isinstance(experiment["cases"], list) and all(isinstance(c, str) for c in experiment["cases"])
            and isinstance(experiment["question"], str) and 1 <= len(experiment["question"]) <= 600):
        raise ValueError("experiment must be an object with exactly cases (a list of training case ids) and a "
                         "question (1-600 characters)")


def run_arm(directory, starting, evolution, development, rounds, recursive, budget, backend,
            max_model_calls, max_input_chars=500000, model_timeout=900, attempts_per_round=3, protocol=None,
            deadline=None, history_rounds=None, max_validation_submissions=None, spend_cap_usd=None,
            best_of=1, gate="standard", experiments_per_round=0, parts_per_response=0, controller=None,
            harness_trials=None, resume=None, frozen_evaluation=True, test_policy=False, train_gate=False,
            noop_guard=False, experiments_floor=0, margin_hint=False, analyses_per_round=0, attribution=False,
            margin_focus=False, probes_per_round=0, robustness_guard=False, incremental_eval=False,
            analysis_first=False, draft_first=False, coverage_guard=False, selftest_reuse=False):
    """One arm. With a deadline (time.time() value), rounds continue until it passes: no new round or model
    request starts after it, and a request already running may finish its round. Frozen evaluation follows.
    max_validation_submissions caps validation-gate decisions; spend_cap_usd stops new model requests once the
    priced cost of the arm's responses reaches it (configs/model_prices.json).

    Opt-in options (defaults reproduce the earlier harness exactly):
    best_of: each attempt draws this many independent proposals in parallel; all are self-tested and the passing
      one with the lowest training macro relative L2 is submitted.
    gate: "pass-first" accepts a candidate that passes more validation cases and fails none that passed
      (evaluator.acceptance_gate pass_first).
    experiments_per_round: requests per round in which the model may run a candidate on chosen training cases
      before submitting; experiments use no attempt and never touch validation cases.
    parts_per_response (harness v2.1, modular protocols): a candidate may span several responses of at most this
      many parts each ("more_parts": true continues it); continuations are model calls but not attempts, and a
      response cut off at the output limit is answered with a request to send fewer parts.
    controller (harness v3): source of the editable improvement controller H (pde_rsi.controller); the arm then asks
      H for each round's focus, context, extra self-tests, repair guidance and update target. harness_trials (live
      arm only; HARNESS_TRIALS gives the settings) lets the model propose harness updates, each judged by a paired
      continuation trial from a snapshot (harness_trial below). resume continues from a snapshot (version is then
      the snapshot's): {"feedback", "transcript", "round_starts"}; frozen_evaluation=False skips the final public
      evaluation (trial branches).
    train_gate (harness v3.2): the self-test runs every training case, and a candidate that fails a training case
      the active solver passes is not submitted (no validation submission is used). After TRAIN_GATE_WAIVE_ROUNDS
      rounds in a row that ended without a submission because of this rule, the rule is waived for one round, so a
      plateau cannot freeze the solver. Training results are kept per program, so the active solver is not
      re-evaluated on the training cases at the start of a round when they are already known.
    noop_guard (harness v3.3, needs train_gate): a candidate whose result on every training case is exactly the
      active solver's is not submitted unless it changes a shared part (identify, common). experiments_floor
      (harness v3.3, needs test_policy): every round allows at least this many experiments. margin_hint adds a
      prompt sentence on passing with margin.
    analyses_per_round (harness v3.4, modular protocols): a response may instead run an analysis, Python code that
      defines analyze(cases), in the sandbox on the public files of chosen training or validation cases (view, noisy
      samples, gridded inputs), as a native coding agent can on its workspace; it uses no attempt and no submission.
    attribution (harness v3.5, modular protocols): training diagnostics add each coefficient's relative error, and once
      per active solver its training cases are re-run with the true class and coefficients (labels that training
      feedback already releases) in place of its identification; the round message reports both, case by case.
    margin_focus (harness v3.7): the round message reports the active solver's accuracy margins on the training
      cases (accuracy_margins); when only margins remain, or the solver has not changed for MARGIN_STALL_ROUNDS
      rounds, the round's focus becomes bringing those errors well below the tolerance.
    probes_per_round (harness v3.8, modular protocols): a response may instead run a probe, Python code that defines
      probe(solve, cases, make_problem), in the sandbox with solve bound to a candidate (the active program with the
      response's program_updates, if any), on problems it builds from the public case files; it uses no attempt and
      no submission. robustness_guard (harness v3.8, needs train_gate and probes): once the active solver passes
      every training case, the round message carries ROBUSTNESS_FOCUS_NOTE, and a candidate that only polishes the
      training errors (polish_only) is not submitted unless a probe ran earlier in the round; waived after
      ROBUSTNESS_WAIVE_ROUNDS such rounds in a row. incremental_eval (harness v3.8, modular protocols): evaluations
      reuse rows whose dependencies are unchanged (IncrementalEvaluation).
    analysis_first (harness v3.9, needs analyses_per_round): the round's first solver proposal is not executed until
      an analysis has run in that round; one sent earlier is returned once (ANALYSIS_FIRST_RETURN), using no attempt.
    draft_first (harness v3.10, modular protocols): the arm's first model request is the single run's request
      (request_one_shot: write the complete program for every class, no feedback), in directory/draft and charged to
      the arm's model calls and time; a valid answer becomes the starting program, so classes that no training case
      uses are written before any training feedback steers the program. coverage_guard (harness v3.10, needs
      train_gate): the round message lists the classes that no training case uses (COVERAGE_NOTE), and a candidate
      whose router and common parts no longer mention a class or layout name that the active ones mention, or that
      lacks a class part the active program has, is not submitted (rule coverage_drop). selftest_reuse (harness
      v3.10, needs train_gate): a self-test reuses the active solver's row of a training case when the candidate
      changes neither the router nor common nor any part that the case's routed class part depends on
      (selftest_rows); validation submissions still run every case."""
    from .costs import load_prices, response_cost
    options = rsi_options(best_of, gate, experiments_per_round, parts_per_response)
    gate_options = {"pass_first": True} if gate == "pass-first" else {}
    protocol = protocol or CodeProtocol()
    if attribution:  # harness v3.5: coefficient errors on labelled (training) rows
        if not getattr(protocol, "modular", False):
            raise ValueError("attribution (harness v3.5) needs a modular (harness v2) protocol")
        protocol = CoefficientFeedback(protocol)
    if incremental_eval:  # harness v3.8: rows of cases whose solve depends on no changed part are reused
        if not getattr(protocol, "modular", False):
            raise ValueError("incremental_eval (harness v3.8) needs a modular (harness v2) protocol")
        protocol = IncrementalEvaluation(protocol)
    prices = load_prices() if spend_cap_usd is not None else None
    if prices is not None and (prices.get(starting.model) or {}).get("output") is None:
        raise ValueError(f"No price for {starting.model} in configs/model_prices.json; cannot enforce a spending cap")
    spent = 0.0
    directory = project_path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    budget.ledger_path = directory/"solve_calls.jsonl"
    draft = None
    if draft_first and resume is None:  # harness v3.10: the arm's own one-request draft is its starting program
        if not getattr(protocol, "modular", False):
            raise ValueError("draft_first (harness v3.10) needs a modular (harness v2) protocol")
        drafted, draft = request_draft(directory/"draft", starting, evolution, development, backend, protocol, budget,
                                       model_timeout, max_input_chars, parts_per_response)
        append_event(directory/"events.jsonl", {"iteration": 0, "event": "draft", "status": draft["status"],
                                                "message": draft["message"], "requests": len(draft["requests"]),
                                                "changed_families": draft.get("changed_families")})
        if draft["status"] == "ok":
            starting = drafted
    version = copy.deepcopy(starting)
    budget.phase = "initial_validation"
    feedback = (copy.deepcopy(resume["feedback"]) if resume is not None
                else protocol.evaluate(development, version, budget))
    write_json(directory/"initial_validation.json", feedback)
    write_json(directory/"initial_agent.json", version.snapshot())
    write_program(directory/"programs/initial", version.program)
    initial = metric_summary(feedback)
    all_tasks = evolution+development
    families = list(version.program)
    classes = protocol.classes() if getattr(protocol, "modular", False) else None
    if parts_per_response and classes is None:
        raise ValueError("parts_per_response needs a modular (harness v2) protocol")
    if controller is not None and classes is None:
        raise ValueError("harness v3 (controller) needs a modular (harness v2) protocol")
    from .controller import Controller
    from .harness_trials import TRIAL_RULE_VERSION
    ctl = Controller(controller) if controller is not None else None
    if harness_trials is not None and set(harness_trials)-set(HARNESS_TRIALS):
        raise ValueError(f"unknown harness_trials settings: {sorted(set(harness_trials)-set(HARNESS_TRIALS))}")
    if ctl is not None and best_of > 1:
        raise ValueError("harness v3 does not support best_of > 1")
    from .controller import TEST_POLICY_FUNCTION, TEST_POLICY_LIMITS
    if test_policy and (ctl is None or experiments_per_round):
        raise ValueError("test_policy (harness v3.1) needs a controller and sets experiments per round itself")
    if noop_guard and not train_gate:
        raise ValueError("noop_guard (harness v3.3) needs train_gate: it compares results on every training case")
    if experiments_floor and not (test_policy and 0 < experiments_floor <= TEST_POLICY_LIMITS["max_experiments"]):
        raise ValueError(f"experiments_floor needs test_policy and at most {TEST_POLICY_LIMITS['max_experiments']}")
    # harness v3.1: the controller grants 0..max_experiments per round; the schema and reserves allow the maximum
    experiments_cap = TEST_POLICY_LIMITS["max_experiments"] if test_policy else experiments_per_round
    trials_settings = {**HARNESS_TRIALS, **harness_trials} if (ctl is not None and harness_trials is not None) else None
    if trials_settings is not None:
        from .harness_trials import check_settings
        check_settings(trials_settings)
    controller_failures = []  # failures of every controller this arm used, including replaced ones
    if ctl is not None:
        write_program(directory/"controller/initial", {"controller": ctl.source})
    if analyses_per_round and classes is None:
        raise ValueError("analyses_per_round (harness v3.4) needs a modular (harness v2) protocol")
    if probes_per_round and classes is None:
        raise ValueError("probes_per_round (harness v3.8) needs a modular (harness v2) protocol")
    if robustness_guard and not (train_gate and probes_per_round):
        raise ValueError("robustness_guard (harness v3.8) needs train_gate and probes_per_round")
    if analysis_first and not analyses_per_round:
        raise ValueError("analysis_first (harness v3.9) needs analyses_per_round")
    if (coverage_guard or selftest_reuse) and not train_gate:
        raise ValueError("coverage_guard and selftest_reuse (harness v3.10) need train_gate")
    trained_classes = {getattr(task, "family", None) for task in evolution}  # training labels are released
    uncovered = [c for c in (classes or []) if c not in trained_classes]
    coverage_names = sorted(set(classes or []) | set(re.findall(r"\b\d[dD]_[a-z_]+\b", json.dumps(
        protocol.contract(families), default=str)))) if coverage_guard else []
    schema = proposal_schema(families, classes, len(evolution) if experiments_cap else None,
                             more_parts=bool(parts_per_response), harness=trials_settings is not None,
                             analysis_cases=len(all_tasks) if analyses_per_round else None,
                             probe_cases=len(all_tasks) if probes_per_round else None)
    prompt = system_prompt(recursive, classes is not None, options or None)
    if trials_settings is not None:  # v3: a harness round uses a different proposal shape (HARNESS_SENTENCE)
        prompt = prompt.replace("with exactly the keys hypothesis, program_updates, next_improvement_policy, and "
                                "memory_update,", "with exactly the keys hypothesis, program_updates, "
                                "next_improvement_policy, and memory_update (or, in a harness round, the harness "
                                "proposal keys below),", 1) + HARNESS_SENTENCE + (TEST_POLICY_SENTENCE if test_policy else "")
    if train_gate:
        prompt += TRAIN_GATE_SENTENCE
    if noop_guard:
        prompt += NOOP_GUARD_SENTENCE
    if margin_hint:
        prompt += MARGIN_SENTENCE
    if analyses_per_round:
        prompt = prompt.replace("next_improvement_policy, and memory_update,", "next_improvement_policy, and "
                                "memory_update (or, for an analysis, the analysis keys below),", 1)
        prompt += analysis_sentence(analyses_per_round)
    if attribution:
        prompt += ATTRIBUTION_SENTENCE
    if margin_focus:
        prompt += MARGIN_FOCUS_SENTENCE
    if probes_per_round:
        prompt = prompt.replace("next_improvement_policy, and memory_update,", "next_improvement_policy, and "
                                "memory_update (or, for a probe, the probe keys below),", 1)
        prompt += probe_sentence(probes_per_round)
    if robustness_guard:
        prompt += ROBUSTNESS_SENTENCE
    if analysis_first:
        prompt += ANALYSIS_FIRST_SENTENCE
    if draft is not None and draft["status"] == "ok":
        prompt += DRAFT_SENTENCE
    if coverage_guard:
        prompt += COVERAGE_SENTENCE
    if attribution == 2:  # harness v3.6
        prompt += (" (Harness v3.6: your identification still runs in that re-run; only the class and coefficient "
                   "values it returns are replaced by the true ones.)")
    transcript = [("system", prompt),
                  ("user", {"public_problems": protocol.problem_records(all_tasks),
                            "solver_contract": protocol.contract(families), "proposal_schema": schema})]
    if resume is not None:  # a trial branch continues the saved conversation
        transcript = copy.deepcopy(resume["transcript"])
    accepted = completed = requests = 0
    if draft is not None:  # harness v3.10: the draft's requests are the arm's first model calls
        requests = len(draft["requests"])
    model_seconds = 0.0
    usage_records, resolved_models = [], []
    stop = False
    round_starts = list(resume["round_starts"]) if resume is not None else []
    experiment_cases = {case_key(task): task for task in evolution}
    ops = {"seconds_testing": 0.0, "seconds_validating": 0.0, "self_test_failures_in_a_row": 0,
           "invalid_proposals": 0, "model_failures": 0, "validation_rejections": 0, "rejected_in_a_row": 0,
           "context_characters_last_request": 0, "controller_fallbacks": 0, "harness_proposals": 0,
           "harness_promotions": 0}
    trials, recent = [], []
    if resume is not None:  # a trial branch starts from the live arm's operational state
        ops.update(copy.deepcopy(resume.get("ops", {})))
        recent = copy.deepcopy(resume.get("recent", []))
    if test_policy:
        ops.setdefault("test_policy_blocks", 0)
    if train_gate:
        ops.setdefault("training_regression_blocks", 0)
        ops.setdefault("regression_blocked_rounds_in_a_row", 0)
    if noop_guard:
        ops.setdefault("training_noop_blocks", 0)
    if analyses_per_round:
        ops.setdefault("analyses", 0)
    if attribution:
        ops.setdefault("attribution_runs", 0)
    if margin_focus:
        ops.setdefault("margin_focus_rounds", 0)
    if probes_per_round:
        ops.setdefault("probes", 0)
    if robustness_guard:
        ops.setdefault("robustness_blocks", 0)
        ops.setdefault("robustness_blocked_rounds_in_a_row", 0)
        ops.setdefault("robustness_focus_rounds", 0)
    if analysis_first:
        ops.setdefault("analysis_first_returns", 0)
    if coverage_guard:
        ops.setdefault("coverage_blocks", 0)
    if selftest_reuse:
        ops.setdefault("selftest_rows_reused", 0)
        ops.setdefault("selftest_rows_run", 0)
    round_versions = []  # harness v3.7: the active version at the start of each round
    train_tolerances = {getattr(task, "case_id", None) or getattr(task, "task_id", None):
                        getattr(getattr(task, "truth", task), "relative_l2_tolerance", None) for task in evolution}
    attributions = {}  # harness v3.5: identification attribution by active version id
    analysis_cases = {case_key(task): task for task in all_tasks}

    def waits_for_analysis(outcome):  # harness v3.9: a solver proposal before the round's first analysis
        return (analysis_first and not round_analyses and analyses_left and not analysis_first_returned
                and outcome.get("analysis") is None and outcome.get("probe") is None and outcome.get("harness") is None
                and not (outcome["experiment"] is not None and experiments_left))
    from .modular import COMMON, ROUTER
    shared_parts = {COMMON, ROUTER}
    train_rows = {}  # harness v3.2: training results by version id (self-tested candidates, evaluated actives)
    waive_regressions = False
    round_policy = None
    starting_state_sha256 = None if resume is None else hashlib.sha256(json.dumps(
        {"version": starting.snapshot(), "continuation": resume}, sort_keys=True, allow_nan=False).encode()).hexdigest()
    round_start_ops = copy.deepcopy(ops)
    first_round = resume.get("iteration", 1) if resume is not None else 1
    evolution_feedback = []
    offered_harness = False

    def ctl_state(iteration, **extra):
        """The controller's view: compacted history (earlier rounds only), diagnostics, operations, budget."""
        full = build_messages(transcript)
        current = round_starts[-1] if round_starts and round_starts[-1] < len(transcript) and extra.get("in_round") \
            else len(transcript)
        return {"iteration": iteration, "history": full[2:current],
                "round_starts": [start-2 for start in round_starts if 2 <= start < current],
                "evolution_diagnostics": protocol.diagnostics(evolution_feedback) if evolution_feedback else [],
                "validation_diagnostics": protocol.diagnostics(feedback),
                "active_parts": {name: len(code) for name, code in version.program.items()},
                "memory": version.memory, "policy": version.improvement_workflow, "operational": dict(ops),
                "recent_events": recent[-20:], "training_case_ids": list(experiment_cases), "classes": classes,
                "harness_offer": False, "history_rounds": history_rounds,
                **({"test_policy_limits": dict(TEST_POLICY_LIMITS), "last_test_policy": round_policy}
                   if test_policy else {}),
                "budget": {"model_calls_left": max_model_calls-requests,
                           "seconds_left": None if deadline is None else max(0.0, deadline-time.time()),
                           "validation_submissions_left": None if max_validation_submissions is None
                           else max_validation_submissions-completed},
                **{k: v for k, v in extra.items() if k != "in_round"}}

    def ctl_run(function, state):
        before = len(ctl.failures)
        from .controller import CALL_SECONDS
        timeout = min(CALL_SECONDS, budget.remaining_seconds)
        if resume is not None and deadline is not None:  # a trial branch ends at its own deadline
            timeout = min(timeout, max(0.001, deadline-time.time()))
        answer = ctl.run(function, state, timeout=max(0.001, timeout))
        ops["controller_fallbacks"] += len(ctl.failures)-before
        controller_failures.extend(ctl.failures[before:])
        return answer

    def precheck(iteration, attempt):
        """Messages for the next request, or "break" (model calls used) / "stop" (another limit reached)."""
        if requests >= max_model_calls:
            return "break"
        if deadline is not None and time.time() >= deadline:
            append_event(directory/"events.jsonl", {"iteration": iteration, "attempt": attempt,
                         "event": "time_budget_reached"})
            return "stop"
        if spend_cap_usd is not None and spent >= spend_cap_usd:
            append_event(directory/"events.jsonl", {"iteration": iteration, "attempt": attempt,
                         "event": "spending_cap_reached", "spent_usd": spent})
            return "stop"
        if ctl is None:
            messages = build_messages(history_window(transcript, round_starts, history_rounds))
        else:  # harness v3: fixed system and task messages, H's choice of earlier history, this round's messages
            from .controller import default_answer
            full = build_messages(transcript)
            current = round_starts[-1] if round_starts else len(transcript)
            state = ctl_state(iteration, in_round=True)
            messages = full[:2]+ctl_run("build_context", state)+full[current:]
            if sum(len(message["content"]) for message in messages) > max_input_chars and not ctl.is_default:
                ops["controller_fallbacks"] += 1  # too long: the default context instead of ending the run
                controller_failures.append({"function": "build_context", "error": "context exceeds max_input_chars"})
                messages = full[:2]+default_answer("build_context", state)+full[current:]
        ops["context_characters_last_request"] = sum(len(message["content"]) for message in messages)
        if sum(len(message["content"]) for message in messages) > max_input_chars:
            append_event(directory/"events.jsonl", {"iteration": iteration, "attempt": attempt,
                         "event": "input_character_budget_exhausted"})
            return "stop"
        if budget.remaining_seconds <= 0 or budget.remaining_cpu_seconds <= 0:
            return "stop"
        return messages

    def append_proposal(proposal):
        if isinstance(proposal.get("program_updates"), list) and all(
                isinstance(u, dict) and (isinstance(u.get("code"), str) or isinstance(u.get("edits"), list))
                and isinstance(u.get("change_summary"), str)
                and isinstance(u.get("family"), str) for u in proposal["program_updates"]):
            transcript.append(("assistant", proposal))
        elif analyses_per_round and isinstance(proposal.get("analysis"), dict):
            transcript.append(("assistant", proposal))
        elif probes_per_round and isinstance(proposal.get("probe"), dict):
            transcript.append(("assistant", proposal))
        else:
            transcript.append(("assistant", json.dumps(proposal, allow_nan=False)))

    def record_response(result, iteration, attempt, sample=None):
        """Count a model response; False (and stop) when the resolved model identity changed."""
        nonlocal requests, model_seconds, stop
        requests += 1
        model_seconds += result["wall_seconds"]
        usage_records.append(result["usage"])
        resolved = result["resolved_model"]
        if resolved:
            resolved_models.append(resolved)
            if len(set(resolved_models)) != 1:
                append_event(directory/"events.jsonl", {"iteration": iteration, "attempt": attempt,
                             **({} if sample is None else {"sample": sample}),
                             "event": "model_identity_changed", "resolved_models": resolved_models})
                stop = True
                return False
        return True

    def record_failure(error, iteration, attempt, sample=None, branch_capped=False):
        nonlocal requests, model_seconds, stop
        requests += int(error.call_attempted)
        model_seconds += error.wall_seconds
        usage_records.append(error.usage)
        append_event(directory/"events.jsonl", {"iteration": iteration, "attempt": attempt,
                     **({} if sample is None else {"sample": sample}),
                     "event": "model_failure", "message": str(error), "usage": error.usage,
                     "request_attempted": error.call_attempted})
        message = str(error).lower().replace("_", " ")
        if ctl is not None and "budget exhausted" in message:
            stop = True
            append_event(directory/"events.jsonl", {"iteration": iteration,
                         "event": "shared_model_budget_exhausted"})
        elif resume is not None and (re.search(r"http (429|5\d\d)", message) or (
                ("transport error" in message or "timed out" in message) and not branch_capped)):
            # in a trial branch, an outage or throttling is not this branch's own limit
            append_event(directory/"events.jsonl", {"iteration": iteration, "event": "provider_failure"})

    def charge(call_directory):
        nonlocal spent
        if prices is not None:
            spent += response_cost(call_directory/"response.json", starting.model, prices) or 0.0

    def propose(iteration, attempt, tag, remaining, messages, base=None):
        """One request applied to the active program (or to base, an unfinished multi-response candidate): a
        dict, or None after a rejected response."""
        nonlocal stop, offered_harness
        branch_capped = False
        try:
            try:
                timeout = min(model_timeout, budget.remaining_seconds)
                branch_capped = False
                if resume is not None and deadline is not None:  # a trial branch ends at its own deadline
                    branch_capped = deadline-time.time() < timeout
                    timeout = min(timeout, max(0.0, deadline-time.time()))
                    if timeout <= 0:
                        stop = True
                        return None
                result = backend.complete(messages, schema, directory/f"model-call-{tag}", timeout=timeout)
            finally:  # failed calls are billed too
                charge(directory/f"model-call-{tag}")
            if not record_response(result, iteration, attempt):
                return None
            proposal = result["proposal"]
            write_json(directory/f"proposal-{tag}.json", {"proposal": proposal})
            append_proposal(proposal)
            experiment = None
            more = False
            if ctl is not None and isinstance(proposal, dict):
                if offered_harness and not harness_eligible(iteration):
                    offered_harness = False  # the per-run limit or budget ran out during this round
                target = proposal.get("update_target", "solver")
                proposal = {key: value for key, value in proposal.items() if key != "update_target"}
                if target == "harness":
                    if base is not None:
                        raise ValueError("a harness proposal cannot continue a multi-response solver candidate")
                    if not offered_harness:
                        raise ValueError("harness proposals are not available now (none offered, or the per-run "
                                         "limit or budget for trials is used up); send a solver proposal")
                    benign = {"more_parts": False, "program_updates": [], "harness_updates": None}
                    proposal = {key: value for key, value in proposal.items()
                                if not (key in benign and key != "harness_updates" and value == benign[key])}
                    if "more_parts" in proposal or "experiment" in proposal:
                        raise ValueError("a harness proposal is one complete response: send all harness_updates "
                                         "at once, without more_parts or experiment")
                    return {"harness": proposal, "result": result, "resolved": result["resolved_model"],
                            "candidate": None, "changed": [], "experiment": None, "more": False}
                if target != "solver":
                    raise ValueError("update_target must be \"solver\" or \"harness\"")
                if offered_harness and base is None:
                    raise ValueError("this is a harness round (the controller requested a harness update): send "
                                     "update_target \"harness\" with harness_updates; the solver is unchanged")
                if proposal.get("harness_updates") in ([], None):
                    proposal.pop("harness_updates", None)
                elif "harness_updates" in proposal:
                    raise ValueError("harness_updates need \"update_target\": \"harness\" (in a round with a harness "
                                     "offer); a proposal changes either the solver or the controller")
            if probes_per_round and isinstance(proposal, dict) and "probe" in proposal:  # harness v3.8
                if base is not None:
                    raise ValueError("a probe cannot interrupt a multi-response candidate; send its remaining parts "
                                     "first")
                check_probe_request(proposal["probe"], analysis_cases)
                rest = {key: value for key, value in proposal.items() if key in
                        ("hypothesis", "program_updates", "next_improvement_policy", "memory_update")}
                if rest.get("program_updates"):
                    candidate, changed = apply_proposal(version, rest, recursive, classes)
                    write_program(directory/f"programs/probe-{tag}", candidate.program)
                else:
                    candidate, changed = version, []
                return {"probe": proposal["probe"], "result": result, "resolved": result["resolved_model"],
                        "candidate": candidate, "changed": changed, "experiment": None, "more": False}
            if analyses_per_round and isinstance(proposal, dict) and "analysis" in proposal:  # harness v3.4
                if base is not None:
                    raise ValueError("an analysis cannot interrupt a multi-response candidate; send its remaining "
                                     "parts first")
                check_analysis_request(proposal["analysis"], analysis_cases)
                return {"analysis": proposal["analysis"], "result": result, "resolved": result["resolved_model"],
                        "candidate": None, "changed": [], "experiment": None, "more": False}
            if parts_per_response and isinstance(proposal, dict) and "more_parts" in proposal:
                more = proposal["more_parts"] is True
                proposal = {key: value for key, value in proposal.items() if key != "more_parts"}
            if experiments_cap and isinstance(proposal, dict) and "experiment" in proposal:
                experiment = proposal["experiment"]
                proposal = {key: value for key, value in proposal.items() if key != "experiment"}
                check_experiment(experiment)
            candidate, changed = apply_proposal(base or version, proposal, recursive, classes)
            write_json(directory/f"proposal-{tag}.json",
                       {"proposal": result["proposal"], "changed_families": changed, **candidate.snapshot()})
            write_program(directory/f"programs/candidate-{tag}", candidate.program)
        except ModelCallError as error:
            record_failure(error, iteration, attempt, branch_capped=branch_capped)
            ops["model_failures"] += 1
            if parts_per_response and "incomplete_response" in str(error):
                transcript.append(("user", "Response rejected: it was cut off at the output limit "
                                   f"({backend.config.max_output_tokens} tokens) and discarded"
                                   + (", together with the parts sent before it for this candidate" if base else "")
                                   + f". Attempts remaining this round: {remaining}. Send at most "
                                   f"{parts_per_response} parts per response, prefer edits to complete rewrites, and "
                                   "add \"more_parts\": true to send the rest in following responses."))
                return None
            transcript.append(("user", "Response rejected: "+str(error)[:1000]+
                               f". Attempts remaining this round: {remaining}. "
                               "Return exactly one complete JSON object matching the schema."))
            return None
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            ops["invalid_proposals"] += 1
            append_event(directory/"events.jsonl", {"iteration": iteration, "attempt": attempt,
                         "event": "invalid_proposal", "message": str(error)[:1000]})
            transcript.append(("user", "Proposal rejected before execution: "+str(error)[:1000]+
                               f". The active programs are unchanged. Attempts remaining this round: {remaining}."))
            return None
        return {"candidate": candidate, "changed": changed, "result": result, "resolved": result["resolved_model"],
                "experiment": experiment, "more": more}

    def merge_continuation(pending, outcome):
        """A continued candidate as one proposal against the active version: union of changed parts, one generation."""
        candidate = outcome["candidate"]
        candidate.parent_id = pending["candidate"].parent_id
        candidate.generation = pending["candidate"].generation
        if recursive and len(candidate.memory) > len(version.memory)+1:  # keep one lesson per candidate
            last = candidate.memory[-1]
            candidate.memory = version.memory+[{**last, "changed_families": sorted(set(pending["changed"]) |
                                                                                   set(outcome["changed"]))}]
        return {**outcome, "changed": sorted(set(pending["changed"]) | set(outcome["changed"]))}

    def self_test(candidate, tag, extra_ids=(), policy=None, changed=()):
        """The mandatory self-test decides submission; extra tests (harness v3) are reported, not gating.
        harness v3.1: the round's test policy adds gating cases, a stricter per-case limit and a required training
        gain. Returns (rows, broken cases, gated macro relative L2, number of gated rows, test-policy failures).
        changed: the candidate's changed parts (harness v3.3 no-op check)."""
        budget.phase = f"self_test_{tag}"
        started = time.time()
        mandatory = list(evolution) if train_gate else protocol.self_test_tasks(evolution)
        gated = mandatory+[experiment_cases[c] for c in (policy or {}).get("self_test_cases", [])
                           if experiment_cases[c] not in mandatory]
        extra = [experiment_cases[c] for c in extra_ids if experiment_cases[c] not in gated]
        test = selftest_rows(gated+extra, candidate) if selftest_reuse else protocol.evaluate(gated+extra, candidate, budget)
        ops["seconds_testing"] += time.time()-started
        write_json(directory/f"self-test-{tag}.json", test)
        core = test[:len(gated)]
        if train_gate:  # harness v3.2: the broken-case rule keeps its cases; the others gate only by regression
            required = {task.task_id for task in protocol.self_test_tasks(evolution)} | {
                experiment_cases[c].task_id for c in (policy or {}).get("self_test_cases", [])}
            broken = self_test_failures([r for r in core if r["task_id"] in required])
        else:
            broken = self_test_failures(core)
        macro, failures = metric_summary(core)["macro_relative_l2"], []
        if policy is not None and not broken:
            key = {task.task_id: name for name, task in experiment_cases.items()}
            if policy["max_relative_l2"] < BROKEN_RELATIVE_L2:
                over = [key.get(r["task_id"], r["task_id"]) for r in core if r["relative_l2"] >= policy["max_relative_l2"]]
                if over:
                    failures.append({"rule": "max_relative_l2", "limit": policy["max_relative_l2"], "cases": over})
            if policy["require_train_gain"]:
                ids = {task.task_id for task in gated}
                active = metric_summary([r for r in evolution_feedback if r["task_id"] in ids])["macro_relative_l2"]
                if not macro < active*(1-TEST_POLICY_MIN_GAIN):
                    failures.append({"rule": "require_train_gain", "candidate_macro_relative_l2": macro,
                                     "active_macro_relative_l2": active, "required_gain": TEST_POLICY_MIN_GAIN})
        if train_gate and not broken:  # harness v3.2: every training case was self-tested
            train_rows[candidate.version_id] = core[:len(evolution)]
            if not waive_regressions:
                key = {task.task_id: name for name, task in experiment_cases.items()}
                passing = {r["task_id"] for r in evolution_feedback if r["passed"]}
                lost = [key.get(r["task_id"], r["task_id"]) for r in core if r["task_id"] in passing and not r["passed"]]
                if lost:
                    failures.append({"rule": "no_training_regression", "cases": lost})
            if (noop_guard and not set(changed) & shared_parts
                    and same_results(core[:len(evolution)], evolution_feedback)):
                failures.append({"rule": "no_training_change", "changed_parts": sorted(changed)})
            if coverage_guard:  # harness v3.10
                dropped = coverage_dropped(version.program, candidate.program, coverage_names)
                if dropped:
                    failures.append({"rule": "coverage_drop", "names": dropped})
                    ops["coverage_blocks"] += 1
            if (robustness_guard and not waive_robustness and all(r["passed"] for r in evolution_feedback)
                    and ops["probes"] == round_start_ops["probes"]
                    and polish_only(core[:len(evolution)], evolution_feedback)):
                failures.append({"rule": "probe_required", "polish_fraction": POLISH_FRACTION})
        return test, broken, macro, len(gated), failures

    def selftest_rows(tasks, candidate):
        """harness v3.10: the self-test, reusing the active solver's row of each training case that the candidate
        cannot have changed: the router and common are unchanged, and so is every part that the case's routed class
        part depends on (part_dependencies, from that part). A changed program still runs at least one case; when a
        case run fails to execute while its active row did not, every case is run."""
        from .modular import part_dependencies
        known = {row["task_id"]: row for row in evolution_feedback}
        diff = {p for p in set(candidate.program) | set(version.program)
                if candidate.program.get(p) != version.program.get(p)}
        reuse = {}
        if diff and not diff & shared_parts:
            for task in tasks:
                row = known.get(task.task_id)
                family = (row or {}).get("identified_family")
                if row is None or row.get("status") != "ok" or family not in version.program:
                    continue
                if not (part_dependencies(version.program, [family]) | part_dependencies(candidate.program, [family])) & diff:
                    reuse[task.task_id] = row
        run = [task for task in tasks if task.task_id not in reuse]
        if not run and tasks:
            run = [tasks[0]]
            reuse.pop(tasks[0].task_id)
        fresh = protocol.evaluate(run, candidate, budget) if run else []
        if reuse and any(row.get("status") != "ok" and (known.get(row["task_id"]) or {}).get("status") == "ok"
                         for row in fresh):
            fresh += protocol.evaluate([task for task in tasks if task.task_id in reuse], candidate, budget)
            reuse = {}
        ops["selftest_rows_reused"] += len(reuse)
        ops["selftest_rows_run"] += len(fresh)
        by_id = {row["task_id"]: row for row in fresh}
        return [copy.deepcopy(reuse[task.task_id]) if task.task_id in reuse else by_id[task.task_id] for task in tasks]

    def self_test_feedback(iteration, attempt, broken, test_macro, active_train_macro, test, remaining, extra=None,
                           policy_failures=None):
        ops["self_test_failures_in_a_row"] += 1
        if policy_failures:
            extra = {**(extra or {}), "test_policy_failures": policy_failures}
        if ctl is not None:  # harness v3: the controller adds repair guidance
            repair = ctl_run("plan_repair", ctl_state(iteration, self_test={
                "broken_cases": broken, "train_diagnostics": protocol.diagnostics(test),
                **({"test_policy_failures": policy_failures} if policy_failures else {})}))
            extra = {**(extra or {}), **({"controller_repair_note": repair["note"]} if repair["note"] else {})}
        regression_only = bool(policy_failures) and all(f["rule"] == "no_training_regression" for f in policy_failures)
        noop_only = bool(policy_failures) and all(f["rule"] == "no_training_change" for f in policy_failures)
        probe_only = bool(policy_failures) and all(f["rule"] == "probe_required" for f in policy_failures)
        coverage_only = bool(policy_failures) and all(f["rule"] == "coverage_drop" for f in policy_failures)
        transcript.append(("user", {"self_test": {
            "iteration": iteration, "attempt": attempt, "submitted": False, "broken_cases": broken,
            "candidate_train_macro_relative_l2": test_macro, "active_train_macro_relative_l2": active_train_macro,
            "train_diagnostics": protocol.diagnostics(test), "attempts_remaining": remaining, **(extra or {})},
            "instruction": (("The candidate was not submitted because training cases failed to execute, violated "
                             "IC/BC or resource limits, or had relative L2 >= 1. ") if broken or not policy_failures else
                            ("The candidate was not submitted: it fails training cases that the active solver passes "
                             "(test_policy_failures, rule no_training_regression). No validation submission was "
                             "used. ") if regression_only else
                            ("The candidate was not submitted: its result on every training case is exactly that of "
                             "the active solver (test_policy_failures, rule no_training_change), so the changed parts "
                             "did not alter any computed training solution. No validation submission was used. Check "
                             "that the edited code runs for these cases, or change what does. ") if noop_only else
                            ("The candidate was not submitted: the active solver passes every training case, and this "
                             "candidate changes no training error by more than 10% (test_policy_failures, rule "
                             "probe_required), so training cannot tell whether it generalizes better. Run a probe in "
                             "this round (on this candidate or another) on problems beyond the training cases first. "
                             "No validation submission was used. ") if probe_only else
                            ("The candidate was not submitted: its identify and common parts no longer mention class "
                             "or layout names that the active ones handle, or it lacks a class part the active program "
                             "has (test_policy_failures, rule coverage_drop). Classes and layouts that no training "
                             "case uses may still be in the hidden test, so keep them routed and solved. No validation "
                             "submission was used. ") if coverage_only else
                            ("The candidate was not submitted: it did not meet this round's test policy, set by the "
                             "improvement controller (test_policy_failures). No validation submission was used. ")
                            + ("Return a revised complete proposal. program_updates apply to the ACTIVE program, "
                               "so include every family you want changed." if remaining else
                               "No attempts remain this round; the active programs are unchanged."))}))

    def analysis_payload(task):
        """The case's public files as a native coding agent's workspace holds them (scripts/run_native_agent.py):
        the view, the noisy samples and, for the inventory suite, the gridded inputs."""
        import numpy as np
        data = task.data() if callable(getattr(task, "data", None)) else {}
        record = {"case_id": case_key(task), "split": "training" if case_key(task) in experiment_cases else "validation",
                  "view": protocol.problem_records([task])[0], "inputs": {},
                  "data": {key: np.asarray(data[key]).tolist() for key in ("u", "x", "y", "t", "points")
                           if data.get(key) is not None}}
        if protocol.name == "inventory":
            record["inputs"] = {name: np.asarray(value).tolist()
                                for name, value in (task.truth.spec.get("fields") or {}).items()}
            if task.truth.layout == "4d_points":
                from .inventory import reference
                record["inputs"]["points"] = np.asarray(reference(task.truth)["points"]).tolist()
        return record

    def run_analysis_request(iteration, attempt, tag, number, request, left):
        """harness v3.4: one analysis on public case files; no attempt and no validation submission."""
        from .codegen import run_analysis
        budget.phase = f"analysis_{tag}"
        chosen = list(dict.fromkeys(request["cases"]))
        result = run_analysis(request["code"], [analysis_payload(analysis_cases[c]) for c in chosen], budget,
                              ANALYSIS_SECONDS, ANALYSIS_MEMORY_MB, ANALYSIS_RESULT_CHARS)
        write_json(directory/f"analysis-{tag}.json", {"request": request, "result": result})
        ops["analyses"] += 1
        append_event(directory/"events.jsonl", {"event": "analysis", "iteration": iteration, "attempt": attempt,
                     "analysis": number, "cases": chosen, "status": result["status"], "chars": result.get("chars"),
                     "truncated": result.get("truncated"), "wall_seconds": result["wall_seconds"]})
        transcript.append(("user", {"analysis_result": {
            "iteration": iteration, "attempt": attempt, "analysis": number, "question": request["question"],
            "cases": chosen, **{key: result[key] for key in ("status", "result", "chars", "truncated", "message")
                                if key in result},
            "wall_seconds": round(result["wall_seconds"], 1), "analyses_remaining_this_round": left},
            "instruction": "This analysis used no attempt and no validation submission. Return your next response: "
                           "a solver proposal (program_updates apply to the ACTIVE program)"
                           + (", or another analysis." if left else "; no analyses remain this round.")}))

    def run_probe_request(iteration, attempt, tag, number, outcome, left):
        """harness v3.8: one probe of a candidate on problems the model builds; no attempt and no submission."""
        from .codegen import run_probe
        from .modular import assemble
        budget.phase = f"probe_{tag}"
        request = outcome["probe"]
        chosen = list(dict.fromkeys(request["cases"]))
        candidate = outcome["candidate"]
        result = run_probe(assemble(candidate.program), request["code"],
                           [analysis_payload(analysis_cases[c]) for c in chosen], budget, PROBE_SECONDS,
                           PROBE_MEMORY_MB, bool(getattr(protocol, "gpu", False)), PROBE_RESULT_CHARS)
        write_json(directory/f"probe-{tag}.json", {"request": request, "changed_families": outcome["changed"],
                                                   "candidate_id": candidate.version_id, "result": result})
        ops["probes"] += 1
        probed = ("the active program" if not outcome["changed"] else
                  "the active program with this response's program_updates ("+", ".join(outcome["changed"])+")")
        append_event(directory/"events.jsonl", {"event": "probe", "iteration": iteration, "attempt": attempt,
                     "probe": number, "cases": chosen, "changed_families": outcome["changed"],
                     "status": result["status"], "solves": result.get("solves"), "chars": result.get("chars"),
                     "truncated": result.get("truncated"), "wall_seconds": result["wall_seconds"],
                     "model_usage": outcome["result"]["usage"]})
        transcript.append(("user", {"probe_result": {
            "iteration": iteration, "attempt": attempt, "probe": number, "question": request["question"],
            "cases": chosen, "probed": probed,
            **{key: result[key] for key in ("status", "result", "chars", "truncated", "solves", "message")
               if key in result},
            "wall_seconds": round(result["wall_seconds"], 1), "probes_remaining_this_round": left},
            "instruction": "This probe used no attempt and no validation submission, and its candidate was not "
                           "submitted. Return your next response: a solver proposal (program_updates apply to the "
                           "ACTIVE program, so include every change you want)"
                           + (", or another probe." if left else "; no probes remain this round.")}))

    def attribute(iteration):
        """harness v3.5: the active solver on the training cases with the true class and coefficients in place of its
        identification (computed once per active version); None without labelled rows or solver budget."""
        if version.version_id in attributions:
            return attributions[version.version_id]
        labelled = [row for row in protocol.diagnostics(evolution_feedback) if "true_family" in row]
        if len(labelled) != len(evolution):
            return None
        try:
            budget.reserve(len(evolution))
        except BudgetExceeded:
            return None
        budget.phase = f"attribution_{iteration:03d}"
        started = time.time()
        oracle = copy.deepcopy(version)
        oracle.program = oracle_program(version.program, labelled, merge=attribution == 2)
        rows = protocol.evaluate(evolution, oracle, budget)
        ops["seconds_testing"] += time.time()-started
        ops["attribution_runs"] += 1
        write_json(directory/f"attribution-{iteration:03d}.json", rows)
        own = {row["task_id"]: row for row in evolution_feedback}
        cases = []
        for task, label, row in zip(evolution, labelled, rows):
            mine = own.get(task.task_id, {})
            errors = [v for v in (mine.get("parameter_relative_errors") or {}).values() if isinstance(v, (int, float))]
            cases.append({"case_id": label["case_id"], "true_family": label["true_family"],
                          "identified_family": mine.get("identified_family"),
                          "max_coefficient_relative_error": max(errors) if errors else None,
                          "relative_l2_own_identification": mine.get("relative_l2"),
                          "passed_own_identification": mine.get("passed"),
                          "relative_l2_true_coefficients": row["relative_l2"],
                          "final_relative_l2_true_coefficients": row["final_relative_l2"],
                          "passed_true_coefficients": row["passed"],
                          **({"status_true_coefficients": row["status"], "message": (row.get("message") or "")[:300]}
                             if row["status"] != "ok" else {})})
        summary = {"training_cases": len(cases),
                   "passed_own_identification": sum(bool(c["passed_own_identification"]) for c in cases),
                   "passed_true_coefficients": sum(bool(c["passed_true_coefficients"]) for c in cases),
                   "fail_only_from_identification": sum(bool(c["passed_true_coefficients"]
                                                             and not c["passed_own_identification"]) for c in cases),
                   "fail_even_with_true_coefficients": sum(not c["passed_true_coefficients"] for c in cases)}
        append_event(directory/"events.jsonl", {"event": "attribution", "iteration": iteration,
                     "active_version_id": version.version_id, **summary,
                     "wall_seconds": round(time.time()-started, 1)})
        attributions[version.version_id] = {"summary": summary, "cases": cases}
        return attributions[version.version_id]

    def run_experiment(iteration, attempt, tag, number, outcome, evolution_feedback, left):
        request = outcome["experiment"]
        unknown = [case for case in request["cases"] if case not in experiment_cases]
        result = {"iteration": iteration, "attempt": attempt, "experiment": number, "question": request["question"]}
        if unknown:
            result.update(error="Unknown training case ids: "+", ".join(unknown[:20]), cases=request["cases"])
        else:
            chosen = list(dict.fromkeys(request["cases"])) or list(experiment_cases)
            tasks = [experiment_cases[case] for case in chosen]
            budget.phase = f"experiment_{tag}"
            rows = protocol.evaluate(tasks, outcome["candidate"], budget)
            write_json(directory/f"experiment-{tag}.json", rows)
            ids = {task.task_id for task in tasks}
            active_rows = [row for row in evolution_feedback if row["task_id"] in ids]
            result.update(cases=chosen, candidate_macro_relative_l2=metric_summary(rows)["macro_relative_l2"],
                          active_macro_relative_l2=metric_summary(active_rows)["macro_relative_l2"],
                          candidate_diagnostics=protocol.diagnostics(rows),
                          active_diagnostics=protocol.diagnostics(active_rows))
        result["experiments_remaining_this_round"] = left
        append_event(directory/"events.jsonl", {
            "event": "experiment", **{key: value for key, value in result.items()
                                      if key not in ("candidate_diagnostics", "active_diagnostics")},
            "changed_families": outcome["changed"], "model_usage": outcome["result"]["usage"]})
        transcript.append(("user", {"experiment_result": result, "instruction": (
            "This experiment was not submitted and used no attempt. Return your next proposal. program_updates "
            "apply to the ACTIVE program, so include every change you want; add an experiment key to run another "
            "experiment" + (" (none remain this round)." if not left else "."))}))

    def harness_eligible(iteration):
        """Fixed supervisor rule: when the model may be offered a harness proposal (harness v3)."""
        if trials_settings is None or ops["harness_proposals"] >= trials_settings["max_proposals"]:
            return False
        if spend_cap_usd is not None and spend_cap_usd-spent <= 0:
            return False
        if iteration < trials_settings["first_round"] and ops["rejected_in_a_row"] < trials_settings["after_rejections"]:
            return False
        if deadline is not None and deadline-time.time() < 2*trials_settings["trial_seconds"]+600:
            return False
        if (max_validation_submissions is not None
                and max_validation_submissions-completed < 2*trials_settings["trial_submissions"]+1):
            return False
        from .harness_trials import resource_limits
        limits = resource_limits(budget, trials_settings, len(all_tasks) if frozen_evaluation else 0, deadline)
        round_reserve = len(evolution)*(1+attempts_per_round*best_of+experiments_cap)+len(development)+len(all_tasks)
        return (max_model_calls-requests >= 2*trials_settings["trial_calls"]+2
                and limits["solver_calls"] >= round_reserve and limits["seconds"] >= 60
                and limits["cpu_seconds"] > 0)

    def harness_offer_text():
        return {"comparison_rule_version": TRIAL_RULE_VERSION,
                "harness_proposals_left_in_run": trials_settings["max_proposals"]-ops["harness_proposals"],
                "editable_source": ctl.source,
                "functions": {**CONTROLLER_FUNCTIONS_DOC, **(TEST_POLICY_FUNCTION_DOC if test_policy else {})},
                "state_fields": {**CONTROLLER_STATE_DOC, **(TEST_POLICY_STATE_DOC if test_policy else {})},
                "instruction": (
                    "This is a harness round: the controller requested an improvement of itself, so this round "
                    "improves the improvement controller instead of the solver. Return "
                    "{\"update_target\": \"harness\", \"hypothesis\", \"harness_updates\", \"next_improvement_policy\", "
                    "\"memory_update\"}; harness_updates is a list of exact {\"old\", \"new\"} replacements in "
                    "editable_source, or one {\"code\": complete source}. The supervisor checks the new controller "
                    "statically and on the current state, then runs two equal short continuations from this exact "
                    f"state: one with the current controller and one with yours (each up to "
                    f"{trials_settings['trial_submissions']} validation submissions, {trials_settings['trial_calls']} "
                    f"model calls and {trials_settings['trial_seconds']/60:.0f} minutes). Yours is promoted only if its "
                    "final accepted solver is better (more validation passes, or equal passes and a capped macro "
                    "relative L2 lower by more than 0.5%, with no class mean worse by more than 5%). The solver resumes "
                    "from this state either way. Only the controller changes: next_improvement_policy and "
                    "memory_update are saved for audit and do not change policy or memory in a harness proposal. "
                    "Reaching either branch's own equal allocation is normal: the supervisor compares the final "
                    "accepted solvers. Different actual calls or submissions do not invalidate the comparison. "
                    "Trials consume this run's budget. Every harness proposal counts toward "
                    "harness_proposals_left_in_run, including one rejected before its trial.")}

    def harness_trial(iteration, attempt, tag, outcome, remaining):
        """A harness proposal: checks, then the paired continuation trial; "retry" (attempts remain) or "done".
        Both branches start from the state at the start of this round, with equal limits capped by what the live
        arm has left, the live arm's options and operational state; the proposed branch also runs with the
        identical policy and memory. A branch failure or unequal branches make the trial inconclusive."""
        nonlocal ctl, requests, model_seconds, completed, spent, stop, offered_harness
        from .controller import apply_harness_updates, interface_test
        from .harness_trials import (TrialBackend, resource_limits, validation_count, pair_inconclusive_reason,
                                     LOCAL_LIMIT_EVENTS, SHARED_LIMIT_EVENTS)
        proposal = outcome["harness"]
        ops["harness_proposals"] += 1
        number = ops["harness_proposals"]
        record = {"trial": number, "iteration": iteration, "attempt": attempt, "hypothesis": proposal.get("hypothesis"),
                  "trial_rule_version": TRIAL_RULE_VERSION}

        def tell(status, extra, instruction):
            transcript.append(("user", {"harness_decision": {"trial": number, "status": status, **extra,
                                                            "instruction": instruction}}))

        def reject(reason):
            record.update(status="rejected_before_trial", reason=reason[:1000])
            trials.append(record)
            append_event(directory/"events.jsonl", {"iteration": iteration, "event": "harness_proposal", **record})
            nonlocal offered_harness
            offered_harness = offered_harness and harness_eligible(iteration)
            tell("rejected_before_trial", {"reason": reason[:1000], "attempts_remaining": remaining},
                 "The controller is unchanged. " + (
                     "No attempts remain this round." if not remaining else
                     "Send a revised harness proposal (this is still a harness round)." if offered_harness else
                     "No more harness proposals are available in this run: send a solver proposal for the rest "
                     "of this round."))
            return "retry" if remaining else "done"
        extra = set(proposal) - {"hypothesis", "harness_updates", "next_improvement_policy", "memory_update"}
        if extra:
            return reject(f"unexpected keys in a harness proposal: {sorted(extra)}")
        try:
            new_source = apply_harness_updates(ctl.source, proposal.get("harness_updates"))
        except (ValueError, ProgramRejected) as error:
            return reject(f"harness_updates rejected: {error}")
        write_program(directory/f"controller/trial-{number}", {"proposed": new_source})
        def screen_seconds_left():
            left = budget.remaining_seconds-min(600.0, 0.1*budget.max_wall_seconds)
            return left if deadline is None else min(left, deadline-time.time())
        failures = interface_test(new_source, ctl_state(iteration, in_round=True), seconds_left=screen_seconds_left)
        if failures:
            return reject("interface test failed: " + "; ".join(failures)[:900])
        calls = min(trials_settings["trial_calls"], (max_model_calls-requests)//2)
        submissions = trials_settings["trial_submissions"] if max_validation_submissions is None else \
            min(trials_settings["trial_submissions"], (max_validation_submissions-completed)//2)
        resources = resource_limits(budget, trials_settings, len(all_tasks) if frozen_evaluation else 0, deadline)
        seconds = resources["seconds"]
        round_reserve = len(evolution)*(1+attempts_per_round*best_of+experiments_cap)+len(development)+len(all_tasks)
        branch_spend = None if spend_cap_usd is None else max(0.0, (spend_cap_usd-spent)/2)
        if (calls < 1 or submissions < 1 or seconds < 60 or resources["cpu_seconds"] <= 0
                or resources["solver_calls"] < round_reserve or (branch_spend is not None and branch_spend <= 0)):
            return reject("not enough budget left for two equal trial branches and the final evaluation")
        start = round_starts[-1]  # the state at the start of this round, before the offer and the proposal
        snapshot = {"feedback": copy.deepcopy(feedback), "transcript": copy.deepcopy(transcript[:start]),
                    "round_starts": list(round_starts[:-1]), "iteration": iteration,
                    "ops": copy.deepcopy(round_start_ops),
                    "recent": copy.deepcopy(recent)}
        trial_dir = directory/f"harness-trial-{number}"
        write_json(trial_dir/"snapshot.json", {"version": version.snapshot(), "controller": ctl.source,
                                              "continuation": snapshot,
                                              "training_diagnostics": protocol.diagnostics(evolution_feedback)})
        # Only H differs between branches. Policy/memory suggestions remain in the saved proposal for analysis;
        # applying them here or on promotion would mix controller evolution with a separate change to M.
        branches, inconclusive = {}, None
        for name, source in (("incumbent", ctl.source), ("proposed", new_source)):
            # Never silently shorten the second arm if a shared/global interruption consumed its allocation.
            if (budget.remaining_seconds < seconds or budget.remaining_cpu_seconds < resources["cpu_seconds"]
                    or budget.max_solver_calls-budget.solver_calls < resources["solver_calls"]
                    or (deadline is not None and deadline-time.time() < seconds)):
                inconclusive = "a shared parent limit prevented a full equal branch allocation"
                break
            began = time.time()
            branch_dir = trial_dir/name
            child = Budget(resources["solver_calls"], seconds, max_cpu_seconds=resources["cpu_seconds"])
            metered = TrialBackend(backend, calls, prices, starting.model, branch_dir)
            sub = None
            try:
                sub, _, _ = run_arm(branch_dir, copy.deepcopy(version), evolution, development,
                                    trials_settings["trial_rounds"], recursive, child, metered, calls,
                                    max_input_chars, model_timeout, attempts_per_round, protocol,
                                    deadline=time.time()+seconds, history_rounds=history_rounds,
                                    max_validation_submissions=submissions, spend_cap_usd=branch_spend,
                                    best_of=best_of, gate=gate, experiments_per_round=experiments_per_round,
                                    parts_per_response=parts_per_response, controller=source, resume=snapshot,
                                    frozen_evaluation=False, test_policy=test_policy)
            except Exception as error:  # every partial branch is charged in finally
                inconclusive = f"trial branch failed: {type(error).__name__}: {error}"[:600]
            finally:
                requests += metered.calls
                model_seconds += metered.seconds
                usage_records.extend(metered.usage)
                spent += metered.cost
                resolved_models.extend(metered.resolved)
                used_submissions = validation_count(branch_dir)
                completed += used_submissions
                budget.solver_calls += child.solver_calls
                budget.sandbox_cpu_seconds += child.sandbox_cpu_seconds
                budget.child_wall_seconds += child.child_wall_seconds
                write_json(branch_dir/"resource_accounting.json", child.report())
            events_path = branch_dir/"events.jsonl"
            ended = ({json.loads(line).get("event") for line in events_path.read_text().splitlines() if line}
                     if events_path.exists() else set())
            local_limits = set(ended & LOCAL_LIMIT_EVENTS)
            shared_limits = set(ended & SHARED_LIMIT_EVENTS)
            if child.remaining_cpu_seconds <= 0 or child.remaining_seconds <= 0:
                local_limits.add("branch_resource_budget_exhausted")
            allocation = {"solver_calls": child.max_solver_calls, "seconds": child.max_wall_seconds,
                          "cpu_seconds": child.max_cpu_seconds, "model_calls": calls,
                          "validation_submissions": submissions, "spend_cap_usd": branch_spend,
                          "max_input_chars": max_input_chars, "max_output_tokens": backend.config.max_output_tokens,
                          "model": starting.model, "rounds": trials_settings["trial_rounds"],
                          "attempts_per_round": attempts_per_round, "history_rounds": history_rounds,
                          "gate": gate, "best_of": best_of, "experiments_per_round": experiments_per_round,
                          "parts_per_response": parts_per_response, "test_policy": test_policy}
            branches[name] = {"score": trial_score(sub["final_validation_rows"]) if sub is not None else None,
                              "accepted_solver_version_id": sub.get("frozen_version_id") if sub is not None else None,
                              "allocation": allocation,
                              "starting_state_sha256": sub.get("starting_state_sha256") if sub is not None else None,
                              "accepted_candidates": sub["accepted_candidates"] if sub is not None else None,
                              "validation_submissions": used_submissions, "model_calls": metered.calls,
                              "wall_seconds": time.time()-began, "limits_hit": sorted(local_limits | shared_limits),
                              "local_limits_hit": sorted(local_limits), "shared_limits_hit": sorted(shared_limits),
                              "resources": child.report(), "accounting": metered.report()}
            if inconclusive is not None:
                branches[name]["error"] = inconclusive
                break
        shared_interruptions = []
        if len(set(resolved_models)) > 1:
            stop = True
            shared_interruptions.append("model_identity_changed")
            append_event(directory/"events.jsonl", {"iteration": iteration, "event": "model_identity_changed",
                                                    "resolved_models": resolved_models})
        if deadline is not None and time.time() >= deadline:
            shared_interruptions.append("parent_improvement_deadline_exhausted")
        if budget.remaining_seconds <= 0:
            shared_interruptions.append("parent_wall_budget_exhausted")
        if budget.remaining_cpu_seconds <= 0:
            shared_interruptions.append("parent_cpu_budget_exhausted")
        if budget.solver_calls > budget.max_solver_calls:
            shared_interruptions.append("parent_solver_budget_exceeded")
        inconclusive = pair_inconclusive_reason(branches, failure=inconclusive, shared_limits=shared_interruptions)
        decision = (compare_trial(branches["incumbent"]["score"], branches["proposed"]["score"])
                    if inconclusive is None else {"promote": False, "inconclusive": inconclusive})
        status = "promoted" if decision["promote"] else "inconclusive" if inconclusive else "kept_incumbent"
        record.update(status=status, branches=branches, decision=decision, limits={
            "model_calls": calls, "validation_submissions": submissions, **resources})
        if decision["promote"]:
            ctl = Controller(new_source)
            ops["harness_promotions"] += 1
            write_program(directory/f"controller/promoted-{number}", {"controller": new_source})
        trials.append(record)
        append_event(directory/"events.jsonl", {"iteration": iteration, "event": "harness_trial", **record})
        visible = {name: {"validation_passes": b["score"]["passes"] if b["score"] is not None else None,
                          "cases": b["score"]["cases"] if b["score"] is not None else None,
                          "capped_macro_relative_l2": b["score"]["capped_macro_relative_l2"] if b["score"] is not None else None,
                          "accepted_candidates": b["accepted_candidates"],
                          "validation_submissions": b["validation_submissions"], "model_calls": b["model_calls"],
                          "minutes": round(b["wall_seconds"]/60, 1)} for name, b in branches.items()}
        tell(status, {"branches": visible, "more_passes": decision.get("more_passes"),
                      "relative_gain": decision.get("relative_gain"),
                      "class_regressions": len(decision.get("class_regressions") or []),
                      **({"inconclusive": inconclusive} if inconclusive else {})},
             ("The proposed controller now runs every later round, including later harness proposals. "
              if decision["promote"] else "The current controller stays. ") +
             "The solver resumes from the state before the trial; the trial branches' solvers are discarded.")
        return "done"

    def sample_best_of(iteration, attempt, tag, remaining, messages, active_train_macro):
        """Best-of-K attempt: (candidate, changed, result, resolved, test_macro, attempt) or None."""
        count = min(best_of, max_model_calls-requests)
        timeout = min(model_timeout, budget.remaining_seconds)

        def call(sample):
            note = {"best_of_sample": sample, "samples_this_attempt": count}
            try:
                return backend.complete(messages+[{"role": "user", "content": json.dumps(note)}], schema,
                                        directory/f"model-call-{tag}-s{sample}", timeout=timeout)
            except ModelCallError as error:
                return error
        with ThreadPoolExecutor(count) as pool:
            responses = list(pool.map(call, range(1, count+1)))
        samples, answered = [], []
        for sample, response in enumerate(responses, 1):  # bill and count every sample before using any
            charge(directory/f"model-call-{tag}-s{sample}")
            if isinstance(response, ModelCallError):
                record_failure(response, iteration, attempt, sample)
                samples.append({"sample": sample, "status": "model_failure", "message": str(response)[:300]})
            elif record_response(response, iteration, attempt, sample):
                answered.append((sample, response))
        if stop:
            return None
        for sample, response in answered:
            proposal = response["proposal"]
            write_json(directory/f"proposal-{tag}-s{sample}.json", {"proposal": proposal})
            try:
                candidate, changed = apply_proposal(version, proposal, recursive, classes)
            except (ValueError, TypeError, KeyError, AttributeError) as error:
                append_event(directory/"events.jsonl", {"iteration": iteration, "attempt": attempt, "sample": sample,
                             "event": "invalid_proposal", "message": str(error)[:1000]})
                samples.append({"sample": sample, "status": "invalid_proposal", "message": str(error)[:300],
                                "proposal": proposal})
                continue
            write_json(directory/f"proposal-{tag}-s{sample}.json",
                       {"proposal": proposal, "changed_families": changed, **candidate.snapshot()})
            write_program(directory/f"programs/candidate-{tag}-s{sample}", candidate.program)
            test, broken, test_macro, _, _ = self_test(candidate, f"{tag}-s{sample}")  # best_of: no v3 policy
            append_event(directory/"events.jsonl", {"iteration": iteration, "attempt": attempt, "sample": sample,
                         "event": "self_test", "passed": not broken, "broken_cases": broken,
                         "changed_families": changed, "candidate_train_macro_relative_l2": test_macro,
                         "active_train_macro_relative_l2": active_train_macro, "model_usage": response["usage"]})
            samples.append({"sample": sample, "status": "self_tested", "broken_cases": broken,
                            "candidate_train_macro_relative_l2": test_macro, "proposal": proposal,
                            "candidate": candidate, "changed": changed, "result": response, "test": test})
        samples.sort(key=lambda s: s["sample"])
        tested = [s for s in samples if s["status"] == "self_tested"]
        passing = [s for s in tested if not s["broken_cases"]]
        chosen = min(passing or tested, key=lambda s: (s["candidate_train_macro_relative_l2"], s["sample"]),
                     default=None)
        overview = [{key: s[key] for key in ("sample", "status", "message", "broken_cases",
                                             "candidate_train_macro_relative_l2") if key in s} for s in samples]
        append_event(directory/"events.jsonl", {"iteration": iteration, "attempt": attempt, "event": "best_of",
                     "samples": overview, "selected_sample": chosen["sample"] if passing else None})
        if passing:
            append_proposal(chosen["proposal"])
            return (chosen["candidate"], chosen["changed"], chosen["result"], chosen["result"]["resolved_model"],
                    chosen["candidate_train_macro_relative_l2"], attempt)
        if chosen is not None:  # every self-tested sample was broken: show the least broken one
            append_proposal(chosen["proposal"])
            self_test_feedback(iteration, attempt, chosen["broken_cases"], chosen["candidate_train_macro_relative_l2"],
                               active_train_macro, chosen["test"], remaining, {"best_of_samples": overview})
        else:
            transcript.append(("user", f"All {count} sampled responses were rejected: "
                               + "; ".join(f"sample {s['sample']}: {s['message']}" for s in samples)[:2000]
                               + f". Attempts remaining this round: {remaining}. "
                               "Return exactly one complete JSON object matching the schema."))
        return None

    for iteration in range(first_round, first_round+rounds):
        if deadline is not None and time.time() >= deadline:
            append_event(directory/"events.jsonl", {"iteration": iteration, "event": "time_budget_reached"})
            break
        if max_validation_submissions is not None and completed >= max_validation_submissions:
            append_event(directory/"events.jsonl", {"iteration": iteration, "event": "validation_budget_reached"})
            break
        if requests >= max_model_calls:
            append_event(directory/"events.jsonl", {"iteration": iteration, "event": "model_call_budget_exhausted"})
            break
        try:
            budget.reserve(len(evolution)*(1+attempts_per_round*best_of+experiments_cap)
                           +len(development)+len(all_tasks))
        except BudgetExceeded:
            append_event(directory/"events.jsonl", {"iteration": iteration, "event": "solver_budget_exhausted"})
            break
        budget.phase = f"evolution_{iteration:03d}"
        started_eval = time.time()
        if train_gate and version.version_id in train_rows:  # harness v3.2: known from its self-test or last round
            evolution_feedback = train_rows[version.version_id]
        else:
            evolution_feedback = protocol.evaluate(evolution, version, budget)
            if train_gate:
                train_rows[version.version_id] = evolution_feedback
        ops["seconds_testing"] += time.time()-started_eval
        waive_regressions = train_gate and ops["regression_blocked_rounds_in_a_row"] >= TRAIN_GATE_WAIVE_ROUNDS
        if waive_regressions:
            ops["regression_blocked_rounds_in_a_row"] = 0
        waive_robustness = robustness_guard and ops["robustness_blocked_rounds_in_a_row"] >= ROBUSTNESS_WAIVE_ROUNDS
        if waive_robustness:
            ops["robustness_blocked_rounds_in_a_row"] = 0
        write_json(directory/f"evolution-{iteration:03d}.json", evolution_feedback)
        active_train_macro = metric_summary(evolution_feedback)["macro_relative_l2"]
        identification = attribute(iteration) if attribution else None  # harness v3.5
        offered_harness, controller_note, focus, round_policy = False, {}, None, None
        if ctl is not None:  # harness v3: the controller sets the round's focus and update target
            eligible = harness_eligible(iteration)
            state = ctl_state(iteration, harness_offer=eligible)
            focus = ctl_run("choose_focus", state)
            target = ctl_run("propose_update", state)
            offered_harness = eligible and target["target"] == "harness"
            round_policy = ctl_run(TEST_POLICY_FUNCTION, state) if test_policy else None
            if round_policy is not None and round_policy["experiments"] < experiments_floor:  # harness v3.3
                round_policy = {**round_policy, "experiments": experiments_floor}
            controller_note = {"controller": {
                **({"test_policy": round_policy} if round_policy is not None else {}),
                "focus": focus["focus"], "focus_note": focus["note"],
                "update_target_requested": "harness" if offered_harness else "solver", "target_note": target["note"],
                "operational_diagnostics": dict(ops), **({"harness_offer": harness_offer_text()} if offered_harness else {})}}
        margins = None
        if margin_focus:  # harness v3.7: the active solver's accuracy margins on the training cases
            round_versions.append(version.version_id)
            unchanged = next((k for k, vid in enumerate(reversed(round_versions[:-1])) if vid != version.version_id),
                             len(round_versions)-1)
            margins = accuracy_margins(evolution_feedback, train_tolerances)
            if margins.pop("only_margins") or (margins["at_risk"] or margins["near_misses"]) and unchanged >= MARGIN_STALL_ROUNDS:
                margins["focus"] = MARGIN_FOCUS_NOTE
                ops["margin_focus_rounds"] += 1
                if controller_note:
                    controller_note["controller"].update(focus="accuracy_margin", focus_note=MARGIN_FOCUS_NOTE)
            append_event(directory/"events.jsonl", {"event": "margins", "iteration": iteration,
                                                    "at_risk": len(margins["at_risk"]), "near_misses": len(margins["near_misses"]),
                                                    "other_failures": margins["other_failures"],
                                                    "unchanged_rounds": unchanged, "focus": "focus" in margins})
        robustness = None
        if robustness_guard and all(r["passed"] for r in evolution_feedback):  # harness v3.8
            robustness = ROBUSTNESS_FOCUS_NOTE+(" The probe rule is waived this round: the previous rounds ended "
                                                "without a submission because of it." if waive_robustness else "")
            ops["robustness_focus_rounds"] += 1
            if controller_note:
                controller_note["controller"].update(focus="robustness", focus_note=ROBUSTNESS_FOCUS_NOTE)
        round_start_ops = copy.deepcopy(ops)
        round_starts.append(len(transcript))
        transcript.append(("user", {
            **controller_note,
            "iteration": iteration, "active_agent": version.summary(),
            "active_improvement_policy": version.improvement_workflow,
            "active_program": version.program,
            "evolution_diagnostics": protocol.diagnostics(evolution_feedback),
            "validation_diagnostics": protocol.diagnostics(feedback),
            **({"identification_attribution": identification} if identification else {}),
            **({"accuracy_margins": margins} if margins is not None else {}),
            **({"robustness_focus": robustness} if robustness is not None else {}),
            **({"probes_this_round": probes_per_round} if probes_per_round else {}),
            **({"analysis_first": ANALYSIS_FIRST_NOTE} if analysis_first else {}),
            **({"coverage": {"classes_no_training_case_uses": uncovered, "note": COVERAGE_NOTE}}
               if coverage_guard else {}),
            "remaining_rounds_including_this_one": first_round+rounds-iteration if deadline is None else None,
            **({} if deadline is None else {"seconds_until_improvement_deadline": max(0.0, deadline-time.time())}),
            "attempts_this_round": attempts_per_round,
            **({"training_regression_rule": "waived this round: the previous rounds ended without a submission "
                                            "because of it"} if waive_regressions else {}),
            **({"experiments_this_round": round_policy["experiments"] if round_policy is not None
                else experiments_per_round} if experiments_cap else {}),
            "remaining_solver_calls": budget.max_solver_calls-budget.solver_calls-len(all_tasks),
            "remaining_wall_seconds": budget.remaining_seconds if deadline is None else max(0.0, deadline-time.time()),
            "remaining_cpu_seconds": budget.remaining_cpu_seconds}))
        submitted = None
        harness_done = False
        regression_blocked = robustness_blocked = False
        probes_left = probes_per_round
        experiments_left = round_policy["experiments"] if round_policy is not None else experiments_per_round
        analyses_left = analyses_per_round
        round_analyses, analysis_first_returned = 0, False  # harness v3.9
        for attempt in range(1, attempts_per_round+1):
            tag = f"{iteration:03d}-{attempt}"
            remaining = attempts_per_round-attempt
            messages = precheck(iteration, attempt)
            if isinstance(messages, str):
                stop = messages == "stop"
                break
            if best_of > 1:
                submitted = sample_best_of(iteration, attempt, tag, remaining, messages, active_train_macro)
                if stop or submitted is not None:
                    break
                continue
            outcome = propose(iteration, attempt, tag, remaining, messages)
            experiment_number = analysis_number = probe_number = 0
            while outcome is not None and (outcome.get("analysis") is not None or outcome.get("probe") is not None
                                           or (outcome["experiment"] is not None and experiments_left)
                                           or waits_for_analysis(outcome)):
                if waits_for_analysis(outcome):  # harness v3.9: returned once, before any analysis this round
                    analysis_first_returned = True
                    ops["analysis_first_returns"] += 1
                    next_tag = f"{tag}f"
                    append_event(directory/"events.jsonl", {"iteration": iteration, "attempt": attempt,
                                                            "event": "analysis_first_return"})
                    transcript.append(("user", ANALYSIS_FIRST_RETURN))
                elif outcome.get("probe") is not None:  # harness v3.8
                    probe_number += 1
                    next_tag = f"{tag}p{probe_number}"
                    if not probes_left:
                        ops["invalid_proposals"] += 1
                        append_event(directory/"events.jsonl", {"iteration": iteration, "attempt": attempt,
                                     "event": "invalid_proposal", "message": "probe after the round's probes"})
                        transcript.append(("user", "Proposal rejected before execution: no probes remain this "
                                           f"round. The active programs are unchanged. Attempts remaining this round: "
                                           f"{remaining}. Send a solver proposal (program_updates)."))
                        outcome = None
                        break
                    probes_left -= 1
                    run_probe_request(iteration, attempt, next_tag, probe_number, outcome, probes_left)
                elif outcome.get("analysis") is not None:  # harness v3.4
                    analysis_number += 1
                    next_tag = f"{tag}a{analysis_number}"
                    if not analyses_left:
                        ops["invalid_proposals"] += 1
                        append_event(directory/"events.jsonl", {"iteration": iteration, "attempt": attempt,
                                     "event": "invalid_proposal", "message": "analysis after the round's analyses"})
                        transcript.append(("user", "Proposal rejected before execution: no analyses remain this "
                                           f"round. The active programs are unchanged. Attempts remaining this round: "
                                           f"{remaining}. Send a solver proposal (program_updates)."))
                        outcome = None
                        break
                    analyses_left -= 1
                    round_analyses += 1
                    run_analysis_request(iteration, attempt, next_tag, analysis_number, outcome["analysis"],
                                         analyses_left)
                else:
                    experiments_left -= 1
                    experiment_number += 1
                    next_tag = f"{tag}x{experiment_number}"
                    run_experiment(iteration, attempt, next_tag, experiment_number, outcome,
                                   evolution_feedback, experiments_left)
                messages = precheck(iteration, attempt)
                if isinstance(messages, str):
                    stop = messages == "stop"
                    break
                outcome = propose(iteration, attempt, next_tag, remaining, messages)
            if stop or isinstance(messages, str):
                break
            if outcome is not None and outcome.get("harness") is not None:
                if harness_trial(iteration, attempt, tag, outcome, remaining) == "retry":
                    continue
                harness_done = True
                break
            continuation = 0
            while outcome is not None and outcome.get("more") and continuation < MAX_CONTINUATIONS:
                continuation += 1  # harness v2.1: collect the rest of a multi-response candidate
                transcript.append(("user", {"parts_received": sorted(set(outcome["changed"])), "instruction": (
                    "Kept. Send the next parts of this candidate as program_updates (they apply on top of the parts "
                    "already sent); omit more_parts or set it to false in the last response. No attempt is used.")}))
                messages = precheck(iteration, attempt)
                if isinstance(messages, str):
                    stop = messages == "stop"
                    break
                pending = outcome
                outcome = propose(iteration, attempt, f"{tag}c{continuation}", remaining, messages,
                                  base=pending["candidate"])
                if outcome is not None:
                    outcome = merge_continuation(pending, outcome)
            if stop or isinstance(messages, str):
                break
            if outcome is None:
                continue
            candidate, changed, result = outcome["candidate"], outcome["changed"], outcome["result"]
            resolved = outcome["resolved"]
            test_tag = f"{tag}x{experiment_number}" if experiment_number else tag
            extra_ids = (ctl_run("choose_extra_tests", ctl_state(iteration, in_round=True)) if ctl is not None else ())
            test, broken, test_macro, gated_count, policy_failures = self_test(candidate, test_tag, extra_ids,
                                                                                round_policy, changed)
            extra_rows = test[gated_count:]
            extra_tests = {"extra_tests": protocol.diagnostics(extra_rows)} if extra_rows else {}
            if any(f["rule"] not in ("no_training_regression", "no_training_change", "probe_required")
                   for f in policy_failures) and not broken:
                ops["test_policy_blocks"] += 1
            if any(f["rule"] == "no_training_regression" for f in policy_failures) and not broken:
                ops["training_regression_blocks"] += 1
                regression_blocked = True
            if any(f["rule"] == "no_training_change" for f in policy_failures):
                ops["training_noop_blocks"] += 1
            if any(f["rule"] == "probe_required" for f in policy_failures):
                ops["robustness_blocks"] += 1
                robustness_blocked = True
            append_event(directory/"events.jsonl", {"iteration": iteration, "attempt": attempt, "event": "self_test",
                         "passed": not (broken or policy_failures), "broken_cases": broken, "changed_families": changed,
                         **({"test_policy": round_policy, "test_policy_failures": policy_failures}
                            if round_policy is not None else
                            {"test_policy_failures": policy_failures} if train_gate else {}),
                         "candidate_train_macro_relative_l2": test_macro,
                         "active_train_macro_relative_l2": active_train_macro, "model_usage": result["usage"],
                         **({"experiment_ignored": True} if outcome["experiment"] is not None else {})})
            if not broken and not policy_failures:
                submitted = (candidate, changed, result, resolved, test_macro, attempt)
                break
            self_test_feedback(iteration, attempt, broken, test_macro, active_train_macro,
                               test[:gated_count], remaining, extra_tests or None, policy_failures)
        if stop:
            break
        if harness_done:
            recent.append({"iteration": iteration, "target": "harness", "trial": trials[-1]["status"]})
            if max_validation_submissions is not None and completed >= max_validation_submissions:
                append_event(directory/"events.jsonl", {"iteration": iteration, "event": "validation_budget_reached"})
                break
            continue
        if train_gate:  # rounds in a row that the training-regression rule left without a submission
            ops["regression_blocked_rounds_in_a_row"] = (ops["regression_blocked_rounds_in_a_row"]+1
                                                         if submitted is None and regression_blocked else 0)
        if robustness_guard:  # rounds in a row that the probe rule left without a submission
            ops["robustness_blocked_rounds_in_a_row"] = (ops["robustness_blocked_rounds_in_a_row"]+1
                                                         if submitted is None and robustness_blocked else 0)
        if submitted is None:
            ops["rejected_in_a_row"] += 1
            recent.append({"iteration": iteration, "target": "solver", "self_test_passed": False,
                           "focus": focus and focus["focus"]})
            append_event(directory/"events.jsonl", {"iteration": iteration, "event": "no_submission",
                         "message": "No candidate passed the training self-test this round"})
            continue
        candidate, changed, result, resolved, test_macro, attempt = submitted
        budget.phase = f"candidate_validation_{iteration:03d}"
        ops["self_test_failures_in_a_row"] = 0
        started_val = time.time()
        if ctl is not None:
            append_event(directory/"events.jsonl", {"event": "validation_submission_started",
                         "iteration": iteration, "attempt": attempt})
        candidate_feedback = protocol.evaluate(development, candidate, budget)
        ops["seconds_validating"] += time.time()-started_val
        write_json(directory/f"candidate-validation-{iteration:03d}.json", candidate_feedback)
        merged = None
        if classes is not None:  # harness v2: class-only changes are gated per part and merged
            from .modular import part_gate
            decision, merged_program, merged_feedback = part_gate(version.program, candidate.program, changed,
                                                                  feedback, candidate_feedback, **gate_options)
            if decision["accepted"] and merged_program != candidate.program:
                merged = copy.deepcopy(candidate)
                merged.program = merged_program
        else:
            decision = acceptance_gate(feedback, candidate_feedback, **gate_options)
        completed += 1
        event = {"iteration": iteration, "attempt": attempt, "parent_id": version.version_id,
                 "candidate_id": candidate.version_id, "changed_families": changed, "gate": decision,
                 "candidate_validation": metric_summary(candidate_feedback), "model_usage": result["usage"],
                 "candidate_train_macro_relative_l2": test_macro, "resolved_model": resolved}
        if decision["accepted"]:
            version, feedback = (merged, merged_feedback) if merged is not None else (candidate, candidate_feedback)
            accepted += 1
            ops["rejected_in_a_row"] = 0
        else:
            ops["validation_rejections"] += 1
            ops["rejected_in_a_row"] += 1
        recent.append({"iteration": iteration, "target": "solver", "changed": changed, "accepted": decision["accepted"],
                       "reasons": protocol.reasons(decision["reasons"], development)[:6],  # anonymized, as the model sees
                       "focus": focus and focus["focus"]})
        event["active_version_id"] = version.version_id
        append_event(directory/"events.jsonl", event)
        transcript.append(("user", {"candidate_decision": {
            **(extra_tests if ctl is not None else {}),
            "iteration": iteration, "attempt": attempt, "accepted": decision["accepted"], "reasons": protocol.reasons(decision["reasons"], development),
            "relative_gain": decision["relative_gain"], "changed_families": changed,
            "candidate_train_macro_relative_l2": test_macro, "active_train_macro_relative_l2": active_train_macro,
            "candidate_macro_relative_l2": event["candidate_validation"]["macro_relative_l2"],
            "candidate_validation_diagnostics": protocol.diagnostics(candidate_feedback),
            **({"part_decisions": {part: {**d, "reasons": protocol.reasons(d["reasons"], development)}
                                   for part, d in decision["parts"].items()},
                "accepted_parts": decision.get("accepted_parts", [])} if "parts" in decision else {}),
            **({"pass_first_waived": protocol.reasons(decision["pass_first"]["waived"], development)}
               if "pass_first" in decision else {}),
            "active_version_id": version.version_id}}))
        write_json(directory/f"checkpoint-{iteration:03d}.json", version.snapshot())
    write_json(directory/"frozen_agent.json", version.snapshot())
    write_program(directory/"programs/frozen", version.program)
    frozen = []
    if frozen_evaluation:
        budget.phase = "frozen_public_evaluation"
        frozen = protocol.evaluate(all_tasks, version, budget, solution_directory=directory/"solutions")
        write_json(directory/"frozen_results.json", frozen)
    if ctl is not None:
        write_program(directory/"controller/final", {"controller": ctl.source})
    report = {"model": starting.model, "resolved_models": sorted(set(resolved_models)),
              **({} if starting_state_sha256 is None else {"starting_state_sha256": starting_state_sha256}),
              "recursive_policy_updates_enabled": recursive, "accepted_candidates": accepted,
              "accepted_generation_updates": version.generation-starting.generation,
              "requested_rounds": rounds, "completed_rounds": completed, "attempts_per_round": attempts_per_round,
              "initial_validation": initial, "selected_validation": metric_summary(feedback),
              "frozen_public": metric_summary(frozen) if frozen else None,
              "frozen_by_split": ({split: metric_summary([row for row in frozen if row["split"] == split])
                                   for split in ("evolution", "development")} if frozen else None),
              "frozen_version_id": version.version_id, "frozen_program": program_digest(version.program),
              "changed_from_start": sorted(f for f in version.program if version.program[f] != starting.program.get(f)),
              "budget": {**budget.report(), "max_model_calls": max_model_calls, "model_calls": requests,
                         "max_input_characters_per_request": max_input_chars,
                         "max_output_tokens_per_request": backend.config.max_output_tokens,
                         "model_cost_usd": spent if prices is not None else None, "spend_cap_usd": spend_cap_usd,
                         "max_validation_submissions": max_validation_submissions,
                         "model_wall_seconds": model_seconds, "model_usage": usage_records},
              "complete_frozen_evaluation": all(row["status"] == "ok" for row in frozen) if frozen else None,
              **({"incremental_evaluation": dict(protocol.counts)} if incremental_eval else {}),
              **({"harness": {"version": "v3", "trial_rule_version": TRIAL_RULE_VERSION,
                              "operational": ops, "trials": trials,
                              "controller_promotions": ops["harness_promotions"],
                              "controller_failures": controller_failures[-50:],
                              "controller_failure_count": len(controller_failures),
                              "final_controller_is_default": ctl.is_default}}
                 if ctl is not None else {}),
              **({"final_validation_rows": feedback} if resume is not None else {}),
              **({"rsi_options": options} if options else {})}
    write_json(directory/"report.json", report)
    return report, version, frozen


RETRYABLE_FAILURES = ("transport_error", "HTTP 429", "HTTP 5")

# Harness v3: when a harness proposal may be offered, and the paired trial that judges it. Pilot settings, set
# before any run (not tuned): offer from round 5, or after 2 rejected or unsubmitted rounds in a row; at most 2 harness
# proposals per run; each trial branch gets 2 validation submissions, 8 model calls and 12 minutes (both branches
# together about 20% of a 2-hour run). All of it counts against the run's budget.
HARNESS_TRIALS = {"first_round": 5, "after_rejections": 2, "max_proposals": 2, "trial_rounds": 4,
                  "trial_submissions": 2, "trial_calls": 8, "trial_seconds": 720}
TRIAL_FAILURE_ERROR = 1.0  # a case that fails, or has relative L2 above 1, scores 1.0 in the trial comparison
HARNESS_SENTENCE = (
    " Harness v3: an improvement controller, Python functions choose_focus, build_context, choose_extra_tests, "
    "plan_repair and propose_update, decides each round's focus, which earlier messages you see, extra self-tests and "
    "repair guidance; its notes appear under \"controller\" in the round message, with operational diagnostics. "
    "When the round message contains controller.harness_offer, the round is a harness round: return a harness "
    "proposal ({\"update_target\": \"harness\", \"hypothesis\", \"harness_updates\", \"next_improvement_policy\", "
    "\"memory_update\"}); otherwise return a solver proposal (update_target \"solver\" or omitted, with "
    "program_updates). A proposal changes either the solver or the controller, never both.")
TEST_POLICY_MIN_GAIN = 0.005  # require_train_gain: the same 0.5% as the validation gate's macro criterion
TEST_POLICY_SENTENCE = (
    " Harness v3.1: the controller also sets each round's test policy, shown as controller.test_policy in the round "
    "message: extra training cases the self-test must pass (self_test_cases), a stricter per-case relative L2 limit "
    "(max_relative_l2), whether a candidate must lower the training macro relative L2 of the self-tested cases by "
    "more than 0.5% before it may use a validation submission (require_train_gain), and how many experiments you may "
    "run this round (experiments; add an \"experiment\": {\"cases\", \"question\"} key to a proposal to run that "
    "candidate on chosen training cases without submitting it). The validation gate itself never changes.")
TRAIN_GATE_WAIVE_ROUNDS = 2  # harness v3.2: the training-regression rule is waived after this many blocked rounds
TRAIN_GATE_SENTENCE = (
    " Harness v3.2: every candidate is self-tested on all training cases, and a candidate that fails a training case "
    "the active solver passes is not submitted (test_policy_failures, rule no_training_regression); no validation "
    "submission is used. Keep every training case that passes passing. If two rounds in a row end without a "
    "submission because of this rule, it is waived for one round (training_regression_rule in the round message).")
NOOP_GUARD_SENTENCE = (
    " Harness v3.3: a candidate whose result on every training case is exactly that of the active solver is not "
    "submitted unless it changes the identify or common part (test_policy_failures, rule no_training_change); no "
    "validation submission is used. Such a change did not alter any computed training solution: check that the "
    "edited code runs for these cases (dispatch, the class or branch actually used, the parameter regime).")
MARGIN_SENTENCE = (
    " A case passes only if its space-time and its final-time relative L2 are both within its tolerance. Errors on "
    "the unseen test cases of the same kinds scatter around the training and validation errors, so aim well below "
    "tolerance (for example under half of it) rather than just under it.")
AT_RISK_FRACTION = 0.5  # harness v3.7: a passing training case with a larger share of its tolerance is at risk
NEAR_MISS_FACTOR = 5.0  # harness v3.7: a failing case (class right) within this many tolerances is a near miss
MARGIN_STALL_ROUNDS = 2  # harness v3.7: margin focus also after this many rounds with the same active solver
MARGIN_FOCUS_SENTENCE = (
    " Harness v3.7: the round message's accuracy_margins lists, for the active solver, the training cases that pass "
    "with an error above half their tolerance (at_risk) and those that fail within five times it with the right "
    "class (near_misses), each with error_over_tolerance (the larger of its space-time and final-time relative L2 "
    "over its tolerance); other_failures counts the remaining failing cases. When only such margins remain, or the "
    "solver has not changed for two rounds, the round's focus is accuracy_margin (see accuracy_margins.focus).")
MARGIN_FOCUS_NOTE = (
    "Bring the at_risk and near_misses errors well below the tolerance, for example under half of it: refine the "
    "grid or the time step, raise the order of the scheme, or resolve sharp fronts and layers; if a near miss "
    "comes from the identified coefficients, make them more precise. Use an experiment to check that the error "
    "falls when you refine, and keep every passing case passing.")
ANALYSIS_FIRST_SENTENCE = (
    " Harness v3.9: each round starts with an analysis. The round's first solver proposal is not executed until an "
    "analysis has run in that round; one sent earlier is returned once, without using an attempt. Use the analysis to "
    "test the hypothesis behind the change you plan (for example the equation class, a coefficient, or why a case "
    "misses its tolerance) on the training or validation cases.")
ANALYSIS_FIRST_NOTE = ("Start this round with an analysis (analysis keys) that tests the hypothesis behind your next "
                       "change; your solver proposal follows it.")
ANALYSIS_FIRST_RETURN = ("Proposal not executed (harness v3.9): the round's first solver proposal waits for an analysis. "
                         "Send an analysis (analysis keys) of the training or validation cases now, then your "
                         "program_updates. No attempt is used.")
ANALYSIS_SECONDS = 60  # harness v3.4: wall and CPU limit of one analysis
# harness v3.10: the starting program is the arm's own draft, and classes without training cases stay covered
DRAFT_SENTENCE = (" Harness v3.10: the active program at the start is your own complete draft, written for every "
                  "class in the library before any feedback; improve it, and keep every class it solves working.")
COVERAGE_SENTENCE = (" Harness v3.10 coverage rule: the hidden test may contain classes and input layouts that no "
                     "training or validation case uses. A candidate whose identify and common parts stop mentioning a "
                     "class or layout name that the active ones mention, or that lacks a class part the active program "
                     "has, is not submitted (rule coverage_drop).")
COVERAGE_NOTE = ("No training case uses these classes, and the hidden test may contain them and layouts that no "
                 "training case has: keep them routed and solved when you change identify or common.")


def coverage_dropped(active, candidate, names):
    """harness v3.10: class or layout names that the active router and common parts mention and the candidate's no
    longer do, and class parts of the active program that the candidate lacks."""
    from .modular import COMMON, ROUTER
    shared = lambda program: (program.get(ROUTER) or "")+"\n"+(program.get(COMMON) or "")  # noqa: E731
    before, after = shared(active), shared(candidate)
    dropped = [name for name in names if re.search(rf"\b{re.escape(name)}\b", before)
               and not re.search(rf"\b{re.escape(name)}\b", after)]
    return dropped+[part for part in active if part not in candidate and part not in dropped]
ANALYSIS_MEMORY_MB = 4096
ANALYSIS_RESULT_CHARS = 8000
PROBE_SECONDS = 300  # harness v3.8: wall and CPU limit of one probe (an ext or inventory solve may take 300 s)
PROBE_MEMORY_MB = 16384  # as a solve
PROBE_RESULT_CHARS = 8000
POLISH_FRACTION = 0.10  # harness v3.8: a candidate within this share of every active training error is a polish
ROBUSTNESS_WAIVE_ROUNDS = 2  # harness v3.8: the probe rule is waived after this many blocked rounds in a row
ROBUSTNESS_SENTENCE = (
    " Harness v3.8 robustness rule: once the active solver passes every training case, training no longer shows "
    "what still fails; the hidden test cases are new instances of the same problems (other coefficients, data and "
    "regimes), and they decide the result. The round message then carries robustness_focus. In such a round a "
    "candidate whose error on every training case is within 10% of the active solver's (same passes) is not "
    "submitted unless a probe ran earlier in the same round (test_policy_failures, rule probe_required); no "
    "validation submission is used. If two rounds in a row end without a submission because of this rule, it is "
    "waived for one round.")
ROBUSTNESS_FOCUS_NOTE = (
    "The active solver passes every training case, so training cannot show what still fails. Use probes to test it "
    "beyond the training cases: build problems of each kind with other coefficients, initial data, forcing and "
    "regimes than the training and validation cases (within what the problem descriptions allow), including "
    "manufactured solutions whose exact answer you know, and check the error, refinement convergence and the "
    "identified class and coefficients. Fix what fails there; a change that only polishes training errors does not "
    "help on the hidden cases.")


def probe_sentence(per_round):
    return (
        " Harness v3.8 probe tool: instead of a solver proposal, a response may be {\"hypothesis\": ..., "
        "\"program_updates\": [...] (optional), \"probe\": {\"code\", \"cases\", \"question\"}, "
        "\"next_improvement_policy\": null, \"memory_update\": \"\"}. The probe runs on the candidate made by "
        "applying program_updates to the active program (or on the active program when program_updates is omitted); "
        "the candidate is not self-tested or submitted. code is Python under the same import and safety rules as "
        "solver programs and defines probe(solve, cases, make_problem); the harness runs it in the sandbox (one core "
        f"and a GPU share, {PROBE_SECONDS} s, {PROBE_MEMORY_MB} MB) and returns its JSON-serializable return value "
        f"(at most {PROBE_RESULT_CHARS:,} characters). solve(problem) calls the candidate's solve and returns what it "
        "returns (exceptions propagate to the probe). make_problem(view, **fields) builds a problem object as the "
        "solver receives it: the attributes of view (a public problem record, for example a case's view) followed by "
        "fields such as forcing, initial, boundary (your own callables, with the signatures in solver_contract), "
        "data_x, data_y, data_t, data_u (samples you generate, with noise if you wish) and gridded inputs; device and "
        "elapsed_seconds are set by solve. cases are the listed public cases as for an analysis (case_id, split, "
        "view, data, inputs). Nothing is compared with a reference: build problems whose answer you know or can "
        "check (manufactured solutions, refinement, conservation), with coefficients, data and regimes other than "
        "the training cases', and test the solver there as a native coding agent tests its solver.py. Up to "
        f"{per_round} probes per round; a probe uses no attempt and no validation submission. A probe sent after "
        "the round's probes are used up is rejected and uses an attempt.")


ATTRIBUTION_SENTENCE = (
    " Harness v3.5: training diagnostics also give parameter_relative_errors, the relative error of each identified "
    "coefficient against the true one. The round message carries identification_attribution: the active solver re-run "
    "on the training cases with the TRUE class and coefficients in place of its own identification (validation cases "
    "are never re-run), case by case. A case that fails with its own identification but passes with the true "
    "coefficients fails because of the identification; a case that fails either way fails in the solver part.")
ORACLE_ROUTER = '''"""Harness v3.5 error attribution: the TRUE class and coefficients of each training case replace the
identification; the active solver's class parts are unchanged."""

ORACLE = {labels}


def solve(problem):
    model = ORACLE[problem.case_id]
    solver = SOLVERS.get(model["family"])
    if solver is None:
        raise NotImplementedError("No part solves this class yet")
    return {{**solver(problem, model), "model": model}}
'''
# harness v3.6: appended to the active router, it wraps the model's own identify_case, so the model's own solve()
# still identifies and dispatches as it always does; only the class and coefficient values it returns are replaced by
# the true ones (a solver part that reads other keys of its model, or a router with its own dispatch, runs unchanged)
ORACLE_MERGE = '''

# ---- harness v3.6 error attribution: the TRUE class and coefficients of each training case
ORACLE = {labels}
own_identify_case = identify_case


def identify_case(problem):
    truth = ORACLE[problem.case_id]
    try:
        model = dict(own_identify_case(problem))
    except Exception:
        model = {{}}
    if model.get("family") != truth["family"]:
        model = {{"method": model.get("method", "numerical")}}
    parameters = dict(model.get("parameters") or {{}})
    parameters.update(truth["parameters"])
    model.update(family=truth["family"], parameters=parameters)
    return model
'''


class CoefficientFeedback:
    """Harness v3.5: the protocol, with parameter_relative_errors added to the diagnostics of every row whose true
    labels the protocol already releases (training rows); validation rows are unchanged."""
    def __init__(self, protocol):
        self.protocol = protocol

    def __getattr__(self, name):
        return getattr(self.protocol, name)

    def __setattr__(self, name, value):  # attribute writes (e.g. split_names) reach the wrapped protocol
        if name == "protocol":
            object.__setattr__(self, name, value)
        else:
            setattr(self.protocol, name, value)

    def diagnostics(self, results):
        rows = self.protocol.diagnostics(results)
        return [{**row, "parameter_relative_errors": result.get("parameter_relative_errors")} if "true_family" in row
                else row for row, result in zip(rows, results)]


class IncrementalEvaluation:
    """Harness v3.8: the protocol, with self-test, experiment and validation runs that reuse a case's earlier row
    when the parts its solve depends on are unchanged: the router, common and the class part the router reported
    (identified_family), with every part whose top-level names they reference, transitively. A changed program is
    still run on at least one case, and when every case run in a call fails, the call is run in full (a module that
    fails as a whole would fail every case). Frozen evaluations (with a solution directory) are always run in full;
    the evaluator and the cases are unchanged."""
    def __init__(self, protocol):
        object.__setattr__(self, "protocol", protocol)
        object.__setattr__(self, "rows", {})  # task id -> [(dependency signature, row)], newest last
        object.__setattr__(self, "counts", {"reused": 0, "run": 0})

    def __getattr__(self, name):
        return getattr(self.protocol, name)

    def __setattr__(self, name, value):  # attribute writes (e.g. split_names) reach the wrapped protocol
        setattr(self.protocol, name, value)

    @staticmethod
    def signature(program, family):
        from .modular import COMMON, ROUTER, part_dependencies
        parts = part_dependencies(program, [ROUTER, COMMON, family])
        return code_sha256(json.dumps([[name, program.get(name)] for name in sorted(parts)]))

    def evaluate(self, tasks, version, budget, solution_directory=None):
        program = version.program
        if solution_directory is not None or not isinstance(program, dict):
            return self.protocol.evaluate(tasks, version, budget, solution_directory)
        reused = {}
        for task in tasks:
            for signature, row in reversed(self.rows.get(task.task_id, [])):
                if signature == self.signature(program, row["identified_family"]):
                    reused[task.task_id] = row
                    break
        from .modular import assemble
        full = code_sha256(assemble(program))
        run = [task for task in tasks if task.task_id not in reused]
        if not run and tasks and not any(row.get("program_sha256") == full for row in reused.values()):
            run = [tasks[0]]  # a changed program runs at least once
            reused.pop(tasks[0].task_id)
        fresh = self.protocol.evaluate(run, version, budget) if run else []
        if reused and fresh and all(row.get("status") != "ok" for row in fresh):
            rest = [task for task in tasks if task.task_id in reused]
            fresh += self.protocol.evaluate(rest, version, budget)
            reused = {}
        by_id = {row["task_id"]: row for row in fresh}
        for row in fresh:
            if row.get("status") == "ok" and row.get("identified_family"):
                kept = self.rows.setdefault(row["task_id"], [])
                kept.append((self.signature(program, row["identified_family"]), copy.deepcopy(row)))
                del kept[:-8]
        self.counts["reused"] += len(reused)
        self.counts["run"] += len(fresh)
        return [copy.deepcopy(reused[task.task_id]) if task.task_id in reused else by_id[task.task_id]
                for task in tasks]


def oracle_program(program, labelled_rows, merge=False):
    """The program with its router replaced by ORACLE_ROUTER over the labelled (training) diagnostics rows; with merge
    (harness v3.6), ORACLE_MERGE is appended to the router instead, keeping the model's own identification output."""
    from .modular import ROUTER
    labels = json.loads(json.dumps({row["case_id"]: {"family": row["true_family"],
                                                     "parameters": row.get("true_parameters") or {},
                                                     "method": "numerical"} for row in labelled_rows}, default=float))
    if merge and re.search(r"^def identify_case\(", program.get(ROUTER, ""), re.M):
        return {**program, ROUTER: program[ROUTER]+ORACLE_MERGE.format(labels=repr(labels))}
    return {**program, ROUTER: ORACLE_ROUTER.format(labels=repr(labels))}


def accuracy_margins(rows, tolerances):
    """Harness v3.7: the training cases at risk (passing with an error above AT_RISK_FRACTION of the tolerance) and the
    near misses (failing within NEAR_MISS_FACTOR tolerances, class right), worst first, the count of other failing
    cases, and only_margins: some margin to gain and no other failure. The error is the larger of the space-time and
    final-time relative L2; cases without a tolerance are skipped."""
    at_risk, near, other = [], [], 0
    for row in rows:
        key = row.get("case_id") or row.get("task_id")
        tolerance = tolerances.get(key)
        if not tolerance:
            continue
        executed = row.get("status") == "ok" and row.get("relative_l2") is not None
        ratio = max(row["relative_l2"], row.get("final_relative_l2") or 0.0)/tolerance if executed else None
        if row.get("passed"):
            if ratio > AT_RISK_FRACTION:
                at_risk.append({"case_id": key, "error_over_tolerance": round(ratio, 3)})
        elif executed and row.get("family_correct", True) and 1.0 < ratio <= NEAR_MISS_FACTOR:
            near.append({"case_id": key, "error_over_tolerance": round(ratio, 3)})
        else:
            other += 1
    worst = lambda items: sorted(items, key=lambda item: -item["error_over_tolerance"])  # noqa: E731
    return {"at_risk": worst(at_risk), "near_misses": worst(near), "other_failures": other,
            "only_margins": bool(at_risk or near) and not other}


def analysis_sentence(per_round):
    return (
        " Harness v3.4 analysis tool: instead of a solver proposal, a response may be {\"hypothesis\": ..., "
        "\"analysis\": {\"code\", \"cases\", \"question\"}, \"next_improvement_policy\": null, \"memory_update\": \"\"} "
        "without program_updates. code is Python under the same import and safety rules as solver programs and "
        "defines analyze(cases); the harness runs it in the sandbox (one core, "
        f"{ANALYSIS_SECONDS} s, {ANALYSIS_MEMORY_MB} MB) on the listed case ids (training or validation) and returns "
        f"its JSON-serializable return value (numpy arrays become lists; at most {ANALYSIS_RESULT_CHARS:,} "
        "characters). Each case is a dict: case_id, split (training or validation), view (the public problem record), "
        "data (the noisy samples as numpy arrays: u and its coordinates x, y, t or points, those the case has) and "
        "inputs (gridded input arrays, when the case has them). The black-box forcing, initial and boundary functions "
        "are not available, and nothing is compared with a reference. Use it to study the data (for example, fit "
        "candidate models to it), or to test numerical code on problems you construct yourself, such as manufactured "
        f"solutions. Up to {per_round} analyses per round; an analysis uses no attempt and no validation submission. "
        "An analysis sent after the round's analyses are used up is rejected and uses an attempt.")


TEST_POLICY_FUNCTION_DOC = {
    "choose_test_policy(state)": "-> {'self_test_cases': [training case ids that must also pass the self-test], "
                                 "'max_relative_l2': per-case limit on self-tested cases (1e-4 to 1.0), "
                                 "'require_train_gain': bool (a candidate must lower the self-tested training macro "
                                 "relative L2 by more than 0.5% before it may use a validation submission), "
                                 "'experiments': int (0 to test_policy_limits['max_experiments']), 'note': str}; "
                                 "optional (default: no extra cases, limit 1.0, no gain required, 0 experiments)"}
TEST_POLICY_STATE_DOC = {
    "test_policy_limits": "supervisor limits on choose_test_policy",
    "last_test_policy": "this round's test policy (None before choose_test_policy runs)",
    "operational.test_policy_blocks": "candidates that passed the mandatory self-test but not the test policy"}
CONTROLLER_FUNCTIONS_DOC = {
    "choose_focus(state)": "-> {'focus': None|'identification'|'coefficients'|'accuracy'|'runtime'|'robustness', "
                           "'note': str}; shown to the model in the round message",
    "build_context(state)": "-> list of {'role': 'user'|'assistant', 'content': str}: the earlier messages the model "
                            "sees (system and task messages are added before, the current round's after)",
    "choose_extra_tests(state)": "-> up to 8 training case ids, self-tested in addition to the mandatory cases "
                                 "(reported, not gating)",
    "plan_repair(state)": "-> {'note': str}: guidance added to the feedback after a failed self-test "
                          "(state['self_test'] holds the broken cases and diagnostics)",
    "propose_update(state)": "-> {'target': 'solver'|'harness', 'note': str}; harness counts only when "
                             "state['harness_offer'] is true"}
CONTROLLER_STATE_DOC = {
    "iteration": "round number",
    "history": "earlier messages, oldest first, compacted as the model sees them: each is {'role', 'content'}, where "
               "content is a JSON string (round contexts, proposals, decisions) or plain text (rejection messages)",
    "history_rounds": "the run's context window in rounds, counting the current one (None: every round)",
    "round_starts": "index in history where each earlier round starts",
    "evolution_diagnostics": "this round's training diagnostics (true class and coefficients included)",
    "validation_diagnostics": "the active solver's validation diagnostics (errors only)",
    "active_parts": "part name -> characters", "memory": "lessons", "policy": "active improvement policy",
    "operational": "seconds_testing, seconds_validating, self_test_failures_in_a_row, invalid_proposals, "
                   "model_failures, validation_rejections, rejected_in_a_row, context_characters_last_request, "
                   "controller_fallbacks, harness_proposals, harness_promotions",
    "recent_events": "last 20 rounds: target, changed parts, acceptance, reasons, focus",
    "training_case_ids": "ids for choose_extra_tests", "classes": "library classes",
    "harness_offer": "in choose_focus and propose_update: whether the supervisor allows a harness proposal this "
                     "round (propose_update's 'harness' then makes it a harness round); False elsewhere",
    "budget": "model calls, seconds and validation submissions left"}


def trial_score(rows):
    """Endpoint of a harness-trial branch: validation passes and the capped macro relative L2 (class means of
    per-case errors capped at TRIAL_FAILURE_ERROR, failures counted at the cap)."""
    by_class = {}
    for row in rows:
        error = row.get("relative_l2")
        ok = (row["status"] == "ok" and row.get("constraints_pass", False) and row.get("resources_pass", False)
              and isinstance(error, (int, float)) and math.isfinite(error))
        by_class.setdefault(row["family"], []).append(min(error, TRIAL_FAILURE_ERROR) if ok else TRIAL_FAILURE_ERROR)
    means = {name: sum(v)/len(v) for name, v in by_class.items()}
    return {"passes": sum(bool(r["passed"]) for r in rows), "cases": len(rows),
            "capped_macro_relative_l2": sum(means.values())/len(means), "class_means": means}


def compare_trial(incumbent, proposed, minimum_gain=0.005, regression_tolerance=0.05):
    """Predefined promotion rule: more passes, or equal passes and a capped macro relative L2 lower by more than
    minimum_gain; either way no class mean above the incumbent's by more than regression_tolerance. Otherwise the
    incumbent stays (an inconclusive trial keeps it)."""
    regressions = [name for name, value in proposed["class_means"].items()
                   if value > max(incumbent["class_means"].get(name, value)*(1+regression_tolerance), 1e-12)]
    better = (proposed["passes"] > incumbent["passes"] or
              (proposed["passes"] == incumbent["passes"] and proposed["capped_macro_relative_l2"]
               < incumbent["capped_macro_relative_l2"]*(1-minimum_gain)))
    return {"promote": better and not regressions, "more_passes": proposed["passes"]-incumbent["passes"],
            "relative_gain": 1-proposed["capped_macro_relative_l2"]/max(incumbent["capped_macro_relative_l2"], 1e-30),
            "class_regressions": regressions}
MAX_CONTINUATIONS = 8  # harness v2.1: follow-up responses per multi-response candidate


def one_shot_transcript(starting, evolution, development, protocol, evolution_feedback, validation_feedback,
                        parts_per_response=0):
    """The single run's messages: what RSI sees in its first round. Returns (transcript, schema, classes)."""
    families = list(starting.program)
    classes = protocol.classes() if getattr(protocol, "modular", False) else None
    schema = proposal_schema(families, classes, more_parts=bool(parts_per_response))
    transcript = [("system", one_shot_system_prompt(classes is not None, parts_per_response)),
                  ("user", {"public_problems": protocol.problem_records(evolution+development),
                            "solver_contract": protocol.contract(families), "proposal_schema": schema}),
                  ("user", {"iteration": 1, "active_agent": starting.summary(),
                            "active_improvement_policy": starting.improvement_workflow,
                            "active_program": starting.program,
                            "evolution_diagnostics": protocol.diagnostics(evolution_feedback),
                            "validation_diagnostics": protocol.diagnostics(validation_feedback),
                            "single_run": True, "attempts_this_round": 1})]
    return transcript, schema, classes


def repair_one_shot(strict_directory, directory, starting, evolution, development, backend, protocol=None,
                    model_timeout=900, max_requests=3):
    """Single run with one rule repair. When the single run's one answer was rejected before execution (static
    policy, schema, program length) or cut off at the output cap, send that one rejection message back and accept
    one corrected answer. No solver has run, so this carries no information about results; it only lets the
    model meet the code rules that RSI and the native agents can meet by retrying. The strict single run in
    strict_directory is left unchanged. Writes the same files as request_one_shot."""
    protocol = protocol or CodeProtocol()
    strict_directory, directory = project_path(strict_directory), project_path(directory)
    strict = json.loads((strict_directory/"one_shot.json").read_text())
    if strict["status"] == "ok":
        raise ValueError("the strict single run's answer was valid; nothing to repair")
    directory.mkdir(parents=True, exist_ok=False)
    evolution_feedback = json.loads((strict_directory/"evolution-001.json").read_text())
    validation_feedback = json.loads((strict_directory/"initial_validation.json").read_text())
    for name in ("evolution-001.json", "initial_validation.json"):
        (directory/name).write_text((strict_directory/name).read_text())
    write_json(directory/"initial_agent.json", starting.snapshot())
    write_program(directory/"programs/initial", starting.program)
    transcript, schema, classes = one_shot_transcript(starting, evolution, development, protocol,
                                                      evolution_feedback, validation_feedback)
    first = strict_directory/"proposal-001-1.json"
    if strict["status"] == "invalid_proposal" and first.exists():
        transcript.append(("assistant", json.loads(first.read_text())["proposal"]))
        notice = (f"Your answer was rejected before execution: {strict['message']}. No solver has been run. "
                  "This is your one repair: return a corrected complete answer that meets the rules.")
    else:
        notice = (f"Your answer was cut off at the {strict.get('max_output_tokens')}-token output limit before it was "
                  "complete, so nothing could be used. No solver has been run. This is your one repair: return a "
                  f"complete answer that fits, with less reasoning, keeping every program well under "
                  f"{MAX_CODE_CHARS:,} characters.")
    transcript.append(("user", notice))
    messages = build_messages(transcript)
    record = {"one_shot": True, "repair": True, "repair_of": {"status": strict["status"], "message": strict["message"]},
              "repair_notice": notice, "requests": [], "status": None, "message": None,
              "max_output_tokens": backend.config.max_output_tokens, "model_timeout_seconds": model_timeout,
              "prompt_version": strict.get("prompt_version", ONE_SHOT_PROMPT_VERSION)}
    version = copy.deepcopy(starting)
    for request in range(1, max_requests+1):
        call = directory/("model-call-001-2" if request == 1 else f"model-call-001-2-resend{request}")
        try:
            result = backend.complete(messages, schema, call, timeout=model_timeout)
        except ModelCallError as error:
            record["requests"].append({"directory": call.name, "error": str(error), "usage": error.usage,
                                       "wall_seconds": error.wall_seconds})
            if any(code in str(error) for code in RETRYABLE_FAILURES) and request < max_requests:
                continue
            record.update(status="model_failure", message=str(error))
            break
        record["requests"].append({"directory": call.name, "usage": result["usage"],
                                   "wall_seconds": result["wall_seconds"], "resolved_model": result["resolved_model"]})
        proposal = result["proposal"]
        write_json(directory/"proposal-001-2.json", {"proposal": proposal})
        try:
            version, changed = apply_proposal(starting, proposal, False, classes)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            record.update(status="invalid_proposal", message=str(error)[:1000])
            break
        write_json(directory/"proposal-001-2.json", {"proposal": proposal, "changed_families": changed,
                                                     **version.snapshot()})
        record.update(status="ok", changed_families=changed)
        break
    write_json(directory/"one_shot.json", record)
    append_event(directory/"events.jsonl", {"iteration": 1, "attempt": 2, "event": "one_shot_repair", **record})
    write_json(directory/"frozen_agent.json", version.snapshot())
    write_program(directory/"programs/frozen", version.program)
    return version


def request_one_shot(directory, starting, evolution, development, backend, protocol=None,
                     evolution_feedback=None, validation_feedback=None, budget=None, model_timeout=900,
                     max_input_chars=500000, max_requests=3, parts_per_response=0):
    """The single-run baseline's request: one model call carrying what RSI sees in its first round (task, contract,
    starting programs and their diagnostics), with no feedback, revision, self-test, or gate. Provider failures
    (transport, HTTP 429/5xx) are re-sent up to max_requests; any answer the model gives is final. Writes
    one_shot.json and programs/frozen (the returned programs, or the starting ones when the answer is invalid).
    Starting-program feedback may be passed in (it is deterministic); otherwise it is computed with budget.
    parts_per_response > 0 (single-v2): the program may span several responses, see request_one_shot_parts."""
    protocol = protocol or CodeProtocol()
    directory = project_path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    if evolution_feedback is None:
        budget.phase = "initial_evolution"
        evolution_feedback = protocol.evaluate(evolution, starting, budget)
    if validation_feedback is None:
        budget.phase = "initial_validation"
        validation_feedback = protocol.evaluate(development, starting, budget)
    write_json(directory/"evolution-001.json", evolution_feedback)
    write_json(directory/"initial_validation.json", validation_feedback)
    write_json(directory/"initial_agent.json", starting.snapshot())
    write_program(directory/"programs/initial", starting.program)
    transcript, schema, classes = one_shot_transcript(starting, evolution, development, protocol,
                                                      evolution_feedback, validation_feedback, parts_per_response)
    messages = build_messages(transcript)
    record = {"one_shot": True, "requests": [], "status": None, "message": None,
              "max_output_tokens": backend.config.max_output_tokens, "model_timeout_seconds": model_timeout,
              "prompt_version": ONE_SHOT_MULTI_PROMPT_VERSION if parts_per_response else ONE_SHOT_PROMPT_VERSION,
              **({"parts_per_response": parts_per_response} if parts_per_response else {})}
    version = copy.deepcopy(starting)
    if sum(len(message["content"]) for message in messages) > max_input_chars:
        record.update(status="input_character_budget_exhausted")
    if parts_per_response and record["status"] is None:
        version = request_one_shot_parts(directory, starting, transcript, schema, classes, backend, record,
                                         model_timeout, max_input_chars, max_requests, parts_per_response)
    for request in range(1, max_requests+1):
        if record["status"] is not None:
            break
        call = directory/("model-call-001-1" if request == 1 else f"model-call-001-1-resend{request}")
        try:
            result = backend.complete(messages, schema, call, timeout=model_timeout)
        except ModelCallError as error:
            record["requests"].append({"directory": call.name, "error": str(error), "usage": error.usage,
                                       "wall_seconds": error.wall_seconds})
            if any(code in str(error) for code in RETRYABLE_FAILURES) and request < max_requests:
                continue
            record.update(status="model_failure", message=str(error))
            break
        record["requests"].append({"directory": call.name, "usage": result["usage"],
                                   "wall_seconds": result["wall_seconds"], "resolved_model": result["resolved_model"]})
        proposal = result["proposal"]
        write_json(directory/"proposal-001-1.json", {"proposal": proposal})
        try:
            version, changed = apply_proposal(starting, proposal, False, classes)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            record.update(status="invalid_proposal", message=str(error)[:1000])
            break
        write_json(directory/"proposal-001-1.json", {"proposal": proposal, "changed_families": changed,
                                                     **version.snapshot()})
        record.update(status="ok", changed_families=changed)
    write_json(directory/"one_shot.json", record)
    append_event(directory/"events.jsonl", {"iteration": 1, "attempt": 1, "event": "one_shot", **record})
    write_json(directory/"frozen_agent.json", version.snapshot())
    write_program(directory/"programs/frozen", version.program)
    return version


DRAFT_MAX_REQUESTS, DRAFT_REPAIRS, DRAFT_COVERAGE_ASKS = 10, 3, 2  # harness v3.10 draft limits


def class_covered(program, name):
    """harness v3.10: the program has a part for the class, or some part names it as a string (a SOLVERS entry)."""
    return name in program or any(re.search(rf"""['"]{re.escape(name)}['"]""", code) for code in program.values())


def request_draft(directory, starting, evolution, development, backend, protocol, budget, model_timeout,
                  max_input_chars, parts_per_response):
    """harness v3.10: the RSI arm's draft. The first request is the single run's (one_shot_transcript); the follow-ups
    are format and completeness notes only, never a test result: an answer rejected before execution (code rules,
    schema) is returned with its message (up to DRAFT_REPAIRS times), a cut-off answer is discarded with a note to send
    fewer parts, "more_parts" continues the program, and while a library class has no code the model is asked for it
    (up to DRAFT_COVERAGE_ASKS times). At most DRAFT_MAX_REQUESTS requests, all charged to the arm. Writes
    directory/one_shot.json and the draft program; returns (version, record), version the starting one unless
    record["status"] == "ok"."""
    directory = project_path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    budget.phase = "draft"
    evolution_feedback = protocol.evaluate(evolution, starting, budget)
    validation_feedback = protocol.evaluate(development, starting, budget)
    transcript, schema, classes = one_shot_transcript(starting, evolution, development, protocol, evolution_feedback,
                                                      validation_feedback, parts_per_response)
    record = {"draft": True, "requests": [], "status": None, "message": None, "repairs": 0, "coverage_asks": 0,
              "max_output_tokens": backend.config.max_output_tokens,
              "prompt_version": ONE_SHOT_MULTI_PROMPT_VERSION if parts_per_response else ONE_SHOT_PROMPT_VERSION}
    version, resends = copy.deepcopy(starting), 0
    while len(record["requests"]) < DRAFT_MAX_REQUESTS:
        messages = build_messages(transcript)
        if sum(len(message["content"]) for message in messages) > max_input_chars:
            record.update(status="input_character_budget_exhausted")
            break
        call = directory/f"model-call-000-{len(record['requests'])+1}"
        try:
            result = backend.complete(messages, schema, call, timeout=model_timeout)
        except ModelCallError as error:
            record["requests"].append({"directory": call.name, "error": str(error), "usage": error.usage,
                                       "wall_seconds": error.wall_seconds})
            if "incomplete_response" in str(error):
                transcript.append(("user", "Response rejected: it was cut off at the output limit "
                                   f"({backend.config.max_output_tokens} tokens) and discarded; the parts sent before it "
                                   f"are kept. Send at most {parts_per_response or 3} parts per response, and add "
                                   "\"more_parts\": true to send the rest in following responses."))
                continue
            if any(code in str(error) for code in RETRYABLE_FAILURES) and resends < 2:
                resends += 1
                continue
            record.update(status="model_failure", message=str(error))
            break
        record["requests"].append({"directory": call.name, "usage": result["usage"],
                                   "wall_seconds": result["wall_seconds"], "resolved_model": result["resolved_model"]})
        proposal = result["proposal"]
        write_json(directory/f"proposal-000-r{len(record['requests'])}.json", {"proposal": proposal})
        more = isinstance(proposal, dict) and proposal.get("more_parts") is True
        applied = {key: value for key, value in proposal.items() if key != "more_parts"} \
            if isinstance(proposal, dict) else proposal
        transcript.append(("assistant", proposal))
        try:
            version, _ = apply_proposal(version, applied, False, classes)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            record["message"] = str(error)[:1000]
            if record["repairs"] >= DRAFT_REPAIRS:
                record.update(status="invalid_proposal")
                break
            record["repairs"] += 1
            transcript.append(("user", f"Rejected before execution: {str(error)[:1000]}. Nothing has been run and the "
                               "rejected parts were not kept. Send corrected parts that meet the rules (program_updates "
                               "on top of the parts already kept)."))
            continue
        missing = [name for name in classes if not class_covered(version.program, name)]
        if more or (missing and record["coverage_asks"] < DRAFT_COVERAGE_ASKS):
            if not more:
                record["coverage_asks"] += 1
            transcript.append(("user", {"parts_received": sorted(version.program), "program_so_far": version.program,
                                        **({"classes_without_code": missing} if missing and not more else {}),
                                        "instruction": (
                "Kept. Send the next parts of this program as program_updates (they apply on top of the parts already "
                "sent, shown in program_so_far); omit more_parts or set it to false in the last response. Nothing has "
                "been run." if more else
                "Kept. The program has no code for these classes of the library (classes_without_code), and the "
                "hidden test may contain them. Send their parts, and identify changes if it must route them, as "
                "program_updates on top of program_so_far. Nothing has been run.")}))
            continue
        record.update(status="ok", message=None, classes_without_code=missing)
        break
    if record["status"] is None:
        record.update(status="incomplete_program", message=f"no final answer after {len(record['requests'])} requests")
    if record["status"] != "ok":
        version = copy.deepcopy(starting)
    record["changed_families"] = sorted(f for f in version.program if version.program[f] != starting.program.get(f))
    write_json(directory/"one_shot.json", record)
    write_json(directory/"draft_agent.json", version.snapshot())
    write_program(directory/"programs/draft", version.program)
    return version, record


def request_one_shot_parts(directory, starting, transcript, schema, classes, backend, record, model_timeout,
                           max_input_chars, max_requests, parts_per_response):
    """single-v2: collect one program over up to 1+MAX_CONTINUATIONS responses. Between responses the model gets
    only an acknowledgement; a response cut off at the output limit is discarded with a note to send fewer parts
    (format only, never execution feedback). Provider failures are re-sent as in the one-request run. Fills record
    (status ok | model_failure | invalid_proposal | incomplete_program) and returns the program version."""
    version, changed, responses, cutoffs, resends = copy.deepcopy(starting), set(), 0, 0, 0
    while True:
        messages = build_messages(transcript)
        if sum(len(message["content"]) for message in messages) > max_input_chars:
            record.update(status="input_character_budget_exhausted")
            break
        call = directory/f"model-call-001-{len(record['requests'])+1}"
        try:
            result = backend.complete(messages, schema, call, timeout=model_timeout)
        except ModelCallError as error:
            record["requests"].append({"directory": call.name, "error": str(error), "usage": error.usage,
                                       "wall_seconds": error.wall_seconds})
            if "incomplete_response" in str(error) and cutoffs < 3:
                cutoffs += 1  # format note only: the cut-off answer is discarded
                transcript.append(("user", "Response rejected: it was cut off at the output limit "
                                   f"({backend.config.max_output_tokens} tokens) and discarded; the parts sent before it "
                                   f"are kept. Send at most {parts_per_response} parts per response, and add "
                                   "\"more_parts\": true to send the rest in following responses."))
                continue
            if any(code in str(error) for code in RETRYABLE_FAILURES) and resends < max_requests-1:
                resends += 1
                continue
            record.update(status="model_failure", message=str(error))
            break
        record["requests"].append({"directory": call.name, "usage": result["usage"],
                                   "wall_seconds": result["wall_seconds"], "resolved_model": result["resolved_model"]})
        responses += 1
        proposal = result["proposal"]
        more = isinstance(proposal, dict) and proposal.get("more_parts") is True
        applied = {key: value for key, value in proposal.items() if key != "more_parts"} \
            if isinstance(proposal, dict) else proposal
        write_json(directory/f"proposal-001-r{responses}.json", {"proposal": proposal})
        try:
            version, new = apply_proposal(version, applied, False, classes)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            record.update(status="invalid_proposal", message=str(error)[:1000])
            break
        changed |= set(new)
        if not more:
            record.update(status="ok")
            break
        if responses > MAX_CONTINUATIONS:
            record.update(status="incomplete_program", message=f"more_parts after {responses} responses")
            break
        transcript.append(("assistant", proposal))
        # earlier responses are compacted in the transcript (code shown as hashes), so the parts sent so far are
        # shown in full: the model's own text, never a test result
        transcript.append(("user", {"parts_received": sorted(changed),
                                    "program_so_far": {name: version.program[name] for name in sorted(changed)},
                                    "instruction": (
            "Kept. Send the next parts of this program as program_updates (they apply on top of the parts already "
            "sent, shown in program_so_far); omit more_parts or set it to false in the last response. Nothing has "
            "been run.")}))
    record.update(responses=responses, changed_families=sorted(changed))
    if record["status"] == "ok":
        write_json(directory/"proposal-001-1.json", {"proposal": "see proposal-001-r*.json",
                                                     "changed_families": sorted(changed), **version.snapshot()})
    else:
        version = copy.deepcopy(starting)  # an unfinished or invalid program is not frozen
    return version


def finish_one_shot(directory, starting, evolution, development, budget, protocol=None, max_output_tokens=None):
    """Score the frozen single-run programs on all public cases and write report.json."""
    from .costs import load_prices, response_cost
    protocol = protocol or CodeProtocol()
    directory = project_path(directory)
    record = json.loads((directory/"one_shot.json").read_text())
    version = copy.deepcopy(starting)
    version.program = {path.stem: path.read_text() for path in sorted((directory/"programs/frozen").glob("*.py"))}
    budget.ledger_path = directory/"solve_calls.jsonl"
    budget.phase = "frozen_public_evaluation"
    frozen = protocol.evaluate(evolution+development, version, budget, solution_directory=directory/"solutions")
    write_json(directory/"frozen_results.json", frozen)
    prices = load_prices()
    costs = [response_cost(directory/r["directory"]/"response.json", starting.model, prices) for r in record["requests"]]
    resolved = sorted({r["resolved_model"] for r in record["requests"] if r.get("resolved_model")})
    report = {"model": starting.model, "resolved_models": resolved, "one_shot": True,
              "one_shot_status": record["status"], "one_shot_message": record["message"],
              "recursive_policy_updates_enabled": False, "accepted_candidates": int(record["status"] == "ok"),
              "accepted_generation_updates": 0, "requested_rounds": 1, "completed_rounds": 1, "attempts_per_round": 1,
              "initial_validation": metric_summary(json.loads((directory/"initial_validation.json").read_text())),
              "selected_validation": metric_summary([row for row in frozen if row["split"] == "development"]),
              "frozen_public": metric_summary(frozen),
              "frozen_by_split": {split: metric_summary([row for row in frozen if row["split"] == split])
                                  for split in ("evolution", "development")},
              "frozen_version_id": version.version_id, "frozen_program": program_digest(version.program),
              "changed_from_start": sorted(f for f in version.program if version.program[f] != starting.program.get(f)),
              "budget": {**budget.report(), "max_model_calls": 1, "model_calls": len(record["requests"]),
                         "model_requests_resent": max(0, len(record["requests"])-1),
                         "max_output_tokens_per_request": max_output_tokens,
                         "model_cost_usd": sum(costs) if all(c is not None for c in costs) else None,
                         "model_wall_seconds": sum(r["wall_seconds"] for r in record["requests"]),
                         "model_usage": [r["usage"] for r in record["requests"]]},
              "complete_frozen_evaluation": all(row["status"] == "ok" for row in frozen)}
    write_json(directory/"report.json", report)
    return report, version, frozen


def run_one_shot(directory, starting, evolution, development, budget, backend, protocol=None, model_timeout=900,
                 max_input_chars=500000, **_):
    """Single run: one request, then the frozen programs are scored (see request_one_shot)."""
    request_one_shot(directory, starting, evolution, development, backend, protocol, budget=budget,
                     model_timeout=model_timeout, max_input_chars=max_input_chars)
    return finish_one_shot(directory, starting, evolution, development, budget, protocol,
                           backend.config.max_output_tokens)


def write_tables(directory, arms):
    rows, families, summary = [], [], []
    for arm, (report, version, results) in arms.items():
        for result in results:
            rows.append({"arm": arm, "task_id": result["task_id"], "family": result["family"],
                         "split": result["split"], "status": result["status"],
                         **{key: result.get(key) for key in METRICS}, "passed": result["passed"],
                         "wall_seconds": result.get("wall_seconds"), "cpu_seconds": result.get("cpu_seconds"),
                         "peak_memory_mb": result.get("peak_memory_mb"), "returned_nx": result.get("nx"),
                         "returned_ny": result.get("ny"), "returned_nt": result.get("nt"),
                         "program_sha256": result.get("program_sha256"),
                         **({"case_id": result["case_id"]} if "case_id" in result else {}),
                         **({"family_correct": result.get("family_correct")} if "family_correct" in result else {})})
        for split, split_report in report["frozen_by_split"].items():
            for family, value in split_report["families"].items():
                families.append({"arm": arm, "split": split, "family": family, "cases": value["count"],
                                 "pass_rate": value["pass_rate"],
                                 **{"mean_"+key: value["mean_"+key] for key in METRICS}})
        value = report["frozen_public"]
        summary.append({"arm": arm, "cases": value["count"], "pass_rate": value["pass_rate"],
                        **{"mean_"+key: value["mean_"+key] for key in METRICS},
                        "accepted_candidates": report["accepted_candidates"],
                        "completed_rounds": report["completed_rounds"],
                        "solver_calls": report["budget"]["solver_calls"], "model_calls": report["budget"]["model_calls"],
                        "cpu_seconds": report["budget"]["total_cpu_seconds"],
                        "wall_seconds": report["budget"]["elapsed_wall_seconds"]})
    for filename, records in (("per_case_l2.csv", rows), ("per_family_l2.csv", families), ("comparison.csv", summary)):
        with project_path(directory/filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return summary


def _format(value):
    return "n/a" if value is None else f"{value:.6g}"


def write_summary(output, metadata):
    lines = [f"Code-writing single-run and RSI agents on the 48 public manufactured problems ({metadata['start']} start).",
             f"Model: {metadata['model_config']['model']}. Evaluator: {metadata['evaluator_version']}. "
             f"Sandbox: {metadata['sandbox']['sandbox_version']}.", "",
             "| Arm | Passes | Absolute L2 | Relative L2 | Final absolute L2 | Final relative L2 | Accepted / rounds | Solver calls | Model calls |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    reference = metadata["starting_reference"]
    lines.append(f"| starting programs ({metadata['start']}) | "
                 f"{round(reference['pass_rate']*reference['count'])}/{reference['count']} | "
                 + " | ".join(_format(reference["mean_"+key]) for key in METRICS) + " | — | — | — |")
    for name, report in metadata["arms"].items():
        value = report["frozen_public"]
        lines.append(f"| {name} | {round(value['pass_rate']*value['count'])}/{value['count']} | "
                     + " | ".join(_format(value["mean_"+key]) for key in METRICS)
                     + (" | one request | " if report.get("one_shot") else
                        f" | {report['accepted_candidates']}/{report['requested_rounds']} | ")
                     + f"{report['budget']['solver_calls']} | {report['budget']['model_calls']} |")
    lines += ["", "Means are arithmetic over all 48 public cases. Validation results were queried repeatedly during "
              "selection; these are development measurements, not sealed-test evidence."]
    if "continuation" in metadata:
        lines += ["", "| Continuation branch | Initial validation macro rel. L2 | Selected | Future gain | Accepted |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for name, report in metadata["continuation"].items():
            before = report["initial_validation"]["macro_relative_l2"]
            after = report["selected_validation"]["macro_relative_l2"]
            lines.append(f"| {name} | {_format(before)} | {_format(after)} | {_format(before-after)} | "
                         f"{report['accepted_candidates']}/{report['requested_rounds']} |")
        lines += ["", f"Evolved-minus-initial workflow advantage: {_format(metadata['continuation_policy_advantage'])}."]
    project_path(output/"summary.md").write_text("\n".join(lines)+"\n")


def load_public_tasks(root, package, families):
    """Public evolution/development tasks for the requested families, in family order."""
    tasks = {"evolution": [], "development": []}
    if any(family in FAMILIES for family in families):
        published = public_tasks(root, package)
        for split in tasks:
            tasks[split] += [task for task in published[split] if task.family in families]
    if any(family in WAVE_FAMILIES for family in families):
        for split in tasks:
            tasks[split] += [task for task in load_wave_tasks(root, split) if task.family in families]
    if any(family in GROUP_FAMILIES for family in families):
        for split in tasks:
            tasks[split] += [task for task in load_group_tasks(root, split) if task.family in families]
    for split, items in tasks.items():
        items.sort(key=lambda task: (families.index(task.family), task.task_id))
        if {task.family for task in items} != set(families):
            raise ValueError(f"Missing public {split} tasks for some requested families")
    return tasks


def cpu_model():
    with open("/proc/cpuinfo") as stream:
        for line in stream:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def _arm_worker(core, backend_factory, model_config, limits, kwargs, base_url=None):
    """Run one arm in its own process, pinned to one CPU core (sandboxed solves inherit the pinning).
    The budget is created here so its CPU meter starts from this process's own counters. base_url replaces the
    model endpoint for this arm (RSI-PDE Bench: each arm calls the model through its own metering proxy)."""
    if core is not None:
        os.sched_setaffinity(0, {core})
    if base_url is not None:
        model_config = dataclasses.replace(model_config, base_url=base_url)
    max_calls, wall_seconds, cpu_seconds = limits
    arm = run_one_shot if kwargs.pop("one_shot", False) else run_arm
    return arm(backend=backend_factory(model_config),
               budget=Budget(max_calls, wall_seconds, max_cpu_seconds=cpu_seconds), **kwargs)


def run_comparison(root, package, output, model_config, rounds=6, max_calls=None, wall_seconds=5400,
                   cpu_seconds=3600, max_model_calls=None, probe_rounds=1, backend_factory=ModelBackend,
                   max_input_chars=500000, model_timeout=900, start="classical", attempts_per_round=3,
                   families=FAMILIES, protocol=None, time_budget_seconds=None, concurrent_arms=False, cores=None,
                   history_rounds=None, max_rounds=200, max_validation_submissions=None, spend_cap_usd=None,
                   best_of=1, gate="standard", experiments_per_round=0, arm_base_urls=None, parts_per_response=0,
                   harness_trials=None, test_policy=False, no_harness_trials=False, train_gate=False,
                   noop_guard=False, experiments_floor=0, margin_hint=False, analyses_per_round=0,
                   attribution=False, margin_focus=False, probes_per_round=0, robustness_guard=False,
                   incremental_eval=False, analysis_first=False, draft_first=False, coverage_guard=False,
                   selftest_reuse=False):
    """Single run (one model request, frozen as returned) vs RSI. With time_budget_seconds, each arm improves until a shared wall-clock deadline
    (rounds are capped only by max_rounds); wall_seconds/cpu_seconds stay hard ceilings that must also cover
    the frozen evaluation. concurrent_arms runs both arms at once, each pinned to its own core from cores.
    Harness v3.2 (RSI arm): no_harness_trials keeps the default controller (and test policy) but never offers a
    harness proposal, and train_gate turns on run_arm's training gate. Harness v3.3 (RSI arm): noop_guard,
    experiments_floor and margin_hint as in run_arm; harness v3.4 adds analyses_per_round, harness v3.5 attribution,
    harness v3.7 margin_focus, harness v3.8 probes_per_round, robustness_guard and incremental_eval, harness v3.9
    analysis_first."""
    root, output = project_path(root), project_path(output)
    if time_budget_seconds is not None:
        if time_budget_seconds <= 0 or probe_rounds:
            raise ValueError("A time budget must be positive and is run without continuation probes")
        if wall_seconds < time_budget_seconds+1800 or cpu_seconds < time_budget_seconds+1800:
            raise ValueError("Hard wall/CPU ceilings must exceed the time budget by at least 30 minutes")
        rounds = max_rounds
    if concurrent_arms:
        cores = list(cores or sorted(os.sched_getaffinity(0))[:2])
        if len(cores) != 2 or len(set(cores)) != 2 or not set(cores) <= os.sched_getaffinity(0):
            raise ValueError("Concurrent arms need two distinct allowed CPU cores")
    package = project_path(package) if package is not None else None  # only the published 1D set needs it
    if rounds < 1 or probe_rounds < 0:
        raise ValueError("At least one main round and nonnegative continuation rounds are required")
    if start not in STARTS:
        raise ValueError(f"start must be one of {STARTS}")
    if attempts_per_round < 1:
        raise ValueError("At least one attempt per round is required")
    options = rsi_options(best_of, gate, experiments_per_round, parts_per_response)  # RSI arm only; the single run stays one request
    v3_kwargs = {}
    if harness_trials is not None:  # harness v3 (RSI arm): the editable controller and paired harness trials
        from .controller import DEFAULT_CONTROLLER
        from .harness_trials import TRIAL_RULE_VERSION
        settings = dict(harness_trials)
        if time_budget_seconds is not None:  # both trial branches together take about 20% of the time budget
            settings.setdefault("trial_seconds", 0.1*time_budget_seconds)
        v3_kwargs = {"controller": DEFAULT_CONTROLLER, "harness_trials": None if no_harness_trials else settings}
        if test_policy:  # harness v3.1: the controller also sets each round's test policy
            from .controller import DEFAULT_CONTROLLER_V31
            v3_kwargs.update(controller=DEFAULT_CONTROLLER_V31, test_policy=True)
    elif test_policy or no_harness_trials:
        raise ValueError("test_policy and no_harness_trials need harness v3 (harness_trials)")
    if (noop_guard and not train_gate) or (experiments_floor and not test_policy):
        raise ValueError("noop_guard needs train_gate, and experiments_floor needs test_policy")
    v33_kwargs = {key: value for key, value in (("noop_guard", noop_guard), ("experiments_floor", experiments_floor),
                                                ("margin_hint", margin_hint), ("analyses_per_round", analyses_per_round),
                                                ("attribution", attribution), ("margin_focus", margin_focus),
                                                ("probes_per_round", probes_per_round),
                                                ("robustness_guard", robustness_guard),
                                                ("incremental_eval", incremental_eval),
                                                ("analysis_first", analysis_first), ("draft_first", draft_first),
                                                ("coverage_guard", coverage_guard), ("selftest_reuse", selftest_reuse))
                  if value}
    protocol = protocol or CodeProtocol()
    families = tuple(families)
    if protocol.name == "code" and (not families or len(set(families)) != len(families)
                                    or any(f not in ALL_FAMILIES for f in families)):
        raise ValueError(f"families must be distinct members of {ALL_FAMILIES}")
    tasks = protocol.load_tasks(root, package, families)
    evolution, development = tasks["evolution"], tasks["development"]

    def solver_calls(count):
        per_round = len(evolution)*(1+attempts_per_round*best_of+experiments_per_round)+len(development)
        return len(development)+per_round*count+len(evolution)+len(development)
    required = solver_calls(rounds)
    if max_calls is None:
        max_calls = required
    if max_calls < required:
        raise ValueError(f"Each arm needs {required} calls including frozen evaluation")
    if max_model_calls is None:
        max_model_calls = rounds*(attempts_per_round*best_of+experiments_per_round)
    if max_model_calls < rounds:
        raise ValueError("The model allowance must cover all requested rounds")
    sandbox = sandbox_self_test()
    output.mkdir(parents=True, exist_ok=False)
    starting = CodeVersion(model=model_config.model, program=protocol.starting_program(start, families),
                           improvement_workflow=getattr(protocol, "initial_workflow", INITIAL_WORKFLOW))
    metadata = {"kind": "code_writing_single_vs_rsi", "protocol_version": PROTOCOL_VERSION,
                "task_protocol": protocol.name, "task_protocol_metadata": protocol.metadata(tasks), "created_utc": datetime.now(timezone.utc).isoformat(),
                "model_config": model_config.to_dict(), "evaluator_version": EVALUATOR_VERSION, "sandbox": sandbox,
                "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted((root/"src").rglob("*.py"))},
                "families": list(families),
                "dataset_manifest_sha256": (hashlib.sha256((package/"manifest.json").read_bytes()).hexdigest()
                                            if any(f in FAMILIES for f in families) else None),
                "wave_manifest_sha256": (hashlib.sha256((root/"benchmarks/wave2d/manifest.json").read_bytes()).hexdigest()
                                         if any(f in WAVE_FAMILIES for f in families) else None),
                "group_manifest_sha256": (
                    hashlib.sha256((root/"benchmarks/group_fpde/manifest.json").read_bytes()).hexdigest()
                    if any(f in GROUP_FAMILIES for f in families) else None),
                "task_ids": {split: [t.task_id for t in items] for split, items in tasks.items()},
                "start": start, "starting_program": program_digest(starting.program),
                "configuration": {"rounds": rounds, "max_solver_calls_per_arm": max_calls,
                                  "max_model_calls_per_arm": max_model_calls, "max_wall_seconds_per_arm": wall_seconds,
                                  "max_cpu_seconds_per_arm": cpu_seconds, "cpu_threads": 1, "gpus": 0,
                                  "max_input_characters_per_request": max_input_chars,
                                  "model_timeout_seconds": model_timeout, "probe_rounds": probe_rounds,
                                  "start": start, "attempts_per_round": attempts_per_round,
                                  "self_test_broken_relative_l2": BROKEN_RELATIVE_L2,
                                  "time_budget_seconds_per_arm": time_budget_seconds,
                                  "concurrent_arms": concurrent_arms, "history_rounds": history_rounds,
                                  "max_validation_submissions": max_validation_submissions,
                                  "spend_cap_usd_per_arm": spend_cap_usd, "arm_base_urls": arm_base_urls,
                                  **({"harness_v3": ({**HARNESS_TRIALS, **v3_kwargs["harness_trials"]}
                                                     if v3_kwargs["harness_trials"] is not None else {"trials": False}),
                                      "harness_trial_rule_version": TRIAL_RULE_VERSION,
                                      "test_policy": bool(v3_kwargs.get("test_policy"))} if v3_kwargs else {}),
                                  **({"train_gate": True, "train_gate_waive_rounds": TRAIN_GATE_WAIVE_ROUNDS}
                                     if train_gate else {}),
                                  **({"harness_v3_3": v33_kwargs} if v33_kwargs else {}),
                                  **({"rsi_options": options} if options else {})},
                "hardware": {"node": platform.node(), "cpu_model": cpu_model(), "logical_cpus": os.cpu_count(),
                             "allowed_cores": sorted(os.sched_getaffinity(0)),
                             "arm_cores": dict(zip(("single", "rsi"), cores)) if concurrent_arms else None,
                             "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
                "interpretation": "code-writing agent; public development/selection results, not sealed-test RSI evidence",
                "single_arm": "one_shot", "arms": {}, "sealed_cases_used": False}
    write_json(output/"manifest.json", metadata)
    # Reference only: the starting programs on all public cases, outside every arm budget.
    reference_budget = Budget(len(evolution)+len(development), wall_seconds, max_cpu_seconds=cpu_seconds,
                              ledger_path=None)
    reference_results = protocol.evaluate(evolution+development, starting, reference_budget)
    write_json(output/"starting_reference_results.json", reference_results)
    metadata["starting_reference"] = metric_summary(reference_results)
    arms = {}

    def arm_kwargs(name, deadline):
        return dict(directory=output/name, starting=starting, evolution=evolution, development=development,
                    rounds=rounds, recursive=name == "rsi", max_model_calls=max_model_calls, max_input_chars=max_input_chars, model_timeout=model_timeout,
                    attempts_per_round=attempts_per_round, protocol=protocol, deadline=deadline,
                    history_rounds=history_rounds, max_validation_submissions=max_validation_submissions,
                    spend_cap_usd=spend_cap_usd, one_shot=name == "single",
                    **(options if name == "rsi" else {}),
                    **(v3_kwargs if name == "rsi" else {}),
                    **({"train_gate": True} if train_gate and name == "rsi" else {}),
                    **(v33_kwargs if name == "rsi" else {}))
    if concurrent_arms:
        # One shared deadline: both arms improve in the same wall-clock window on the same node.
        deadline = None if time_budget_seconds is None else time.time()+time_budget_seconds
        metadata["arm_start_utc"] = datetime.now(timezone.utc).isoformat()
        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("fork")) as pool:
            futures = {name: pool.submit(_arm_worker, core, backend_factory, model_config,
                                         (max_calls, wall_seconds, cpu_seconds), arm_kwargs(name, deadline),
                                         (arm_base_urls or {}).get(name))
                       for name, core in zip(("single", "rsi"), cores)}
            arms = {name: future.result() for name, future in futures.items()}
        for name in ("single", "rsi"):
            metadata["arms"][name] = arms[name][0]
        write_json(output/"manifest.json", metadata)
    else:
        for name in ("single", "rsi"):
            deadline = None if time_budget_seconds is None else time.time()+time_budget_seconds
            arms[name] = _arm_worker(None, backend_factory, model_config, (max_calls, wall_seconds, cpu_seconds),
                                     arm_kwargs(name, deadline), (arm_base_urls or {}).get(name))
            metadata["arms"][name] = arms[name][0]
            write_json(output/"manifest.json", metadata)
    metadata["comparison"] = write_tables(output, arms)
    metadata["matched_actual_solver_calls"] = len({a[0]["budget"]["solver_calls"] for a in arms.values()}) == 1
    metadata["matched_actual_model_calls"] = len({a[0]["budget"]["model_calls"] for a in arms.values()}) == 1
    resolved = {m for a in arms.values() for m in a[0]["resolved_models"]}
    metadata["resolved_model_identity_consistent"] = len(resolved) <= 1
    metadata["all_requested_rounds_complete"] = all(a[0]["completed_rounds"] == a[0]["requested_rounds"]
                                                    for a in arms.values())
    metadata["all_within_resource_ceilings"] = all(a[0]["budget"]["within_resource_ceilings"] for a in arms.values())
    if probe_rounds:
        continuations = {}
        source = arms["rsi"][1]
        calls = solver_calls(probe_rounds)
        for name in ("initial_policy", "evolved_policy"):
            start = copy.deepcopy(source)
            if name == "initial_policy":
                start.improvement_workflow = INITIAL_WORKFLOW
            continuations[name] = run_arm(output/"continuation"/name, start, evolution, development,
                                         probe_rounds, False, Budget(calls, wall_seconds, max_cpu_seconds=cpu_seconds),
                                         backend_factory(model_config),
                                         probe_rounds*(attempts_per_round*best_of+experiments_per_round),
                                         max_input_chars, model_timeout, attempts_per_round, protocol, **options)
        metadata["continuation"] = {name: item[0] for name, item in continuations.items()}
        write_tables(output/"continuation", continuations)
        gains = {name: item[0]["initial_validation"]["macro_relative_l2"]-
                      item[0]["selected_validation"]["macro_relative_l2"]
                 for name, item in continuations.items()}
        metadata["continuation_policy_advantage"] = gains["evolved_policy"]-gains["initial_policy"]
        metadata["continuation_distinct_workflows"] = (source.improvement_workflow != INITIAL_WORKFLOW)
        metadata["continuation_matched_actual_calls"] = len({item[0]["budget"]["solver_calls"]
                                                              for item in continuations.values()}) == 1
    write_json(output/"manifest.json", metadata)
    write_summary(output, metadata)
    return metadata

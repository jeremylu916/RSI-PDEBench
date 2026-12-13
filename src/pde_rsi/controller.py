"""Harness v3 (2026-10-24): the editable improvement controller H and its sandboxed execution.

The evolving state of an RSI arm is (P, H, M): the solver program P (router, class parts, common), the controller
H (this module's DEFAULT_CONTROLLER, rewritten by accepted harness proposals) and the policy and memory M. H is
untrusted Python source with five functions; the fixed supervisor (code_agents.run_arm) calls them, checks their
outputs, and keeps model calls, self-tests, metrics, the validation gate, data access and resource limits:

    choose_focus(state)        what this round should prioritize (identification, coefficients, accuracy, runtime)
    build_context(state)       which earlier messages the model sees (the supervisor adds the fixed system and task
                               messages before them and the current round's messages after them)
    choose_extra_tests(state)  training cases to self-test in addition to the mandatory ones
    plan_repair(state)         guidance appended to the feedback after a failed self-test
    propose_update(state)      "solver" or "harness" (harness only when the supervisor offers it)

Each call runs in a fresh bubblewrap process without network, project files or credentials, with CPU, memory,
process and answer-size limits; the controller sees restricted builtins and module proxies with vetted names only
(controller_worker.ALLOWED). State goes in as JSON and the answer comes back on a separate pipe. A call that fails,
times out or returns an invalid answer is answered by default_answer() instead (trusted code with the default
controller's behaviour), and the supervisor records it. The default controller reproduces harness v2.1 exactly; it
runs as default_answer() in the supervisor process.
"""

import ast
import copy
import json
import math
import os
import shutil
import subprocess
import threading
from pathlib import Path

from .codegen import FORBIDDEN_ATTRIBUTES, FORBIDDEN_NAMES, ENV_PREFIX, ProgramRejected
from .controller_worker import ALLOWED as ALLOWED_NAMES

FUNCTIONS = ("choose_focus", "build_context", "choose_extra_tests", "plan_repair", "propose_update")
# harness v3.1 (test policy): an optional sixth function; a controller without it gets the default answer
TEST_POLICY_FUNCTION = "choose_test_policy"
# Fixed supervisor limits on a test policy (the validation gate itself is never changed by the controller)
TEST_POLICY_LIMITS = {"min_max_relative_l2": 1e-4, "max_max_relative_l2": 1.0, "max_experiments": 2}
MODULES = frozenset(ALLOWED_NAMES)
# the solver policy's names, without the two that are safe on the controller's proxies (json.dumps, re.compile)
FORBIDDEN_CONTROLLER_ATTRIBUTES = (FORBIDDEN_ATTRIBUTES - {"dumps", "compile"}) | {
    "gi_yieldfrom", "cr_await", "ag_await", "f_trace", "mro", "subclasses",
    "format", "format_map"}  # format fields traverse attributes outside the static check; f-strings do not
MAX_ANSWER_BYTES = 8 << 20
MAX_CONTROLLER_CHARS = 30_000
MAX_NOTE_CHARS = 2000
MAX_EXTRA_TESTS = 8
CALL_SECONDS = 20
WORKER = Path(__file__).resolve().parent/"controller_worker.py"
FOCI = (None, "identification", "coefficients", "accuracy", "runtime", "robustness")

DEFAULT_CONTROLLER = '''"""Improvement controller (harness v3). The supervisor calls these functions every round; edit them through a
harness proposal. state is a dict: see "state_fields" in the harness offer of the round message."""


def choose_focus(state):
    """What this round should prioritize: None, "identification", "coefficients", "accuracy", "runtime" or
    "robustness", with a note for the model."""
    return {"focus": None, "note": ""}


def build_context(state):
    """The earlier messages to show the model (a list of {"role", "content"} from state["history"], or new
    summaries). The supervisor adds the system and task messages before them and this round's messages after."""
    rounds = state.get("history_rounds")  # the run's window, counting the current round; None: every round
    history, starts = state["history"], state["round_starts"]
    if not rounds or len(starts) <= rounds-1:
        return history
    return history[starts[-(rounds-1)]:] if rounds > 1 else []


def choose_extra_tests(state):
    """Training case ids to self-test in addition to the mandatory ones (at most 8)."""
    return []


def plan_repair(state):
    """Guidance appended to the feedback after a candidate failed its self-test."""
    return {"note": ""}


def propose_update(state):
    """"solver" (improve the solver program) or "harness" (improve this controller); harness only when
    state["harness_offer"] is true; "harness" then makes the round a harness round."""
    return {"target": "harness" if state.get("harness_offer") else "solver", "note": ""}
'''

TEST_POLICY_DEFAULT_SOURCE = '''

def choose_test_policy(state):
    """The round's self-test and experiment policy (harness v3.1). self_test_cases: training case ids that must
    also pass the self-test (the mandatory cases always do); max_relative_l2: a stricter per-case limit on every
    self-tested case (at most 1.0); require_train_gain: the candidate must lower the training macro relative L2
    of the self-tested cases by more than 0.5% before it may use a validation submission; experiments: how many
    unsubmitted experiments on training cases the model may run this round (0 to
    state["test_policy_limits"]["max_experiments"])."""
    return {"self_test_cases": [], "max_relative_l2": 1.0, "require_train_gain": False, "experiments": 0,
            "note": ""}
'''
DEFAULT_CONTROLLER_V31 = DEFAULT_CONTROLLER + TEST_POLICY_DEFAULT_SOURCE
DEFAULT_TEST_POLICY = {"self_test_cases": [], "max_relative_l2": 1.0, "require_train_gain": False, "experiments": 0,
                       "note": ""}


class ControllerError(ValueError):
    pass


def check_controller(code):
    """Static policy for controller source: allowed imports only, no I/O or introspection, all five functions."""
    if not isinstance(code, str) or not code.strip():
        raise ProgramRejected("controller must be nonempty Python source")
    if len(code) > MAX_CONTROLLER_CHARS:
        raise ProgramRejected(f"controller exceeds {MAX_CONTROLLER_CHARS} characters")
    try:
        tree = ast.parse(code)
    except (RecursionError, MemoryError):
        raise ProgramRejected(f"controller is nested too deeply to parse") from None
    except SyntaxError as error:
        raise ProgramRejected(f"controller syntax error at line {error.lineno}: {error.msg}") from None
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any((a.asname or "").startswith("_") for a in node.names):
            raise ProgramRejected(f"controller line {line}: import aliases may not start with an underscore")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in MODULES:
                    raise ProgramRejected(f"controller line {line}: import {alias.name!r} is not permitted")
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in MODULES:
                raise ProgramRejected(f"controller line {line}: import from {node.module!r} is not permitted")
            for alias in node.names:
                if alias.name not in ALLOWED_NAMES[node.module]:
                    raise ProgramRejected(f"controller line {line}: {node.module}.{alias.name} is not permitted")
        elif isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id == "print"
                                             or (node.id.startswith("_") and node.id != "_")):  # bare _ is a throwaway
            raise ProgramRejected(f"controller line {line}: name {node.id!r} is not permitted")
        elif isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_CONTROLLER_ATTRIBUTES):
            raise ProgramRejected(f"controller line {line}: attribute {node.attr!r} is not permitted")
    defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    missing = [name for name in FUNCTIONS if name not in defined]
    if missing:
        raise ProgramRejected(f"controller must define {', '.join(missing)}")
    return True


def apply_harness_updates(source, updates):
    """New controller source from a harness proposal: a list of {"old", "new"} exact replacements (each old text
    occurring once), or one {"code": complete source}."""
    if not isinstance(updates, list) or not 1 <= len(updates) <= 20:
        raise ValueError("harness_updates must list one to 20 edits, or one {\"code\": ...} item")
    if len(updates) == 1 and isinstance(updates[0], dict) and set(updates[0]) <= {"code", "summary"}:
        new = updates[0].get("code")
        if not isinstance(new, str):
            raise ValueError("harness_updates code must be a string")
    else:
        new = source
        for edit in updates:
            if not isinstance(edit, dict) or not {"old", "new"} <= set(edit) or set(edit) - {"old", "new", "summary"}:
                raise ValueError("each harness edit needs exactly old and new (and an optional summary)")
            if not isinstance(edit["old"], str) or not isinstance(edit["new"], str) or not edit["old"]:
                raise ValueError("harness edit old/new must be strings, old nonempty")
            if new.count(edit["old"]) != 1:
                raise ValueError(f"harness edit old text must occur exactly once (found {new.count(edit['old'])})")
            new = new.replace(edit["old"], edit["new"])
    if new == source:
        raise ValueError("harness proposal leaves the controller unchanged")
    check_controller(new)
    return new


def sandbox(timeout, answer_fd):
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        raise RuntimeError("bubblewrap (bwrap) is required to execute controller code")
    prefix = str(ENV_PREFIX.resolve())
    return [bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/bin", "/bin", "--ro-bind", prefix, prefix,
            "--ro-bind", str(WORKER), "/sandbox/controller.py", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--chdir", "/tmp", "--setenv", "HOME", "/tmp",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--setenv", "CONTROLLER_CPU_SECONDS", str(max(1, math.ceil(timeout))),
            "--setenv", "CONTROLLER_ANSWER_FD", str(answer_fd),
            f"{prefix}/bin/python", "-I", "/sandbox/controller.py"]


def call(source, function, state, timeout=CALL_SECONDS):
    """Run one controller function on state in the sandbox; its result, or ControllerError for any failure
    (an answer larger than MAX_ANSWER_BYTES, a timeout, malformed JSON, a raised exception)."""
    try:
        request = json.dumps({"code": source, "function": function, "state": state}, allow_nan=False,
                             default=str).encode()
    except (TypeError, ValueError) as error:
        raise ControllerError(f"state for {function} is not JSON: {error}") from None
    read_end, write_end = os.pipe()
    chunks, size = [], [0]
    try:
        proc = subprocess.Popen(sandbox(timeout, write_end), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, pass_fds=(write_end,))
    except Exception as error:
        os.close(read_end)
        os.close(write_end)
        raise ControllerError(f"{function}: sandbox did not start ({error})") from None
    os.close(write_end)

    def reader():
        with os.fdopen(read_end, "rb") as stream:
            while True:
                block = stream.read(1 << 16)
                if not block:
                    return
                size[0] += len(block)
                if size[0] > MAX_ANSWER_BYTES:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    return
                chunks.append(block)
    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        proc.stdin.write(request)
        proc.stdin.close()
    except OSError:
        pass
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise ControllerError(f"{function} timed out after {timeout} s") from None
    thread.join(timeout=10)
    if size[0] > MAX_ANSWER_BYTES:
        raise ControllerError(f"{function} answer exceeds {MAX_ANSWER_BYTES} bytes")
    try:
        answer = json.loads(b"".join(chunks))
    except ValueError:
        raise ControllerError(f"{function} produced no answer (exit {proc.returncode})") from None
    if not isinstance(answer, dict) or not ("result" in answer or isinstance(answer.get("error"), str)):
        raise ControllerError(f"{function} produced a malformed answer")
    if answer.get("error"):
        raise ControllerError(f"{function} raised {answer['error'][:600]}")
    return answer["result"]


def default_answer(function, state):
    """The default controller's answers, computed by trusted supervisor code (no sandbox): used when the default
    controller is active and as the fallback of a failing controller. Kept equal to DEFAULT_CONTROLLER."""
    if function == "choose_focus":
        return {"focus": None, "note": ""}
    if function == "build_context":
        rounds = state.get("history_rounds")
        history, starts = state["history"], state["round_starts"]
        if not rounds or len(starts) <= rounds-1:
            return history
        return history[starts[-(rounds-1)]:] if rounds > 1 else []
    if function == "choose_extra_tests":
        return []
    if function == "plan_repair":
        return {"note": ""}
    if function == "propose_update":
        return {"target": "harness" if state.get("harness_offer") else "solver", "note": ""}
    if function == TEST_POLICY_FUNCTION:
        return dict(DEFAULT_TEST_POLICY)
    raise ControllerError(f"unknown controller function {function}")


def checked(function, value, state):
    """Validate one function's answer against the interface; raise ControllerError when it does not fit."""
    def note(item):
        text = item.get("note", "") if isinstance(item, dict) else None
        if not isinstance(text, str):
            raise ControllerError(f"{function} note must be a string")
        return text[:MAX_NOTE_CHARS]
    if function == "choose_focus":
        if not isinstance(value, dict) or value.get("focus") not in FOCI:
            raise ControllerError(f"choose_focus must return {{'focus': one of {FOCI}, 'note': str}}")
        return {"focus": value["focus"], "note": note(value)}
    if function == "build_context":
        if not isinstance(value, list) or not all(isinstance(m, dict) and m.get("role") in ("user", "assistant")
                                                  and isinstance(m.get("content"), str) for m in value):
            raise ControllerError("build_context must return a list of {'role': 'user'|'assistant', 'content': str}")
        return [{"role": m["role"], "content": m["content"]} for m in value]
    if function == "choose_extra_tests":
        if not isinstance(value, list) or not all(isinstance(c, str) for c in value):
            raise ControllerError("choose_extra_tests must return a list of training case ids")
        known = set(state.get("training_case_ids") or [])
        return [c for c in dict.fromkeys(value) if c in known][:MAX_EXTRA_TESTS]
    if function == "plan_repair":
        return {"note": note(value)}
    if function == "propose_update":
        if not isinstance(value, dict) or value.get("target") not in ("solver", "harness"):
            raise ControllerError("propose_update must return {'target': 'solver'|'harness', 'note': str}")
        target = value["target"] if state.get("harness_offer") else "solver"
        return {"target": target, "note": note(value)}
    if function == TEST_POLICY_FUNCTION:
        if not isinstance(value, dict) or set(value) - set(DEFAULT_TEST_POLICY):
            raise ControllerError(f"choose_test_policy must return a dict with keys among {sorted(DEFAULT_TEST_POLICY)}")
        policy = {**DEFAULT_TEST_POLICY, **value}
        cases, limit, gain, experiments = (policy["self_test_cases"], policy["max_relative_l2"],
                                           policy["require_train_gain"], policy["experiments"])
        if not isinstance(cases, list) or not all(isinstance(c, str) for c in cases):
            raise ControllerError("self_test_cases must be a list of training case ids")
        if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not limit == limit:
            raise ControllerError("max_relative_l2 must be a number")
        if not isinstance(gain, bool):
            raise ControllerError("require_train_gain must be true or false")
        if isinstance(experiments, bool) or not isinstance(experiments, int):
            raise ControllerError("experiments must be an integer")
        known = set(state.get("training_case_ids") or [])
        limits = state.get("test_policy_limits") or TEST_POLICY_LIMITS
        return {"self_test_cases": [c for c in dict.fromkeys(cases) if c in known],
                "max_relative_l2": min(max(float(limit), TEST_POLICY_LIMITS["min_max_relative_l2"]),
                                       TEST_POLICY_LIMITS["max_max_relative_l2"]),
                "require_train_gain": gain,
                "experiments": min(max(experiments, 0), limits["max_experiments"], TEST_POLICY_LIMITS["max_experiments"]),
                "note": note(policy)}
    raise ControllerError(f"unknown controller function {function}")


class Controller:
    """Controller source and its fallback: when a function fails in any way, default_answer() answers."""

    def __init__(self, source=DEFAULT_CONTROLLER):
        check_controller(source)
        self.source = source
        self.failures = []

    @property
    def is_default(self):
        return self.source in (DEFAULT_CONTROLLER, DEFAULT_CONTROLLER_V31)

    def defines(self, function):
        return function in defined_functions(self.source)

    def run(self, function, state, timeout=CALL_SECONDS):
        if self.is_default or (function == TEST_POLICY_FUNCTION and not self.defines(function)):
            return checked(function, default_answer(function, state), state)  # trusted default implementation
        try:
            return checked(function, call(self.source, function, state, timeout=timeout), state)
        except Exception as error:  # noqa: BLE001 - any controller failure falls back, never stops the run
            self.failures.append({"function": function, "error": f"{type(error).__name__}: {error}"[:600]})
            return checked(function, default_answer(function, state), state)


def defined_functions(source):
    return {node.name for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}


def interface_test(source, state, seconds_left=None):
    """Every function of a proposed controller runs on the current state and answers within the interface;
    a list of failures (empty when it passes). Run before any benchmark resource is spent on it."""
    failures = []
    probe = copy.deepcopy(state)
    optional = (TEST_POLICY_FUNCTION,) if TEST_POLICY_FUNCTION in defined_functions(source) else ()
    for offer in (False, True):
        probe["harness_offer"] = offer
        for function in FUNCTIONS+optional:
            try:
                timeout = CALL_SECONDS if seconds_left is None else min(CALL_SECONDS, seconds_left())
                if timeout <= 0:
                    return failures+["interface test exhausted the remaining time allowance"]
                checked(function, call(source, function, probe, timeout=timeout), probe)
            except Exception as error:  # noqa: BLE001 - every failure rejects the proposal
                failures.append(f"{function} (harness_offer={offer}): {type(error).__name__}: {error}")
    return failures

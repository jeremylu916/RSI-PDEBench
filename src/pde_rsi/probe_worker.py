"""Run one agent-written probe inside the bubblewrap sandbox (harness v3.8 probe tool).

Bind-mounted read-only as /sandbox/probe.py next to the solver worker (/sandbox/child.py), whose import and builtin
restrictions it reuses. It must not import pde_rsi. The request holds the candidate solver program, the probe code
and the public files of the chosen cases, as a native coding agent's workspace holds them (view, noisy samples,
gridded inputs); no black-box callable, reference, or label is present. The probe defines
probe(solve, cases, make_problem): solve runs the candidate on a problem the probe builds with make_problem (its own
forcing, initial and boundary data, samples, resolutions), as a native agent can call its solver.py on problems it
constructs. The worker writes {"result": JSON text, "chars", "truncated", "runtime_seconds", "solves"}.
"""

import builtins
import importlib.util
import json
import linecache
import math
import resource
import sys
import time
import traceback
import types

import numpy as np

spec = importlib.util.spec_from_file_location("child", "/sandbox/child.py")
child = importlib.util.module_from_spec(spec)
spec.loader.exec_module(child)  # imports the allowed modules before the limits apply
PROBE_FILENAME = "<agent-probe>"
SOLVER_FILENAME = "<agent-solver>"


def encode(item):
    """JSON fallback: numpy arrays and scalars become lists and numbers, anything else its repr."""
    if isinstance(item, np.ndarray):
        return item.tolist()
    if isinstance(item, np.generic):
        return item.item()
    return repr(item)


def case_record(case):
    arrays = {name: {key: np.asarray(value) for key, value in (case.get(name) or {}).items()}
              for name in ("data", "inputs")}
    return {"case_id": case["case_id"], "split": case["split"], "view": case["view"], **arrays}


def main():
    started = time.perf_counter()
    request = json.loads(sys.stdin.read())
    code, program, limit = request["code"], request["program"], int(request["max_result_chars"])
    gpu = bool(request.get("gpu"))
    if gpu:  # imported before the limits apply; one CPU thread as for every solve
        import torch
        import torch.autograd  # noqa: F401
        import torch.nn  # noqa: F401
        import torch.nn.functional  # noqa: F401
        import torch.optim  # noqa: F401
        torch.set_num_threads(1)
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = "cpu"
    cases = [case_record(case) for case in request["cases"]]
    cpu = max(1, math.ceil(float(request["cpu_limit_seconds"])))
    memory = int(request["memory_mb"])*1024**2
    del request
    output = sys.stdout.buffer
    sys.stdout = sys.stderr  # prints are not the result channel
    for filename, text in ((PROBE_FILENAME, code), (SOLVER_FILENAME, program)):
        linecache.cache[filename] = (len(text), None, text.splitlines(True), filename)
    allowed = {name: getattr(builtins, name) for name in child.SAFE_BUILTINS}
    allowed["__import__"] = child.restricted_import
    solver_namespace = {"__builtins__": dict(allowed), "__name__": "agent_solver"}
    probe_namespace = {"__builtins__": dict(allowed), "__name__": "agent_probe"}
    if not gpu:  # CUDA reserves far more virtual address space than it uses
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256*1024**2, 256*1024**2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    solves = [0]

    def make_problem(view=None, **fields):
        """A problem object as the solver receives it: the view's attributes, then the given fields (forcing,
        initial, boundary, data_x, data_y, data_t, data_u, ...); device and elapsed_seconds are set by solve."""
        return types.SimpleNamespace(**{**dict(view or {}), **fields})

    try:
        exec(compile(program, SOLVER_FILENAME, "exec"), solver_namespace)
        candidate_solve = solver_namespace.get("solve")
        if not callable(candidate_solve):
            raise ValueError("The candidate program does not define solve(problem)")

        def solve(problem):
            """The candidate's solve(problem); elapsed_seconds counts from this call, as from a solve's start."""
            solves[0] += 1
            began = time.perf_counter()
            problem.device = device
            problem.elapsed_seconds = lambda: time.perf_counter()-began
            return candidate_solve(problem)

        exec(compile(code, PROBE_FILENAME, "exec"), probe_namespace)
        probe = probe_namespace.get("probe")
        if not callable(probe):
            raise ValueError("The probe must define probe(solve, cases, make_problem)")
        text = json.dumps(probe(solve, cases, make_problem), default=encode)
    except BaseException as error:  # noqa: B902 - report every failure, including SystemExit
        frames = traceback.extract_tb(error.__traceback__)
        agent_frames = traceback.StackSummary.from_list(
            [f for f in frames if f.filename in (PROBE_FILENAME, SOLVER_FILENAME)])
        message = "".join(agent_frames.format()) + "".join(traceback.format_exception_only(error))
        sys.stderr.write(message[-2000:])
        sys.stderr.flush()
        raise SystemExit(3)
    output.write(json.dumps({"result": text[:limit], "chars": len(text), "truncated": len(text) > limit,
                             "runtime_seconds": time.perf_counter()-started, "solves": solves[0]}).encode())
    output.flush()


if __name__ == "__main__":
    main()

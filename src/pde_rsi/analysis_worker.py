"""Run one agent-written analysis inside the bubblewrap sandbox (harness v3.4 analysis tool).

Bind-mounted read-only as /sandbox/analysis.py next to the solver worker (/sandbox/child.py), whose import and
builtin restrictions it reuses. It must not import pde_rsi. The request holds the analysis code and the public
files of the chosen cases, as a native coding agent sees them in its workspace (view, noisy samples, gridded
inputs); no black-box callable, reference, or label is present. The code defines analyze(cases) and returns a
JSON-serializable value; the worker writes {"result": JSON text, "chars", "truncated", "runtime_seconds"}.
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

import numpy as np

spec = importlib.util.spec_from_file_location("child", "/sandbox/child.py")
child = importlib.util.module_from_spec(spec)
spec.loader.exec_module(child)  # imports the allowed modules before the limits apply
FILENAME = "<agent-analysis>"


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
    code, limit = request["code"], int(request["max_result_chars"])
    cases = [case_record(case) for case in request["cases"]]
    cpu = max(1, math.ceil(float(request["cpu_limit_seconds"])))
    memory = int(request["memory_mb"])*1024**2
    del request
    output = sys.stdout.buffer
    sys.stdout = sys.stderr  # prints are not the result channel
    linecache.cache[FILENAME] = (len(code), None, code.splitlines(True), FILENAME)
    allowed = {name: getattr(builtins, name) for name in child.SAFE_BUILTINS}
    allowed["__import__"] = child.restricted_import
    namespace = {"__builtins__": allowed, "__name__": "agent_analysis"}
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256*1024**2, 256*1024**2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        exec(compile(code, FILENAME, "exec"), namespace)
        analyze = namespace.get("analyze")
        if not callable(analyze):
            raise ValueError("The analysis must define analyze(cases)")
        text = json.dumps(analyze(cases), default=encode)
    except BaseException as error:  # noqa: B902 - report every failure, including SystemExit
        frames = traceback.extract_tb(error.__traceback__)
        agent_frames = traceback.StackSummary.from_list([f for f in frames if f.filename == FILENAME])
        message = "".join(agent_frames.format()) + "".join(traceback.format_exception_only(error))
        sys.stderr.write(message[-2000:])
        sys.stderr.flush()
        raise SystemExit(3)
    output.write(json.dumps({"result": text[:limit], "chars": len(text), "truncated": len(text) > limit,
                             "runtime_seconds": time.perf_counter()-started}).encode())
    output.flush()


if __name__ == "__main__":
    main()

"""Runs inside the controller sandbox (controller.sandbox): one function of controller source on a JSON state.

Reads {"code", "function", "state"} from stdin and writes {"result": ...} or {"error": ...} to the answer file
descriptor (CONTROLLER_ANSWER_FD, a pipe inherited from the supervisor); stdout and stderr go to /dev/null, so controller code cannot write
the answer. The controller sees restricted builtins and, for each allowed module, a proxy that exposes only the
vetted names in ALLOWED (no module objects, so no path to sys, os or the real builtins). CPU time, memory and
process creation are limited before the controller code runs. This file must not import pde_rsi.
"""

import json
import os
import resource
import sys
import types

# module -> names a controller may use (kept equal to controller.ALLOWED_NAMES)
ALLOWED = {
    "math": tuple(n for n in dir(__import__("math")) if not n.startswith("_")),
    "collections": ("Counter", "OrderedDict", "defaultdict", "deque", "ChainMap"),
    "itertools": tuple(n for n in dir(__import__("itertools")) if not n.startswith("_")),
    "functools": ("reduce", "lru_cache", "cache", "partial", "cmp_to_key"),
    "re": ("compile", "match", "search", "fullmatch", "findall", "finditer", "sub", "subn", "split", "escape",
           "IGNORECASE", "MULTILINE", "DOTALL", "I", "M", "S"),
    "json": ("loads", "dumps"),
    "statistics": ("mean", "fmean", "median", "median_low", "median_high", "mode", "stdev", "pstdev", "variance",
                   "pvariance", "quantiles"),
    "heapq": ("heappush", "heappop", "heapify", "heapreplace", "heappushpop", "nlargest", "nsmallest", "merge"),
}
SAFE_BUILTINS = ("abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "frozenset",
                 "int", "isinstance", "len", "list", "map", "max", "min", "next", "range", "repr", "reversed",
                 "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip", "ValueError", "KeyError",
                 "TypeError", "IndexError", "Exception", "StopIteration", "True", "False", "None")


def main():
    answer_fd = int(os.environ["CONTROLLER_ANSWER_FD"])
    request = json.loads(sys.stdin.read())
    proxies = {name: types.SimpleNamespace(**{attr: getattr(__import__(name), attr) for attr in names})
               for name, names in ALLOWED.items()}  # imports happen before the limits

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in proxies:
            raise ImportError(f"import {name!r} is not permitted")
        return proxies[name]
    import builtins
    safe = {name: getattr(builtins, name) for name in SAFE_BUILTINS if hasattr(builtins, name)}
    safe["__import__"] = guarded_import
    namespace = {"__builtins__": safe, "__name__": "controller"}
    seconds = int(os.environ.get("CONTROLLER_CPU_SECONDS", "20"))
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds))
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    try:
        exec(compile(request["code"], "<controller>", "exec"), namespace)
        result = namespace[request["function"]](request["state"])
        out = json.dumps({"result": result}, allow_nan=False)
    except BaseException as error:  # noqa: BLE001 - reported to the supervisor
        out = json.dumps({"error": f"{type(error).__name__}: {error}"[:2000]})
    data = out.encode()
    while data:  # a pipe may take a large answer in several writes
        data = data[os.write(answer_fd, data):]


if __name__ == "__main__":
    main()

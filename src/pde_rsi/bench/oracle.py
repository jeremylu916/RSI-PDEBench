"""Hard-ID rule R4 (docs/hard-id-spec.md): a case is feasible when an oracle that knows its class and starts at the true
coefficients fits them to the case's own noisy samples by least squares (the reference forward model, the samples'
positions, the 1 % noise draw) and the fitted solution reaches half the tolerance in the suite's own evaluator, in
both the space-time and the final-time error. The same evaluation of the true solution checks C5 (it passes, with its
initial and boundary data to 1e-10). Evaluator-only: never part of an entrant's run.
"""

import time
import types

import numpy as np
from scipy.optimize import least_squares

MARGIN = 0.5
POSITIVE = ("D", "nu", "k", "lam", "M", "eps", "c", "w1", "w2")


def _bounds(name, value):
    if name.startswith("alpha"):
        return 1e-6, 1-1e-6
    if name in POSITIVE:
        return value*1e-6, np.inf
    if name == "mu":
        return 0.0, np.inf
    return -np.inf, np.inf  # signed: v, v/D, cx, cy


def _with(spec, names, values):
    out = dict(spec)
    for name, value in zip(names, values):
        if name == "v/D":  # 3b: only the ratio is identifiable; keep D
            out["v"] = float(value)*spec["D"]
        else:
            out[name] = float(value)
    return out


def _true(spec, names):
    return np.array([spec["v"]/spec["D"] if name == "v/D" else spec[name] for name in names], dtype=float)


# ---------------------------------------------------------------- part I (closed forms and computed forward cases)
def _tex_grid(task, spec):
    from .. import equations_bench as eq
    from .. import pdebench as pb
    x, t = pb.evaluation_nodes(task)
    if task.dimension == 2:
        tt, yy, xx = np.meshgrid(t, x, x, indexing="ij")
        return types.SimpleNamespace(x=x, y=x, t=t, u=eq.exact(spec, xx, tt, yy), method="oracle")
    tt, xx = np.meshgrid(t, x, indexing="ij")
    return types.SimpleNamespace(x=x, y=None, t=t, u=eq.exact(spec, xx, tt), method="oracle")


def _tex_samples(case, spec):
    from .. import equations_bench as eq
    data, n = case.data(), len(case.data()["u"])
    return eq.exact(spec, np.zeros(n) if data["x"] is None else data["x"], np.zeros(n) if data["t"] is None else data["t"],
                    data["y"])


def tex_model(case):
    from .. import pdebench as pb
    return (lambda spec: _tex_samples(case, spec), lambda spec: _tex_grid(case.truth, spec),
            lambda solution: pb.evaluate(case.truth, solution))


# ---------------------------------------------------------------- parts II and III (samples on evaluation nodes)
def _nearest(axis, values):
    index = np.clip(np.searchsorted(axis, values), 1, len(axis)-1)
    index = np.where(np.abs(axis[index-1]-values) <= np.abs(axis[index]-values), index-1, index)
    if not np.allclose(axis[index], values, rtol=0, atol=1e-9*(np.abs(axis).max()+1)):
        raise ValueError("the samples are not on evaluation nodes")
    return index


def grid_model(case, track, solve, reference=None):
    """(samples, grid, evaluate) of a case whose samples sit on evaluation nodes. solve(spec) gives u on the
    evaluation grid in the suite's reference layout: ext [t, x, c] or [t, y, x, c] (t = [0] when steady); inventory
    [t, x], [t, y, x] or [y, x]. reference: the stored grid of the true coefficients, used instead of a solve."""
    task = case.truth
    if track == "ext":
        from .. import pdebench_ext as px
        axes, evaluate = px.evaluation_axes(task), px.evaluate
    else:
        from .. import inventory as inv
        axes, evaluate = inv.evaluation_axes(task), inv.evaluate
    data = case.data()
    index = {axis: _nearest(axes[axis], np.asarray(data[axis], dtype=float))
             for axis in ("t", "y", "x") if axis in axes and data.get(axis) is not None}
    steady = "t" not in axes
    cache = {}

    def key(spec):
        return repr(sorted((k, v) for k, v in spec.items() if isinstance(v, (int, float))))
    truth = key(task.spec)

    def solved(spec):
        k = key(spec)
        if k not in cache:
            cache.clear()
            cache[k] = reference if reference is not None and k == truth else np.asarray(solve(spec), float)
        return cache[k]

    def samples(spec):
        u = solved(spec)
        if track == "ext" and steady:
            u = u[0]
        return u[tuple(index[axis] for axis in ("t", "y", "x") if axis in index)]

    def grid(spec):
        u, x, y = solved(spec), axes["x"], axes.get("y")
        if track == "ext" and steady:
            u = u[0]
        if track == "inventory" and task.layout in ("1d_periodic", "2d_periodic_time"):  # the evaluator wants both ends
            x, u = np.append(x, task.spec["b"]), np.concatenate([u, u[..., :1]], axis=-1)
            if task.layout == "2d_periodic_time":
                y, u = np.append(y, task.spec["b"]), np.concatenate([u, u[:, :1, :]], axis=1)
        return types.SimpleNamespace(x=x, y=y, t=axes.get("t", np.zeros(1)), u=u, method="oracle")
    return samples, grid, lambda solution: evaluate(task, solution)


# ---------------------------------------------------------------- driver
def check(case, track, model=None, diff_step=None, newton=False):
    """{feasible, errors of the fit and of the truth, true and fitted coefficients, seconds} of one case. newton: one
    Gauss-Newton step from the truth (the linearised least-squares fit, len(hidden) + 1 forward solves) for the
    families whose forward model is a costly solve."""
    from .hardid import hidden
    started = time.time()
    spec, task = case.truth.spec, case.truth
    samples, grid, evaluate = model or {"tex": tex_model}[track](case)
    names = hidden(track, spec)
    truth = evaluate(grid(spec))  # C5: the exact solution passes its own evaluator
    row = {"task_id": case.task_id, "source": case.case_id, "track": track, "hidden": list(names),
           "truth_passed": bool(truth.get("passed", truth["relative_l2"] <= task.relative_l2_tolerance)),
           "truth_boundary_error": truth.get("boundary_error"), "truth_initial_error": truth.get("initial_error")}
    if not names:  # nothing to identify: a forward solve, feasible by construction
        row.update(feasible=row["truth_passed"], relative_l2=0.0, final_relative_l2=0.0, seconds=time.time()-started)
        return row
    data = np.asarray(case.data()["u"], dtype=float)
    theta = _true(spec, names)
    bounds = np.array([_bounds(name, value) for name, value in zip(names, theta)]).T

    def residual(values):
        return (np.asarray(samples(_with(spec, names, values)), dtype=float)-data).ravel()
    if newton:
        base = residual(theta)
        steps = 1e-4*np.maximum(np.abs(theta), 1e-2)
        jacobian = np.stack([(residual(theta+step*np.eye(len(theta))[i])-base)/step for i, step in enumerate(steps)], 1)
        fitted = np.clip(theta+np.linalg.lstsq(jacobian, -base, rcond=None)[0], *bounds)
        fit = types.SimpleNamespace(x=fitted, nfev=len(theta)+1)
    else:
        fit = least_squares(residual, theta, bounds=bounds, x_scale=np.abs(theta)+1e-3, method="trf",
                            ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=60*len(names),
                            **({"diff_step": diff_step} if diff_step else {}))
    result = evaluate(grid(_with(spec, names, fit.x)))
    limit = MARGIN*task.relative_l2_tolerance
    row.update(theta=theta.tolist(), fitted=fit.x.tolist(), evaluations=int(fit.nfev),
               relative_l2=result["relative_l2"], final_relative_l2=result["final_relative_l2"],
               feasible=bool(row["truth_passed"] and result["relative_l2"] <= limit and result["final_relative_l2"] <= limit),
               seconds=time.time()-started)
    return row

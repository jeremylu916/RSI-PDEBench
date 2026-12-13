"""Hard-ID (docs/hard-id-spec.md): a sealed subset in which the hidden coefficients can be learned
only from the noisy samples.

- R1: the forcing, initial and boundary data, the sample locations and the public view are drawn without the hidden
  coefficients, and the solution is computed from them ("forward" cases, equations_bench.py, equations_ext.py,
  equations_inventory.py). Templates without such a construction and a verifiable reference are left out: tex 10 and
  11 (variable order) and ext 13b (Kovasznay flow).
- R2: no hidden coefficient is constant across cases (3c, 13a, 14b, burgers_random and ns get ranges).
- R3: 256 samples with 1 % noise, noise level hidden, tolerances unchanged.
- R4: a case is kept only if an oracle that knows the class fits the coefficients to the case's own noisy samples
  well enough to reach half the tolerance (oracle.py).
- R5: a pool of POOL (40) cases per template from a secret seed; in the order of their secret ids, the first KEEP
  feasible cases of each
  give 1 training, 1 validation and 5 test cases. No agent's results are used.
Pool case ids: hi-<pb|ext|inv>-<template>-<index>. Everything about the sealed pool lives in
evaluator_private/bench/hardid; the public calibration draw (seed CALIBRATION) checks the generators.
"""

import hashlib
import math

import numpy as np

from .. import expanded as X
from ..storage import PROJECT_ROOT
from .spec import BENCH_VERSION

HARDID = PROJECT_ROOT/"evaluator_private/bench/hardid"
# Hard-U (docs/hard-u-spec.md): Hard-ID's cases from a fresh sealed pool (hu- sources); the hidden test holds
# only templates that never appear in training or validation
HARDU = PROJECT_ROOT/"evaluator_private/bench/hardu"
HARDU_TEST = 10  # test cases per unseen template
CALIBRATION_DIR = PROJECT_ROOT/"data/bench/hardid/calibration"
EXCLUDED = {"tex": ("10", "11"), "ext": ("13b",), "inventory": ()}
POOL, KEEP = 40, 7  # 40, not the drafted 20: at 1 % noise R4 keeps 30-100 % of a template's cases (calibration)
POOL_TRACK = {"tex": "pb", "ext": "ext", "inventory": "inv"}
TRACK_OF = {value: key for key, value in POOL_TRACK.items()}
CALIBRATION = f"{BENCH_VERSION}:hardid-calibration"  # public: generator checks only, never test data
LATTICE_STEPS = 499*8  # 3a and 3d: a multiple of the 499 intervals of the evaluation grid in time
# Part I templates whose sampler is unchanged (their side data already carry no coefficient)
TEX_UNCHANGED = ("2b", "2c", "3b", "4b")


def selection_path():
    """The sealed selection; tests may point RSI_PDE_HARDID_SELECTION_FOR_TESTS at a calibration selection instead."""
    import os
    from pathlib import Path
    return Path(os.environ.get("RSI_PDE_HARDID_SELECTION_FOR_TESTS") or HARDID/"selection.json")


def pool_version(prefix="hi"):
    from .splits import secret
    return f"{BENCH_VERSION}:{'hardu' if prefix == 'hu' else 'hardid'}-pool:{secret()}"


def hardu_selection_path():
    import os
    from pathlib import Path
    return Path(os.environ.get("RSI_PDE_HARDU_SELECTION_FOR_TESTS") or HARDU/"selection.json")


# Hard-U rule U6 (coefficient shift): each seen template's main coefficient has its range split at the midpoint
# (geometric for log-uniform ranges); training and validation come from one half, the template's shifted test cases
# from the other. key: a spec key, or "pe" (|v|/D); the ranges are the samplers' (Hard-ID's).
SHIFT = {
    "tex": {"1a": ("D", 0.05, 1.0, True), "1b": ("D", 0.3, 3.0, True), "1c": ("D", 0.3, 3.0, True),
            "2a": ("D", 0.05, 1.0, True), "2b": ("D", 0.05, 0.5, True), "2c": ("D", 0.05, 0.5, True),
            "3a": ("D", 0.05, 1.0, True), "3b": ("pe", 50.0, 600.0, True), "3c": ("pe", 50.0, 500.0, True),
            "3d": ("D", 0.005, 0.03, False), "4a": ("D", 0.05, 0.5, False),
            "4b": ("D", 0.005/math.pi, 0.03/math.pi, False), "4c": ("D", 0.005, 0.03, True), "5": ("D", 0.1, 1.0, False),
            "6": ("alpha", 0.2, 0.9, False), "7": ("D", 0.05, 1.0, True), "8": ("D", 0.05, 1.0, True),
            "9": ("D", 0.3, 3.0, True)},
    "ext": {"13a": ("nu", 0.005, 0.06, True), "14a": ("M", 0.5, 1.5, False), "14b": ("M", 0.5, 1.5, False),
            "15a": ("c", 0.5, 2.0, False), "15b": ("c", 0.5, 2.0, False), "16a": ("k", 0.5, 2.9, False),
            "16b": ("k", 5.0, 14.0, False)},
    "inventory": {"burgers_gauss": ("D", 0.02, 0.05, False), "burgers_random": ("D", 0.007, 0.014, True),
                  "convdiff": ("D", 0.5, 1.5, False), "helmholtz": ("k", 2.5, 4.2, False),
                  "ns": ("D", 5e-4, 2e-3, False), "kolmogorov": ("D", 7e-4, 1.5e-3, False),
                  "allen_cahn": ("lam", 0.6, 1.0, False), "burgers2d": ("cx", 0.75, 1.05, False),
                  "adr": ("lam", 0.3, 0.6, False)},
}
HARDU_SHIFTED_TEST = 5  # shifted test cases per seen template with a main coefficient


def coefficient_half(track, spec):
    """"low" or "high": the half of its template's main-coefficient range a case lies in (None: no coefficient)."""
    template = spec.get("problem") or spec.get("family_key")
    if template not in SHIFT[track]:
        return None
    key, low, high, log = SHIFT[track][template]
    value = abs(spec["v"])/spec["D"] if key == "pe" else spec[key]
    middle = math.sqrt(low*high) if log else (low+high)/2
    return "low" if value < middle else "high"


def shifted_half(track, template):
    """The half that gives a seen template's shifted test cases: a coin from the bench secret, per template."""
    from .splits import secret
    coin = X.rng("hardu-shift", track, template, version=f"{BENCH_VERSION}:hardu-shift:{secret()}").integers(2)
    return ("low", "high")[int(coin)]


def unseen_templates(track):
    """Hard-U rule U1: half of the part's templates (rounded down), drawn from the bench secret."""
    from .splits import secret
    names = templates(track)
    order = X.rng("hardu-split", track, version=f"{BENCH_VERSION}:hardu-split:{secret()}").permutation(len(names))
    return sorted(names[i] for i in order[:len(names)//2])


def templates(track):
    from .splits import templates as all_templates
    return [t for t in all_templates(track) if t not in EXCLUDED[track]]


def hidden(track, spec):
    """Names of the hidden coefficients of a case (the oracle's unknowns and the check's redrawn keys)."""
    if track == "tex":
        from .. import pdebench as pb
        return tuple(pb.true_parameters(pb.BenchTask("", pb.CLASS[spec["problem"]], "", spec)))
    if track == "ext":
        from .hardid_ext import THETA
        return THETA[spec["problem"]]
    from .. import inventory as inv
    names = {"D": "D", "v": "c", "nu": "D", "mu": "mu", "k": "k", "lam": "lam", "cx": "cx", "cy": "cy"}
    return tuple(names[name] for name in inv.true_parameters(spec))


# ---------------------------------------------------------------- part I
def _signed(r, low, high):
    return float(r.choice([-1.0, 1.0])*r.uniform(low, high))


def _modes(r, count, kmax, low, high):
    ks = sorted(int(k) for k in r.choice(np.arange(1, kmax+1), size=count, replace=False))
    return [[k, _signed(r, low, high)] for k in ks]


def tex_values(problem, r):
    """Coefficients and side data of a forward case (equations_bench.forward_*): the side data never use the
    coefficients, which are drawn from the bench's ranges."""
    u = lambda low, high: float(r.uniform(low, high))  # noqa: E731
    lu = lambda low, high: X.log_uniform(r, low, high)  # noqa: E731
    lift = lambda: dict(bc_left=u(-1.0, 1.0), bc_right=u(-1.0, 1.0))  # noqa: E731
    if problem == "1a":  # u = lift + (F/D) s with the forcing amplitude F drawn on its own
        return dict(a=0.0, b=u(1.0, 3.0), D=lu(0.05, 1.0), F=lu(0.05, 1.0), profile=X.PROFILES[int(r.integers(0, 3))],
                    **lift())
    if problem == "1b":
        return dict(a=0.0, b=1.0, D=lu(0.3, 3.0), A1=_signed(r, 0.5, 1.5), A2=_signed(r, 0.5, 1.5))
    if problem == "1c":
        return dict(a=0.0, b=1.0, D=lu(0.3, 3.0), sharpness=lu(10.0, 500.0), x0=u(0.3, 0.7), F=u(0.5, 1.5),
                    bc_left=u(-1.5, 1.5), bc_right=u(-1.5, 1.5))
    if problem in ("2a", "7", "8"):
        values = dict(a=0.0, b=u(1.0, 3.0), T=u(0.5, 1.0), D=lu(0.05, 1.0), **lift(),
                      modes_ic=_modes(r, 2, 4, 0.3, 1.0),
                      modes_f=[[k, F, u(0.0, 1.5)] for k, F in _modes(r, 2, 4, 0.5, 2.0)])
        if problem == "7":
            values["alpha"] = u(0.3, 0.9)
        if problem == "8":
            values.update(alpha1=u(0.2, 0.5), alpha2=u(0.6, 0.9), w1=u(0.3, 1.5), w2=u(0.3, 1.5))
        return values
    if problem == "9":  # low regularity at t = 0 as in the hardened bench: u ~ t^(alpha + q), q in [0.05, 0.5]
        return dict(a=0.0, b=math.pi, T=1.0, D=lu(0.3, 3.0), alpha=u(0.2, 0.9), modes_ic=[],
                    modes_f=[[1, u(0.5, 1.5), u(0.05, 0.5)]])
    if problem == "6":
        return dict(T=1.0, alpha=u(0.2, 0.9), F=u(0.5, 1.5), q=u(0.05, 0.5))
    if problem == "3a":
        return dict(a=0.0, b=u(1.0, 3.0), T=u(0.5, 1.0), D=lu(0.05, 1.0), v=_signed(r, 0.3, 1.5), **lift(),
                    modes_ic=_modes(r, 2, 3, 0.3, 1.0),
                    forcing_terms=[[k, F, u(0.0, 6.0)] for k, F in _modes(r, 2, 3, 0.5, 2.0)],
                    time_lattice=LATTICE_STEPS, nodes=96)
    if problem == "3d":
        L = u(3.0, 5.0)
        return dict(a=0.0, b=L, T=1.0, x0=u(0.35, 0.65)*L, sigma0=u(0.1, 0.25), v=u(-0.8, 0.8), D=u(0.005, 0.03),
                    time_lattice=LATTICE_STEPS, nodes=256)
    if problem == "4a":
        return dict(a=0.0, b=u(1.0, 3.0), T=u(0.5, 1.0), D=u(0.05, 0.5), modes_ic=_modes(r, 2, 3, 0.3, 1.0))
    if problem == "4c":  # the shock moves at (ul + ur)/2 and stays 1.6 from both ends (13 widths at most)
        ul = u(0.8, 1.6)
        ur = u(-0.5, ul-1.0)
        travel = (ul+ur)/2
        return dict(a=min(0.0, travel)-1.6, b=max(0.0, travel)+1.6, T=1.0, ul=ul, ur=ur, x0=0.0, width=u(0.02, 0.1),
                    D=lu(0.005, 0.03))
    if problem == "5":
        cells = [(m, n) for m in (1, 2, 3) for n in (1, 2, 3)]
        picked = r.choice(len(cells), size=3, replace=False)
        return dict(a=0.0, b=u(1.0, 2.0), T=u(0.5, 1.0), D=u(0.1, 1.0),
                    modes_ic=[[cells[i][0], cells[i][1], _signed(r, 0.3, 1.0)] for i in sorted(picked)])
    raise ValueError(f"no forward sampler for {problem!r}")


def tex_spec(problem, index, version):
    from .. import pdebench as pb
    from .splits import harden_tex
    if problem in TEX_UNCHANGED:
        spec = X.tex_spec(problem, index, version=version, adjust=harden_tex)
        if problem == "3b":  # same case; its boundary values are given exactly (equations_bench.forward_boundary)
            spec["forward"] = True
        return spec
    r = X.rng("hardid-tex", problem, index, version=version)
    if problem == "3c":  # |v| drawn (it was 1 in every case), D = |v|/Pe with the bench's |Pe| in 50-500
        spec = X.tex_spec(problem, index, version=version, adjust=harden_tex)
        speed, pe = _signed(r, 0.5, 2.0), X.log_uniform(r, 50.0, 500.0)
        spec.update(v=speed, D=abs(speed)/pe)
        return spec
    spec = pb.make_spec(problem, "evolution", tex_values(problem, r))
    spec["forward"] = True
    if problem != "1a":
        spec["profile"] = None
    return spec


# ---------------------------------------------------------------- parts II and III
def ext_spec(case, index, version):
    from .. import pdebench_ext as px
    from .hardid_ext import ext_values
    spec = px.make_spec(case, "evolution")
    spec.update(ext_values(case, X.rng("hardid-ext", case, index, version=version)))
    return spec


def inventory_values(family, index, version, instance):
    from .splits import harden_inventory
    values = X.inventory_variant(family, X.rng("inventory", family, index, version=version), index, version=version,
                                 instance=instance)
    values = harden_inventory(family, values, X.rng("adjust", family, index, version=version))
    r = X.rng("hardid-inventory", family, index, version=version)
    if family == "burgers_random":  # the viscosity was 0.01 in every case
        values["D"] = X.log_uniform(r, 0.007, 0.014)
    if family == "ns":  # the drag was 0 in every case
        values["mu"] = float(r.uniform(0.0, 0.1))
    if family == "convdiff":  # zero Dirichlet data (they were the free-space solution's, which give c and D away)
        values["x0"] = float(r.uniform(6.0, 9.0))  # the data then vanish at both ends to 2.4e-5 before the correction
    return values


def inventory_spec(family, index, version, instance):
    from .. import inventory as inv
    spec = inv.make_spec(family, "evolution", inventory_values(family, index, version, instance))
    if family == "convdiff":
        spec.update(forward=True, time_lattice=LATTICE_STEPS, nodes=128)
    return spec


# ---------------------------------------------------------------- pool and calibration cases
def pool_sources(track, prefix="hi", count=POOL):
    """hi-<pb|ext|inv>-<template>-<index> (sealed pool) or hc-... (public calibration draw)."""
    return [f"{prefix}-{POOL_TRACK[track]}-{template}-{index:02d}" for template in templates(track)
            for index in range(count)]


def pool_task_id(track, source):
    """Sealed pool: a hash of the source with the secret, the same whichever split the case lands in. Calibration:
    the public source itself."""
    if source.startswith("hc-"):
        return f"hardid-cal-{source[3:]}"
    from .splits import secret
    if source.startswith("hu-"):
        digest = hashlib.sha256(f"rsi-pdebench-variants-v1:hardu:{source}:{secret()}".encode()).hexdigest()[:10]
        return f"hardu-{track}-{digest}"
    digest = hashlib.sha256(f"rsi-pdebench-variants-v1:hardid:{source}:{secret()}".encode()).hexdigest()[:10]
    return f"hardid-{track}-{digest}"


_SOURCES = {}


def task_source(task_id):
    if task_id.startswith("hardid-cal-"):
        return "hc-"+task_id[len("hardid-cal-"):]
    if not _SOURCES:
        _SOURCES.update({pool_task_id(track, source): source for track in POOL_TRACK for prefix in ("hi", "hu")
                         for source in pool_sources(track, prefix)})
    return _SOURCES.get(task_id)


def reference_dir(source):
    return {"hi": HARDID, "hu": HARDU}.get(source[:2], CALIBRATION_DIR)/"references"


def pool_instances():
    """DiffusionPDE instances of the sealed pool, one per index: secret draws from 200-999 that neither the hidden
    test nor the Hard2 pool uses."""
    from .splits import hidden_instances, pool_instances as hard2_instances
    used = {i for family in X.DATASET_FAMILIES for i in hidden_instances(family)} | set(hard2_instances())
    r = X.rng("instances", "hardid-pool", version=pool_version())
    return tuple(int(i) for i in r.choice(sorted(set(range(200, 1000))-used), POOL, replace=False))


def hardu_pool_instances():
    """DiffusionPDE instances of the Hard-U pool: secret draws from 200-999 that the hidden test, Hard2 and Hard-ID do
    not use."""
    from .splits import hidden_instances, pool_instances as hard2_instances
    used = ({i for family in X.DATASET_FAMILIES for i in hidden_instances(family)} | set(hard2_instances())
            | set(pool_instances()))
    r = X.rng("instances", "hardu-pool", version=pool_version("hu"))
    return tuple(int(i) for i in r.choice(sorted(set(range(200, 1000))-used), POOL, replace=False))


def source_task(source, task_id, split):
    """The hidden-truth task of a pool (hi-) or calibration (hc-) case."""
    from .. import inventory as inv
    from .. import pdebench as pb
    from .. import pdebench_ext as px
    prefix, kind, rest = source.split("-", 2)
    template, index = rest.rsplit("-", 1)
    index, version = int(index), (pool_version(prefix) if prefix in ("hi", "hu") else CALIBRATION)
    if kind == "pb":
        return pb.BenchTask(task_id, pb.CLASS[template], split, tex_spec(template, index, version))
    if kind == "ext":
        klass, _, seconds, _ = px.CASES[template]
        return px.ExtTask(task_id, klass, split, ext_spec(template, index, version), max_seconds=seconds)
    klass, _, _, seconds = inv.FAMILIES[template]
    instance = None
    if template in X.DATASET_FAMILIES:  # calibration: the public calibration instances 110-119
        instance = {"hi": pool_instances, "hu": hardu_pool_instances}[prefix]()[index] if prefix in ("hi", "hu") \
            else 110+index % 10
    return inv.InvTask(task_id, klass, split, inventory_spec(template, index, version, instance), max_seconds=seconds,
                       relative_l2_tolerance=inv.TOLERANCES.get(template, inv.TOLERANCE))


def cases(track, sources, split="test"):
    """Case objects (1 % noise) of pool or calibration sources, under their Hard-ID task ids."""
    from .. import inventory as inv
    from .. import pdebench as pb
    from .. import pdebench_ext as px
    wrap = {"tex": pb.BenchCase, "ext": px.ExtCase, "inventory": inv.InvCase}[track]
    return [wrap(source, source_task(source, pool_task_id(track, source), split)) for source in sources]


def convdiff_reference(spec, axes, nodes=None):
    """u[t, x] of the Hard-ID convection-diffusion family (zero Dirichlet data) on the evaluation grid, with the
    Chebyshev engine of part I case 3d (same equation, data and boundary values)."""
    from .. import equations_bench as eb
    engine = dict(problem="3d", forward=True, a=spec["a"], b=spec["b"], T=spec["T"], x0=spec["x0"],
                  sigma0=spec["sigma0"], v=spec["c"], D=spec["D"], time_lattice=spec["time_lattice"],
                  nodes=nodes or spec["nodes"])
    tt, xx = np.meshgrid(axes["t"], axes["x"], indexing="ij")
    return eb.exact(engine, xx, tt)

"""RSI-PDEbench splits: bench-train, bench-val (public) and bench-test (hidden), drawn from the expanded generator.

Every template of a track appears PER_TEMPLATE[split] times per split, with numbers from expanded.py's samplers
(the same distribution as the 1001-case release), seeded by "rsi-pde-bench-v1:<split>". The hidden test seed also
contains a secret (evaluator_private/bench/secret.txt), so it cannot be regenerated from the public code; its
references live in evaluator_private/bench/references. Case ids are opaque ("case-bt07") and ordered by a hash,
and task ids carry no template name. Variant indices are chosen so that training and validation cases have the
release's nonzero Dirichlet data and boundary-layer amplitude (index 1 and 2 of the samplers).
"""

import hashlib
import json
import math
import secrets as _secrets

from .. import expanded as X
from ..storage import PROJECT_ROOT
from .spec import BENCH_VERSION, PER_TEMPLATE

SECRET = PROJECT_ROOT/"evaluator_private/bench/secret.txt"
SPLIT_NAMES = {"bench-train": "train", "bench-val": "val", "bench-test": "test", "bench-calibration": "calibration"}
TASK_SPLIT = {"train": "evolution", "val": "development", "test": "test", "calibration": "calibration"}
PREFIX = {"train": "bt", "val": "bv", "test": "bh", "calibration": "bc"}
INDICES = {"train": (1,), "val": (2,), "test": (0, 1, 2, 3, 4), "calibration": tuple(range(10))}
# calibration: a public draw of the hardened templates only, to check them with the calibration probes; it is
# never shown to an entrant and never used as test data
HARDENED = {"tex": ("3b", "3c", "6", "9", "11"), "inventory": ("burgers_gauss", "helmholtz"), "ext": ()}
# DiffusionPDE test instances of the dataset-based inventory families: 0-3 earlier splits, 4-23 the 1001 release
INSTANCES = {"train": (100,), "val": (101,), "calibration": tuple(range(110, 120))}  # test: five secret draws
# from 200-999 per family


# Hardening (step 2 of docs/rsi-pde-bench.md): templates that the strongest calibration probes solved on every
# variant of the 1001-case release get harder numbers in the bench splits. The closed forms stay exact.
def harden_tex(problem, values, r):
    sign = math.copysign(1.0, values["v"]) if "v" in values else 1.0
    if problem == "3b":  # thinner boundary layer: |Pe| 50-600 (release 5-150)
        return {**values, "v": sign*X.log_uniform(r, 50.0, 600.0)*values["D"]}
    if problem == "3c":  # |Pe| 50-500 (release 5-120)
        return {**values, "D": 1.0/X.log_uniform(r, 50.0, 500.0)}
    if problem in ("6", "9"):  # low regularity in time: u ~ t^p with p just above alpha (release p >= max(alpha, 0.5))
        return {**values, "p": values["alpha"]+float(r.uniform(0.05, 0.5))}
    if problem == "11":  # the same against the largest order c of alpha(x, t) = c t^2 sin x
        return {**values, "p": values["c"]+float(r.uniform(0.05, 0.5))}
    return values


def harden_inventory(family, variant, r):
    if family == "burgers_gauss":  # sharper fronts: D 0.02-0.05 (release 0.05-0.2)
        return {**variant, "D": float(r.uniform(0.02, 0.05))}
    if family == "helmholtz":  # more oscillatory: k 2.5-4.2, below the first Dirichlet eigenvalue pi*sqrt(2) = 4.44
        return {**variant, "k": float(r.uniform(2.5, 4.2))}
    return variant


def secret(create=False):
    if not SECRET.exists():
        if not create:
            raise FileNotFoundError(f"{SECRET} missing: the hidden test split is evaluator-only")
        SECRET.parent.mkdir(parents=True, exist_ok=True)
        SECRET.write_text(_secrets.token_hex(16)+"\n")
    return SECRET.read_text().strip()


def version(split):
    return f"{BENCH_VERSION}:{split}" + (f":{secret()}" if split == "test" else "")


def templates(track):
    from .. import inventory as inv
    return {"tex": X.TEX_CASES, "ext": X.EXT_CASES, "inventory": list(inv.FAMILIES)}[track]


def hidden_instances(family):
    r = X.rng("instances", family, version=version("test"))
    return tuple(int(i) for i in r.choice(range(200, 1000), PER_TEMPLATE["test"], replace=False))


def task_id(track, split, template, index):
    digest = hashlib.sha256(f"{version(split)}:{track}:{template}:{index}".encode()).hexdigest()[:10]
    return f"bench-{track}-{split}-{digest}"


def tasks(track, split, hide_time_dependence=False):
    """The hidden-truth tasks of one split, with the expanded generator's numbers."""
    from .. import inventory as inv
    from .. import pdebench as pb
    from .. import pdebench_ext as px
    seed, out = version(split), []
    names = HARDENED[track] if split == "calibration" else templates(track)
    for template in names:
        for k, index in enumerate(INDICES[split][:PER_TEMPLATE.get(split, 10)]):
            tid, name = task_id(track, split, template, index), TASK_SPLIT[split]
            if track == "tex":
                spec = X.tex_spec(template, index, version=seed, adjust=harden_tex)
                out.append(pb.BenchTask(tid, pb.CLASS[template], name, spec))
            elif track == "ext":
                klass, _, seconds, _ = px.CASES[template]
                out.append(px.ExtTask(tid, klass, name, X.ext_spec(template, index, version=seed), max_seconds=seconds))
            else:
                instance = (INSTANCES.get(split) or hidden_instances(template))[k] \
                    if template in X.DATASET_FAMILIES else None
                variant = X.inventory_variant(template, X.rng("inventory", template, index, version=seed), index,
                                              version=seed, instance=instance)
                variant = harden_inventory(template, variant, X.rng("adjust", template, index, version=seed))
                klass, _, _, seconds = inv.FAMILIES[template]
                out.append(inv.InvTask(tid, klass, name, inv.make_spec(template, "evolution", variant),
                                       max_seconds=seconds,
                                       relative_l2_tolerance=inv.TOLERANCES.get(template, inv.TOLERANCE)))
    if track == "tex" and hide_time_dependence:
        raise ValueError("RSI-PDEbench poses steady cases as steady (no hidden time dependence)")
    return out


# ---------------------------------------------------------------- Hard and Noisy variants
# 200 hard and 200 easy cases of the 1001-case expanded release, chosen by the calibration probes
# (scripts/bench_select_variants.py, data/bench/variants/selection.json). The Noisy variant poses the easy cases with
# data noise of 50% of the signal RMS. Splits: "<variant>-train", "<variant>-val", "<variant>-test". The expanded
# release is public, so a variant's test cases are held out from the entrant but not sealed.
VARIANT_SELECTION = PROJECT_ROOT/"data/bench/variants/selection.json"
VARIANTS = ("hard", "noisy", "hard2", "hard0", "hardid", "hardu", "ood2", "ood2r")
VARIANT_PREFIX = {"hard": {"train": "ht", "val": "hv", "test": "hh"}, "noisy": {"train": "nt", "val": "nv", "test": "nh"},
                  "hard2": {"train": "gt", "val": "gv", "test": "gh"}, "hard0": {"train": "zt", "val": "zv", "test": "zh"},
                  "hardid": {"train": "it", "val": "iv", "test": "ih"}, "hardu": {"train": "ut", "val": "uv", "test": "uh"},
                  "ood2": {"train": "ot", "val": "ov", "test": "oh"},
                  "ood2r": {"train": "rt", "val": "rv", "test": "rh"}}
_SELECTION = {}
# Full0 (2026-10-31): the full benchmark's own cases (same task ids, so the same sample points and references) with
# noise-free data samples; the task text is unchanged, as for Hard0. Splits full0-train, full0-val, full0-test.
FULL0_PREFIX = {"train": "ft", "val": "fv", "test": "fh"}

# Hard2 (2026-10-29): the Hard rule applied to a fresh, sealed draw. A pool of 20 cases per template of parts 1-3
# (840: the release's distribution and indices, no hardening) from a secret seed, with secret DiffusionPDE instances,
# is solved by the same four calibration probes (scripts/bench_calibrate.py --tracks tex-h2 ext-h2 inventory-h2), and
# the same ranking and split pick its 200 cases (scripts/bench_select_variants.py --pool hard2). The pool's seed,
# instances, references, calibration rows and selection are evaluator-only (evaluator_private/bench/hard2); entrants
# get the training and validation views as for every variant.
HARD2 = PROJECT_ROOT/"evaluator_private/bench/hard2"
POOL_TRACK = {"tex": "pb", "ext": "ext", "inventory": "inv"}  # pool case ids: h2-<pb|ext|inv>-<template>-<index>


def variant_selection():
    if not _SELECTION:
        _SELECTION.update(json.loads(VARIANT_SELECTION.read_text()))
        if (HARD2/"selection.json").exists():
            _SELECTION["variants"].update(json.loads((HARD2/"selection.json").read_text())["variants"])
        from .hardid import selection_path  # Hard-ID (2026-10-31): sealed, selected by scripts/build_hardid.py
        if selection_path().exists():
            _SELECTION["variants"].update(json.loads(selection_path().read_text())["variants"])
        from .hardid import hardu_selection_path  # Hard-U (2026-11-01): docs/hard-u-spec.md
        if hardu_selection_path().exists():
            _SELECTION["variants"].update(json.loads(hardu_selection_path().read_text())["variants"])
        from .ood2 import OOD2  # OOD-2 (2026-11-02): docs/ood2-spec.md
        if (OOD2/"selection.json").exists():
            _SELECTION["variants"].update(json.loads((OOD2/"selection.json").read_text())["variants"])
        from .ood2r import selection_path as ood2r_selection_path  # OOD-2 revised (2026-11-03): docs/ood2r-spec.md
        if ood2r_selection_path().exists():
            _SELECTION["variants"].update(json.loads(ood2r_selection_path().read_text())["variants"])
        # Hard0 (2026-10-29): the Hard cases and splits with noise-free data samples (noise fraction 0)
        _SELECTION["variants"]["hard0"] = {**_SELECTION["variants"]["hard"], "noise_fraction": 0.0}
    return _SELECTION


def variant_task_id(variant, track, split, source):
    if variant in ("hardid", "hardu"):  # sealed, one id whatever split the case lands in: R4 runs before the split
        from .hardid import pool_task_id
        return pool_task_id(track, source)
    if variant == "hard0":  # the Hard tasks themselves, so parts 1 and 2 (seeded by task id) sample the same points
        variant = "hard"
    if variant == "ood2r" and source.startswith("x-"):  # old Hard's own cases keep old Hard's task ids, as Hard0's
        variant = "hard"
    salt = f":{secret()}" if variant in ("hard2", "ood2", "ood2r") else ""  # sealed: the id does not reveal its pool case
    digest = hashlib.sha256(f"rsi-pdebench-variants-v1:{variant}:{source}{salt}".encode()).hexdigest()[:10]
    return f"{variant}-{track}-{split}-{digest}"


def pool_version():
    return f"{BENCH_VERSION}:hard2-pool:{secret()}"


def pool_instances():
    """DiffusionPDE instances of the Hard2 pool, one per index as in the release: secret draws from 200-999 that the
    hidden test does not use."""
    used = {i for family in X.DATASET_FAMILIES for i in hidden_instances(family)}
    r = X.rng("instances", "hard2-pool", version=pool_version())
    return tuple(int(i) for i in r.choice(sorted(set(range(200, 1000))-used), X.COUNTS["pdebench"], replace=False))


def source_task(source, task_id, split):
    """The hidden-truth task of a release case (x-...) or a Hard2 pool case (h2-...), under the given id and split."""
    from .. import inventory as inv
    from .. import pdebench as pb
    from .. import pdebench_ext as px
    if source.startswith(("hi-", "hc-", "hu-")):  # Hard-ID and Hard-U pools, and the public calibration draw
        from .hardid import source_task as hardid_task
        return hardid_task(source, task_id, split)
    pool, ood2 = source.startswith("h2-"), source.startswith("o2-")  # o2-: the OOD-2 shifted pool (bench/ood2.py)
    kind, rest = source.split("-", 2)[1:]
    template, index = rest.rsplit("-", 1)
    if ood2:
        from . import ood2 as O
    index, seed = int(index), (pool_version() if pool else O.pool_version() if ood2 else X.VERSION)
    if kind == "pb":
        return pb.BenchTask(task_id, pb.CLASS[template], split, X.tex_spec(template, index, version=seed))
    if kind == "ext":
        klass, _, seconds, _ = px.CASES[template]
        return px.ExtTask(task_id, klass, split, X.ext_spec(template, index, version=seed), max_seconds=seconds)
    klass, _, _, seconds = inv.FAMILIES[template]
    instance = ((pool_instances() if pool else O.pool_instances())[index]
                if (pool or ood2) and template in X.DATASET_FAMILIES else None)
    values = X.inventory_variant(template, X.rng("inventory", template, index, version=seed), index, version=seed,
                                 instance=instance)
    return inv.InvTask(task_id, klass, split, inv.make_spec(template, "evolution", values), max_seconds=seconds,
                       relative_l2_tolerance=inv.TOLERANCES.get(template, inv.TOLERANCE))


def pool_cases(track):
    """The Hard2 pool's cases of one track (evaluator-only), with the release's per-index split names."""
    from .. import inventory as inv
    from .. import pdebench as pb
    from .. import pdebench_ext as px
    wrap, count = {"tex": pb.BenchCase, "ext": px.ExtCase, "inventory": inv.InvCase}[track], X.COUNTS["pdebench"]
    sources = [f"h2-{POOL_TRACK[track]}-{template}-{index:02d}" for template in templates(track) for index in range(count)]
    return [wrap(source, source_task(source, source, X.split_of(int(source[-2:]), count))) for source in sources]


def variant_source(task_id):
    """The expanded-release case id behind a variant task id (its references are the expanded case's), or None."""
    if not task_id.startswith(tuple(f"{v}-" for v in VARIANTS)):
        return None
    if task_id.startswith(("hardid-", "hardu-")):  # every pool case, selected or not (R4 reads their references)
        from .hardid import task_source
        return task_source(task_id)
    if "_sources" not in _SELECTION:
        _SELECTION["_sources"] = {
            variant_task_id(variant, track, split, source): source
            for variant, value in variant_selection()["variants"].items()
            for track, parts in value["splits"].items() for split, items in parts.items() for source in items}
    return _SELECTION["_sources"].get(task_id)


def variant_tasks(variant, track, split):
    return [source_task(source, variant_task_id(variant, track, split, source), TASK_SPLIT[split])
            for source in variant_selection()["variants"][variant]["splits"][track][split]]


def bench_cases(track, split, noise_fraction, hide_time_dependence=False):
    from .. import inventory as inv
    from .. import pdebench as pb
    from .. import pdebench_ext as px
    variant, _, part = split.partition("-")
    if variant == "full0":
        if part not in ("train", "val", "test"):
            raise ValueError("Full0 splits are full0-train, full0-val and full0-test")
        items = sorted(tasks(track, part, hide_time_dependence),
                       key=lambda t: hashlib.sha256(f"{BENCH_VERSION}:{t.task_id}".encode()).hexdigest())
        case = {"tex": pb.BenchCase, "ext": px.ExtCase, "inventory": inv.InvCase}[track]
        return [case(f"case-{FULL0_PREFIX[part]}{i:02d}", task, 0.0) for i, task in enumerate(items)]
    if variant in VARIANTS:
        if part not in ("train", "val", "test"):
            raise ValueError(f"variant splits are {variant}-train, {variant}-val and {variant}-test")
        noise = variant_selection()["variants"][variant]["noise_fraction"]
        items = sorted(variant_tasks(variant, track, part),
                       key=lambda t: hashlib.sha256(f"{BENCH_VERSION}:{t.task_id}".encode()).hexdigest())
        case = {"tex": pb.BenchCase, "ext": px.ExtCase, "inventory": inv.InvCase}[track]
        return [case(f"case-{VARIANT_PREFIX[variant][part]}{i:02d}", task,
                     noise_fraction if noise is None else noise) for i, task in enumerate(items)]
    if split not in SPLIT_NAMES:
        raise ValueError(f"RSI-PDEbench splits are {tuple(SPLIT_NAMES)} and <hard|noisy|hard0|hardid|hardu|full0>-<train|val|test>")
    split = SPLIT_NAMES[split]
    items = sorted(tasks(track, split, hide_time_dependence),
                   key=lambda t: hashlib.sha256(f"{BENCH_VERSION}:{t.task_id}".encode()).hexdigest())
    case = {"tex": pb.BenchCase, "ext": px.ExtCase, "inventory": inv.InvCase}[track]
    return [case(f"case-{PREFIX[split]}{i:02d}", task, noise_fraction) for i, task in enumerate(items)]

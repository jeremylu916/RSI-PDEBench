"""OOD-2 (docs/ood2-spec.md): Hard2's 200 cases, re-split by a per-template
coefficient coin and posed noise-free, plus the 100 hardest cases of a sealed shifted pool, ranked by the four
calibration probes as Hard2 was. Everything about the pool is evaluator-only (evaluator_private/bench/ood2).

Coefficient shift: each template's main coefficient (MAIN, as Hard2's generator draws it) has its range split at the
midpoint, geometric for log-uniform ranges. A coin from the bench secret picks the held-out half per template;
training and validation cases come only from the other half. Shifted pool: for each template that keeps a training
case, cases of Hard2's generator from a sealed stream, kept in order when the coefficient falls in the held-out half,
until POOL_PER_TEMPLATE per template.
"""

import collections
import functools
import hashlib
import json
import math

from .. import expanded as X
from ..storage import PROJECT_ROOT
from .spec import BENCH_VERSION

OOD2 = PROJECT_ROOT/"evaluator_private/bench/ood2"
POOL_PER_TEMPLATE = 20
MAX_INDEX = 200  # a template's stream ends here; a held-out half that rare would stop the build
SHIFTED = 100
TRACKS = ("tex", "ext", "inventory")
POOL_TRACK = {"tex": "pb", "ext": "ext", "inventory": "inv"}  # pool ids: o2-<pb|ext|inv>-<template>-<index:03d>
L, U = True, False
# template -> (spec key, low, high, log-uniform): the main coefficient as src/pde_rsi/expanded.py and inventory.py draw
# it ("pe": the Péclet number |v|/D of 3b and 3c; template 9's D and 14b's mobility are fixed, so its fractional order
# and its interface width are the coefficients that vary)
MAIN = {
    "tex": {"1a": ("D", 0.05, 1.0, L), "1b": ("D", 0.3, 3.0, L), "1c": ("D", 0.3, 3.0, L), "2a": ("D", 0.05, 1.0, L),
            "2b": ("D", 0.05, 0.5, L), "2c": ("D", 0.05, 0.5, L), "3a": ("D", 0.05, 1.0, L),
            "3b": ("pe", 5.0, 150.0, L), "3c": ("pe", 5.0, 120.0, L), "3d": ("D", 0.005, 0.03, U),
            "4a": ("D", 0.05, 0.5, U), "4b": ("D", 0.005/math.pi, 0.03/math.pi, U), "4c": ("D", 0.005, 0.03, L),
            "5": ("D", 0.1, 1.0, U), "6": ("alpha", 0.2, 0.9, U), "7": ("D", 0.05, 1.0, L),
            "8": ("D", 0.05, 1.0, L), "9": ("alpha", 0.2, 0.9, U)},
    "ext": {"13a": ("nu", 0.005, 0.1, L), "14a": ("M", 0.5, 1.5, U), "14b": ("eps", 0.1, 0.16, U),
            "15a": ("c", 0.5, 2.0, U), "15b": ("c", 0.5, 2.0, U), "16a": ("k", 0.5, 2.9, U),
            "16b": ("k", 5.0, 14.0, U)},
    "inventory": {"burgers_gauss": ("D", 0.05, 0.2, U), "convdiff": ("D", 0.5, 1.5, U),
                  "helmholtz": ("k", 0.5, 2.0, U), "ns": ("D", 5e-4, 2e-3, U), "kolmogorov": ("D", 7e-4, 1.5e-3, U),
                  "allen_cahn": ("lam", 0.6, 1.0, U), "adr": ("lam", 0.3, 0.6, U)},
}


def template_of(source):
    """h2-pb-1a-03 -> 1a, o2-inv-burgers_gauss-011 -> burgers_gauss."""
    return source.split("-", 2)[2].rsplit("-", 1)[0]


def track_of(source):
    return {"pb": "tex", "ext": "ext", "inv": "inventory"}[source.split("-", 2)[1]]


def coefficient(track, template, spec):
    key = MAIN[track][template][0]
    return abs(spec["v"])/spec["D"] if key == "pe" else float(spec[key])


def half(track, template, value):
    _, low, high, log = MAIN[track][template]
    middle = math.sqrt(low*high) if log else (low+high)/2
    return "low" if value < middle else "high"


def held_out_half(track, template):
    """The half that gives the template's shifted test cases: a coin from the bench secret, per template."""
    from .splits import secret
    coin = X.rng("ood2-shift", track, template, version=f"{BENCH_VERSION}:ood2-shift:{secret()}").integers(2)
    return ("low", "high")[int(coin)]


def training_half(track, template):
    return "high" if held_out_half(track, template) == "low" else "low"


@functools.lru_cache(maxsize=None)
def source_half(source):
    from .splits import source_task
    track, template = track_of(source), template_of(source)
    return half(track, template, coefficient(track, template, source_task(source, source, "evolution").spec))


def pool_version():
    from .splits import secret
    return f"{BENCH_VERSION}:ood2-pool:{secret()}"


@functools.lru_cache(maxsize=None)
def pool_instances():
    """DiffusionPDE instances of the shifted pool, one per stream index: secret draws from 200-999 that neither the
    hidden test nor the Hard2, Hard-ID or Hard-U pools use."""
    from .hardid import hardu_pool_instances, pool_instances as hardid_instances
    from .splits import hidden_instances, pool_instances as hard2_instances
    used = ({i for family in X.DATASET_FAMILIES for i in hidden_instances(family)} | set(hard2_instances())
            | set(hardid_instances()) | set(hardu_pool_instances()))
    r = X.rng("instances", "ood2-pool", version=pool_version())
    return tuple(int(i) for i in r.choice(sorted(set(range(200, 1000))-used), MAX_INDEX, replace=False))


def hard2_selection():
    from .splits import HARD2
    return json.loads((HARD2/"selection.json").read_text())["variants"]["hard2"]


def hard2_order(sources):
    """Hard2's fixed order within a template (scripts/bench_select_variants.py split)."""
    return sorted(sources, key=lambda c: hashlib.sha256(f"rsi-pdebench-variants:{c}".encode()).hexdigest())


def resplit():
    """Hard2's 200 cases re-split by the coins: per template, its cases in the training half give 1 training case, then
    1 validation case, the rest test, in Hard2's order; its cases in the held-out half are test cases. Returns
    ({track: {train, val, test}}, sorted seen templates [(track, template)])."""
    by_template = collections.defaultdict(list)
    for track, parts in hard2_selection()["splits"].items():
        for sources in parts.values():
            for source in sources:
                by_template[(track, template_of(source))].append(source)
    out, seen = {track: {"train": [], "val": [], "test": []} for track in TRACKS}, []
    for (track, template), sources in sorted(by_template.items()):
        inside = [s for s in hard2_order(sources) if source_half(s) == training_half(track, template)]
        out[track]["train"] += inside[:1]
        out[track]["val"] += inside[1:2]
        out[track]["test"] += inside[2:]+[s for s in hard2_order(sources) if s not in inside]
        if inside:
            seen.append((track, template))
    return out, seen


@functools.lru_cache(maxsize=None)
def pool_sources(track):
    """The shifted pool of one track: per seen template, stream indices in order, kept while the main coefficient
    falls in the held-out half, until POOL_PER_TEMPLATE."""
    from .splits import source_task
    sources = []
    for seen_track, template in resplit()[1]:
        if seen_track != track:
            continue
        kept = []
        for index in range(MAX_INDEX):
            source = f"o2-{POOL_TRACK[track]}-{template}-{index:03d}"
            value = coefficient(track, template, source_task(source, source, "evolution").spec)
            if half(track, template, value) == held_out_half(track, template):
                kept.append(source)
                if len(kept) == POOL_PER_TEMPLATE:
                    break
        if len(kept) < POOL_PER_TEMPLATE:
            raise RuntimeError(f"{track}/{template}: only {len(kept)} held-out cases in {MAX_INDEX} stream indices")
        sources += kept
    return tuple(sources)


def pool_cases(track):
    """The shifted pool's cases of one track (evaluator-only), as calibration and references see them."""
    from .. import inventory as inv
    from .. import pdebench as pb
    from .. import pdebench_ext as px
    from .splits import source_task
    wrap = {"tex": pb.BenchCase, "ext": px.ExtCase, "inventory": inv.InvCase}[track]
    return [wrap(source, source_task(source, source, "evolution")) for source in pool_sources(track)]


def rank(calibration_rows):
    """{source: {"passes", "mean_error"}} -> sources from hardest: fewest probe passes, then the highest mean capped
    relative L2 (the Hard rule, scripts/bench_select_variants.py), then the source id."""
    return sorted(calibration_rows, key=lambda c: (calibration_rows[c]["passes"], -calibration_rows[c]["mean_error"], c))


def selection(calibration_rows):
    """The OOD-2 selection: the re-split 200 and the SHIFTED hardest pool cases as test cases."""
    splits_, seen = resplit()
    pool = {s for track in TRACKS for s in pool_sources(track)}
    missing = sorted(pool-set(calibration_rows))
    if missing:
        raise SystemExit(f"{len(missing)} pool cases lack calibration rows, e.g. {missing[:3]}")
    shifted = rank({s: calibration_rows[s] for s in pool})[:SHIFTED]
    for source in shifted:
        splits_[track_of(source)]["test"].append(source)
    hard2 = [s for parts in hard2_selection()["splits"].values() for v in parts.values() for s in v]
    return {"noise_fraction": 0.0, "cases": len(hard2)+len(shifted), "complete": True, "splits": splits_,
            "test_groups": {"hard2": sorted(s for track in TRACKS for s in splits_[track]["test"] if s.startswith("h2-")),
                            "shifted": sorted(shifted)},
            "held_out_half": {f"{track}/{template}": held_out_half(track, template)
                              for track in TRACKS for template in sorted({template_of(s) for s in hard2}
                                                                         & set(MAIN[track]))},
            "seen_templates": [f"{track}/{template}" for track, template in seen],
            "shifted_probe_passes": dict(collections.Counter(calibration_rows[s]["passes"] for s in shifted)),
            "shifted_templates": dict(collections.Counter(f"{track_of(s)}/{template_of(s)}" for s in shifted))}

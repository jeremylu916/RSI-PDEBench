"""OOD-2, revised (docs/ood2r-spec.md): old Hard's cases as old Hard posed them (1%
noise, its level not given) under the coefficient shift of Hard-U's rule U6, plus five shifted test cases per seen
template. It replaces OOD-2 (bench/ood2.py, built on Hard2's cases), which stays sealed as it was.

Coefficient shift: OOD-2's main coefficients, halves and per-template coin (bench/ood2.py MAIN, half, held_out_half),
with the main coefficient of the three templates old Hard trains on that Hard2's re-split did not: 10 and 11 (c, the
amplitude of the variable fractional order) and 2-D Burgers (cx, the x transport coefficient).

- Test: old Hard's 151 test cases, unchanged. Old Hard's own cases keep old Hard's task ids (bench/splits.py
  variant_task_id), so they are posed with the same samples and noise.
- Training and validation: old Hard's 49, except the 28 whose main coefficient lies in the held-out half. Each of
  these is replaced, in its split, by a fresh case of its template from OOD-2's sealed stream (o2-): the first stream
  indices whose coefficient lies in the training half. The shifted pool takes the held-out half, so the two never meet.
- Shifted: per seen template (an old Hard training case and a main coefficient: 27), the 5 cases of its 20-case pool
  that the four calibration probes fail most (old Hard's ranking, bench/ood2.py rank). The pool is OOD-2's rule (the
  first 20 stream indices in the held-out half), so for the 22 templates OOD-2 pooled it is OOD-2's pool and its
  calibration rows; the other five (9, 10, 11, 16a, 2-D Burgers) are pooled, referenced and calibrated here.
No entrant's results enter any choice. Everything about the build is evaluator-only (evaluator_private/bench/ood2r);
the new cases' references sit with OOD-2's (evaluator_private/bench/ood2/references), where the evaluators read o2-
cases from.
"""

import collections
import functools
import json

from ..storage import PROJECT_ROOT
from . import ood2 as O

OOD2R = PROJECT_ROOT/"evaluator_private/bench/ood2r"
VARIANT = "ood2r"
SHIFTED_PER_TEMPLATE = 5
NOISE_FRACTION = 0.01  # old Hard's: the protocols' default (pdebench.NOISE_FRACTION)
TRACKS = O.TRACKS
MAIN = {track: dict(table) for track, table in O.MAIN.items()}
MAIN["tex"].update({"10": ("c", 0.3, 1.35, False), "11": ("c", 0.2, 0.95, False)})  # expanded.tex_spec
MAIN["inventory"]["burgers2d"] = ("cx", 0.75, 1.05, False)  # inventory.make_spec: cx = 0.90+0.15*xi, xi in [-1, 1]


def template_of(source):
    """x-pb-10-16 -> 10, o2-inv-burgers2d-007 -> burgers2d."""
    return source.split("-", 2)[2].rsplit("-", 1)[0]


def coefficient(track, template, spec):
    key = MAIN[track][template][0]
    return abs(spec["v"])/spec["D"] if key == "pe" else float(spec[key])


def half(track, template, value):
    _, low, high, log = MAIN[track][template]
    middle = (low*high)**0.5 if log else (low+high)/2
    return "low" if value < middle else "high"


@functools.lru_cache(maxsize=None)
def source_value(source):
    from .splits import source_task
    track, template = O.track_of(source), template_of(source)
    return coefficient(track, template, source_task(source, source, "evolution").spec)


def source_half(source):
    track, template = O.track_of(source), template_of(source)
    return half(track, template, source_value(source))


@functools.lru_cache(maxsize=None)
def stream(track, template, side):
    """OOD-2's sealed stream of one template, in order, kept where the main coefficient lies in the given half."""
    out = []
    for index in range(O.MAX_INDEX):
        source = f"o2-{O.POOL_TRACK[track]}-{template}-{index:03d}"
        if source_half(source) == side:
            out.append(source)
    return tuple(out)


def pool(track, template):
    """A seen template's shifted pool: the first 20 stream cases in the held-out half (OOD-2's rule)."""
    out = stream(track, template, O.held_out_half(track, template))[:O.POOL_PER_TEMPLATE]
    if len(out) < O.POOL_PER_TEMPLATE:
        raise RuntimeError(f"{track}/{template}: only {len(out)} held-out cases in {O.MAX_INDEX} stream indices")
    return out


def old_hard():
    from .splits import variant_selection
    return variant_selection()["variants"]["hard"]["splits"]


@functools.lru_cache(maxsize=None)
def build():
    """({track: {train, val, test}}, seen templates [(track, template)], {replaced old Hard case: its replacement})."""
    hard = old_hard()
    splits_ = {track: {"train": [], "val": [], "test": list(hard[track]["test"])} for track in TRACKS}
    replace = collections.defaultdict(list)
    for track in TRACKS:
        for split in ("train", "val"):
            for source in sorted(hard[track][split]):
                template = template_of(source)
                if template in MAIN[track] and source_half(source) != O.training_half(track, template):
                    replace[(track, template)].append((split, source))
                else:
                    splits_[track][split].append(source)
    replacements = {}
    for (track, template), items in sorted(replace.items()):
        fresh = stream(track, template, O.training_half(track, template))
        if len(fresh) < len(items):
            raise RuntimeError(f"{track}/{template}: {len(fresh)} training-half stream cases for {len(items)}")
        for (split, source), new in zip(items, fresh):
            splits_[track][split].append(new)
            replacements[source] = new
    seen = sorted((track, template) for track in TRACKS
                  for template in {template_of(s) for s in hard[track]["train"]} if template in MAIN[track])
    return splits_, tuple(seen), replacements


def pool_sources(track, new_only=False):
    """The shifted pools of one track's seen templates; new_only: those OOD-2 did not pool (to be calibrated here)."""
    covered = {(O.track_of(s), O.template_of(s)) for t in TRACKS for s in O.pool_sources(t)} if new_only else set()
    return tuple(s for seen_track, template in build()[1] if seen_track == track and (track, template) not in covered
                 for s in pool(track, template))


def new_sources(track):
    """The o2- cases this build adds to OOD-2's pool: replacements and the new templates' pools (references)."""
    replacements = sorted(s for s in build()[2].values() if O.track_of(s) == track)
    return tuple(replacements)+pool_sources(track, new_only=True)


def cases(sources):
    """Evaluator-only cases of pool sources, as calibration and references see them (bench/ood2.py pool_cases)."""
    from .. import inventory as inv
    from .. import pdebench as pb
    from .. import pdebench_ext as px
    from .splits import source_task
    return [{"tex": pb.BenchCase, "ext": px.ExtCase, "inventory": inv.InvCase}[O.track_of(s)](
        s, source_task(s, s, "evolution")) for s in sources]


def calibration_paths(track, probe):
    """OOD-2's rows for the pools it built, then this build's for the new templates' pools."""
    return O.OOD2/"calibration"/track/f"{probe}.jsonl", OOD2R/"calibration"/track/f"{probe}.jsonl"


def selection(calibration_rows):
    """The revised OOD-2 selection from {pool source: {"passes", "mean_error"}} (four probes each)."""
    splits_, seen, replacements = build()
    shifted = []
    for track, template in seen:
        candidates = pool(track, template)
        missing = [s for s in candidates if s not in calibration_rows]
        if missing:
            raise SystemExit(f"{track}/{template}: {len(missing)} pool cases lack calibration rows, e.g. {missing[:2]}")
        shifted += O.rank({s: calibration_rows[s] for s in candidates})[:SHIFTED_PER_TEMPLATE]
    for source in shifted:
        splits_[O.track_of(source)]["test"].append(source)
    hard = old_hard()
    return {"noise_fraction": NOISE_FRACTION,
            "cases": sum(len(v) for parts in splits_.values() for v in parts.values()), "complete": True,
            "splits": splits_,
            "test_groups": {"old_hard": sorted(s for track in TRACKS for s in hard[track]["test"]),
                            "shifted": sorted(shifted)},
            "old_hard_test_held_out_half": sorted(
                s for track in TRACKS for s in hard[track]["test"] if template_of(s) in MAIN[track]
                and (O.track_of(s), template_of(s)) in seen and source_half(s) == O.held_out_half(O.track_of(s), template_of(s))),
            "replacements": replacements,
            "held_out_half": {f"{track}/{template}": O.held_out_half(track, template) for track, template in seen},
            "seen_templates": [f"{track}/{template}" for track, template in seen],
            "shifted_probe_passes": dict(collections.Counter(calibration_rows[s]["passes"] for s in shifted)),
            "shifted_templates": dict(collections.Counter(f"{O.track_of(s)}/{template_of(s)}" for s in shifted))}


def selection_path():
    return OOD2R/"selection.json"


def load_selection():
    return json.loads(selection_path().read_text())["variants"][VARIANT]

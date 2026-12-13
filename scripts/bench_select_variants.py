"""RSI-PDEbench Hard and Noisy variants: pick 200 hard and 200 easy cases of the 1001-case expanded release.

Difficulty comes only from the calibration probes (data/bench/calibration/<track>/<probe>.jsonl: four fixed solvers
from earlier runs, no model calls, no hidden-test data). Parts 1-3 (tracks tex, ext, inventory: 840 cases) are
eligible; the manufactured code-protocol suites are a different task format and are left out.
  hard: fewest probe passes, ties broken by the highest mean capped relative L2;
  easy (Noisy variant): most probe passes, then the lowest mean relative L2 (all 173 cases that every probe passes,
        then the easiest that three pass); the Noisy variant poses these with data noise
        of 50% of the signal RMS (the Full benchmark uses 1%).
Each template's selected cases are split by a fixed hash: one training case and one validation case when the template
has at least three, the rest are the variant's test cases (two: one training, one test; one: test only).
Writes data/bench/variants/selection.json.
    python scripts/bench_select_variants.py
"""
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT/"data/bench/calibration"
OUT = ROOT/"data/bench/variants/selection.json"
TRACKS = ("tex", "ext", "inventory")
PROBES = ("v2-rsi-opus55", "v2-rsi-gpt55", "claude-code-opus55", "codex-gpt55")
SIZE = 200
NOISE = {"hard": None, "noisy": 0.5}  # None: the benchmark's own data noise (1%)


def template_of(case_id):
    """x-pb-1a-03 -> 1a, x-ext-ks_manufactured-07 -> ks_manufactured, x-inv-burgers_gauss-11 -> burgers_gauss."""
    return case_id.split("-", 2)[2].rsplit("-", 1)[0]


def load(cal=CAL):
    cases = {}
    for track in TRACKS:
        for probe in PROBES:
            path = cal/track/f"{probe}.jsonl"
            for line in path.read_text().splitlines():
                row = json.loads(line)
                item = cases.setdefault(row["case_id"], {"track": track, "template": template_of(row["case_id"]),
                                                          "passes": 0, "errors": [], "probes": 0})
                item["probes"] += 1
                item["passes"] += bool(row.get("passed"))
                error = row.get("relative_l2")
                item["errors"].append(1.0 if error is None or row.get("status") != "ok" else min(float(error), 1.0))
    missing = [c for c, v in cases.items() if v["probes"] != len(PROBES)]
    if missing:
        raise SystemExit(f"{len(missing)} cases lack a probe result, e.g. {missing[:3]}: finish the calibration first")
    for item in cases.values():
        item["mean_error"] = sum(item["errors"])/len(item["errors"])
    return cases


def split(selected, cases):
    """{track: {train, val, test}} by template, ordered by a fixed hash within each template."""
    by_template = collections.defaultdict(list)
    for case in selected:
        by_template[(cases[case]["track"], cases[case]["template"])].append(case)
    out = {track: {"train": [], "val": [], "test": []} for track in TRACKS}
    for (track, _), items in sorted(by_template.items()):
        items.sort(key=lambda c: hashlib.sha256(f"rsi-pdebench-variants:{c}".encode()).hexdigest())
        if len(items) >= 3:
            out[track]["train"].append(items[0])
            out[track]["val"].append(items[1])
            out[track]["test"] += items[2:]
        elif len(items) == 2:
            out[track]["train"].append(items[0])
            out[track]["test"].append(items[1])
        else:
            out[track]["test"] += items
    return out


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=("release", "hard2"), default="release",
                        help="hard2: the Hard rule on the sealed Hard2 pool (evaluator_private/bench/hard2)")
    if parser.parse_args().pool == "hard2":
        return select_hard2()
    cases = load()
    ranked_hard = sorted(cases, key=lambda c: (cases[c]["passes"], -cases[c]["mean_error"], c))
    ranked_easy = sorted(cases, key=lambda c: (-cases[c]["passes"], cases[c]["mean_error"], c))
    out = {"version": "rsi-pdebench-variants-v1", "source": "expanded-1001-v1 parts 1-3, calibration probes " +
           ", ".join(PROBES), "variants": {}}
    for name, picked in (("hard", ranked_hard[:SIZE]), ("noisy", ranked_easy[:SIZE])):
        parts = split(picked, cases)
        out["variants"][name] = {
            "noise_fraction": NOISE[name], "cases": SIZE, "splits": parts,
            "probe_passes": dict(collections.Counter(cases[c]["passes"] for c in picked)),
            "templates": dict(collections.Counter(cases[c]["template"] for c in picked))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1)+"\n")
    for name, value in out["variants"].items():
        sizes = {t: {s: len(v) for s, v in d.items()} for t, d in value["splits"].items()}
        print(name, "templates", len(value["templates"]), "probe passes", value["probe_passes"], sizes)


def select_hard2():
    """The same ranking and split on the sealed pool; writes evaluator_private/bench/hard2/selection.json."""
    from pde_rsi.bench.splits import HARD2
    cases = load(HARD2/"calibration")
    picked = sorted(cases, key=lambda c: (cases[c]["passes"], -cases[c]["mean_error"], c))[:SIZE]
    value = {"noise_fraction": NOISE["hard"], "cases": SIZE, "splits": split(picked, cases),
             "probe_passes": dict(collections.Counter(cases[c]["passes"] for c in picked)),
             "templates": dict(collections.Counter(cases[c]["template"] for c in picked))}
    out = {"version": "rsi-pdebench-variants-v1", "source": "hard2 sealed pool (840 cases of parts 1-3), calibration "
           "probes " + ", ".join(PROBES), "variants": {"hard2": value}}
    (HARD2/"selection.json").write_text(json.dumps(out, indent=1)+"\n")
    print("hard2 templates", len(value["templates"]), "probe passes", value["probe_passes"],
          {t: {s: len(v) for s, v in d.items()} for t, d in value["splits"].items()})


if __name__ == "__main__":
    main()

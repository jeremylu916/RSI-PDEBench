"""OOD-2, revised (docs/ood2r-spec.md): the build's progress, and the final selection with its commitment.

    python scripts/build_ood2r.py status
    python scripts/build_ood2r.py select      (once every seen template's pool has its four calibration rows)

The new o2- cases' references come from scripts/build_expanded_references.py --source ood2r, the new templates' pool
rows from scripts/bench_calibrate.py --tracks tex-o2r ext-o2r inventory-o2r; the 22 templates OOD-2 pooled keep
OOD-2's references and rows. select writes evaluator_private/bench/ood2r/selection.json and docs/ood2r-commitment.json,
which holds hashes only (the secret, the held-out halves, the pools, the replacements, the selection and the generator
sources), so it can be published before the first run without revealing a case.
"""

from datetime import datetime
import hashlib
import json
import sys

from pde_rsi import inventory as inv
from pde_rsi import pdebench_ext as px
from pde_rsi.bench import ood2 as O
from pde_rsi.bench import ood2r as R
from pde_rsi.storage import PROJECT_ROOT

PROBES = ("v2-rsi-opus55", "v2-rsi-gpt55", "claude-code-opus55", "codex-gpt55")  # as scripts/bench_select_variants.py
COMMITMENT = PROJECT_ROOT/"docs/ood2r-commitment.json"
GENERATOR_SOURCES = ("docs/ood2r-spec.md", "src/pde_rsi/bench/ood2r.py", "src/pde_rsi/bench/ood2.py",
                     "src/pde_rsi/bench/splits.py", "src/pde_rsi/expanded.py", "src/pde_rsi/pdebench.py",
                     "src/pde_rsi/pdebench_ext.py", "src/pde_rsi/inventory.py", "src/pde_rsi/equations_bench.py",
                     "src/pde_rsi/equations_ext.py", "src/pde_rsi/equations_inventory.py", "scripts/build_ood2r.py",
                     "scripts/bench_calibrate.py")


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else json.dumps(data, sort_keys=True).encode()).hexdigest()


def calibration_rows():
    """{pool source: {"passes", "mean_error"}} for the cases with all four probes (errors capped at 1, a failed run
    counts as 1), read from OOD-2's rows and this build's, as scripts/build_ood2.py reads them."""
    out = {}
    for track in R.TRACKS:
        for probe in PROBES:
            for path in R.calibration_paths(track, probe):
                for line in (path.read_text().splitlines() if path.exists() else []):
                    row = json.loads(line)
                    item = out.setdefault(row["case_id"], {"passes": 0, "errors": [], "probes": set()})
                    if probe in item["probes"]:  # a resumed calibration may repeat a row
                        continue
                    item["probes"].add(probe)
                    item["passes"] += bool(row.get("passed"))
                    error = row.get("relative_l2")
                    item["errors"].append(1.0 if error is None or row.get("status") != "ok" else min(float(error), 1.0))
    return {case: {"passes": v["passes"], "mean_error": sum(v["errors"])/len(v["errors"])}
            for case, v in out.items() if len(v["probes"]) == len(PROBES)}


def has_reference(source):
    """ext 12b/14b and every part III case need a computed reference; the others have closed forms."""
    track = O.track_of(source)
    if track == "tex" or (track == "ext" and R.template_of(source) not in ("12b", "14b")):
        return True
    case = R.cases([source])[0]
    return (px.reference_path(case.truth) if track == "ext" else inv.reference_path(case.truth)).exists()


def status():
    rows = calibration_rows()
    report = {}
    for track in R.TRACKS:
        pool = [s for t, k in R.build()[1] if t == track for s in R.pool(t, k)]
        new = R.new_sources(track)
        report[track] = {"pool": len(pool), "calibrated": sum(s in rows for s in pool), "new_cases": len(new),
                         "new_references": sum(has_reference(s) for s in new)}
    report["complete"] = all(v["calibrated"] == v["pool"] and v["new_references"] == v["new_cases"]
                             for v in report.values())
    print(json.dumps(report, indent=1))
    return report


def select():
    if not status()["complete"]:
        raise SystemExit("references or calibration rows missing; not selecting")
    value = R.selection(calibration_rows())
    out = {"version": "rsi-pdebench-ood2r-v1", "source": "old Hard's 200 cases under the U6 coefficient shift (28 "
           "training/validation cases replaced from OOD-2's sealed stream) and 5 shifted test cases per seen template, "
           "ranked by the calibration probes "+", ".join(PROBES), "variants": {R.VARIANT: value}}
    path = R.selection_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1)+"\n")
    pools = {f"{t}/{k}": list(R.pool(t, k)) for t, k in R.build()[1]}
    from pde_rsi.bench.splits import secret
    commitment = {
        "variant": R.VARIANT, "spec": "docs/ood2r-spec.md", "fixed": f"{datetime.now():%F %T}",
        "secret_sha256": sha256(secret().encode()), "held_out_halves_sha256": sha256(value["held_out_half"]),
        "pools_sha256": sha256(pools), "replacements_sha256": sha256(value["replacements"]),
        "selection_sha256": sha256(path.read_bytes()), "noise_fraction": value["noise_fraction"],
        "cases": value["cases"], "split_sizes": {track: {split: len(items) for split, items in parts.items()}
                                                  for track, parts in value["splits"].items()},
        "test_groups": {group: len(items) for group, items in value["test_groups"].items()},
        "seen_templates": len(value["seen_templates"]),
        "generator_sources": {name: sha256((PROJECT_ROOT/name).read_bytes())[:12] for name in GENERATOR_SOURCES}}
    COMMITMENT.write_text(json.dumps(commitment, indent=1)+"\n")
    print(json.dumps({"cases": value["cases"], "split_sizes": commitment["split_sizes"],
                      "test_groups": commitment["test_groups"], "shifted_probe_passes": value["shifted_probe_passes"],
                      "shifted_templates": value["shifted_templates"], "commitment": str(COMMITMENT)}, indent=1))


if __name__ == "__main__":
    {"status": status, "select": select}[sys.argv[1]]()

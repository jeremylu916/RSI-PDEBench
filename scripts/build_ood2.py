"""OOD-2 build (docs/ood2-spec.md): the sealed shifted pool's progress, and the final selection with its commitment.

    python scripts/build_ood2.py status
    python scripts/build_ood2.py select      (once every pool case has its four calibration rows)

select writes evaluator_private/bench/ood2/selection.json and docs/ood2-commitment.json. The commitment holds hashes
only (the secret, the held-out halves, the pool, the selection and the generator sources), so it can be published
before the first run without revealing a case.
"""

import collections
from datetime import datetime
import hashlib
import json
import sys

from pde_rsi.bench import noise_level  # noqa: F401
from pde_rsi.bench import ood2 as O
from pde_rsi.storage import PROJECT_ROOT

PROBES = ("v2-rsi-opus55", "v2-rsi-gpt55", "claude-code-opus55", "codex-gpt55")  # as scripts/bench_select_variants.py
COMMITMENT = PROJECT_ROOT/"docs/ood2-commitment.json"
GENERATOR_SOURCES = ("docs/ood2-spec.md", "src/pde_rsi/bench/ood2.py", "src/pde_rsi/bench/splits.py",
                     "src/pde_rsi/expanded.py", "src/pde_rsi/pdebench.py", "src/pde_rsi/pdebench_ext.py",
                     "src/pde_rsi/inventory.py", "src/pde_rsi/equations_bench.py", "src/pde_rsi/equations_ext.py",
                     "src/pde_rsi/equations_inventory.py", "scripts/build_ood2.py", "scripts/bench_calibrate.py")


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else json.dumps(data, sort_keys=True).encode()).hexdigest()


def calibration_rows():
    """{pool source: {"passes", "mean_error"}} for the cases with all four probes (errors capped at 1, a failed run
    counts as 1), as scripts/bench_select_variants.py load() reads Hard2's rows."""
    out = {}
    for track in O.TRACKS:
        for probe in PROBES:
            path = O.OOD2/"calibration"/track/f"{probe}.jsonl"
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


def status():
    rows = calibration_rows()
    report = {}
    for track in O.TRACKS:
        pool = O.pool_sources(track)
        references = [s for s in pool if (O.OOD2/"references"/f"{s}.npz").exists()]
        report[track] = {"pool": len(pool), "references": len(references), "calibrated": sum(s in rows for s in pool)}
    report["complete"] = all(v["calibrated"] == v["pool"] for v in report.values())
    print(json.dumps(report, indent=1))
    return report


def select():
    rows = calibration_rows()
    value = O.selection(rows)
    out = {"version": "rsi-pdebench-ood2-v1", "source": "Hard2's 200 sealed cases and a sealed shifted pool, ranked by "
           "the calibration probes "+", ".join(PROBES), "variants": {"ood2": value}}
    path = O.OOD2/"selection.json"
    path.write_text(json.dumps(out, indent=1)+"\n")
    pool = {track: list(O.pool_sources(track)) for track in O.TRACKS}
    from pde_rsi.bench.splits import secret
    commitment = {
        "variant": "ood2", "spec": "docs/ood2-spec.md", "fixed": f"{datetime.now():%F %T}",
        "secret_sha256": sha256(secret().encode()), "held_out_halves_sha256": sha256(value["held_out_half"]),
        "pool_sha256": sha256(pool), "selection_sha256": sha256(path.read_bytes()),
        "cases": value["cases"], "split_sizes": {track: {split: len(items) for split, items in parts.items()}
                                                  for track, parts in value["splits"].items()},
        "test_groups": {group: len(items) for group, items in value["test_groups"].items()},
        "generator_sources": {name: sha256((PROJECT_ROOT/name).read_bytes())[:12] for name in GENERATOR_SOURCES}}
    COMMITMENT.write_text(json.dumps(commitment, indent=1)+"\n")
    print(json.dumps({"cases": value["cases"], "complete": value["complete"], "split_sizes": commitment["split_sizes"],
                      "test_groups": commitment["test_groups"], "shifted_probe_passes": value["shifted_probe_passes"],
                      "shifted_templates": value["shifted_templates"], "commitment": str(COMMITMENT)}, indent=1))


if __name__ == "__main__":
    {"status": status, "select": select}[sys.argv[1]]()

"""Hard-ID (docs/hard-id-spec.md): references, the R4 oracle check (with C5) and the sealed selection.

    python scripts/build_hardid.py check --source calibration --tracks tex ext inventory --workers 4 [--count 10]
    python scripts/build_hardid.py check --source pool --tracks tex ext inventory --workers 26
    python scripts/build_hardid.py select

check, calibration: every case of the public draw's first --count indices (hc- sources); rows in
data/bench/hardid/calibration/r4-<track>.json (checks C4 and C5 before anything is sealed).
check, pool: the sealed pool (hi- sources) in the order of its secret task ids, in rounds, until KEEP cases of a
template are feasible or its POOL cases are used up; rows in evaluator_private/bench/hardid/r4-<track>.json.
select: per template, the first KEEP feasible cases in that order give 1 training, 1 validation and 5 test cases;
writes evaluator_private/bench/hardid/selection.json and the public commitment docs/hardid-commitment.json
(SHA-256 of the selection and of the generator sources). Part III references need a compute node.
"""

import argparse
import collections
import datetime
import hashlib
import importlib.util
import json
import multiprocessing
import os
import time

import numpy as np

from pde_rsi.bench import hardid as H
from pde_rsi.bench import oracle as O
from pde_rsi.storage import PROJECT_ROOT

GENERATOR_SOURCES = ("docs/hard-id-spec.md", "src/pde_rsi/bench/hardid.py", "src/pde_rsi/bench/hardid_ext.py",
                     "src/pde_rsi/bench/oracle.py", "src/pde_rsi/bench/splits.py", "src/pde_rsi/equations_bench.py",
                     "src/pde_rsi/equations_ext.py", "src/pde_rsi/equations_inventory.py", "src/pde_rsi/pdebench.py",
                     "src/pde_rsi/pdebench_ext.py", "src/pde_rsi/pdebench_ext_reference.py", "src/pde_rsi/inventory.py",
                     "src/pde_rsi/inventory_reference.py", "scripts/build_hardid.py",
                     "scripts/build_inventory_references.py")
COMMITMENT = PROJECT_ROOT/"docs/hardid-commitment.json"  # published with the code (data/ is not)
VARIANT = "hardid"  # --variant hardu: Hard-U (docs/hard-u-spec.md), the same cases tested on unseen templates


def pool_dir():
    return H.HARDU if VARIANT == "hardu" else H.HARDID


def prefix():
    return "hu" if VARIANT == "hardu" else "hi"


def keep(track, template):
    """Feasible cases a template needs: Hard-ID 7 (1 + 1 + 5); Hard-U 2 (seen: training, validation) or 10 (unseen)."""
    if VARIANT == "hardu":
        return H.HARDU_TEST if template in H.unseen_templates(track) else 2
    return H.KEEP


def commitment_path():
    return PROJECT_ROOT/"docs/hardu-commitment.json" if VARIANT == "hardu" else COMMITMENT
NOTHING_TO_IDENTIFY = {"ext": ("12a", "12b"), "inventory": ("darcy", "poisson", "elliptic4d")}


def template_of(source):
    return source.split("-", 2)[2].rsplit("-", 1)[0]


def load_inventory_builder():
    spec = importlib.util.spec_from_file_location("build_inventory_references",
                                                  PROJECT_ROOT/"scripts/build_inventory_references.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- references and the oracle, per track
def ext_solver(task):
    """u on the evaluation grid for any coefficients: closed form, or the reference solver (12a and 14a forward, 14b);
    with (fine, coarse) solves for the stored references."""
    from pde_rsi import equations_ext as eqx
    from pde_rsi import pdebench_ext as px
    from pde_rsi import pdebench_ext_reference as ref
    from pde_rsi.bench import hardid_ext as HX
    axes = px.evaluation_axes(task)
    if eqx.has_closed_form(task.spec):
        def solve(spec):
            if task.layout == "1d_periodic_time":
                tt, xx = np.meshgrid(axes["t"], axes["x"], indexing="ij")
                return eqx.exact(spec, xx, tt)
            tt, yy, xx = np.meshgrid(axes.get("t", np.zeros(1)), axes["y"], axes["x"], indexing="ij")
            return eqx.exact(spec, xx, tt, yy)
        return solve, None
    if task.spec["problem"] in HX.SETTINGS:
        settings = HX.SETTINGS[task.spec["problem"]]
    else:  # 12b, unchanged: the existing builder's resolutions
        builder = importlib.util.spec_from_file_location("ext_refs", PROJECT_ROOT/"scripts/build_pdebench_ext_references.py")
        module = importlib.util.module_from_spec(builder)
        builder.loader.exec_module(module)
        settings = module.SETTINGS[task.spec["problem"]]

    def solve(spec, level="fine"):
        n, substeps = settings[level]
        if spec.get("forward"):
            return HX.reference_forward(spec, n, axes["t"], axes["x"], substeps)[..., None]
        if spec["problem"] == "12b":
            return ref.kuramoto_sivashinsky(spec, n, axes["t"], axes["x"], substeps)[..., None]
        return ref.cahn_hilliard(spec, n, axes["t"], axes["x"], substeps)[..., None]
    return solve, settings


def ext_row(case):
    from pde_rsi import pdebench_ext as px
    task, problem = case.truth, case.truth.spec["problem"]
    solve, settings = ext_solver(task)
    row = {}
    if settings is not None:
        path = px.reference_path(task)
        if not path.exists():
            started = time.time()
            fine, coarse = solve(task.spec), solve(task.spec, "coarse")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, u=fine[..., 0])
            row.update(reference_seconds=time.time()-started,
                       coarse_vs_fine_relative_l2=float(np.linalg.norm(fine-coarse)/np.linalg.norm(fine)))
    if problem in NOTHING_TO_IDENTIFY["ext"]:
        return {**row, "track": "ext", "hidden": [], "feasible": True, "truth_passed": True}
    model = O.grid_model(case, "ext", solve if settings is None else (lambda spec: solve(spec, "coarse")))
    return {**row, **O.check(case, "ext", model=model, newton=settings is not None)}


def inventory_row(case):
    from pde_rsi import inventory as inv
    builder = load_inventory_builder()
    task, family = case.truth, case.truth.spec["family_key"]
    row = {}
    if not inv.reference_path(task).exists():
        built = builder.build_task(task, family, task.split)
        row.update(reference_seconds=built["seconds"], coarse_vs_fine_relative_l2=built["coarse_vs_fine_relative_l2"])
    if family in NOTHING_TO_IDENTIFY["inventory"]:
        return {**row, "track": "inventory", "hidden": [], "feasible": True, "truth_passed": True}
    # the fit uses the builder's coarse grid (about 8 times cheaper; it differs from the fine reference by ~1e-5)
    axes, coarse = inv.evaluation_axes(task), builder.RESOLUTION[task.spec["kind"]][1]
    model = O.grid_model(case, "inventory", lambda spec: builder.solve(spec, axes, coarse))
    return {**row, **O.check(case, "inventory", model=model, newton=family != "convdiff")}


def job(item):
    track, source = item
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    started = time.time()
    try:
        case = H.cases(track, [source])[0]
        row = {"tex": lambda c: O.check(c, "tex"), "ext": ext_row, "inventory": inventory_row}[track](case)
        row["task_id"] = case.task_id
    except Exception as error:  # recorded: an infeasible case, never a silent drop
        row = {"track": track, "error": repr(error)[:400], "feasible": False, "truth_passed": False}
    row.update(source=source, template=template_of(source), track=track, total_seconds=time.time()-started)
    return row


# ---------------------------------------------------------------- commands
def rows_path(source, track, template):
    return (pool_dir() if source == "pool" else H.CALIBRATION_DIR)/"r4"/f"{track}-{template}.json"


def load_rows(source, track, template):
    path = rows_path(source, track, template)
    return {row["source"]: row for row in json.loads(path.read_text())} if path.exists() else {}


def run(items, workers, source):
    """Check the items not checked yet; one rows file per template, rewritten after every case."""
    done = {(track, template_of(s)): load_rows(source, track, template_of(s)) for track, s in items}
    todo = [(track, s) for track, s in items if s not in done[(track, template_of(s))]]
    print(f"{len(todo)} cases to check ({len(items)-len(todo)} done)", flush=True)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for row in pool.imap_unordered(job, todo):
            key = (row["track"], row["template"])
            done[key][row["source"]] = row
            path = rows_path(source, *key)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(sorted(done[key].values(), key=lambda r: r["source"]), indent=1,
                                       default=float)+"\n")
            print(json.dumps({k: row.get(k) for k in ("source", "feasible", "relative_l2", "final_relative_l2", "error",
                                                       "total_seconds")}, default=float), flush=True)
    return done


def ordered(track, sources):
    """The sealed order: the secret task ids."""
    return sorted(sources, key=lambda source: H.pool_task_id(track, source))


def check(args):
    if args.source == "calibration":
        items = [(track, source) for track in args.tracks for source in H.pool_sources(track, "hc", args.count)
                 if args.templates is None or template_of(source) in args.templates]
        run(items, args.workers, "calibration")
        return
    queue = {(track, template): ordered(track, [s for s in H.pool_sources(track, prefix()) if template_of(s) == template])
             for track in args.tracks for template in H.templates(track)
             if args.templates is None or template in args.templates}
    while True:  # rounds: each group gets as many more cases as it still lacks feasible ones, plus one
        items = []
        for (track, template), _ in queue.items():
            rows = load_rows("pool", track, template)
            for _, sources, need in groups(track, template):
                missing = need-sum(rows[s]["feasible"] for s in sources if s in rows)
                if missing > 0:
                    items += [(track, s) for s in sources if s not in rows][:missing+1]
        if not items:
            break
        run(items, args.workers, "pool")


_HALVES = {}


def groups(track, template):
    """(name, sources in sealed order, cases needed) of a template. Hard-ID: one group of KEEP. Hard-U: an unseen template
    gives HARDU_TEST test cases; a seen one 2 training/validation cases from one half of its main coefficient's range
    and HARDU_SHIFTED_TEST shifted test cases from the other half (rule U6; no main coefficient: training/validation)."""
    sources = ordered(track, [s for s in H.pool_sources(track, prefix()) if template_of(s) == template])
    if VARIANT != "hardu":
        return [("all", sources, H.KEEP)]
    if template in H.unseen_templates(track):
        return [("unseen", sources, H.HARDU_TEST)]
    if template not in H.SHIFT[track]:
        return [("trainval", sources, 2)]
    for source in sources:
        if source not in _HALVES:
            _HALVES[source] = H.coefficient_half(track, H.cases(track, [source])[0].truth.spec)
    test = H.shifted_half(track, template)
    return [("trainval", [s for s in sources if _HALVES[s] != test], 2),
            ("shifted", [s for s in sources if _HALVES[s] == test], H.HARDU_SHIFTED_TEST)]


def first_feasible(sources, rows, need):
    """The first `need` feasible sources in order, as far as checked; complete when found or the list is used up."""
    kept = []
    for source in sources:
        if source not in rows:
            return kept, False
        if rows[source]["feasible"]:
            kept.append(source)
            if len(kept) == need:
                return kept, True
    return kept, True


def determined(track, template, rows):
    """The first KEEP feasible cases in the sealed order, as far as the checked cases decide them (every case before
    one of them checked), and whether the template is complete (KEEP found, or its whole pool checked)."""
    kept = []
    for source in ordered(track, [s for s in H.pool_sources(track, prefix()) if template_of(s) == template]):
        if source not in rows:
            return kept, False
        if rows[source]["feasible"]:
            kept.append(source)
            if len(kept) == keep(track, template):
                return kept, True
    return kept, True


def select(args):
    """Final: every template complete. Provisional (--provisional): training and validation fixed (each template's
    first two feasible cases decided), test cases as far as decided; the final selection must keep them."""
    splits, templates, report, short, test_groups = {}, {}, {}, [], {}
    path = pool_dir()/"selection.json"
    before = json.loads(path.read_text())["variants"][VARIANT] if path.exists() else None
    for track in ("tex", "ext", "inventory"):
        splits[track] = {"train": [], "val": [], "test": []}
        if track not in args.tracks:  # a part fixed earlier (or not yet) keeps what it has
            if before is not None:
                splits[track] = before["splits"][track]
                report.update({k: v for k, v in before["r4"].items() if k.startswith(track+"/")})
                templates.update({k.split("/")[1]: v["kept"] for k, v in before["r4"].items() if k.startswith(track+"/")})
            continue
        for template in H.templates(track):
            rows = load_rows("pool", track, template)
            if VARIANT == "hardu":
                found = {name: first_feasible(sources, rows, need) for name, sources, need in groups(track, template)}
                kept = [s for k, _ in found.values() for s in k]
                complete = all(c for _, c in found.values())
                trainval = found.get("trainval", ([], True))
                if not complete and (not args.provisional or (not trainval[1] and len(trainval[0]) < 2)):
                    short.append(f"{track}/{template}: {[(n, len(k)) for n, (k, _) in found.items()]} decided")
                    continue
            else:
                kept, complete = determined(track, template, rows)
            if not complete and VARIANT != "hardu" and (not args.provisional or len(kept) < 2):
                short.append(f"{track}/{template}: {len(kept)} decided")
                continue
            report[f"{track}/{template}"] = {"checked": len(rows), "feasible_in_checked": sum(r["feasible"]
                                                                                          for r in rows.values()),
                                             "kept": len(kept), "complete": complete}
            templates[template] = len(kept)
            if VARIANT == "hardu":  # seen: training/validation from one half, shifted tests from the other; unseen: tests
                trainval = found.get("trainval", ([], True))[0]
                splits[track]["train"] += trainval[:1]
                splits[track]["val"] += trainval[1:2]
                for group in ("shifted", "unseen"):
                    splits[track]["test"] += found.get(group, ([], True))[0]
                    test_groups.setdefault(group, []).extend(found.get(group, ([], True))[0])
            elif len(kept) >= 3 or (not complete and len(kept) >= 2):  # still open: its first two are decided
                splits[track]["train"].append(kept[0])
                splits[track]["val"].append(kept[1])
                splits[track]["test"] += kept[2:]
            else:
                splits[track]["test"] += kept
    if short:
        raise SystemExit("not decided yet: "+"; ".join(short))
    if before is not None:  # training and validation never change once fixed
        for track in splits:
            for part in ("train", "val"):
                if before["splits"][track][part] and before["splits"][track][part] != splits[track][part]:
                    raise SystemExit(f"{track} {part} would change: {before['splits'][track][part]} -> "
                                     f"{splits[track][part]}")
    complete = len(report) == sum(len(H.templates(t)) for t in splits) and all(r["complete"] for r in report.values())
    value = {"noise_fraction": None, "cases": sum(templates.values()), "splits": splits, "templates": templates,
             "r4": report, "complete": complete}
    out = {"version": "rsi-pdebench-variants-v1", "source": "Hard-ID sealed pool (docs/hard-id-spec.md): "
           f"{H.POOL} cases per template from a secret seed, rule R4, first {H.KEEP} feasible in secret order",
           "variants": {VARIANT: value}}
    if VARIANT == "hardu":
        out["source"] = ("Hard-U sealed pool (docs/hard-u-spec.md): Hard-ID's generators and rule R4 on a fresh pool; "
                         "unseen templates (half of each part, from the secret) give test cases only")
        value["unseen_templates"] = {t: H.unseen_templates(t) for t in splits}
        value["test_groups"] = test_groups  # reported apart: unseen templates, shifted coefficients
        value["shifted_halves"] = {t: {tm: H.shifted_half(t, tm) for tm in H.SHIFT[t]
                                       if tm not in H.unseen_templates(t)} for t in splits}
    path.write_text(json.dumps(out, indent=1)+"\n")
    from pde_rsi.bench.splits import secret
    names = GENERATOR_SOURCES+(("docs/hard-u-spec.md", "src/pde_rsi/bench/noise_level.py") if VARIANT == "hardu" else ())
    sources = {name: hashlib.sha256((PROJECT_ROOT/name).read_bytes()).hexdigest() for name in names}
    commitment = commitment_path()
    record = json.loads(commitment.read_text()) if commitment.exists() else {
        "variant": "hardid", "spec": "docs/hard-id-spec.md",
        "rule": f"pool of {H.POOL} per template from the bench secret; in the order of the secret task ids, the first "
                f"{H.KEEP} cases feasible under R4 give 1 training, 1 validation and the rest test cases",
        "secret_sha256": hashlib.sha256(secret().encode()).hexdigest()}
    if VARIANT == "hardu" and record["variant"] != "hardu":
        record.update(variant="hardu", spec="docs/hard-u-spec.md",
                      rule=f"Hard-ID's generators and R4 on a fresh pool of {H.POOL} per template; half of each part's "
                           "templates (from the secret) are unseen and give their first "
                           f"{H.HARDU_TEST} feasible cases as test cases; a seen template's main-coefficient range is "
                           "split at its midpoint, its first 2 feasible cases in one half (a coin from the secret) are "
                           f"its training and validation cases and its first {H.HARDU_SHIFTED_TEST} in the other half "
                           "are shifted test cases; all in the order of the secret task ids",
                      unseen_templates_sha256=hashlib.sha256(json.dumps(
                          {t: H.unseen_templates(t) for t in splits}, sort_keys=True).encode()).hexdigest(),
                      shifted_halves_sha256=hashlib.sha256(json.dumps(
                          {t: {tm: H.shifted_half(t, tm) for tm in H.SHIFT[t]} for t in splits},
                          sort_keys=True).encode()).hexdigest())
    if record.get("generator_sources_sha256", sources) != sources:
        raise SystemExit("the generator sources changed since the commitment: "
                         + ", ".join(k for k in sources if record["generator_sources_sha256"].get(k) != sources[k]))
    record["generator_sources_sha256"] = sources
    fixed = record.setdefault("training_validation", {})  # per part, recorded once
    for track, d in splits.items():
        if d["train"] and track not in fixed:
            fixed[track] = {"sha256": hashlib.sha256(json.dumps({k: d[k] for k in ("train", "val")},
                                                                sort_keys=True).encode()).hexdigest(),
                            "fixed": datetime.datetime.now().isoformat(timespec="seconds")}
    if complete:
        record.update(selection_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), cases=value["cases"],
                      split_sizes={t: {k: len(v) for k, v in d.items()} for t, d in splits.items()},
                      selection_completed=datetime.datetime.now().isoformat(timespec="seconds"))
    commitment.parent.mkdir(parents=True, exist_ok=True)
    commitment.write_text(json.dumps(record, indent=1)+"\n")
    print(json.dumps({"complete": complete, "cases": value["cases"], "commitment": str(commitment),
                      "incomplete_or_short": {k: v["kept"] for k, v in report.items() if not v["complete"]
                                              or v["kept"] < sum(n for _, _, n in groups(*k.split("/")))}}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check")
    c.add_argument("--source", choices=("calibration", "pool"), required=True)
    c.add_argument("--tracks", nargs="+", default=["tex", "ext", "inventory"])
    c.add_argument("--templates", nargs="*", default=None)
    c.add_argument("--count", type=int, default=10, help="calibration: cases per template")
    c.add_argument("--workers", type=int, default=4)
    c = sub.add_parser("select")
    c.add_argument("--provisional", action="store_true", help="fix training and validation before all tests are decided")
    c.add_argument("--tracks", nargs="+", default=["tex", "ext", "inventory"], help="parts to (re)select now")
    for c in sub.choices.values():
        c.add_argument("--variant", choices=("hardid", "hardu"), default="hardid")
    args = parser.parse_args()
    global VARIANT
    VARIANT = args.variant
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    {"check": check, "select": select}[args.command](args)


if __name__ == "__main__":
    main()

"""RSI-PDEbench v1: run an entrant, score it on the hidden test, report the headline numbers.

    python scripts/bench.py run --entrant pde-rsi-v2 --model opus55 --cores 42,44,46,48,50,52 --output runs/<name>
    python scripts/bench.py run --track ext --entrant claude-code --model opus55 --cores 46,48 --output runs/<name>
    python scripts/bench.py score --runs runs/bench-v1-* --cores 42,44,46,...
    python scripts/bench.py report [--runs ...]

Entrants (src/pde_rsi/bench/spec.py has the budget; docs/rsi-pde-bench.md the rules; pde-rsi-v3.x below):
    pde-rsi-v2    this project's harness v2 (modular parts, patch edits, per-part gate); its run also produces the
                  single-run entrant (one model call, frozen as returned) under its own metering lane
    claude-code   Claude Code in the native-agent sandbox (scripts/run_native_agent.py --bench)
    codex         Codex in the same sandbox
Every model call goes through the metering proxy (pde_rsi.bench.proxy), which enforces the call and token caps.
score: the retained solver after every validation submission (a round) is scored on the hidden bench-test split;
per-case hidden results stay in evaluator_private/bench/scores, the aggregate goes to <run>/bench_score.json.
Run on a GPU node (solver sandbox) after sourcing scripts/env.sh.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from pde_rsi.bench import noise_level
from pde_rsi.bench.proxy import Caps, Meter, MeteringProxy
from pde_rsi.bench.spec import BENCH_VERSION, BUDGET, MODELS, TRACKS
from pde_rsi.costs import cost, load_prices
from pde_rsi.modular import ROUTER, assemble
from pde_rsi.storage import PROJECT_ROOT, project_path
from pde_rsi.harness_trials import TRIAL_RULE_VERSION, LEGACY_TRIAL_RULE_VERSION

SECRET = PROJECT_ROOT/".runtime/secrets/bedrock_api_key"
SCORES = PROJECT_ROOT/"evaluator_private/bench/scores"
SUITE = {"tex": "pdebench", "ext": "pdebench_ext", "inventory": "inventory"}
MODEL_CONFIG = {"opus55": "claude_opus55_64k_code", "gpt55": "gpt55_code", "gpt61": "gpt61_code",
                "sonnet45": "claude_sonnet45_code", "gptoss": "gpt_oss_code"}
NATIVE = {"claude-code": ("opus55", "sonnet45"), "codex": ("gpt55", "gpt61")}  # native agent -> models it can drive
# harness entrants: v2 as published; v2.1 sends at most 3 parts per response and continues a candidate over
# several responses (code_agents.run_arm parts_per_response), so long programs are not cut off at the output limit
HARNESS_OPTIONS = {"pde-rsi-v2": [], "pde-rsi-v2.1": ["--parts-per-response", "3"],
                   # v3 = v2.1 plus the editable improvement controller (src/pde_rsi/controller.py)
                   "pde-rsi-v3": ["--parts-per-response", "3", "--harness-v3"],
                   # v3.1 = v3 plus the controller's test policy (gating self-test cases, thresholds, experiments)
                   "pde-rsi-v3.1": ["--parts-per-response", "3", "--harness-v3", "--test-policy"],
                   # v3.2 = v3.1 without harness trials (default controller and test policy), plus the training gate:
                   # self-test on every training case, no submission that loses a training pass
                   "pde-rsi-v3.2": ["--parts-per-response", "3", "--harness-v3", "--test-policy", "--no-harness-trials",
                                    "--train-gate"],
                   # v3.3 = v3.2 plus the no-op guard (no submission whose training results are exactly the active
                   # solver's), one experiment per round, and the margin sentence
                   "pde-rsi-v3.3": ["--parts-per-response", "3", "--harness-v3", "--test-policy", "--no-harness-trials",
                                    "--train-gate", "--noop-guard", "--experiments-floor", "1", "--margin-hint"],
                   # v3.4 = v3.3 plus the analysis tool: model-written analyses of the public case files in the
                   # sandbox (up to 2 per round), as a native coding agent can run on its workspace
                   "pde-rsi-v3.4": ["--parts-per-response", "3", "--harness-v3", "--test-policy", "--no-harness-trials",
                                    "--train-gate", "--noop-guard", "--experiments-floor", "1", "--margin-hint",
                                    "--analyses-per-round", "2"],
                   # v3.5 = v3.3 plus error attribution: coefficient errors in training feedback, and the active solver
                   # re-run on the training cases with the true class and coefficients (training labels only)
                   "pde-rsi-v3.5": ["--parts-per-response", "3", "--harness-v3", "--test-policy", "--no-harness-trials",
                                    "--train-gate", "--noop-guard", "--experiments-floor", "1", "--margin-hint",
                                    "--error-attribution"],
                   # v3.6 = v3.4 plus error attribution whose re-run keeps the model's own identification output and
                   # replaces only the class and coefficient values (v3.5's replaced the whole output)
                   "pde-rsi-v3.6": ["--parts-per-response", "3", "--harness-v3", "--test-policy", "--no-harness-trials",
                                    "--train-gate", "--noop-guard", "--experiments-floor", "1", "--margin-hint",
                                    "--analyses-per-round", "2", "--error-attribution", "--attribution-merge"],
                   # v3.7 = v3.4 with two experiments per round and margin focus: the round message reports the
                   # active solver's accuracy margins on the training cases, and when only margins remain (or the
                   # solver is unchanged for two rounds) the round's focus is to bring them well below the tolerance
                   "pde-rsi-v3.7": ["--parts-per-response", "3", "--harness-v3", "--test-policy", "--no-harness-trials",
                                    "--train-gate", "--noop-guard", "--experiments-floor", "2", "--margin-hint",
                                    "--analyses-per-round", "2", "--margin-focus"],
                   # v3.8 = v3.4 plus the probe tool (model-written tests that call the candidate's solve on problems
                   # it builds, up to 2 per round), the robustness rule (once training is saturated, a candidate that
                   # only polishes training errors needs a probe in its round before it is submitted) and
                   # incremental evaluation (cases whose solve depends on no changed part are not re-run)
                   "pde-rsi-v3.8": ["--parts-per-response", "3", "--harness-v3", "--test-policy", "--no-harness-trials",
                                    "--train-gate", "--noop-guard", "--experiments-floor", "1", "--margin-hint",
                                    "--analyses-per-round", "2", "--probes-per-round", "2", "--robustness-guard",
                                    "--incremental-eval"],
                   # v3.9 = v3.7 with up to four analyses per round and analysis first: the round's first solver
                   # proposal waits for an analysis in that round (returned once otherwise, using no attempt)
                   "pde-rsi-v3.9": ["--parts-per-response", "3", "--harness-v3", "--test-policy", "--no-harness-trials",
                                    "--train-gate", "--noop-guard", "--experiments-floor", "2", "--margin-hint",
                                    "--analyses-per-round", "4", "--margin-focus", "--analysis-first"],
                   # v3.10 = v3.4 plus draft first (the arm's first request is the single run's, and its
                   # complete program for every class is the starting program), the coverage rule (no candidate that
                   # stops routing a class or layout the active program routes; the round lists classes no training
                   # case uses) and self-test reuse (training rows of cases a candidate cannot have changed)
                   "pde-rsi-v3.10": ["--parts-per-response", "3", "--harness-v3", "--test-policy", "--no-harness-trials",
                                     "--train-gate", "--noop-guard", "--experiments-floor", "1", "--margin-hint",
                                     "--analyses-per-round", "2", "--draft-first", "--coverage-guard",
                                     "--selftest-reuse"]}
V3 = ("pde-rsi-v3", "pde-rsi-v3.1")  # entrants with harness trials


def caps():
    return Caps(BUDGET["model_calls"], BUDGET["prompt_tokens"], BUDGET["output_tokens"])


# ---------------------------------------------------------------- run
def model_config(args):
    """The harness's model configuration; --prompt-cache selects its prompt-caching twin."""
    if not getattr(args, "prompt_cache", False):
        return MODEL_CONFIG[args.model]
    name = MODEL_CONFIG[args.model] + "_cache"
    if not (PROJECT_ROOT/f"configs/agent_models/{name}.json").exists():
        raise SystemExit(f"no model configuration {name}: --prompt-cache needs a Bedrock Converse model")
    return name


def run_harness(args, output):
    """pde-rsi-v2: both arms (single run, RSI) concurrently, each through its own metering proxy."""
    token = SECRET.read_text().strip()
    model = MODELS[args.model]
    # Different seeds have the same leaf name when --track all creates its sub-runs. Each process needs
    # independent proxy ledgers, including when completed earlier runs have left their audit directory behind.
    meter_dir = project_path(tempfile.mkdtemp(prefix=f"bench-meter-{output.name}-", dir=PROJECT_ROOT/".runtime/tmp"))
    meters = {arm: Meter(caps(), model, ledger=meter_dir/f"{arm}_ledger.jsonl") for arm in ("single", "rsi")}
    # a shorter improvement budget only for development runs on public data (never scored, never published)
    wall = int(os.environ.get("RSI_PDE_DEV_WALL_SECONDS", BUDGET["wall_seconds"]))
    with MeteringProxy(meters["single"], token) as single, MeteringProxy(meters["rsi"], token) as rsi:
        command = [sys.executable, "-m", "pde_rsi", "code-agents", *HARNESS_OPTIONS[args.entrant], "--protocol", TRACKS[args.track]["protocol"], "--modular",
                   "--bench", "--start", "scratch", "--probe-rounds", "0", "--attempts-per-round", "3",
                   "--time-budget-seconds", str(wall), "--concurrent-arms", "--history-rounds", "6",
                   "--wall-seconds", str(wall+3600), "--cpu-seconds", str(wall+3600),
                   "--max-validation-submissions", str(BUDGET["validation_submissions"]),
                   "--model-config", f"configs/agent_models/{model_config(args)}.json",
                   "--cores", args.cores, "--output", str(output), "--bench-variant", args.variant,
                   "--arm-base-urls", f"single={single.url},rsi={rsi.url}"]
        status = subprocess.run(command, cwd=PROJECT_ROOT).returncode
    for arm, meter in meters.items():  # the proxies' counts are the ones that bind (the harness's own cap is higher)
        (output/arm).mkdir(parents=True, exist_ok=True)
        if meter.ledger.exists():
            shutil.copyfile(meter.ledger, output/arm/"model_ledger.jsonl")
        (output/arm/"metered_usage.json").write_text(json.dumps(meter.totals(), indent=2)+"\n")
    return status


def run_all(args, output):
    """An RSI-PDEbench run over all 42 templates: one sub-run per problem group, concurrently, two cores each."""
    cores = args.cores.split(",")
    if len(cores) < 2*len(TRACKS):
        raise SystemExit(f"--track all needs {2*len(TRACKS)} cores (two per sub-run)")
    output.mkdir(parents=True, exist_ok=False)
    procs = {part: subprocess.Popen([sys.executable, __file__, "run", "--track", part, "--entrant", args.entrant,
                                     "--variant", args.variant, *(["--show-noise-level"] if args.show_noise_level else []),
                                     *(["--unseen-notice"] if args.unseen_notice else []),
                                     *(["--prompt-cache"] if getattr(args, "prompt_cache", False) else []),
                                     "--model", args.model, "--cores", f"{cores[2*i]},{cores[2*i+1]}",
                                     "--output", str(output/part)], cwd=PROJECT_ROOT,
                                    stdout=open(output/f"{part}.log", "w"), stderr=subprocess.STDOUT)
             for i, part in enumerate(TRACKS)}
    status = max(proc.wait() for proc in procs.values())
    (output/"bench_entry.json").write_text(json.dumps({"bench": BENCH_VERSION, "track": "all", "parts": list(TRACKS),
                                                       "entrant": args.entrant, "model": args.model,
                                                       "exit_status": status, "variant": args.variant,
                                                       **({"noise_level_hidden": True} if noise_level.hidden() else {}),
                                                       **({"unseen_notice": True} if args.unseen_notice else {}),
                                                       **({"prompt_cache": True} if getattr(args, "prompt_cache", False) else {}),
                                                       **({"harness_trial_rule_version": TRIAL_RULE_VERSION}
                                                          if args.entrant in V3 else {})}, indent=2)+"\n")
    return status


def run(args):
    output = project_path(args.output)
    if getattr(args, "prompt_cache", False) and args.entrant not in HARNESS_OPTIONS:
        raise SystemExit("--prompt-cache applies to harness entrants; the native agents use their own clients")
    if not args.show_noise_level:  # the default; inherited by every sub-run, agent and sandbox
        os.environ[noise_level.ENV] = "1"
    # Hard-U (variant hardu) is posed like Full and Noisy, without the notice that the hidden test holds unseen case
    # types; --unseen-notice adds it (docs/hard-u-spec.md, rule U4). The setting is inherited by every sub-run, agent
    # and sandbox.
    if args.unseen_notice:
        if args.variant != "hardu":
            raise SystemExit("--unseen-notice applies to --variant hardu only")
        os.environ[noise_level.UNSEEN_ENV] = "1"
    else:
        os.environ.pop(noise_level.UNSEEN_ENV, None)
    if args.track == "all":
        return run_all(args, output)
    if args.entrant in HARNESS_OPTIONS:
        status = run_harness(args, output)
    else:
        if args.model not in NATIVE[args.entrant]:
            raise SystemExit(f"{args.entrant} runs with {', '.join(NATIVE[args.entrant])} only")
        cores = args.cores.split(",")
        status = subprocess.run([sys.executable, "scripts/run_native_agent.py", "--agent", args.entrant,
                                 "--suite", SUITE[args.track], "--model", MODELS[args.model], "--bench",
                                 "--output", str(output), "--eval-core", cores[0], "--agent-core", cores[1],
                                 "--bench-variant", args.variant],
                                cwd=PROJECT_ROOT).returncode
    (output/"bench_entry.json").write_text(json.dumps({"bench": BENCH_VERSION, "track": args.track,
                                                       "entrant": args.entrant, "model": args.model,
                                                       "exit_status": status, "variant": args.variant,
                                                       **({"noise_level_hidden": True} if noise_level.hidden() else {}),
                                                       **({"unseen_notice": True} if args.unseen_notice else {}),
                                                       **({"prompt_cache": True} if getattr(args, "prompt_cache", False) else {}),
                                                       **({"harness_trial_rule_version": TRIAL_RULE_VERSION}
                                                          if args.entrant in V3 else {})}, indent=2)+"\n")
    return status


# ---------------------------------------------------------------- rounds of a run
def program_code(program):
    """Executable code of a harness program dict (modular parts or a single module)."""
    if set(program) == {ROUTER} and "SOLVERS" not in program[ROUTER]:
        return program[ROUTER]
    return assemble(program)


def rounds(run):
    """{arm: [(submissions used, retained code)]}, starting from the stub at 0 submissions."""
    entry = json.loads((run/"bench_entry.json").read_text())
    if entry["entrant"] not in HARNESS_OPTIONS:
        from pde_rsi.codegen import STUB_PROGRAM
        curve, retained = [(0, STUB_PROGRAM)], STUB_PROGRAM
        path = run/"submissions.jsonl"
        for line in (path.read_text().splitlines() if path.exists() else []):
            item = json.loads(line)
            if item["accepted"]:
                retained = (run/"retained"/f"submission-{item['submission']:03d}.py").read_text()
            curve.append((item["submission"], retained))
        return {entry["entrant"]: curve}
    arms = {}
    for arm in ("rsi", "single"):
        directory = run/arm
        initial = program_code(json.loads((directory/"initial_agent.json").read_text())["agent"]["program"])
        if arm == "single":  # one model call, frozen as returned
            arms["single"] = [(0, program_code(json.loads((directory/"frozen_agent.json").read_text())["agent"]["program"]))]
            continue
        curve = [(0, initial)]
        if entry["entrant"] in V3:
            # Trial submissions consume the same allowance even though their solvers are discarded. Keep those
            # steps on the live solver's curve, so a later live checkpoint has its actual cumulative submission.
            count, retained = 0, initial
            events = directory/"events.jsonl"
            for line in events.read_text().splitlines() if events.exists() else []:
                event = json.loads(line)
                if "gate" in event:
                    count += 1
                    number = event["iteration"]
                    checkpoint = json.loads((directory/f"checkpoint-{number:03d}.json").read_text())
                    retained = program_code(checkpoint["agent"]["program"])
                    curve.append((count, retained))
                elif event.get("event") == "harness_trial":
                    for branch in event["branches"].values():
                        for _ in range(branch["validation_submissions"]):
                            count += 1
                            curve.append((count, retained))
        else:
            validated = sorted(directory.glob("candidate-validation-*.json"))
            for count, path in enumerate(validated, 1):
                number = path.stem.rsplit("-", 1)[1]
                checkpoint = json.loads((directory/f"checkpoint-{number}.json").read_text())
                curve.append((count, program_code(checkpoint["agent"]["program"])))
        frozen = program_code(json.loads((directory/"frozen_agent.json").read_text())["agent"]["program"])
        if curve[-1][1] != frozen:
            raise RuntimeError(f"{run.name}: the last checkpoint differs from the frozen program")
        arms["rsi"] = curve
    return arms


# ---------------------------------------------------------------- hidden-test scoring
def test_split(variant):
    return "bench-test" if variant == "full" else f"{variant}-test"


def score_path(track, variant, sha):
    """Cached hidden-test rows of one program; runs with the noise level hidden are cached apart."""
    tag = "" if variant == "full" else f"-{variant}"
    return SCORES/f"{track}{tag}{'-hidden-noise' if noise_level.hidden() else ''}-{sha}.json"


def hidden_scores(track, codes, cores, variant="full"):
    """Per-case hidden-test rows of each distinct program, cached by code hash (pde_rsi.bench.evaluate); the Hard and
    Noisy variants are scored on their own test cases and cached apart."""
    from pde_rsi.bench.evaluate import score_programs
    if variant in ("hardid", "hardu", "ood2"):  # never cache rows of a partial test selection (scripts/build_hardid.py select)
        from pde_rsi.bench.splits import variant_selection
        if not variant_selection()["variants"][variant].get("complete"):
            raise SystemExit("Hard-ID: the test selection is not complete yet; not scoring")
    results, todo = {}, []
    for code in codes:
        sha = hashlib.sha256(code.encode()).hexdigest()[:16]
        path = score_path(track, variant, sha)
        if path.exists():
            results[sha] = json.loads(path.read_text())
        elif code not in todo:
            todo.append(code)
    if todo:
        print(f"{track}: hidden test for {len(todo)} programs", flush=True)
        SCORES.mkdir(parents=True, exist_ok=True)
        for code, rows in score_programs(track, test_split(variant), todo, cores).items():
            sha = hashlib.sha256(code.encode()).hexdigest()[:16]
            results[sha] = rows
            score_path(track, variant, sha).write_text(json.dumps(rows, indent=1, default=float)+"\n")
    return results


def pass_rate(rows):
    return sum(bool(r["passed"]) for r in rows)/len(rows)


def validation_pass_rate(run, arm):
    if arm in ("claude-code", "codex"):
        rows = json.loads((run/"final/frozen_results.json").read_text())
    else:
        rows = json.loads((run/arm/"frozen_results.json").read_text())
    val = [r for r in rows if r.get("split") == "development"
           or str(r.get("case_id", "")).startswith(("case-bv", "case-hv", "case-nv", "case-gv", "case-zv"))]
    return pass_rate(val) if val else None


def usage(run, arm):
    if arm in ("claude-code", "codex"):
        manifest = json.loads((run/"manifest.json").read_text())
        return manifest.get("metered_usage"), manifest.get("improvement_wall_seconds")
    path = run/arm/"metered_usage.json"
    report = json.loads((run/arm/"report.json").read_text())
    return (json.loads(path.read_text()) if path.exists() else None), report["budget"].get("elapsed_wall_seconds")


def score(args):
    cores = [int(c) for c in args.cores.split(",")]
    prices = load_prices()
    runs = []
    for run in map(project_path, args.runs):  # a run over all templates is scored part by part
        if not (run/"bench_entry.json").exists():  # still running (written when the run ends); score it later
            print(f"skipping unfinished run {run}", flush=True)
            continue
        entry = json.loads((run/"bench_entry.json").read_text())
        runs += [run/part for part in entry["parts"]] if entry.get("parts") else [run]
    for run in runs:
        entry = json.loads((run/"bench_entry.json").read_text())
        if entry.get("noise_level_hidden"):  # score as the run was posed (pde_rsi.bench.noise_level)
            os.environ[noise_level.ENV] = "1"
        else:
            os.environ.pop(noise_level.ENV, None)
        track, model = entry["track"], MODELS[entry["model"]]
        variant = entry.get("variant", "full")
        out = {"bench": BENCH_VERSION, "track": track, "entrant": entry["entrant"], "model": entry["model"],
               "variant": variant, **({"noise_level_hidden": True} if entry.get("noise_level_hidden") else {}), "arms": {}}
        if entry["entrant"] in V3:
            out["harness_trial_rule_version"] = entry.get("harness_trial_rule_version", LEGACY_TRIAL_RULE_VERSION)
        for arm, curve in rounds(run).items():
            from pde_rsi.codegen import STUB_PROGRAM
            codes = [code for _, code in curve if code != STUB_PROGRAM]
            scores = hidden_scores(track, codes, cores, variant)
            points = []
            for submissions, code in curve:
                sha = hashlib.sha256(code.encode()).hexdigest()[:16]
                rate = 0.0 if code == STUB_PROGRAM else pass_rate(scores[sha])
                points.append({"submissions": submissions, "program": sha, "hidden_pass_rate": rate})
            metered, wall = usage(run, arm)
            price = prices.get(model) or {}
            spent = (cost((metered["input"], metered["cache_read"], metered["cache_write"], metered["output"]), price)
                     if metered else None)
            final, val = points[-1]["hidden_pass_rate"], validation_pass_rate(run, arm)
            out["arms"][arm] = {"curve": points, "hidden_pass_rate": final, "validation_pass_rate": val,
                                "dev_test_gap": None if val is None else val-final, "metered_usage": metered,
                                "wall_seconds": wall, "cost_usd": spent, "rounds": points[-1]["submissions"]}
        (run/"bench_score.json").write_text(json.dumps(out, indent=2)+"\n")
        print(run.name, {arm: (a["hidden_pass_rate"], a["rounds"]) for arm, a in out["arms"].items()}, flush=True)


# ---------------------------------------------------------------- report
def report(args):
    runs = [project_path(r) for r in args.runs] if args.runs else sorted(PROJECT_ROOT.glob("runs/bench-v1-*"))
    rows = []
    for run in runs:
        for path in [run/"bench_score.json", *sorted(run.glob("*/bench_score.json"))]:
            if path.exists():
                diagnostic = any((parent/"diagnostic_run.json").exists() for parent in (path.parent, path.parent.parent))
                if diagnostic and not getattr(args, "include_diagnostics", False):
                    continue
                rows += report_rows(path)
    single = {(r["track"], r["model"], r["variant"]): r["hidden_pass_rate"] for r in rows if r["entrant"] == "single run"}

    for r in rows:
        base = single.get((r["track"], r["model"], r["variant"]))
        r["gain_over_single"] = None if base is None or r["entrant"] == "single run" else r["hidden_pass_rate"]-base
    out = PROJECT_ROOT/"reports/bench-v1"
    out.mkdir(parents=True, exist_ok=True)
    (out/"results.json").write_text(json.dumps(rows, indent=2)+"\n")
    fmt = lambda v, d=2: "—" if v is None else f"{v:+.{d}f}" if isinstance(v, float) and v < 0 else f"{v:.{d}f}"  # noqa: E731
    lines = ["| Track | Model | Entrant | Held-out pass rate | Gain over single run | Validation pass rate | Dev–test gap "
             "| Rounds | Model calls | Cost (USD) |", "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    order = {"tex": 0, "ext": 1, "inventory": 2}
    for r in sorted(rows, key=lambda r: (order[r["track"]], r["model"], r["entrant"] != "single run", r["entrant"])):
        calls = (r["metered_usage"] or {}).get("calls")
        lines.append(f"| {r['track']} | {r['model']} | {r['entrant']} | {fmt(r['hidden_pass_rate'])} | "
                     f"{fmt(r['gain_over_single'])} | {fmt(r['validation_pass_rate'])} | {fmt(r['dev_test_gap'])} | "
                     f"{r['rounds']} | {calls if calls is not None else '—'} | {fmt(r['cost_usd'], 1)} |")
    (out/"results.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


def report_rows(path):
    item = json.loads(path.read_text())
    return [{"track": item["track"], "model": item["model"], "variant": item.get("variant", "full"),
             "entrant": {"rsi": item["entrant"], "single": "single run"}.get(arm, arm),
             "run": str(path.parent.relative_to(PROJECT_ROOT)),
             **({"noise_level_hidden": True} if item.get("noise_level_hidden") else {}),
             **({"harness_trial_rule_version": item.get("harness_trial_rule_version", LEGACY_TRIAL_RULE_VERSION)}
                if item["entrant"] in V3 else {}), **a} for arm, a in item["arms"].items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--track", choices=("all", *TRACKS), default="all",
                   help="all (default): every template, as three concurrent sub-runs; or one problem group")
    r.add_argument("--entrant", choices=(*HARNESS_OPTIONS, "claude-code", "codex"), required=True)
    r.add_argument("--model", choices=tuple(MODELS), required=True)
    r.add_argument("--cores", required=True, help="two OS cores per sub-run: the two arms (harness) or evaluation "
                                                   "and agent; six for --track all")
    r.add_argument("--output", required=True)
    r.add_argument("--variant", choices=("full", "hard", "noisy", "hard2", "hard0", "hardid", "hardu", "ood2", "full0"), default="full",
                   help="the Full benchmark, or the Hard or Noisy variant (data/bench/variants/selection.json); full0: Full with noise-free samples")
    r.add_argument("--hide-noise-level", action="store_true",
                   help="pose the cases without their noise level: the default (pde_rsi.bench.noise_level)")
    r.add_argument("--show-noise-level", action="store_true",
                   help="publish each case's noise_std (it leaks the clean solution's RMS)")
    r.add_argument("--unseen-notice", action="store_true",
                   help="--variant hardu: tell entrants that the hidden test holds case types and classes no training "
                        "case uses (the OOD notice); off by default")
    r.add_argument("--prompt-cache", action="store_true",
                   help="harness entrants: Bedrock Converse prompt caching for the model calls "
                        "(configs/agent_models/<model config>_cache.json); it changes the cost, not the prompts")
    s = sub.add_parser("score")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--cores", required=True)
    p = sub.add_parser("report")
    p.add_argument("--runs", nargs="*")
    p.add_argument("--include-diagnostics", action="store_true", help="also include preserved diagnostic trajectories")
    args = parser.parse_args()
    started = time.time()
    status = {"run": run, "score": score, "report": report}[args.command](args)
    if args.command == "run":
        print(f"done in {time.time()-started:.0f} s, exit {status}", flush=True)
        sys.exit(status or 0)


if __name__ == "__main__":
    main()

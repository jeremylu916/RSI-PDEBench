# RSI-PDEbench v1

A benchmark of recursive self-improvement on scientific code.

An entrant is a **self-improvement harness**. For one benchmark part and one fixed foundation model, it develops a PDE
solver program under a fixed budget, using only the part's training and validation cases. The benchmark then scores
the solver that the harness retained after every round on a **hidden test split**. No entrant, and no development
decision, ever sees that split. Code: `src/pde_rsi/bench/` and `scripts/bench.py`.

## Task

Each case is an identify-then-solve problem. The solver receives:

- 256 noisy samples (1 % RMS noise) of the solution of an unknown equation from a class library;
- black-box forcing, initial and boundary data;
- the domain and the evaluation grid.

The program `solve(problem)` must identify the class and its coefficients and return the solution on the whole
domain. A case passes when all of the following hold:

- the space-time and final-time relative L2 errors are at most the tolerance (2e-3; Elliptic equation: 5e-2);
- the initial and boundary data hold to 1e-10;
- the solve fits `max_seconds` and the memory limit.

## Parts

| Part | `--track` | Source | Templates | Train | Validation | Hidden test |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| I | `tex` | `pde_benchmarks.tex`, Problems 1–11 | 20 | 20 | 20 | 100 |
| II | `ext` | `pde_benchmarks.tex`, Problems 12–16 | 10 | 10 | 10 | 50 |
| III | `inventory` | 12 dataset-based PDE families | 12 | 12 | 12 | 60 |

- **Templates:** a template is one problem case of Parts I–II or one family of Part III. Every split has each
  template once (training and validation) or five times (hidden test). `--track all` runs the three parts together
  (42 templates, 210 hidden-test cases).
- **Generator:** the numbers come from the samplers of the 1001-case expanded release (`src/pde_rsi/expanded.py`),
  so the three splits share one distribution.
- **Manufactured families:** the code-protocol families, whose equation is given, are not part of the benchmark;
  the calibration probes solve almost all of them.

## What an entrant gets

- **Workspace:** the task text and class library; the public view and noisy data of every training and validation
  case; a stub solver.
- **Training feedback:** unlimited. Each call runs a candidate on chosen training cases and returns its errors,
  pass/fail, and the true class and coefficients.
- **Validation submissions:** at most 30, each scored on all validation cases (errors only) and passed through the
  acceptance gate:
  - the macro relative L2 must drop by more than 0.5 %;
  - no class may lose passes or rise more than 5 %;
  - no case may rise more than 25 %;
  - every case must execute with exact initial and boundary data.

  The **retained solver** is the last accepted submission. A round is one validation submission.
- **One fixed model** through the metering proxy, under the budget below.

The run never sees the hidden test cases, their references, their seed or their dataset instances. All of these
live in `evaluator_private/bench/`, which is never distributed.

## Budget (the same for every entrant and model)

| Resource | Cap |
| --- | ---: |
| Improvement wall-clock | 2 h |
| Model calls | 400 |
| Prompt tokens (input + cache read + cache write) | 40 M |
| Output tokens | 1.5 M |
| Validation submissions | 30 |
| Solver sandbox | 1 CPU core, a GPU share, the per-case `max_seconds` |

The call and token caps sit well above what a 2-hour run normally uses, so a run is limited by time and validation
submissions.

The **metering proxy** (`pde_rsi.bench.proxy`) is the only place model use is counted:

- The entrant gets a loopback Bedrock endpoint and a dummy credential. The proxy holds the real token, relays every
  request, and reads usage from the response (Converse, InvokeModel streams, OpenAI-compatible Responses).
- It refuses calls to other models, and any call once a cap is reached.
- Tests: `tests/test_bench_proxy.py`.

## Scores

| Number | Definition |
| --- | --- |
| **Held-out pass rate** | Hidden-test cases passed by the final retained solver, after N rounds. |
| **Gain over single run** | Held-out pass rate minus that of the single-run entrant with the same model. The single run makes one model call and is frozen as returned. |
| **Dev–test gap** | Validation pass rate minus held-out pass rate of the same solver. Large values mean overfitting to the validation cases. |
| Curve | Held-out pass rate of the retained solver after each round. |

`python scripts/bench.py score` scores every distinct retained solver on the hidden split. Per-case hidden results
stay in `evaluator_private/bench/scores`; the aggregate goes to `<run>/bench_score.json`.

## Splits and the hidden test

- **Training and validation:** seeded by `rsi-pde-bench-v1:train` and `:val`.
- **Hidden test:**
  - seeded by `rsi-pde-bench-v1:test:<secret>`, where the secret is a random 128-bit value in
    `evaluator_private/bench/secret.txt`;
  - its five DiffusionPDE instances per dataset family are secret draws from 200–999. Training and validation use
    instances 100 and 101; the 1001-case release uses 4–23.
- **Ids:** case ids are opaque (`case-bt07`, `case-bv12`) and ordered by a hash; task ids carry only the part, the
  split and a hash.
- **Overlap:** `tests/test_bench.py` checks that no bench case repeats any other case of the project, public, sealed
  or expanded.
- **Refresh:** a new release changes the version or the secret, which draws a fresh hidden test.
- **References:** closed forms where they exist; otherwise computed (12b and 14b: ETDRK4; Part III: the families'
  reference solvers) and checked against a half-resolution solve.

### Retired splits

The project's earlier sealed splits (pdebench `test`, `test2`, `test3`; `inventory_test`, `inventory_test2`; the
pdebench-ext `test` split; the manufactured reserved cases) are seeded by their split names, so the public generators
reproduce them. They are **retired** and are not held-out tests. The benchmark's hidden test is unaffected: its seed
contains a secret that is never published.

## Calibration

Fixed probe solvers, with no model calls, solve every case of the 1001-case release. The probes are frozen solver
programs of earlier 2-hour runs: two harness solvers and two native coding-agent solvers (`PROBES` in
`scripts/bench_calibrate.py`). `scripts/bench_report_calibration.py` turns their rows into per-template solve rates
and tiers (easy: mean probe pass rate of at least 0.9; medium: 0.3–0.9; hard: below 0.3).

**Hardening:** templates that the strongest probes solved on every release variant get harder numbers in the bench
splits (`harden_tex` and `harden_inventory` in `src/pde_rsi/bench/splits.py`); the closed forms stay exact.

| Template | Release range | Bench range |
| --- | --- | --- |
| 3b | Péclet 5–150 | 50–600 |
| 3c | Péclet 5–120 | 50–500 |
| 6, 9, 11 | time power p ≥ max(alpha, 0.5) | p just above the order: low regularity at t = 0 |
| Gaussian Burgers | D 0.05–0.2 | 0.02–0.05 |
| Helmholtz | k 0.5–2 | 2.5–4.2, below the first Dirichlet eigenvalue |

A separate public calibration draw (10 cases per hardened template; DiffusionPDE instances 110–119) checks that every
hardened template is still solvable and that every exact solution passes its evaluator.

## Variants

`scripts/bench.py run --variant <name>` selects a variant. Each has its own training, validation and test splits
(`<variant>-train`, `<variant>-val`, `<variant>-test`) and its own case-id prefixes (`VARIANT_PREFIX` in
`src/pde_rsi/bench/splits.py`).

| Variant | Cases | Notes |
| --- | --- | --- |
| `full` | the benchmark above | the default |
| `hard` | 200 cases of the 1001-case release that the calibration probes fail most | `scripts/bench_select_variants.py`; 1 % noise |
| `noisy` | 200 cases that the probes pass most | posed with data noise of 50 % of the signal RMS |
| `hard0` | Hard's cases and splits | noise-free samples |
| `full0` | Full's cases and splits | noise-free samples |
| `hard2` | the Hard rule applied to a fresh, sealed pool | pool, references and selection under `evaluator_private/bench/hard2` |
| `hardid` | Hard-ID: cases whose hidden coefficients can be learned only from the noisy samples | [`hard-id-spec.md`](hard-id-spec.md) |
| `hardu` | Hard-U (Hard-OOD): Hard-ID's generators, tested on unseen templates and shifted coefficients | [`hard-u-spec.md`](hard-u-spec.md) |
| `ood2` | Hard2's cases plus coefficient-shifted cases | [`ood2-spec.md`](ood2-spec.md) |
| `ood2r` | Hard's cases plus coefficient-shifted cases | [`ood2r-spec.md`](ood2r-spec.md) |

`ood2r` is defined in `src/pde_rsi/bench/splits.py` and built by `scripts/build_ood2r.py`; `bench.py run` does not
offer it as a choice.

Hard and Noisy select cases from the public release, so their test cases are held out from the entrant but not
sealed. The sealed variants (Hard2, Hard-ID, Hard-U, OOD-2, OOD-2 revised) draw from the bench secret, and their
selections are fixed before any run. The selection files live under `data/bench/variants/` and
`evaluator_private/bench/<variant>/`, which are not part of this repository.

## Noise level

The generators set `noise_std = noise_fraction × RMS(clean solution at the sample points)`, with `noise_fraction`
fixed within a variant. A published `noise_std` would therefore reveal the exact RMS of the true solution, which a
solver could invert to pin a scale-type coefficient. `pde_rsi.bench.noise_level` removes it: with
`RSI_PDE_HIDE_NOISE_LEVEL=1`, case views (and hence the solver's `problem`) have no `noise_std`, and every task text
says the standard deviation is not given. `scripts/bench.py run` hides the noise level by default
(`--show-noise-level` publishes it), records `noise_level_hidden` in `bench_entry.json`, and `bench.py score` scores
such runs the same way. Tests: `tests/test_noise_level.py`.

## Running

```bash
source scripts/env.sh
# one entrant run (GPU node; two cores per part, six for --track all)
python scripts/bench.py run --track all --entrant pde-rsi-v3.4 --model opus55 --cores 2,3,4,5,6,7 --output runs/<name>
python scripts/bench.py run --track tex --entrant claude-code --model opus55 --cores 8,9 --output runs/<name>
# hidden-test scoring of every round, then the table
python scripts/bench.py score --runs runs/<name> --cores 10,11,12,13
python scripts/bench.py report
```

`RSI_PDE_BENCH_SMOKE=1` shrinks the budget for an integration test; its runs are never results.

`--prompt-cache` (harness entrants on Bedrock Converse models) sends each model call with cache points after the
system prompt, the first message and the last message (5-minute TTL), so a call that repeats an earlier prefix is
billed at the cache-read rate. The prompts are unchanged; the metered cache reads and writes still count toward the
prompt-token cap. The run's `bench_entry.json` records `"prompt_cache": true`.

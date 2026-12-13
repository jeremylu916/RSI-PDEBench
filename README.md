# RSI-PDEbench: A Benchmark for Self-Improving Agents in PDE Solving

[Paper (arXiv:2611.14949)](https://arxiv.org/abs/2611.14949) · [Website](https://jeremylu916.github.io/RSI-PDE/)

RSI-PDEbench measures whether an AI agent can improve its own scientific code. An **entrant** is a self-improvement
harness: for one fixed foundation model, it develops a PDE solver program under a fixed budget, using only training
and validation cases. The benchmark scores the solver that the harness retained after every round on a **hidden test
split** that no entrant ever sees.

Each case is an identify-then-solve problem. The solver receives 256 noisy samples of the solution of an unknown
equation from a class library, together with black-box forcing, initial and boundary data. It must identify the
equation class and its coefficients and return the solution on the whole domain. A case passes when the space-time
and final-time relative L2 errors are within tolerance and the initial and boundary data are met exactly.

This repository contains the benchmark generators, the evaluator, the RSI-PDE harness, the native coding-agent
baselines (Claude Code and Codex) and the tests. The full specification is in
[`docs/rsi-pde-bench.md`](docs/rsi-pde-bench.md).

## The benchmark at a glance

| Part | `--track` | Problems | Templates | Train | Validation | Hidden test |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| I | `tex` | `pde_benchmarks.tex`, Problems 1–11 (Poisson, heat, convection–diffusion, Burgers, wave, fractional PDEs) | 20 | 20 | 20 | 100 |
| II | `ext` | `pde_benchmarks.tex`, Problems 12–16 (Kuramoto–Sivashinsky, Navier–Stokes, Cahn–Hilliard, Maxwell) | 10 | 10 | 10 | 50 |
| III | `inventory` | 12 dataset-based families (Burgers, Darcy, Poisson, Helmholtz, Navier–Stokes, Kolmogorov, Allen–Cahn, …) | 12 | 12 | 12 | 60 |

- **Budget per run** (the same for every entrant and model): 2 h of improvement time, 400 model calls, 40 M prompt
  tokens, 1.5 M output tokens and 30 gated validation submissions. Every model call goes through a metering proxy
  that enforces these caps.
- **Scores:** the held-out pass rate after N rounds, the gain over a single-run entrant (one model call, frozen as
  returned) and the dev–test gap.
- **Variants:** Full (default), Hard, Noisy, Hard0, Full0, Hard2, Hard-ID, Hard-U (Hard-OOD), OOD-2 and OOD-2
  revised; see [`docs/rsi-pde-bench.md`](docs/rsi-pde-bench.md#variants) and the variant specs in [`docs/`](docs/).
- **Equations:** Parts I–II in [`pde_benchmarks.tex`](pde_benchmarks.tex); the Part III families in
  `src/pde_rsi/inventory.py` and `src/pde_rsi/equations_inventory.py`. The manufactured code-protocol cases in
  `benchmarks/` are described in [`docs/benchmark-problems.md`](docs/benchmark-problems.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/pde_rsi/` | case generators, reference solvers, evaluator, solver sandbox, model client and the improvement harness (`code_agents.py`, `controller.py`, `modular.py`) |
| `src/pde_rsi/bench/` | benchmark specification (`spec.py`), splits and variants, metering proxy, hidden-test evaluation |
| `scripts/bench.py` | run an entrant, score it on the hidden test, report the headline numbers |
| `scripts/run_native_agent.py` | the Claude Code and Codex baselines in the same sandbox and budget |
| `scripts/build_*.py`, `scripts/bench_*.py` | references, calibration probes and variant selection |
| `configs/` | model configurations (`agent_models/`), prices, environment locks |
| `containers/` | Apptainer and Docker recipes |
| `benchmarks/` | the manufactured code-protocol cases |
| `tests/` | unit and integration tests |
| `docs/` | benchmark specification and variant specs |

## Setup

Requirements:

- Linux with [bubblewrap](https://github.com/containers/bubblewrap) 0.6+ and unprivileged user namespaces (every
  candidate solver runs in a bubblewrap sandbox);
- conda (the project environment is created inside the repository, in `envs/pde-rsi`);
- for GPU (PINN) solves, a separate Python environment with CUDA PyTorch, NumPy and SciPy
  (`containers/gpu-solver-requirements.txt`);
- for model-driven runs, access to the models through Amazon Bedrock; for the native baselines, the Claude Code and
  Codex command-line tools.

```bash
git clone https://github.com/jeremylu916/RSI-PDEBench.git
cd RSI-PDEBench
bash scripts/setup_env.sh        # creates envs/pde-rsi from environment.yml and installs the package
source scripts/env.sh            # keeps caches and temporary files inside the project
bash scripts/test.sh             # unit tests
```

Set the GPU interpreter with `PDE_RSI_GPU_ENV=/path/to/env` or in `configs/gpu_env.json`. Set
`PDE_RSI_PROJECT_ROOT` if the code runs from a different directory than the clone.

### API key

The model client reads the Bedrock API key from `.runtime/secrets/bedrock_api_key`, a path inside the git-ignored
`.runtime/` directory. Create the file yourself and never commit it:

```bash
mkdir -p .runtime/secrets && chmod 700 .runtime/secrets
printf '%s\n' "$YOUR_BEDROCK_API_KEY" > .runtime/secrets/bedrock_api_key && chmod 600 .runtime/secrets/bedrock_api_key
```

To use an environment variable instead, remove `api_key_file` from the model configuration in
`configs/agent_models/`; the client then reads `AWS_BEARER_TOKEN_BEDROCK`. Entrants never see the key: the metering
proxy holds it and gives each entrant a loopback endpoint with a dummy credential.

### Data

Generated data (`data/`), downloaded datasets (`external/`) and run outputs (`runs/`) are not part of the repository.

- **Part III** needs the inputs of the DiffusionPDE test set (Huang et al., 2024) in
  `external/DiffusionPDE-data/testing`; then run `python scripts/extract_inventory_inputs.py` and
  `python scripts/build_inventory_references.py`.
- **Part II** references without a closed form: `python scripts/build_pdebench_ext_references.py`.
- **Hidden test:** the evaluator-only material (secret seed, hidden-test inputs, references and per-case scores) lives
  in `evaluator_private/`, which is never distributed. To draw your own hidden test, create a secret once:

  ```bash
  python -c "from pde_rsi.bench.splits import secret; secret(create=True)"
  ```

## Running the benchmark

```bash
source scripts/env.sh
# an RSI-PDE harness run over all three parts (two CPU cores per part)
python scripts/bench.py run --track all --entrant pde-rsi-v3.4 --model opus55 --cores 2,3,4,5,6,7 --output runs/<name>
# a native coding-agent baseline on one part
python scripts/bench.py run --track tex --entrant claude-code --model opus55 --cores 8,9 --output runs/<name>
# score every round of the retained solver on the hidden test, then print the table
python scripts/bench.py score --runs runs/<name> --cores 10,11,12,13
python scripts/bench.py report
```

- `--entrant`: the harness configurations `pde-rsi-v2` … `pde-rsi-v3.10` (each adds options to the previous ones;
  see `HARNESS_OPTIONS` in `scripts/bench.py`; `pde-rsi-v3.4` is the core loop described in the paper), or the
  native baselines `claude-code` (with `opus55` or `sonnet45`) and `codex` (with `gpt55` or `gpt61`). A harness run
  also produces the single-run entrant under its own metering lane.
- `--model`: a key of `MODELS` in `src/pde_rsi/bench/spec.py`.
- `--variant`: `full` (default), `hard`, `noisy`, `hard0`, `full0`, `hard2`, `hardid`, `hardu`, `ood2`.
- `--prompt-cache`: Bedrock prompt caching for harness entrants (changes the cost, not the prompts).
- `RSI_PDE_BENCH_SMOKE=1` shrinks the budget for an integration test.

To evaluate a single solver file on a public split:

```bash
rsi-pde-bench-eval path/to/solver.py --track tex --split bench-val
```

## License

The code is released under the MIT License ([`LICENSE`](LICENSE)). Data derived from the DiffusionPDE test set keeps
its CC BY-NC-SA 4.0 licence; see [`NOTICE`](NOTICE).

## Citation

```bibtex
@misc{lu2026rsipdebench,
  title         = {{RSI-PDEbench}: A Benchmark for Self-Improving Agents in {PDE} Solving},
  author        = {Lu, Binghang and Cao, Lang and Mou, Changhong and Sun, Yige and Kong, Cindy and Deng, Zheyuan and
                   Yuan, Tian and Hu, Bing and Zhang, Runyu and Lu, Na and Lin, Guang},
  year          = {2026},
  eprint        = {2611.14949},
  archivePrefix = {arXiv}
}
```

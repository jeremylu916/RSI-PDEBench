# OOD-2: Hard2's cases plus shifted coefficients

Variant `ood2` (sealed pool and selection under `evaluator_private/bench/ood2`). It combines the Hard2 cases with
coefficient-shifted test cases, all posed noise-free.

## Rules

- **Base: Hard2's 200 cases** ([`rsi-pde-bench.md`](rsi-pde-bench.md), Variants): the Hard rule (the cases that the
  four frozen calibration programs fail most) applied to a fresh draw sealed in `evaluator_private/bench/hard2`.
- **Noise-free:** every case is posed with noise fraction 0, as Hard0; the noise level is not stated.
- **Main coefficient per template, as Hard2's generator draws it** (`src/pde_rsi/expanded.py`,
  `src/pde_rsi/inventory.py`; L = log-uniform, U = uniform):
  - Part I: 1a, 2a, 3a, 7, 8 D (L 0.05–1); 1b, 1c D (L 0.3–3); 2b, 2c D (L 0.05–0.5); 3b Péclet (L 5–150);
    3c Péclet (L 5–120); 3d D (U 0.005–0.03); 4a D (U 0.05–0.5); 4b D (U 0.005/π–0.03/π); 4c D (L 0.005–0.03);
    5 D (U 0.1–1); 6, 9 fractional order α (U 0.2–0.9; template 9's D is fixed at 1 in this generator).
  - Part II: 13a ν (L 0.005–0.1, capped by 2/(k²T)); 14a mobility M (U 0.5–1.5); 14b interface width ε (U 0.1–0.16;
    its mobility is fixed at 1); 15a, 15b wave speed c (U 0.5–2); 16a k (U 0.5–2.9); 16b k (U 5–14, in the gaps).
  - Part III: Gaussian Burgers D (U 0.05–0.2); convection–diffusion D (U 0.5–1.5); Helmholtz k (U 0.5–2);
    Navier–Stokes ν (U 5e-4–2e-3); Kolmogorov ν (U 7e-4–1.5e-3); Allen–Cahn λ (U 0.6–1); ADR λ (U 0.3–0.6).
- **Coefficient shift:** each template's main coefficient has its range split at the midpoint, geometric for
  log-uniform ranges. Training and validation cases come from one half; the shifted test cases come from the other.
  Which half is held out is a coin from the bench secret, per template. No agent's results enter the coin.
- **Re-split of the 200:** per template, Hard2's cases in the training half give its training and validation cases
  (in Hard2's fixed hash order: 1 training case, then 1 validation case, the rest test); its cases in the held-out
  half are test cases. A template with no case in its training half has no training case, and all its cases are test
  cases.
- **Shifted pool:** for each template with a training case, cases of Hard2's generator from a sealed stream of the
  bench secret, kept in order when the main coefficient falls in the held-out half, until 20 per template. The pool,
  its inputs, references and calibration rows are evaluator-only.
- **Ranking:** the four calibration programs score the pool as they scored Hard2's (at the release's 1 % noise);
  fewest passes first, ties by the highest mean capped relative L2. The top 100 across all templates are the shifted
  test cases; some templates may get none. All 300 cases are then posed noise-free.
- **Reported apart and together:** Hard2 cases (training half and held-out half) and the 100 shifted cases.
- **Task text:** as Full and Noisy (no unseen-types notice).
- **Fixed in advance:** the generator code, the coins, the pool and the selection are hashed in a commitment before
  any run.

## Code

`src/pde_rsi/bench/ood2.py`; `scripts/build_ood2.py status|select`; `scripts/build_expanded_references.py --source
ood2`; `scripts/bench_calibrate.py --tracks tex-o2 ext-o2 inventory-o2`; `tests/test_ood2.py`.

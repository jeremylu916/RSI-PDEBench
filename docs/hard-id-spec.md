# Hard-ID: a subset in which identification has to come from the data

Variant `hardid` (case prefixes `it`, `iv`, `ih`). In the release cases, some coefficients can be read off the
side data (forcing, initial or boundary data) or a fixed template structure, and noise-free samples allow exact
identification. Hard-ID removes these shortcuts, so that a solver passes only by identifying the hidden coefficients
from the noisy samples.

## Goal

A subset in which:

- the hidden coefficients can be learned only from the noisy samples;
- every case can be solved in principle;
- no case is chosen by any agent's results.

## Rules

- **R1. Side data independent of the coefficients.**
  - The forcing, initial data, boundary data and input fields, the sample locations and every public view attribute
    (domain, final time, grids, `max_seconds`) are drawn without reference to the hidden coefficients.
  - The solution is then computed from them (forward construction) instead of being chosen first (manufactured).
    This also removes fixed solution shapes, amplitudes and frequencies.
- **R2. No constants.** Every hidden coefficient is drawn per case from a continuous range. The range is the same for
  training, validation and test, so training labels never reveal a fixed value.
- **R3. Same noise and tolerances as Full.** 256 samples with 1 % RMS noise, the noise level hidden; tolerances 2e-3
  (Elliptic equation: 5e-2); the bench's hardened ranges are kept.
- **R4. Feasible cases only.**
  - An oracle knows the true class. It fits the coefficients to the case's own noisy samples by least squares,
    starting at the truth and using the reference forward model (`src/pde_rsi/bench/oracle.py`).
  - It must reach at most half the tolerance in both the space-time and the final-time error. The other half is
    left for an entrant's own discretization error.
  - Cases the oracle fails are dropped and counted per template.
- **R5. Selection without agents.**
  - A pool of 40 cases per template is drawn from the bench secret, with secret DiffusionPDE instances.
  - In the order of the cases' secret ids, the first 7 cases that pass R4 give 1 training, 1 validation and 5 test
    cases per template. A template with fewer feasible cases keeps what it has: 1 training, 1 validation and the rest
    as test cases (all test cases if fewer than 3).
  - No probe or entrant result ranks or filters cases.

## Checks (on a public calibration draw)

- **C1. Side-data invariance:** for each template, pairs of cases with the same side-data seed and redrawn
  coefficients must have identical side data at 10^4 random points and identical public views, and their references
  must differ by more than 10 × the tolerance.
- **C2. Constants:** every hidden coefficient varies across the draw.
- **C3. References:** closed forms where they exist; otherwise a computed reference that agrees with a refined solve
  to 1e-4 relative or better; every reference passes its own evaluator.
- **C4. Feasibility:** the R4 pass rate per template. Ranges are not narrowed for templates with a low rate; the pool
  of 40 cases per template leaves room for them.
- **C5. Tests:** unit tests for C1–C4 (`tests/test_hardid.py`, `tests/test_hardid_ext.py`).

## Per-template scope

Hard-ID keeps 39 of the 42 templates. Left out: 10 and 11 (variable-order Caputo: no forward construction with a
reference that can be verified) and 13b (Kovasznay flow: an exact Navier–Stokes solution whose boundary data are the
solution itself). Templates with nothing to identify stay in as forward-solve cases.

**Part I** (18 templates; forward cases in `equations_bench.py`, samplers in `src/pde_rsi/bench/hardid.py`):

| Template | Hidden | Hard-ID case | Reference |
| --- | --- | --- | --- |
| 1a Poisson, manufactured | D | forcing −F s″ with its own amplitude F; u = lift + (F/D) s | closed form |
| 1b Poisson, multiscale | D | forcing 4π²A₁ sin 2πx + 250π²A₂ sin 50πx, random A₁, A₂ | closed form |
| 1c Poisson, interior layer | D | forcing F·2a³r/(1+a²r²)², boundary values drawn on their own | closed form |
| 2a Heat, manufactured | D | sine-mode initial data on an affine lift; forcing Σ F tᵠ sin(kπx/L) | Laplace inversion per mode |
| 2b, 2c, 4b | D | unchanged | closed form, Cole–Hopf |
| 3a Convection–diffusion, manufactured | D, v | initial data flat at both ends; forcing Σ F sin(kπx/L) cos ωt | Chebyshev, exact time steps |
| 3b Steady boundary layer | v/D | unchanged; boundary values given exactly | closed form |
| 3c Steady layer with source | D, v | \|v\| drawn from 0.5–2 | closed form |
| 3d Advected Gaussian | D, v | zero boundary values | Chebyshev, exact time steps |
| 4a Burgers, manufactured | D | unforced, odd sine-series initial data | Cole–Hopf quadrature |
| 4c Viscous shock | D | tanh step of its own width, constant boundary values | Cole–Hopf in the shock frame |
| 5 2-D wave | D | unforced, sine-mode initial data | closed form |
| 6 Fractional ODE | α | forcing F tᵠ, q in 0.05–0.5 | closed form |
| 7 Time-fractional diffusion | D, α | as 2a, Caputo order α | Laplace inversion per mode |
| 8 Multi-term | D, α₁, α₂, w₁, w₂ | as 2a, two Caputo terms | Laplace inversion per mode |
| 9 Zero initial data | D, α | one mode, forcing F tᵠ sin x; D drawn | Laplace inversion |

**Part II** (9 templates; `equations_ext.py`, samplers in `src/pde_rsi/bench/hardid_ext.py`, whose docstring lists
each sampler): forward cases 12a (Kuramoto–Sivashinsky), 14a (Cahn–Hilliard), 15b (Maxwell TE_z) and 16a, 16b
(time-harmonic curl-curl) carry `"forward": true`; 13a (Taylor–Green, ν drawn independently of k and T) and 14b
(spinodal decomposition, M and ε drawn) change their samplers only; 12b and 15a keep the release samplers.

**Part III** (12 families; `equations_inventory.py`, `hardid.convdiff_reference`):

| Family | Hidden | Hard-ID change | Reference |
| --- | --- | --- | --- |
| burgers_random | D | D drawn from 0.007–0.014 | ETDRK4 (builder) |
| ns | ν, μ | drag μ drawn from 0–0.1 | integrating-factor RK4 (builder) |
| convdiff | D, c | zero boundary values; centre 6–9; data minus their affine interpolant | Chebyshev, exact time steps |
| burgers_gauss, helmholtz, kolmogorov, allen_cahn, burgers2d, adr | as Full | unchanged | builder |
| darcy, poisson, Elliptic equation | none | unchanged (forward solves) | builder |

The heavy Part III families are fitted with one Gauss–Newton step from the truth on the builder's coarse grid.

## Code and data

- `src/pde_rsi/bench/hardid.py` (samplers, pool, ids), `hardid_ext.py`, `oracle.py`; variant `hardid` in
  `src/pde_rsi/bench/splits.py` (task ids do not depend on the split).
- `scripts/build_hardid.py check|select`: references, the R4 oracle check and the sealed selection.
- Evaluator-only: everything about the sealed pool is in `evaluator_private/bench/hardid` (inputs of the secret
  DiffusionPDE instances, references, R4 rows, selection). The public calibration draw (`hc-` sources, instances
  110–119) goes to `data/bench/hardid/calibration`.

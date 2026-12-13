# OOD-2, revised: Hard's cases plus shifted coefficients

Variant `ood2r` (its build lives in `evaluator_private/bench/ood2r`). It applies the coefficient shift of Hard-U's
rule U6 ([`hard-u-spec.md`](hard-u-spec.md)) to the Hard variant's own cases. It replaces OOD-2
([`ood2-spec.md`](ood2-spec.md), built on Hard2's cases), which stays sealed as it was.

## Rules

- **Base: Hard's 200 cases** ([`rsi-pde-bench.md`](rsi-pde-bench.md), Variants: the 1001-case release's cases that
  the four frozen calibration programs fail most), posed as Hard poses them: 1 % noise, its level not given.
- **Hard's 151 test cases are kept unchanged.** They keep Hard's task ids, so their samples and noise are the same as
  in Hard (all three parts seed them from the task id).
- **Coefficient shift (U6):** each seen template's main coefficient has its range split at the midpoint, geometric
  for log-uniform ranges; training and validation cases come from one half; 5 extra test cases come from the other.
  Which half is held out is a coin from the bench secret, per template (OOD-2's coins). Templates with nothing to
  identify (Kuramoto–Sivashinsky, Darcy, Poisson, the Elliptic equation) get no shifted test.
- **Main coefficients:** OOD-2's (the release generator's ranges), plus three templates Hard trains on: 10 and 11, c,
  the amplitude of the variable fractional order (U 0.3–1.35 and U 0.2–0.95); 2-D Burgers, cx, the x transport
  coefficient (U 0.75–1.05). Every Hard case lies in its range.
- **Training and validation in one half:** of Hard's 49 training and validation cases, those in the training half
  stay; those in the held-out half are replaced, in their split, by fresh cases of their template. No released case
  becomes a test case, and no Hard test case becomes a training case.
- **Seen templates (27):** a Hard training case and a main coefficient. Part I: 1c, 2a, 2b, 2c, 3a, 3d, 4a, 4b, 4c,
  5, 7, 8, 9, 10, 11; Part II: 13a, 14a, 14b, 15a, 16a; Part III: ADR, Allen–Cahn, 2-D Burgers,
  convection–diffusion, Helmholtz, Kolmogorov, Navier–Stokes.
- **Replacements:** OOD-2's sealed stream of the template (the release generator, secret seed and DiffusionPDE
  instances), the first stream indices whose main coefficient lies in the training half.
- **Shifted pool:** the same stream, the first 20 indices in the held-out half, so the two never meet.
- **Shifted cases: 5 per seen template, the hardest:** fewest passes of the four calibration programs, ties by the
  highest mean capped relative L2, then the case id (`rank` in `bench/ood2.py`); the programs score the pool with the
  release's 1 % noise, as the variant is posed.
- **Composition:** 335 cases: 49 training and validation and 286 test (Hard's 151 and 135 shifted). Reported apart and
  together: Hard's test cases (training half and held-out half) and the shifted cases.
- **Task text:** as Full and Noisy (no unseen-types notice); the noise level is not given.
- **Fixed in advance:** the generator code, the coins, the pools, the replacements and the selection are hashed in a
  commitment before any run.

## Code

`src/pde_rsi/bench/ood2r.py`; `scripts/build_ood2r.py status|select`; `scripts/build_expanded_references.py --source
ood2r`; `scripts/bench_calibrate.py --tracks tex-o2r ext-o2r inventory-o2r`; `tests/test_ood2r.py`.

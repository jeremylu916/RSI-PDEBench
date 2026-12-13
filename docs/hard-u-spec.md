# Hard-U (Hard-OOD): Hard-ID's cases, tested on unseen templates and shifted coefficients

Variant `hardu` (case prefixes `ut`, `uv`, `uh`; pool ids `hu-...`; evaluator-only data in
`evaluator_private/bench/hardu`). In Hard-ID every test template also appears in training, with its true class and
coefficients, and in validation. Hard-U tests identification from data out of distribution: **the hidden test holds
templates that never appear in training or validation, and seen templates with coefficients outside the training
range.**

## Rules

- **Same cases as Hard-ID** ([`hard-id-spec.md`](hard-id-spec.md)): the Hard-ID generators (R1, R2), 1 % noise with
  the level hidden (R3), the R4 feasibility check, the 39 templates. Nothing about a case changes.
- **U1. Template split.** In each part, half of the templates (rounded down: 9 of 18, 4 of 9, 6 of 12) are *unseen*,
  drawn at random from the bench secret. No agent's results enter the draw.
- **U2. Splits.**
  - Training and validation: 1 case each per *seen* template.
  - Hidden test: 10 cases per *unseen* template, plus the shifted test cases of U6. Unseen templates contribute
    nothing else.
- **U3. Fresh sealed draw.** A new pool (40 cases per template) from the bench secret, with new secret DiffusionPDE
  instances. In the order of their secret ids, the first feasible cases of each template give its cases. With fewer
  feasible cases than needed, a template keeps what it has, as in Hard-ID.
- **U4. Unseen-types notice (optional).** By default the task text is the same as for Full and Noisy. With
  `scripts/bench.py run --variant hardu --unseen-notice`, every task text also states that the hidden test contains
  case types, and possibly equation classes of the library, that never appear in training or validation, and seen
  case types with coefficients outside the training and validation range (`RSI_PDE_UNSEEN_NOTICE=1`;
  `pde_rsi.bench.noise_level.UNSEEN_NOTICE`). The run's `bench_entry.json` records `"unseen_notice": true`. The class
  library itself is unchanged and lists every class.
- **U5. Fixed in advance.** The generator code, the template split and the selection are fixed and hashed in a
  commitment before any run; a later change is a new subset.
- **U6. Coefficient shift.** Each seen template's main coefficient (diffusivity, viscosity, wave speed, wavenumber,
  fractional order, reaction rate or transport coefficient; for 3b and 3c the Péclet number) has its range split at
  the midpoint, geometric for log-uniform ranges. Its training and validation cases come from one half; 5 further test
  cases come from the other half. Which half is tested is a coin from the bench secret, per template. The halves lie
  inside the ranges whose references were verified for Hard-ID. Seen templates without a coefficient
  (Kuramoto–Sivashinsky, Darcy, Poisson, the Elliptic equation) give no shifted test.

The hidden test has two groups, reported apart and together: unseen templates (10 cases each) and shifted coefficients
(5 per seen template).

## Code

Hard-U shares Hard-ID's samplers, oracle and build script: `scripts/build_hardid.py --variant hardu`,
`hardu_selection_path` in `src/pde_rsi/bench/hardid.py`, and variant `hardu` in `src/pde_rsi/bench/splits.py`.

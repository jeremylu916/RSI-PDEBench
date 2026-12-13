"""Hard-ID samplers of the ext track, pde_benchmarks.tex Problems 12-16 (docs/hard-id-spec.md, part II).

Rule R1: the forcing, initial and boundary data and the public view attributes (domain, final time) are drawn
without reference to the hidden coefficients THETA[case], and the solution is computed from them. Every sampler
draws its side data first, from the generator r, and the hidden coefficients last, from theta_rng (default: r,
continuing the same stream). Side data never depend on theta, so two calls with equal r streams and different
theta_rng give the same side data and different coefficients (check C1).

A pool case's spec is built as in expanded.ext_spec:
    spec = px.make_spec(case, "evolution"); spec.update(ext_values(case, r))
Forward cases (12a, 14a, 15b, 16a, 16b) carry spec["forward"] = True, which equations_ext dispatches on; their specs
still hold make_spec's inert manufactured keys (e.g. A, beta), which no forward branch reads. 13a and 14b change
their samplers only; 12b and 15a are the release's samplers unchanged; 13b is not part of Hard-ID.

12a  Kuramoto-Sivashinsky, forward (nothing to identify). L ~ U[2 pi, 6 pi], T ~ U[0.5, 1]; u0 = three modes
     cos(2 pi j x/L + phase), j in 1-4, amplitude U[0.3, 1]; f = two zero-mean modes (j in 1-4, amplitude
     U[0.5, 2]) times cos(omega t), omega ~ U[1, 2 pi]. No closed form: reference_forward (ETDRK4).
13a  Taylor-Green vortex [nu]. k in 1-4, T ~ U[0.5, 2]; nu ~ logU[0.005, 0.06] independent of k and T (the
     release capped nu at 2/(k^2 T)), so exp(-2 nu k^2 T) >= exp(-3.84).
14a  Cahn-Hilliard, forward [M, eps]. L ~ U[2, 4], T ~ U[0.1, 0.3]; u0 = A cos(kx) cos(ky), k = 2 pi/L,
     A ~ U[0.3, 0.8], plus three modes of amplitude U[0.02, 0.1]; f = three zero-mean modes (amplitude U[0.5, 2])
     times cos(omega t), omega ~ U[2, 20]; mode indices (j, l) with |j|, |l| <= 3. M ~ U[0.5, 1.5],
     eps ~ U[0.05, 0.15]. No closed form: reference_forward (ETDRK4).
14b  Spinodal decomposition [M, eps]: the release's initial modes and T ~ U[0.3, 0.5]; M ~ U[0.5, 1.5] (was 1),
     eps ~ U[0.1, 0.16]. Reference: pdebench_ext_reference.cahn_hilliard, as before.
15b  Maxwell TE_z, current-driven, forward [c]. a, b ~ U[1, 2], T ~ U[0.5, 1]; zero initial fields; J = three
     cavity modes (m, n) in {1, 2, 3}^2, each with a profile (constant, cos(omega t) or sin(omega t), omega ~
     U[1, 10]) and amplitudes +-U[0.5, 1.5] for Jx and Jy. c ~ U[0.5, 2]. Closed form (equations_ext).
16a  Time-harmonic curl-curl, low frequency, forward [k]: f = two vector modes (P, N) in {1, 2, 3}^2 with
     amplitudes +-U[0.5, 1.5]; k ~ U[0.5, 2.9], below the first cavity eigenvalue. Closed form.
16b  As 16a with (P, N) in {1, ..., 4}^2 and k inside a gap of the cavity eigenvalues (expanded.maxwell_gaps),
     30-70 % across it. Closed form.
"""

import math

import numpy as np

from .. import equations_ext as eq
from .. import expanded as X
from ..pdebench_ext_reference import reference_forward  # noqa: F401  (re-exported: references of 12a and 14a)

THETA = {"12a": (), "12b": (), "13a": ("nu",), "14a": ("M", "eps"), "14b": ("M", "eps"), "15a": ("c",),
         "15b": ("c",), "16a": ("k",), "16b": ("k",)}
CASES = tuple(THETA)
FORWARD = eq.FORWARD  # templates with spec["forward"] = True
TWO_PI = 2*math.pi

# Reference resolutions of the computed cases, as in scripts/build_pdebench_ext_references.SETTINGS: (grid points per
# direction, ETDRK4 steps per output interval of pdebench_ext.evaluation_axes: 500 intervals for 12a, 20 for 14a and
# 14b). "fine" is the stored reference, "coarse" the second solve whose difference estimates its error. 12a and 14a
# use reference_forward (u[t, x] and u[t, y, x], no component axis); 14b uses pdebench_ext_reference.cahn_hilliard.
#   12a: fine vs (512, 8) about 3e-12 relative L2 (tests/test_hardid_ext.py).
#   14a: fine covers the whole Hard-ID range: n = 256 gives dx <= eps/3.2 for every L <= 4, eps >= 0.05, and 180
#        substeps give h = T/3600 <= 8.4e-5 <= 0.05 eps^2/M for every T <= 0.3, eps >= 0.05, M <= 1.5. Against
#        (512, 360) at the stiffest corner (L 4, T 0.3, M 1.5, eps 0.05): 1.7e-7 and 2.1e-7 on two side-data draws.
SETTINGS = {"12a": {"fine": (256, 4), "coarse": (128, 2)},
            "14a": {"fine": (256, 180), "coarse": (128, 90)},
            "14b": {"fine": (256, 100), "coarse": (128, 50)}}


def reference_settings(spec):
    """A cheaper (n, substeps) than SETTINGS for one forward 12a or 14a spec, e.g. for the R4 oracle's repeated
    forward solves. 14a (calibrated at the stiffest corner against a solve at twice the resolution and half the step):
    n >= 3.2 L/eps grid points (dx <= eps/3.2; 128, 192 or 256 in the Hard-ID ranges) and steps h <= 0.05 eps^2/M,
    which the explicit cubic term needs. It reads the hidden coefficients, which an evaluator-only solve may."""
    if spec["problem"] == "12a":
        return SETTINGS["12a"]["fine"]
    length, eps, M = spec["b"], spec["eps"], spec["M"]
    n = next((size for size in (128, 192, 256, 384, 512) if size >= 3.2*length/eps), 512)
    substeps = max(4, math.ceil(spec["T"]/20/(0.05*eps*eps/M)))
    return n, substeps


def _uniform(r):
    return lambda a, b: float(r.uniform(a, b))


def _signed(r, low, high):
    return float(r.choice([-1.0, 1.0]))*float(r.uniform(low, high))


def _pairs(r, count, candidates):
    """count distinct pairs from candidates, in draw order."""
    index = r.choice(len(candidates), size=count, replace=False)
    return [candidates[int(i)] for i in index]


# 2-D Fourier modes cos(2 pi (j x + l y)/L + phase) up to |j|, |l| <= 3, one of each +-(j, l) pair
HALF_PLANE = [(j, l) for j in range(0, 4) for l in range(-3, 4) if j > 0 or l > 0]


def side_values(case, r):
    """The hidden spec's values except THETA[case] (forcing, initial data, domain, final time), drawn from r."""
    u = _uniform(r)
    if case == "12a":
        length, T = u(TWO_PI, 3*TWO_PI), u(0.5, 1.0)
        initial = [[u(0.3, 1.0), int(j), u(0.0, TWO_PI)] for j in sorted(r.choice(np.arange(1, 5), 3, replace=False))]
        forcing = [[u(0.5, 2.0), int(j), u(0.0, TWO_PI)] for j in sorted(r.choice(np.arange(1, 5), 2, replace=False))]
        return dict(forward=True, b=length, T=T, initial_modes=initial, forcing_modes=forcing, omega=u(1.0, TWO_PI))
    if case == "13a":
        k = int(r.integers(1, 5))
        return dict(b=TWO_PI, d=TWO_PI, k=k, T=u(0.5, 2.0))
    if case == "14a":
        length, T = u(2.0, 4.0), u(0.1, 0.3)
        A = u(0.3, 0.8)
        initial = [[A/2, 1, 1, 0.0], [A/2, 1, -1, 0.0]]  # A cos(kx) cos(ky)
        initial += [[u(0.02, 0.1), j, l, u(0.0, TWO_PI)]
                    for j, l in _pairs(r, 3, [m for m in HALF_PLANE if m not in ((1, 1), (1, -1))])]
        forcing = [[u(0.5, 2.0), j, l, u(0.0, TWO_PI)] for j, l in _pairs(r, 3, HALF_PLANE)]
        return dict(forward=True, b=length, d=length, T=T, initial_modes=initial, forcing_modes=forcing,
                    omega=u(2.0, 20.0))
    if case == "14b":  # the release's initial modes (expanded.ext_values)
        modes = []
        while len(modes) < 5:
            kx, ky = int(r.integers(0, 6)), int(r.integers(0, 6))
            if (kx or ky) and (kx, ky) not in [(m[1], m[2]) for m in modes]:
                modes.append([u(0.04, 0.1), kx, ky, u(0.0, TWO_PI)])
        return dict(b=TWO_PI, d=TWO_PI, T=u(0.3, 0.5), modes=modes)
    if case == "15b":
        a, b, T = u(1.0, 2.0), u(1.0, 2.0), u(0.5, 1.0)
        modes = []
        for m, n in _pairs(r, 3, [(m, n) for m in (1, 2, 3) for n in (1, 2, 3)]):
            profile = int(r.integers(0, 3))  # 0: constant, 1: cos(omega t), 2: sin(omega t)
            omega = u(1.0, 10.0) if profile else 0.0
            jx, jy = [0.0]*3, [0.0]*3
            jx[profile], jy[profile] = _signed(r, 0.5, 1.5), _signed(r, 0.5, 1.5)
            modes.append([m, n, omega, *jx, *jy])
        return dict(forward=True, b=a, d=b, c0=0.0, T=T, current_modes=modes)
    if case in ("16a", "16b"):
        top = 3 if case == "16a" else 4
        pairs = _pairs(r, 2, [(P, N) for P in range(1, top+1) for N in range(1, top+1)])
        return dict(forward=True, forcing_modes=[[P, N, _signed(r, 0.5, 1.5), _signed(r, 0.5, 1.5)] for P, N in pairs])
    raise ValueError(f"No Hard-ID side sampler for {case!r}")


def theta_values(case, r):
    """THETA[case], drawn from r without reference to the side data."""
    u = _uniform(r)
    if case == "13a":
        return dict(nu=X.log_uniform(r, 0.005, 0.06))
    if case in ("14a", "14b"):
        M = u(0.5, 1.5)
        return dict(M=M, eps=u(0.05, 0.15) if case == "14a" else u(0.1, 0.16))
    if case in ("15a", "15b"):
        return dict(c=u(0.5, 2.0))
    if case == "16a":
        return dict(k=u(0.5, 2.9))  # below the first cavity eigenvalue pi
    if case == "16b":
        gaps = X.maxwell_gaps(5.0, 14.0)
        low, high = gaps[int(r.integers(0, len(gaps)))]
        return dict(k=low+(high-low)*u(0.3, 0.7))
    if case in ("12a", "12b"):
        return {}
    raise ValueError(f"No Hard-ID coefficient sampler for {case!r}")


def ext_values(case, r, theta_rng=None):
    """Values of one Hard-ID pool case (r: numpy Generator). theta_rng, when given, draws THETA[case] instead of r, so
    that ext_values(case, r1, theta_rng=r2) with r1 a copy of r keeps the side data and redraws the coefficients."""
    if case not in THETA:
        raise ValueError(f"{case!r} is not a Hard-ID ext template")
    if case in ("12b", "15a"):  # the release's samplers, unchanged
        values = X.ext_values(case, r)
        if theta_rng is not None and THETA[case]:
            values.update(theta_values(case, theta_rng))
        return values
    values = side_values(case, r)
    values.update(theta_values(case, r if theta_rng is None else theta_rng))
    return values

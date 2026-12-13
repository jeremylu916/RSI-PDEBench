"""Hard-ID, ext track (docs/hard-id-spec.md, part II): samplers, side-data invariance under the hidden coefficients
(C1), closed forms (15b, 16a, 16b), ETDRK4 references (12a, 14a), and unchanged non-forward behaviour.

About a minute of CPU on one core. RSI_PDE_SLOW_TESTS=1 adds the 14a reference check at the stiffest corner of the
ranges (about 100 CPU-seconds). Run with: python -m unittest tests.test_hardid_ext -v
"""

import json
import math
import os
import shutil
import time
import unittest
from unittest import mock

import numpy as np
from scipy.linalg import expm

from pde_rsi import equations_ext as eq
from pde_rsi import expanded as X
from pde_rsi import pdebench_ext as px
from pde_rsi import pdebench_ext_reference as ref
from pde_rsi.bench import hardid_ext as H
from pde_rsi.bench import noise_level
from pde_rsi.runner import Budget

CHANGED = ("13a", "14a", "14b", "15b", "16a", "16b")  # templates with a coefficient whose sampler changed (12a: none)
CLOSED = ("13a", "15b", "16a", "16b")


def spec(case, seed, theta_seed=None):
    """A Hard-ID spec as the pool builds it; theta_seed redraws the coefficients from another stream."""
    s = px.make_spec(case, "evolution")
    theta_rng = None if theta_seed is None else X.rng("hardid-test-theta", case, seed, theta_seed)
    s.update(H.ext_values(case, X.rng("hardid-test", case, seed), theta_rng=theta_rng))
    return s


def pair(case, seed):
    """Two specs from the same side-data stream whose coefficients differ (one of them by at least 25 %)."""
    first = spec(case, seed)
    for theta_seed in range(100):
        second = spec(case, seed, theta_seed)
        if max(abs(second[k]-first[k])/abs(first[k]) for k in H.THETA[case]) >= 0.25:
            return first, second
    raise AssertionError("no coefficient redraw differs by 25 %")


def task(s, task_id="hardid-test"):
    klass, _, seconds, _ = px.CASES[s["problem"]]
    return px.ExtTask(task_id, klass, "evolution", s, max_seconds=seconds)


def relative(u, v):
    return float(np.sqrt(np.sum((u-v)**2)/np.sum(v**2)))


def grid_solution(s, n=64):
    """The solution on the evaluation grid ([t, (y,) x, component]); 14a/14b at low resolution (enough to compare
    different coefficients)."""
    axes = px.evaluation_axes(task(s))
    if eq.has_closed_form(s):
        if "t" not in axes:
            yy, xx = np.meshgrid(axes["y"], axes["x"], indexing="ij")
            return eq.exact(s, xx, 0.0, yy)[None]
        tt, yy, xx = np.meshgrid(axes["t"], axes["y"], axes["x"], indexing="ij")
        u = eq.exact(s, xx, tt, yy)
        if s["problem"] == "13a":  # pressure up to a constant, as the evaluator compares it
            u[..., 2] -= u[..., 2].mean(axis=(1, 2), keepdims=True)
        return u
    if s.get("forward"):
        return ref.reference_forward(s, n, axes["t"], axes["x"], H.reference_settings(s)[1])
    return ref.cahn_hilliard(s, n, axes["t"], axes["x"], 100)


def side_data(s, rng, count=2000):
    """forcing and (time-dependent cases) initial data at random points, also outside the domain and after T."""
    y0, y1 = px.y_range(s)
    a, b, T = s["a"], s["b"], s["T"] or 1.0
    x = rng.uniform(a-0.5*(b-a), b+0.5*(b-a), count)
    y = None if s["layout"] == "1d_periodic_time" else rng.uniform(y0-0.5*(y1-y0), y1+0.5*(y1-y0), count)
    t = rng.uniform(0.0, 2.0*T, count)
    out = {"forcing": eq.forcing(s, x, t, y)}
    if s["layout"] != "2d_steady":
        out["initial"] = eq.initial(s, x, y)
    return out


def tangential_on_walls(s, side, t):
    """max |Ex| on the bottom and top walls and |Ey| on the left and right walls (perfect conductor)."""
    y0, y1 = px.y_range(s)
    a, b = s["a"], s["b"]
    xs, ys, zero = a+(b-a)*side, y0+(y1-y0)*side, 0*side
    return max(np.abs(eq.exact(s, xs, t, y0+zero)[:, 0]).max(), np.abs(eq.exact(s, xs, t, y1+zero)[:, 0]).max(),
               np.abs(eq.exact(s, a+zero, t, ys)[:, 1]).max(), np.abs(eq.exact(s, b+zero, t, ys)[:, 1]).max())


def fd(g, var, h):
    """Fourth-order central difference of g(**point) in var with step h."""
    def derivative(**p):
        at = lambda shift: g(**{**p, var: p[var]+shift})  # noqa: E731
        return (-at(2*h)+8*at(h)-8*at(-h)+at(-2*h))/(12*h)
    return derivative


# ---------------------------------------------------------------- samplers
class SamplerTests(unittest.TestCase):
    def test_values_are_plain_json_and_forward_flags(self):
        def leaves(value):
            if isinstance(value, list):
                return [leaf for item in value for leaf in leaves(item)]
            return [value]
        for case in H.CASES:
            for seed in range(5):
                values = H.ext_values(case, X.rng("hardid-test", case, seed))
                self.assertEqual(json.loads(json.dumps(values)), values, case)
                for key, value in values.items():
                    for leaf in leaves(value):
                        self.assertIn(type(leaf), (int, float, bool) if key == "forward" else (int, float), (case, key))
                self.assertEqual(values.get("forward", False), case in H.FORWARD, case)
                self.assertTrue(set(H.THETA[case]) <= set(values), case)
        with self.assertRaises(ValueError):
            H.ext_values("13b", np.random.default_rng(0))

    def test_unchanged_templates_use_the_release_sampler(self):
        for case in ("12b", "15a"):
            for seed in range(3):
                self.assertEqual(H.ext_values(case, np.random.default_rng(seed)),
                                 X.ext_values(case, np.random.default_rng(seed)))

    def test_coefficient_ranges_vary_and_13a_decay_is_bounded(self):  # C2 and the 13a / 14b / 16b ranges
        draws = {case: [spec(case, seed) for seed in range(200)] for case in CHANGED+("15a",)}
        ranges = {("13a", "nu"): (0.005, 0.06), ("14a", "M"): (0.5, 1.5), ("14a", "eps"): (0.05, 0.15),
                  ("14b", "M"): (0.5, 1.5), ("14b", "eps"): (0.1, 0.16), ("15a", "c"): (0.5, 2.0),
                  ("15b", "c"): (0.5, 2.0), ("16a", "k"): (0.5, 2.9), ("16b", "k"): (5.0, 14.0)}
        for case, specs in draws.items():
            for name in H.THETA[case]:
                values = np.array([s[name] for s in specs])
                self.assertGreater(len(np.unique(values)), 190, (case, name))  # continuous, no constant
                low, high = ranges[case, name]
                self.assertTrue(np.all((values >= low) & (values <= high)), (case, name))
        decay = [2*s["nu"]*s["k"]**2*s["T"] for s in draws["13a"]]
        self.assertLessEqual(max(decay), 3.84+1e-12)
        self.assertGreater(len({s["k"] for s in draws["13a"]}), 3)
        eigen = sorted({math.pi*math.hypot(m, n) for m in range(6) for n in range(6) if m or n})
        for s in draws["16b"]:
            below, above = max(e for e in eigen if e < s["k"]), min(e for e in eigen if e > s["k"])
            self.assertGreaterEqual(min(s["k"]-below, above-s["k"]), 0.3*(above-below)-1e-12)

    def test_theta_redraw_keeps_every_other_value(self):
        for case in H.CASES:
            first, second = spec(case, 0), spec(case, 0, 1)
            rest = lambda s: {k: v for k, v in s.items() if k not in H.THETA[case]}  # noqa: E731
            self.assertEqual(json.dumps(rest(first)), json.dumps(rest(second)), case)


# ---------------------------------------------------------------- (a) side data do not depend on the coefficients
class InvarianceTests(unittest.TestCase):
    def test_side_data_bitwise_equal_and_solutions_differ(self):
        for case in CHANGED:
            first, second = pair(case, 0)
            one, two = side_data(first, np.random.default_rng(1)), side_data(second, np.random.default_rng(1))
            self.assertEqual(sorted(one), sorted(two))
            for name in one:
                self.assertEqual(one[name].shape, two[name].shape, (case, name))
                self.assertEqual(one[name].tobytes(), two[name].tobytes(), (case, name))
            difference = relative(grid_solution(first), grid_solution(second))
            print(f"\n(a) {case}: theta {[round(first[k], 4) for k in H.THETA[case]]} vs "
                  f"{[round(second[k], 4) for k in H.THETA[case]]}: solutions differ by {difference:.3g} relative")
            self.assertGreater(difference, 10*px.TOLERANCE, case)

    def test_side_data_never_read_the_coefficients(self):
        """Forward specs and 14b evaluate their forcing and initial data with the coefficients removed. (13a's initial
        data, the Taylor-Green vortex at t = 0, reads nu but equals exp(0) = 1 times its shape for every nu.)"""
        for case in ("12a", "14a", "14b", "15b", "16a", "16b"):
            s = spec(case, 2)
            blind = {k: v for k, v in s.items() if k not in H.THETA[case]}
            for name, value in side_data(blind, np.random.default_rng(3)).items():
                self.assertEqual(value.tobytes(), side_data(s, np.random.default_rng(3))[name].tobytes(), (case, name))

    def test_public_views_equal(self):
        with mock.patch.dict(os.environ, {noise_level.ENV: "1"}):
            for case in CLOSED:
                first, second = pair(case, 3)
                views = [px.ExtCase("case-x", task(s, f"hardid-test-view-{case}-{i}")).public_view()
                         for i, s in enumerate((first, second))]
                self.assertNotIn("noise_std", views[0])
                self.assertEqual(views[0], views[1], case)


# ---------------------------------------------------------------- (b) closed forms
class ClosedFormTests(unittest.TestCase):
    def test_15b_maxwell_residual_boundary_initial(self):
        rng = np.random.default_rng(4)
        for seed in range(3):
            s = spec("15b", seed)
            a, b, c, T = s["b"], s["d"], s["c"], s["T"]
            P = dict(x=a*rng.uniform(0.05, 0.95, 50), y=b*rng.uniform(0.05, 0.95, 50), t=T*rng.uniform(0.05, 1.0, 50))
            F = [lambda x, y, t, j=j: eq.exact(s, x, t, y)[..., j] for j in range(3)]
            J = eq.forcing(s, P["x"], P["t"], P["y"])
            ex_t, ey_t, hz_t = (fd(f, "t", 1e-4)(**P) for f in F)
            residuals = [ex_t-(c*fd(F[2], "y", 1e-3)(**P)-J[:, 0]), ey_t-(-c*fd(F[2], "x", 1e-3)(**P)-J[:, 1]),
                         hz_t+c*(fd(F[1], "x", 1e-3)(**P)-fd(F[0], "y", 1e-3)(**P))]
            scale = max(np.abs(J).max(), np.abs(ex_t).max(), np.abs(ey_t).max(), np.abs(hz_t).max())
            worst = max(float(np.abs(r).max()) for r in residuals)/scale
            self.assertLess(worst, 1e-7, seed)
            # perfect conductor: Ex = 0 on y = 0, b; Ey = 0 on x = 0, a (all t); zero fields at t = 0
            edge = tangential_on_walls(s, rng.uniform(0, 1, 200), T*rng.uniform(0, 1, 200))
            self.assertLess(edge/np.abs(eq.exact(s, P["x"], P["t"], P["y"])).max(), 1e-13)
            self.assertFalse(np.any(eq.initial(s, P["x"], P["y"])))
            self.assertLess(np.abs(eq.exact(s, P["x"], 0.0, P["y"])).max(), 1e-15)
            print(f"\n(b) 15b draw {seed}: PDE residual {worst:.2e} relative, tangential E on the walls {edge:.1e}")

    def test_15b_mode_amplitudes_match_matrix_exponential(self):
        """Each mode against expm of the augmented system (ex, ey, h, 1, cos, sin), also at exact resonance."""
        s = spec("15b", 5)
        a, b, c = s["b"], s["d"], s["c"]
        rows = list(s["current_modes"])
        m, n = rows[0][:2]
        rows.append([m, n, c*math.hypot(m*math.pi/a, n*math.pi/b), 0.3, 1.0, -0.5, -0.4, 0.7, 0.2])  # resonant
        ts = np.linspace(0.0, 2*s["T"], 9)
        for m, n, omega, *p in rows:
            alpha, beta = m*math.pi/a, n*math.pi/b
            G = np.zeros((6, 6))
            G[:3, :3] = c*np.array([[0, 0, -beta], [0, 0, alpha], [beta, -alpha, 0]])
            G[0, 3:], G[1, 3:] = -np.array(p[:3]), -np.array(p[3:])
            G[4, 5], G[5, 4] = -omega, omega
            expected = np.array([(expm(t*G)@[0, 0, 0, 1, 1, 0])[:3] for t in ts])
            x0, y0 = 0.37*a, 0.29*b
            shape = np.array([math.cos(alpha*x0)*math.sin(beta*y0), math.sin(alpha*x0)*math.cos(beta*y0),
                              math.cos(alpha*x0)*math.cos(beta*y0)])
            got = eq.exact({**s, "current_modes": [[m, n, omega, *p]]}, x0+0*ts, ts, y0+0*ts)/shape
            self.assertLess(np.abs(got-expected).max()/np.abs(expected).max(), 1e-11)

    def test_16_curl_curl_residual_boundary_and_mode_solve(self):
        rng = np.random.default_rng(6)
        for case in ("16a", "16b"):
            for seed in range(3):
                s = spec(case, seed)
                k = s["k"]
                P = dict(x=rng.uniform(0.05, 0.95, 50), y=rng.uniform(0.05, 0.95, 50), t=0*np.ones(50))
                ex, ey = (lambda x, y, t: eq.exact(s, x, t, y)[..., 0]), (lambda x, y, t: eq.exact(s, x, t, y)[..., 1])

                def curl(x, y, t):
                    return fd(ey, "x", 1e-3)(x=x, y=y, t=t)-fd(ex, "y", 1e-3)(x=x, y=y, t=t)
                f = eq.forcing(s, P["x"], P["t"], P["y"])
                residuals = [fd(curl, "y", 1e-3)(**P)-k*k*ex(**P)-f[:, 0],
                             -fd(curl, "x", 1e-3)(**P)-k*k*ey(**P)-f[:, 1]]
                scale = max(np.abs(f).max(), k*k*np.abs(eq.exact(s, P["x"], 0.0, P["y"])).max())
                worst = max(float(np.abs(r).max()) for r in residuals)/scale
                self.assertLess(worst, 1e-6, (case, seed))
                edge = tangential_on_walls(s, rng.uniform(0, 1, 200), 0.0)
                self.assertLess(edge, 1e-13*max(1.0, np.abs(eq.exact(s, P["x"], 0.0, P["y"])).max()))
                for Pm, Nm, fa, fb in s["forcing_modes"]:
                    K = math.pi**2*np.array([[Nm*Nm, -Pm*Nm], [-Pm*Nm, Pm*Pm]])
                    expected = np.linalg.solve(K-k*k*np.eye(2), [fa, fb])
                    x0, y0 = 0.31, 0.43
                    shape = [math.cos(Pm*math.pi*x0)*math.sin(Nm*math.pi*y0),
                             math.sin(Pm*math.pi*x0)*math.cos(Nm*math.pi*y0)]
                    got = eq.exact({**s, "forcing_modes": [[Pm, Nm, fa, fb]]}, x0, 0.0, y0)/shape
                    self.assertLess(np.abs(got-expected).max()/np.abs(expected).max(), 1e-12)
                print(f"\n(b) {case} draw {seed}: k = {k:.3f}, curl-curl residual {worst:.2e} relative, "
                      f"walls {edge:.1e}")


# ---------------------------------------------------------------- (c) ETDRK4 references
class ReferenceTests(unittest.TestCase):
    def check_refinement(self, s, label, settings=None):
        """The reference at (n, substeps) (default: SETTINGS fine) against (2n, 2 substeps) on the evaluation grid;
        with SETTINGS, also the coarse solve that the reference builders report."""
        axes = px.evaluation_axes(task(s))
        n, substeps = settings or H.SETTINGS[s["problem"]]["fine"]
        started = time.process_time()
        reference = ref.reference_forward(s, n, axes["t"], axes["x"], substeps)
        middle = time.process_time()
        refined = ref.reference_forward(s, 2*n, axes["t"], axes["x"], 2*substeps)
        done = time.process_time()
        self.assertEqual(reference.shape, (len(axes["t"]),)+(len(axes["x"]),)*(2 if s["problem"] == "14a" else 1))
        error, final = relative(reference, refined), relative(reference[-1], refined[-1])
        steps = substeps*(len(axes["t"])-1)
        line = (f"\n(c) {label}: n = {n}, {steps} steps ({middle-started:.1f} s CPU) vs n = {2*n}, {2*steps} steps "
                f"({done-middle:.1f} s): relative L2 {error:.2e}, final time {final:.2e}")
        if settings is None:
            coarse_n, coarse_substeps = H.SETTINGS[s["problem"]]["coarse"]
            coarse = ref.reference_forward(s, coarse_n, axes["t"], axes["x"], coarse_substeps)
            line += f"; coarse ({coarse_n}, {coarse_substeps}) vs fine {relative(coarse, reference):.2e}"
        print(line)
        self.assertLessEqual(error, 1e-6, label)
        self.assertLessEqual(final, 1e-6, label)
        space = np.meshgrid(axes["x"], axes["x"]) if s["problem"] == "14a" else (axes["x"],)
        self.assertLess(np.abs(reference[0]-eq.initial(s, *space)[..., 0]).max(), 1e-12)

    def test_12a_two_draws(self):
        for seed in range(2):
            self.check_refinement(spec("12a", seed), f"12a draw {seed}")

    def label(self, s, seed):
        return f"14a draw {seed} (L {s['b']:.2f}, T {s['T']:.3f}, M {s['M']:.2f}, eps {s['eps']:.3f})"

    def test_14a_draw_0(self):  # SETTINGS fine (256, 180) against (512, 360): about 100 CPU-s
        self.check_refinement(spec("14a", 0), self.label(spec("14a", 0), 0))

    def test_14a_draw_1(self):
        self.check_refinement(spec("14a", 1), self.label(spec("14a", 1), 1))

    def test_14a_adaptive_settings_two_draws(self):
        for seed in range(2):
            s = spec("14a", seed)
            self.check_refinement(s, self.label(s, seed)+" adaptive", H.reference_settings(s))

    def test_14a_settings_cover_the_range(self):
        """SETTINGS fine is at least as fine as reference_settings (the calibrated rule) on every draw."""
        n, substeps = H.SETTINGS["14a"]["fine"]
        for seed in range(300):
            s = spec("14a", seed)
            n_rule, substeps_rule = H.reference_settings(s)
            self.assertLessEqual(n_rule, n)
            self.assertLessEqual(s["T"]/20/substeps, 0.05*s["eps"]**2/s["M"]*(1+1e-9))
        corner = {"problem": "14a", "b": 4.0, "T": 0.3, "M": 1.5, "eps": 0.05}
        self.assertEqual(H.reference_settings(corner), (n, substeps))

    @unittest.skipUnless(os.environ.get("RSI_PDE_SLOW_TESTS") == "1", "set RSI_PDE_SLOW_TESTS=1 (about 100 CPU-s)")
    def test_14a_stiffest_corner(self):
        s = {**spec("14a", 0), "b": 4.0, "d": 4.0, "T": 0.3, "M": 1.5, "eps": 0.05}
        self.check_refinement(s, "14a corner L 4, T 0.3, M 1.5, eps 0.05")

    def test_12a_reference_solves_the_forced_equation(self):
        """Residual of u_t + u u_x + u_xx + u_xxxx - f (spectral in x on the solver grid, differences in t) and the
        fourth-order convergence of the forced stages."""
        s = spec("12a", 1)
        n, L, dt = 128, s["b"], 2e-3
        x, times = L*np.arange(n)/n, dt*np.arange(201)
        u = ref.reference_forward(s, n, times, x, 8)
        k = np.fft.fftfreq(n, d=1.0/n)*2*np.pi/L

        def dx(values, order):
            return np.real(np.fft.ifft((1j*k)**order*np.fft.fft(values, axis=-1), axis=-1))
        i = np.arange(50, 199)
        ut = (-u[i+2]+8*u[i+1]-8*u[i-1]+u[i-2])/(12*dt)
        f = eq.forcing(s, x[None, :], times[i][:, None])[..., 0]
        residual = ut+u[i]*dx(u[i], 1)+dx(u[i], 2)+dx(u[i], 4)-f
        worst = float(np.abs(residual).max()/max(np.abs(ut).max(), np.abs(f).max()))
        self.assertLess(worst, 1e-6)
        axes = px.evaluation_axes(task(s))
        exact = ref.reference_forward(s, 64, axes["t"], axes["x"], 16)
        errors = [relative(ref.reference_forward(s, 64, axes["t"], axes["x"], sub), exact) for sub in (1, 2)]
        print(f"\n(c) 12a forced-equation residual {worst:.1e}; time errors {errors[0]:.1e} -> {errors[1]:.1e}")
        self.assertGreater(errors[0]/errors[1], 8.0)  # better than third order in time

    def test_14a_reference_solves_the_forced_equation(self):
        """Residual of u_t - M Lap(u^3 - u - eps^2 Lap u) - f on the solver grid."""
        s = {**spec("14a", 2), "eps": 0.12}  # interfaces resolved by n = 128, so pointwise u^3 aliases negligibly
        n, L, M, eps, dt = 128, s["b"], s["M"], s["eps"], 5e-4
        x, times = L*np.arange(n)/n, dt*np.arange(81)
        u = ref.reference_forward(s, n, times, x, 10)
        k = np.fft.fftfreq(n, d=1.0/n)*2*np.pi/L
        k2 = k[:, None]**2+k[None, :]**2

        def lap(values):
            return np.real(np.fft.ifft2(-k2*np.fft.fft2(values)))
        X_, Y_ = np.meshgrid(x, x)
        worst = 0.0
        for i in range(20, 79, 6):
            ut = (-u[i+2]+8*u[i+1]-8*u[i-1]+u[i-2])/(12*dt)
            f = eq.forcing(s, X_, times[i], Y_)[..., 0]
            residual = ut-M*lap(u[i]**3-u[i]-eps*eps*lap(u[i]))-f
            worst = max(worst, float(np.abs(residual).max()/max(np.abs(ut).max(), np.abs(f).max())))
        print(f"\n(c) 14a forced-equation residual {worst:.1e}")
        self.assertLess(worst, 1e-5)


# ---------------------------------------------------------------- the sandbox's black boxes on forward specs
SANDBOX_PROGRAM = '''import numpy as np


def solve(problem):
    x = np.linspace(problem.domain["x"][0], problem.domain["x"][1], 33)
    k = len(problem.components)
    if problem.layout == "1d_periodic_time":
        t = np.linspace(0.0, problem.domain["t"][1], 5)
        f = problem.forcing(x[None, :], t[:, None])
        first = problem.initial(x)
        u = np.zeros((len(t), len(x))) + first[None, :]
        u[:, -1] = u[:, 0]
        out = {"x": x, "t": t, "u": u}
    else:
        y = np.linspace(problem.domain["y"][0], problem.domain["y"][1], 33)
        X, Y = np.meshgrid(x, y)
        if problem.layout == "2d_steady":
            f = problem.forcing(X, Y)
            first = np.zeros(1)
            out = {"x": x, "y": y, "u": np.zeros(X.shape + (k,))}
        else:
            t = np.linspace(0.0, problem.domain["t"][1], 5)
            f = problem.forcing(X[None], Y[None], t[:, None, None])
            first = problem.initial(X, Y)
            u = np.repeat((first if first.ndim == 3 else first[..., None])[None], len(t), axis=0)
            out = {"x": x, "y": y, "t": t, "u": u if k > 1 else u[..., 0]}
    out["model"] = {"family": "unknown", "method": "numerical",
                    "parameters": {"forcing_sum": float(np.sum(f)), "forcing_abs": float(np.sum(np.abs(f))),
                                   "initial_sum": float(np.sum(first))}}
    return out
'''


@unittest.skipUnless(shutil.which("bwrap"), "needs bubblewrap")
class SandboxTests(unittest.TestCase):
    def test_forward_cases_run_in_the_sandbox(self):
        """The sandbox's forcing / initial closures over the JSON hidden spec give the values computed here."""
        for case in H.FORWARD:
            s = spec(case, 4)
            t = task(s, f"hardid-test-sandbox-{case}")
            axes = px.evaluation_axes(t)
            if eq.has_closed_form(s):
                value = px.reference(t)
            else:  # coarse reference: only the run, the constraints and the black boxes are checked here
                value = ref.reference_forward(s, 64, axes["t"], axes["x"], H.reference_settings(s)[1])[..., None]
            with mock.patch.object(px, "reference", lambda task_, value=value: value):
                result = px.run_case(px.ExtCase("case-x", t), SANDBOX_PROGRAM, Budget(1, 120, max_cpu_seconds=120),
                                     gpu=False)
            self.assertEqual(result["status"], "ok", (case, result.get("message")))
            self.assertLess(result["boundary_error"], 1e-10, case)
            self.assertLess(result["initial_error"], 1e-10, case)
            y0, y1 = px.y_range(s)
            x, y = np.linspace(s["a"], s["b"], 33), np.linspace(y0, y1, 33)
            X_, Y_ = np.meshgrid(x, y)
            if s["layout"] == "1d_periodic_time":
                f, first = eq.forcing(s, x[None, :], np.linspace(0, s["T"], 5)[:, None]), eq.initial(s, x)
            elif s["layout"] == "2d_steady":
                f, first = eq.forcing(s, X_, 0.0, Y_), np.zeros(1)
            else:
                f = eq.forcing(s, X_[None], np.linspace(0, s["T"], 5)[:, None, None], Y_[None])
                first = eq.initial(s, X_, Y_)
            got = result["identified_parameters"]
            self.assertAlmostEqual(got["forcing_sum"], float(np.sum(f)), delta=1e-9*float(np.sum(np.abs(f))))
            self.assertAlmostEqual(got["forcing_abs"], float(np.sum(np.abs(f))), delta=1e-9*float(np.sum(np.abs(f))))
            self.assertAlmostEqual(got["initial_sum"], float(np.sum(first)),
                                   delta=1e-9*(1+float(np.sum(np.abs(first)))))


# ---------------------------------------------------------------- (d) non-forward specs unchanged
# equations_ext's dispatch as it was before Hard-ID (2026-10-31), verbatim but for the eq. prefixes.
def original_has_closed_form(spec):
    return spec["problem"] not in ("12b", "14b")


def original_exact(spec, x, t, y=None):
    p = spec["problem"]
    x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
    y = None if y is None else np.asarray(y, dtype=float)
    if p == "12a":
        return eq._stack(eq._ks_manufactured(spec, x, t)[0])
    if p in ("13a", "13b"):
        return eq._stack(*eq._navier_stokes(spec, x, y, t))
    if p == "14a":
        return eq._stack(eq._cahn_hilliard_manufactured(spec, x, y, t)[0])
    if p in ("15a", "15b"):
        return eq._stack(*eq._maxwell(spec, x, y, t)[0])
    if p in ("16a", "16b"):
        return eq._stack(*eq._curl_curl(spec, x, y)[0])
    raise ValueError(f"No closed form for problem {p!r}")


def original_forcing(spec, x, t, y=None):
    p = spec["problem"]
    x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
    y = None if y is None else np.asarray(y, dtype=float)
    zero = 0*x+0*t+(0 if y is None else 0*y)
    if p == "12a":
        return eq._stack(eq._ks_manufactured(spec, x, t)[1])
    if p in ("12b", "14b"):
        return eq._stack(zero)
    if p in ("13a", "13b"):
        return eq._stack(zero, zero)
    if p == "14a":
        return eq._stack(eq._cahn_hilliard_manufactured(spec, x, y, t)[1])
    if p in ("15a", "15b"):
        return eq._stack(*eq._maxwell(spec, x, y, t)[1])
    if p in ("16a", "16b"):
        return eq._stack(*eq._curl_curl(spec, x, y)[1])
    raise ValueError(f"Unknown problem {p!r}")


def original_initial(spec, x, y=None):
    p = spec["problem"]
    if p == "12b":
        return eq._stack(eq.ks_initial_12b(spec, x))
    if p == "14b":
        return eq._stack(eq.ch_initial_14b(spec, x, y))
    return original_exact(spec, x, 0.0, y)


class ExistingBehaviourTests(unittest.TestCase):
    def test_non_forward_specs_give_identical_outputs(self):
        specs = [c.truth.spec for split in px.SPLITS for c in px.make_cases(split)]
        specs += [X.ext_spec(case, index) for case in X.EXT_CASES for index in range(3)]
        specs += [spec(case, seed) for case in ("13a", "14b") for seed in range(2)]  # Hard-ID samplers, not forward
        rng = np.random.default_rng(7)
        for s in specs:
            self.assertFalse(s.get("forward"))
            self.assertEqual(eq.has_closed_form(s), original_has_closed_form(s))
            y0, y1 = px.y_range(s)
            x, y = rng.uniform(s["a"], s["b"], 64), rng.uniform(y0, y1, 64)
            t = rng.uniform(0.0, s["T"] or 1.0, 64)
            y = None if s["layout"] == "1d_periodic_time" else y
            pairs = [(eq.forcing(s, x, t, y), original_forcing(s, x, t, y))]
            if s["layout"] != "2d_steady":
                pairs.append((eq.initial(s, x, y), original_initial(s, x, y)))
            if eq.has_closed_form(s):
                pairs.append((eq.exact(s, x, t, y), original_exact(s, x, t, y)))
            else:
                self.assertRaises(ValueError, eq.exact, s, x, t, y)
            if s["problem"] == "13b":
                pairs.append((eq.boundary(s, x, y), eq._stack(*eq._navier_stokes(s, x, y, 0.0)[:2])))
            for new, old in pairs:
                self.assertEqual((new.shape, new.tobytes()), (old.shape, old.tobytes()), s["problem"])
        with self.assertRaises(ValueError):
            ref.reference_forward(specs[0], 16, np.linspace(0, 1, 3), np.linspace(0, 1, 5), 1)


if __name__ == "__main__":
    unittest.main()

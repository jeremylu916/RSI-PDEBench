"""Hard-ID (docs/hard-id-spec.md): check C1 (the side data and public view do not depend on the hidden coefficients)
and the part I forward references (C3), on the public calibration draw. Fast: closed forms and small solves."""

import math
import os
import unittest

import numpy as np

os.environ.setdefault("RSI_PDE_HIDE_NOISE_LEVEL", "1")  # the default of bench.py run

from pde_rsi import equations_bench as eq  # noqa: E402
from pde_rsi import pdebench as pb  # noqa: E402
from pde_rsi.bench import hardid as H  # noqa: E402


def perturbed(spec, names):
    """The same case with every hidden coefficient moved well inside its range."""
    out = dict(spec)
    for name in names:
        if name.startswith("alpha"):
            out[name] = spec[name]+(0.08 if spec[name] < 0.5 else -0.08)
        elif name == "v/D":
            out["v"] = 1.37*spec["v"]
        else:
            out[name] = 1.37*spec[name]
    return out


def relative(a, b):
    return float(np.linalg.norm(np.ravel(a-b))/np.linalg.norm(np.ravel(b)))


class SideDataTest(unittest.TestCase):
    def test_part_one_side_data_ignore_the_hidden_coefficients(self):
        rng = np.random.default_rng(7)
        for template in H.templates("tex"):
            for index in range(3):
                spec = H.tex_spec(template, index, H.CALIBRATION)
                names = H.hidden("tex", spec)
                other = perturbed(spec, names)
                with self.subTest(template=template, index=index):
                    task = pb.BenchTask("hardid-cal-check", pb.CLASS[template], "test", spec)
                    twin = pb.BenchTask("hardid-cal-check", pb.CLASS[template], "test", other)
                    a, b, T = spec.get("a") or 0.0, spec.get("b") or 1.0, spec.get("T") or 1.0
                    x, t = rng.uniform(a-1, b+1, 500), rng.uniform(0, 3*T, 500)  # also outside the domain and after T
                    y = rng.uniform(a-1, b+1, 500) if task.dimension == 2 else None
                    if task.dimension == 0:
                        x = np.zeros(500)
                    self.assertTrue(np.array_equal(eq.forcing(spec, x, t, y), eq.forcing(other, x, t, y)), "forcing")
                    if not task.steady:
                        self.assertTrue(np.array_equal(eq.initial(spec, x, y), eq.initial(other, x, y)), "initial data")
                    if task.dimension == 1:
                        for time in (0.0, 0.3*T, T, 2.5*T):
                            self.assertTrue(np.array_equal(eq.boundary(spec, time), eq.boundary(other, time)), "boundary")
                    case, double = pb.BenchCase("case-c", task), pb.BenchCase("case-c", twin)
                    self.assertEqual(case.public_view(), double.public_view())
                    for axis in ("x", "y", "t"):
                        first, second = case.data()[axis], double.data()[axis]
                        self.assertTrue(first is second is None or np.array_equal(first, second), axis)
                    nodes_x, nodes_t = pb.evaluation_nodes(task)
                    if task.dimension == 2:
                        tt, yy, xx = np.meshgrid(nodes_t[::10], nodes_x[::8], nodes_x[::8], indexing="ij")
                        grids = eq.exact(spec, xx, tt, yy), eq.exact(other, xx, tt, yy)
                    else:
                        tt, xx = np.meshgrid(nodes_t[::7], nodes_x[::4], indexing="ij")
                        grids = eq.exact(spec, xx, tt), eq.exact(other, xx, tt)
                    # a 37 % change of the coefficients moves the solution by more than the tolerance
                    self.assertGreater(relative(*grids), task.relative_l2_tolerance, "the samples must matter")

    def test_constants_vary(self):
        for template in H.templates("tex"):
            specs = [H.tex_spec(template, index, H.CALIBRATION) for index in range(6)]
            for name in H.hidden("tex", specs[0]):
                values = {round(s["v"]/s["D"] if name == "v/D" else s[name], 12) for s in specs}
                self.assertGreater(len(values), 1, f"{template}: {name} is constant")


class ForwardReferenceTest(unittest.TestCase):
    def test_sine_modes_against_closed_forms(self):
        spec = dict(problem="2a", forward=True, a=0.0, b=2.0, T=1.0, D=0.3, modes_ic=[[1, 0.7]], modes_f=[[2, 1.5, 0.0]])
        t = np.linspace(0.01, 1, 40)
        ks, c = eq.sine_mode_amplitudes(spec, t)
        mu = [0.3*(k*math.pi/2)**2 for k in ks]
        self.assertLess(relative(c[:, 0], 0.7*np.exp(-mu[0]*t)), 1e-10)
        self.assertLess(relative(c[:, 1], 1.5*(1-np.exp(-mu[1]*t))/mu[1]), 1e-10)

    def test_lattice_against_sine_modes(self):
        spec = dict(problem="3a", forward=True, a=0.0, b=2.0, T=1.0, D=0.2, v=0.0, time_lattice=H.LATTICE_STEPS,
                    nodes=64, modes_ic=[[1, 0.6]], forcing_terms=[[1, 1.3, 2.0]])
        x, t = np.linspace(0, 2, 41), np.linspace(0, 1, 500)[::50]
        xx, tt = np.meshgrid(x, t)
        z = np.linspace(0, 1, 20001)
        u0 = eq.bump(z)*0.6*np.sin(math.pi*z)
        series = 0*xx
        for m in range(1, 5):  # sin(pi z)^3 has modes 1 and 3 only
            lam, c0 = 0.2*(m*math.pi/2)**2, 2*np.trapz(u0*np.sin(m*math.pi*z), z)
            amplitude = c0*np.exp(-lam*tt)
            if m == 1:
                amplitude = amplitude+1.3*(lam*np.cos(2*tt)+2*np.sin(2*tt)-lam*np.exp(-lam*tt))/(lam*lam+4)
            series = series+amplitude*np.sin(m*math.pi*xx/2)
        self.assertLess(relative(eq.exact(spec, xx, tt), series), 1e-9)

    def test_burgers_against_the_existing_cases(self):
        x = np.linspace(0, 1, 101)
        a4 = dict(problem="4a", forward=True, a=0.0, b=1.0, T=1.0, D=0.05, modes_ic=[[1, -1.0]])
        b4 = dict(problem="4b", a=-1.0, b=1.0, T=1.0, D=0.05)
        self.assertLess(relative(eq.exact(a4, x, 0.5), eq.exact(b4, x, np.full_like(x, 0.5))), 1e-12)
        D, ul, ur = 0.01, 1.4, -0.3
        half, speed = (ul-ur)/2, (ul+ur)/2
        c4 = dict(problem="4c", forward=True, a=-1.6, b=2.5, T=1.0, D=D, ul=ul, ur=ur, x0=0.0, width=2*D/half)
        xs = np.linspace(-1.6, 2.5, 200)
        wave = speed-half*np.tanh(half*(xs-speed*0.6)/(2*D))
        self.assertLess(relative(eq.exact(c4, xs, np.full_like(xs, 0.6)), wave), 1e-12)


if __name__ == "__main__":
    unittest.main()

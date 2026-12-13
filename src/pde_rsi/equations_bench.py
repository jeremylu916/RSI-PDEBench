"""Forcing, initial/boundary data, and exact solutions for the pde_benchmarks.tex suite.

A case is a flat dict `spec` (see pdebench.py). This module is imported by the host evaluator and
bind-mounted read-only into the sandbox, where solver programs see only black-box closures over
forcing, initial, and boundary; they cannot import or read this file. It must not import pde_rsi.

Conventions follow pde_benchmarks.tex: 0**0 = 1; Caputo derivatives start at t = 0, and a variable
order is evaluated at the current point (x, t).
"""

import json
import math

import numpy as np
from scipy.special import gamma

PI = math.pi


def tpow(t, e):
    """t**e with the convention 0**0 = 1 (e may be an array)."""
    t, e = np.asarray(t, dtype=float), np.asarray(e, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(e == 0, 1.0, np.power(t, e))


def profile(spec, x):
    """Spatial profile s and its first two derivatives on (0, L) (training/validation/reserved)."""
    L = spec["b"]-spec["a"]
    z = (np.asarray(x, dtype=float)-spec["a"])/L
    if spec["profile"] == "sine":
        k = PI/L
        return np.sin(PI*z), k*np.cos(PI*z), -k*k*np.sin(PI*z)
    if spec["profile"] == "polynomial":
        return 4*z*(1-z), 4/L*(1-2*z), np.full_like(z, -8/L**2)
    if spec["profile"] == "mixed_sine":
        k = PI/L
        return (np.sin(PI*z)+0.25*np.sin(3*PI*z), k*np.cos(PI*z)+0.75*k*np.cos(3*PI*z),
                -k*k*np.sin(PI*z)-2.25*k*k*np.sin(3*PI*z))
    raise ValueError(f"Unknown profile {spec['profile']!r}")


def caputo_power(order, power, t):
    """Caputo derivative of t**power (power > 0) of the given (possibly array-valued) order."""
    order = np.asarray(order, dtype=float)
    return gamma(power+1)/gamma(power+1-order)*tpow(t, power-order)


def order(spec, x, t):
    """Fractional order alpha at (x, t) for the variable-order problems; the constant order otherwise."""
    if spec["problem"] == "10":
        return spec["c"]*np.sin(t)**2*np.ones_like(np.asarray(x, dtype=float))
    if spec["problem"] == "11":
        return spec["c"]*t*t*np.sin(np.asarray(x, dtype=float))
    return spec["alpha"]


def heat_mode_amplitude(spec, t):
    """a(t) of Case 2c: a' + lambda a = cos(gamma t), a(0) = 0."""
    lam, g = spec["D"]*PI**2/(spec["b"]-spec["a"])**2, spec["gamma"]
    return (lam*np.cos(g*t)+g*np.sin(g*t)-lam*np.exp(-lam*t))/(lam*lam+g*g)


def layer(spec, x):
    """(exp(Pe x/L) - 1)/(exp(Pe) - 1), evaluated stably for either sign of Pe."""
    L = spec["b"]-spec["a"]
    pe, z = spec["v"]*L/spec["D"], (np.asarray(x, dtype=float)-spec["a"])/L
    if pe > 0:
        return (np.exp(pe*(z-1))-math.exp(-pe))/(-math.expm1(-pe))
    return np.expm1(pe*z)/math.expm1(pe)


LIFTED = ("1a", "2a", "3a", "4a", "7", "8")


def lift(spec, x):
    """Affine Dirichlet lift b0 + (b1 - b0)(x - a)/L of the manufactured 1-D cases and its slope (0 by default)."""
    b0, b1 = spec.get("bc_left", 0.0), spec.get("bc_right", 0.0)
    slope = (b1-b0)/(spec["b"]-spec["a"])
    return b0+slope*(np.asarray(x, dtype=float)-spec["a"]), slope


HERMITE_Z = np.linspace(-10.0, 10.0, 4001)


def burgers_cole_hopf(spec, x, t):
    """Case 4b: u(x, t) by Cole-Hopf; trapezoid in z (eta = 2 sqrt(D t) z) with log-sum-exp scaling."""
    x = np.asarray(x, dtype=float)
    if t <= 0:
        return -np.sin(PI*x)
    D = spec["D"]
    y = x[:, None]-2*math.sqrt(D*t)*HERMITE_Z[None, :]
    exponent = -np.cos(PI*y)/(2*PI*D)-HERMITE_Z[None, :]**2
    weight = np.exp(exponent-exponent.max(axis=1, keepdims=True))
    return -np.sum(np.sin(PI*y)*weight, axis=1)/np.sum(weight, axis=1)


# ---------------------------------------------------------------- Hard-ID forward cases (docs/hard-id-spec.md)
# A case with spec["forward"] draws its forcing, initial and boundary data without the hidden coefficients (rule R1),
# and its solution is computed from them: closed forms (1a, 1b, 1c, 5, 6), Cole-Hopf quadrature (4a, 4c), the inverse
# Laplace transform of each sine mode (2a, 7, 8, 9), or Chebyshev collocation with exact matrix-exponential steps on a
# time lattice, which the data samples are drawn on (3a, 3d). Side data read only keys outside HIDDEN.
HIDDEN = {"1a": ("D",), "1b": ("D",), "1c": ("D",), "2a": ("D",), "3a": ("D", "v"), "3d": ("D", "v"), "4a": ("D",),
          "4c": ("D",), "5": ("D",), "6": ("alpha",), "7": ("D", "alpha"), "8": ("D", "alpha1", "alpha2", "w1", "w2"),
          "9": ("D", "alpha")}
SINE_MODES = ("2a", "7", "8", "9")
LATTICE = ("3a", "3d")
TALBOT_NODES = 32


def laplace_inverse(transform, t, nodes=TALBOT_NODES):
    """f(t), t > 0, from its Laplace transform by the trapezoid rule on the parabola s = n(0.1309 - 0.1194 th^2 +
    0.25 i th)/t, |th| < pi (Weideman and Trefethen 2007; error about e^-n). transform maps s of shape (len(t), n) to
    F(s), possibly with trailing axes."""
    t = np.asarray(t, dtype=float)
    theta = -PI+(np.arange(nodes)+0.5)*(2*PI/nodes)
    z = nodes*(0.1309-0.1194*theta**2+0.25j*theta)
    weight = np.exp(z)*(-0.2388*theta+0.25j)/1j  # e^z (dz/dth) h/(2 pi i) with h = 2 pi/n
    total = np.einsum("tn...,n->t...", transform(z[None, :]/t[:, None]), weight)
    return np.real(total)/t.reshape((-1,)+(1,)*(total.ndim-1))


def sine_mode_orders(spec):
    """(orders, weights) of the time derivatives: two Caputo orders (8), one (7, 9), or the first derivative (2a)."""
    if spec["problem"] == "8":
        return (spec["alpha1"], spec["alpha2"]), (spec["w1"], spec["w2"])
    if spec["problem"] in ("7", "9"):
        return (spec["alpha"],), (1.0,)
    return (1.0,), (1.0,)


def sine_mode_amplitudes(spec, t):
    """Wavenumbers k and c_k(t) (one row per t) of u = lift + sum_k c_k(t) sin(k pi (x - a)/L). Mode k obeys
    sum_i w_i Caputo(alpha_i, c_k) + D (k pi/L)^2 c_k = sum F t^q with c_k(0) = c0_k; its transform is inverted."""
    t = np.asarray(t, dtype=float).reshape(-1)
    ks = np.array(sorted({int(m[0]) for m in spec["modes_ic"]} | {int(m[0]) for m in spec["modes_f"]}))
    c0 = np.array([sum(c for k, c in spec["modes_ic"] if int(k) == kk) for kk in ks], dtype=float)
    lam = spec["D"]*(ks*PI/(spec["b"]-spec["a"]))**2
    orders, weights = sine_mode_orders(spec)

    def transform(s):
        s = s[..., None]
        rate = sum(w*s**a for a, w in zip(orders, weights))
        memory = sum(w*s**(a-1) for a, w in zip(orders, weights))
        source = sum(np.where(ks == int(k), F*gamma(q+1)*s**(-(q+1)), 0) for k, F, q in spec["modes_f"])
        return (source+c0*memory)/(rate+lam)
    out = np.tile(c0, (t.size, 1))
    if np.any(t > 0):
        out[t > 0] = laplace_inverse(transform, t[t > 0])
    return ks, out


def sine_mode_exact(spec, x, t):
    x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
    times, where = np.unique(t, return_inverse=True)
    ks, c = sine_mode_amplitudes(spec, times)
    z = (x-spec["a"])/(spec["b"]-spec["a"])
    modes = np.sin(PI*ks*z[..., None])
    return lift(spec, x)[0]+np.sum(c[where.reshape(x.shape)]*modes, axis=-1)


def chebyshev(n):
    """Nodes cos(pi j/n), j = 0..n, and the Chebyshev differentiation matrix on [-1, 1] (Trefethen 2000, cheb.m)."""
    x = np.cos(PI*np.arange(n+1)/n)
    c = np.hstack([2.0, np.ones(n-1), 2.0])*(-1.0)**np.arange(n+1)
    d = np.outer(c, 1/c)/(x[:, None]-x[None, :]+np.eye(n+1))
    return x, d-np.diag(d.sum(axis=1))


def bump(z):
    """sin(pi z)^2, zero with its first derivative at z = 0 and 1."""
    return np.sin(PI*z)**2


def corner_shape(z):
    """z - 10 z^3 + 15 z^4 - 6 z^5: zero at z = 0 and 1, slope 1 and curvature 0 at both."""
    return z-10*z**3+15*z**4-6*z**5


_LATTICE = {}


def lattice_solution(spec):
    """(nodes, u[j, node]) at t_j = j T/K, K = time_lattice, for the convection-diffusion cases 3a and 3d: Chebyshev
    collocation with `nodes` intervals in x; in time, the matrix exponential of the system augmented with the
    forcing's time basis (cos, sin of each forcing frequency, and 1), applied K times."""
    from scipy.linalg import expm
    key = json.dumps(spec, sort_keys=True)
    if key not in _LATTICE:
        a, T, K, n = spec["a"], spec["T"], int(spec["time_lattice"]), int(spec["nodes"])
        L = spec["b"]-a
        z, d = chebyshev(n)
        xi = a+L*(1+z)/2
        d1 = d*(2/L)
        operator = spec["D"]*(d1@d1)-spec["v"]*d1
        inner, m, terms = slice(1, n), n-1, spec.get("forcing_terms", [])
        g, slope = lift(spec, xi)
        system = np.zeros((m+2*len(terms)+1,)*2)
        system[:m, :m] = operator[inner, inner]
        for j, (k, F, omega) in enumerate(terms):  # F sin(k pi (x - a)/L) cos(omega t)
            system[:m, m+2*j] = F*np.sin(k*PI*(xi[inner]-a)/L)
            system[m+2*j, m+2*j+1], system[m+2*j+1, m+2*j] = -omega, omega
        system[:m, -1] = -spec["v"]*slope  # w = u - lift obeys w_t = D w_xx - v w_x + f - v lift'
        state = np.zeros(len(system))
        state[:m] = initial(spec, xi[inner])-g[inner]
        state[m:m+2*len(terms):2] = 1.0
        state[-1] = 1.0
        step = expm(system*(T/K))
        values = np.tile(g, (K+1, 1))
        for j in range(K+1):
            values[j, inner] += state[:m]
            state = step@state
        _LATTICE[key] = (xi, values)
    return _LATTICE[key]


def chebyshev_interpolation(nodes, x):
    """Rows: barycentric interpolation weights from Chebyshev nodes (cos(pi j/n) mapped) to the points x."""
    w = (-1.0)**np.arange(len(nodes))
    w[0], w[-1] = 0.5*w[0], 0.5*w[-1]
    diff = np.asarray(x, dtype=float)[:, None]-nodes[None, :]
    hit = diff == 0
    c = w/np.where(hit, 1.0, diff)
    rows = c/c.sum(axis=1, keepdims=True)
    on_node = hit.any(axis=1)
    rows[on_node] = hit[on_node].astype(float)
    return rows


def lattice_exact(spec, x, t):
    nodes, values = lattice_solution(spec)
    K, T = int(spec["time_lattice"]), spec["T"]
    x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
    j = np.rint(t*K/T).astype(int)
    if np.any(np.abs(j*T/K-t) > 1e-9*T) or j.min() < 0 or j.max() > K:
        raise ValueError("cases 3a and 3d are evaluated on their time lattice only")
    xs, xi = np.unique(x, return_inverse=True)
    js, ji = np.unique(j, return_inverse=True)
    table = values[js]@chebyshev_interpolation(nodes, xs).T
    return table[ji.reshape(x.shape), xi.reshape(x.shape)]


def logcosh(r):
    r = np.abs(r)
    return r+np.log1p(np.exp(-2*r))-math.log(2.0)


def cole_hopf(x, t, D, u0, potential, z):
    """u(x, t) of u_t + u u_x = D u_xx on the line with u(., 0) = u0 = potential': the Cole-Hopf integral as a
    trapezoid rule in z, y = x - 2 sqrt(D t) z, with log-sum-exp scaling."""
    y = np.asarray(x, dtype=float)[:, None]-2*math.sqrt(D*t)*z[None, :]
    exponent = -potential(y)/(2*D)-z[None, :]**2
    weight = np.exp(exponent-exponent.max(axis=1, keepdims=True))
    return np.sum(u0(y)*weight, axis=1)/np.sum(weight, axis=1)


def burgers_forward(spec, x, t):
    """4a: odd sine-series data on (0, L) with u = 0 at both ends (its odd 2L-periodic extension solves the line
    problem). 4c: a tanh step of width w, solved in the frame of the shock speed s = (ul + ur)/2."""
    x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
    out = np.empty(x.shape)
    flat_x, flat_t, flat_out = x.reshape(-1), t.reshape(-1), out.reshape(-1)
    D, nodes = spec["D"], int(spec.get("quadrature", 4001))
    for value in np.unique(flat_t):
        mask = flat_t == value
        if value <= 0:
            flat_out[mask] = initial(spec, flat_x[mask])
            continue
        if spec["problem"] == "4a":
            L = spec["b"]-spec["a"]
            modes = [(int(k), b) for k, b in spec["modes_ic"]]

            def u0(y):
                return sum(b*np.sin(k*PI*y/L) for k, b in modes)

            def potential(y):
                return sum(b*L/(k*PI)*(1-np.cos(k*PI*y/L)) for k, b in modes)
            flat_out[mask] = cole_hopf(flat_x[mask], value, D, u0, potential, np.linspace(-10.0, 10.0, nodes))
        else:
            speed, half, x0, w = (spec["ul"]+spec["ur"])/2, (spec["ul"]-spec["ur"])/2, spec["x0"], spec["width"]
            reach = half*math.sqrt(value/D)/2+12.0  # the integrand peaks near |z| = half sqrt(t/D)/2
            z = np.linspace(-reach, reach, max(nodes, int(2*reach/0.004)+1))
            flat_out[mask] = speed+cole_hopf(flat_x[mask]-speed*value, value, D,
                                             lambda y: -half*np.tanh((y-x0)/w),
                                             lambda y: -half*w*logcosh((y-x0)/w), z)
    return out


def interior_layer(spec, x):
    """arctan(a (x - x0)) minus its affine interpolant between the ends: zero at both ends."""
    a, x0, left, right = spec["sharpness"], spec["x0"], spec["a"], spec["b"]
    ends = np.arctan(a*(left-x0)), np.arctan(a*(right-x0))
    return np.arctan(a*(x-x0))-ends[0]-(ends[1]-ends[0])*(x-left)/(right-left)


def forward_exact(spec, x, t, y=None):
    p = spec["problem"]
    x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
    if p == "1a":
        return lift(spec, x)[0]+spec["F"]/spec["D"]*profile(spec, x)[0]+0*t
    if p == "1b":
        return (spec["A1"]*np.sin(2*PI*x)+0.1*spec["A2"]*np.sin(50*PI*x))/spec["D"]+0*t
    if p == "1c":
        return lift(spec, x)[0]+spec["F"]/spec["D"]*interior_layer(spec, x)+0*t
    if p == "3b":  # the bench's case; only its boundary values are set explicitly (forward_boundary)
        return spec.get("U", 1.0)*layer(spec, x)+0*t
    if p in SINE_MODES:
        return sine_mode_exact(spec, x, t)
    if p in LATTICE:
        return lattice_exact(spec, x, t)
    if p in ("4a", "4c"):
        return burgers_forward(spec, x, t)
    if p == "5":
        L, y = spec["b"]-spec["a"], np.asarray(y, dtype=float)
        return sum(c*np.cos(PI*math.sqrt(spec["D"]*(m*m+n*n))/L*t)*np.sin(m*PI*(x-spec["a"])/L)
                   * np.sin(n*PI*(y-spec["a"])/L) for m, n, c in spec["modes_ic"])
    if p == "6":
        q = spec["q"]
        return spec["F"]*gamma(q+1)/gamma(q+1+spec["alpha"])*tpow(t, q+spec["alpha"])+0*x
    raise ValueError(f"No forward case {p!r}")


def forward_forcing(spec, x, t, y=None):
    p = spec["problem"]
    x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
    zero = 0*x+0*t+(0 if y is None else 0*np.asarray(y, dtype=float))
    if p == "1a":
        return -spec["F"]*profile(spec, x)[2]+zero
    if p == "1b":
        return 4*PI**2*spec["A1"]*np.sin(2*PI*x)+250*PI**2*spec["A2"]*np.sin(50*PI*x)+zero
    if p == "1c":
        a, r = spec["sharpness"], x-spec["x0"]
        return spec["F"]*2*a**3*r/(1+a*a*r*r)**2+zero
    if p in SINE_MODES:
        z = (x-spec["a"])/(spec["b"]-spec["a"])
        return zero+sum(F*tpow(t, q)*np.sin(int(k)*PI*z) for k, F, q in spec["modes_f"])
    if p == "3a":
        z = (x-spec["a"])/(spec["b"]-spec["a"])
        return zero+sum(F*np.sin(int(k)*PI*z)*np.cos(omega*t) for k, F, omega in spec["forcing_terms"])
    if p == "6":
        return spec["F"]*tpow(t, spec["q"])+zero
    return zero  # 3d, 4a, 4c, 5


def forward_initial(spec, x, y=None):
    p = spec["problem"]
    x = np.asarray(x, dtype=float)
    if p == "6":
        return 0.0*x
    if p == "5":
        L, y = spec["b"]-spec["a"], np.asarray(y, dtype=float)
        return 0*x+0*y+sum(c*np.sin(m*PI*(x-spec["a"])/L)*np.sin(n*PI*(y-spec["a"])/L) for m, n, c in spec["modes_ic"])
    z = (x-spec["a"])/(spec["b"]-spec["a"])
    if p in SINE_MODES:
        return lift(spec, x)[0]+sum(c*np.sin(int(k)*PI*z) for k, c in spec["modes_ic"])
    if p == "3a":  # zero slope and curvature at both ends, so the data are compatible with the boundary values
        ell, slope = lift(spec, x)
        return (ell+bump(z)*sum(c*np.sin(int(k)*PI*z) for k, c in spec["modes_ic"])
                - slope*(spec["b"]-spec["a"])*corner_shape(z))
    if p == "3d":  # a Gaussian minus its affine interpolant between the ends, so that it vanishes there
        def gauss(v):
            return np.exp(-(v-spec["x0"])**2/(2*spec["sigma0"]**2))
        left, right = gauss(spec["a"]), gauss(spec["b"])
        return gauss(x)-left-(right-left)*z
    if p == "4a":
        return 0*x+sum(b*np.sin(int(k)*PI*z) for k, b in spec["modes_ic"])
    if p == "4c":
        return (spec["ul"]+spec["ur"])/2-(spec["ul"]-spec["ur"])/2*np.tanh((x-spec["x0"])/spec["width"])
    raise ValueError(f"No initial data for forward case {p!r}")


def forward_boundary(spec, t):
    p = spec["problem"]
    if p in ("1a", "1c", "2a", "3a", "7", "8"):
        return np.array([spec.get("bc_left", 0.0), spec.get("bc_right", 0.0)], dtype=float)
    if p == "4c":
        return np.array([spec["ul"], spec["ur"]], dtype=float)
    if p == "3b":  # exactly [0, U]: the closed form's end values carry the Peclet number in their last bit
        return np.array([0.0, spec.get("U", 1.0)], dtype=float)
    return np.zeros(2)  # 1b, 3d, 4a, 9



def exact(spec, x, t, y=None):
    """Exact solution at points (x, t[, y]); arrays broadcast. Steady cases ignore t; the FODE ignores x."""
    if spec.get("forward"):
        return forward_exact(spec, x, t, y)
    p, A = spec["problem"], spec.get("A")
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    if p == "1a":
        return A*profile(spec, x)[0]+lift(spec, x)[0]+0*t
    if p == "1b":
        return np.sin(2*PI*x)+0.1*np.sin(50*PI*x)+0*t
    if p == "1c":
        return np.arctan(spec["sharpness"]*(x-spec["x0"]))+0*t
    if p == "3b":
        return spec.get("U", 1.0)*layer(spec, x)+0*t
    if p == "3c":
        L = spec["b"]-spec["a"]
        return (x-spec["a"]-L*layer(spec, x))/spec["v"]+0*t
    if p in ("2a", "3a", "4a", "7", "8"):
        return A*profile(spec, x)[0]*(1+tpow(t, spec["beta"]))+lift(spec, x)[0]
    if p == "2b":
        L = spec["b"]-spec["a"]
        return np.exp(-spec["D"]*PI**2/L**2*t)*np.sin(PI*(x-spec["a"])/L)
    if p == "2c":
        return heat_mode_amplitude(spec, t)*np.sin(PI*(x-spec["a"])/(spec["b"]-spec["a"]))
    if p == "3d":
        sigma2 = spec["sigma0"]**2+2*spec["D"]*t
        return spec["sigma0"]/np.sqrt(sigma2)*np.exp(-(x-spec["x0"]-spec["v"]*t)**2/(2*sigma2))
    if p == "4b":
        x, t = np.broadcast_arrays(x, t)
        out = np.empty(x.shape)
        flat_x, flat_t, flat_out = x.reshape(-1), t.reshape(-1), out.reshape(-1)
        for value in np.unique(flat_t):
            mask = flat_t == value
            flat_out[mask] = burgers_cole_hopf(spec, flat_x[mask], float(value))
        return out
    if p == "4c":
        ul, ur, D = spec["ul"], spec["ur"], spec["D"]
        return (ul+ur)/2-(ul-ur)/2*np.tanh((ul-ur)*(x-(ul+ur)/2*t)/(4*D))
    if p == "5":
        omega = PI*math.sqrt(2*spec["D"])/(spec["b"]-spec["a"])
        return A*profile(spec, x)[0]*profile(spec, y)[0]*(np.cos(omega*t)+tpow(t, spec["beta"]))
    if p == "6":
        return tpow(t, spec["p"])+0*x
    if p in ("9", "10", "11"):
        return tpow(t, spec["p"])*np.sin(x)
    raise ValueError(f"Unknown problem {p!r}")


def forcing(spec, x, t, y=None):
    """Source term f at points (x, t[, y]) with t >= 0; the FODE ignores x and steady cases ignore t."""
    if spec.get("forward"):
        return forward_forcing(spec, x, t, y)
    p, A = spec["problem"], spec.get("A")
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    zero = 0*x+0*t
    D = spec.get("D")
    if p == "1a":
        return -D*A*profile(spec, x)[2]+zero
    if p == "1b":
        return D*(4*PI**2*np.sin(2*PI*x)+250*PI**2*np.sin(50*PI*x))+zero
    if p == "1c":
        a, r = spec["sharpness"], x-spec["x0"]
        return 2*D*a**3*r/(1+a*a*r*r)**2+zero
    if p in ("2b", "3b", "3d", "4b", "4c"):
        return zero
    if p == "3c":
        return 1.0+zero
    if p == "2c":
        return np.sin(PI*(x-spec["a"])/(spec["b"]-spec["a"]))*np.cos(spec["gamma"]*t)
    if p in ("2a", "3a", "4a", "7", "8"):
        s, ds, d2s = profile(spec, x)
        beta, g = spec["beta"], 1+tpow(t, spec["beta"])
        if p == "7":
            rate = caputo_power(spec["alpha"], beta, t)
        elif p == "8":
            rate = spec["w1"]*caputo_power(spec["alpha1"], beta, t)+spec["w2"]*caputo_power(spec["alpha2"], beta, t)
        else:
            rate = beta*tpow(t, beta-1)
        value = A*(rate*s-D*g*d2s)
        ell, slope = lift(spec, x)
        if p == "3a":
            value = value+A*spec["v"]*g*ds+spec["v"]*slope
        if p == "4a":  # (w + ell)(w_x + ell') with w = A s g
            w, wx = A*s*g, A*ds*g
            value = value+w*wx+w*slope+ell*wx+ell*slope
        return value
    if p == "5":
        omega = PI*math.sqrt(2*D)/(spec["b"]-spec["a"])
        (sx, _, dxx), (sy, _, dyy) = profile(spec, x), profile(spec, y)
        beta = spec["beta"]
        acceleration = -omega**2*np.cos(omega*t)+beta*(beta-1)*tpow(t, beta-2)
        return A*acceleration*sx*sy-D*A*(np.cos(omega*t)+tpow(t, beta))*(dxx*sy+sx*dyy)
    if p == "6":
        return caputo_power(spec["alpha"], spec["p"], t)+zero
    if p in ("9", "10", "11"):
        return (caputo_power(order(spec, x, t), spec["p"], t)+tpow(t, spec["p"]))*np.sin(x)
    raise ValueError(f"Unknown problem {p!r}")


def initial(spec, x, y=None):
    """u at t = 0 (the FODE ignores x)."""
    if spec.get("forward"):
        return forward_initial(spec, x, y)
    if spec["problem"] == "5":
        return exact(spec, x, 0.0, y)
    return exact(spec, x, 0.0)


def initial_velocity(spec, x, y):
    """u_t at t = 0 for the wave problem (zero for every profile since beta >= 2)."""
    return np.zeros(np.broadcast(np.asarray(x, dtype=float), np.asarray(y, dtype=float)).shape)


def boundary(spec, t):
    """Dirichlet values [u(a, t), u(b, t)] for one-dimensional cases (taken from the exact solution)."""
    if spec.get("forward"):
        return forward_boundary(spec, t)
    if spec["problem"] in LIFTED and (spec.get("bc_left", 0.0) or spec.get("bc_right", 0.0)):
        return np.array([spec.get("bc_left", 0.0), spec.get("bc_right", 0.0)], dtype=float)
    if spec["problem"] in ("1a", "1b", "2a", "2b", "2c", "3a", "3c", "4a", "4b", "7", "8", "9", "10", "11"):
        return np.zeros(2)  # homogeneous; 1b, 3c, 4b, and 9-11 vanish at both ends exactly
    return np.array([float(exact(spec, spec["a"], t)), float(exact(spec, spec["b"], t))])

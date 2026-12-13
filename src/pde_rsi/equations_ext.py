"""Forcing, initial/boundary data, and closed-form solutions for pde_benchmarks.tex Problems 12-16.

Problem 12: Kuramoto-Sivashinsky (12a manufactured, 12b chaotic; 12b has no closed form).
Problem 13: 2-D incompressible Navier-Stokes (13a Taylor-Green vortex, 13b Kovasznay flow).
Problem 14: Cahn-Hilliard (14a manufactured, 14b spinodal decomposition; 14b has no closed form).
Problem 15: Maxwell's equations, 2-D TE_z time domain (15a resonant cavity mode, 15b current-driven).
Problem 16: time-harmonic electromagnetic (curl-curl) equation (16a low frequency, 16b high frequency).

A case is a flat dict `spec` (see pdebench_ext.py). Every field function returns an array whose last axis lists the
components of the case (see COMPONENTS). This module is bind-mounted read-only into the sandbox, where solver
programs see only black-box closures over forcing, initial, and boundary data. It must not import pde_rsi.

Hard-ID forward cases (docs/hard-id-spec.md, rule R1; samplers in bench/hardid_ext.py) set spec["forward"] = True
for 12a, 14a, 15b, 16a and 16b: their forcing and initial data are drawn without the hidden coefficients and the
solution is computed from them. Every forward branch is keyed on spec.get("forward"); other specs are unaffected.
"""

import math

import numpy as np

PI = math.pi
COMPONENTS = {"12": ("u",), "13": ("u", "v", "p"), "14": ("u",), "15": ("Ex", "Ey", "Hz"), "16": ("Ex", "Ey")}
FORCING_COMPONENTS = {"12": ("f",), "13": ("fx", "fy"), "14": ("f",), "15": ("Jx", "Jy"), "16": ("fx", "fy")}


def problem_number(spec):
    return spec["problem"].rstrip("ab")


def tpow(t, e):
    t, e = np.asarray(t, dtype=float), np.asarray(e, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(e == 0, 1.0, np.power(t, e))


def _stack(*arrays):
    arrays = np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in arrays])
    return np.stack(arrays, axis=-1)


# ---------------------------------------------------------------- Problem 12: Kuramoto-Sivashinsky
def _ks_manufactured(spec, x, t):
    A, k, beta = spec["A"], 2*PI/spec["b"], spec["beta"]
    g = 1+tpow(t, beta)
    u = A*np.sin(k*x)*g
    f = A*(beta*tpow(t, beta-1)+(k**4-k**2)*g)*np.sin(k*x)+A*A*k/2*g*g*np.sin(2*k*x)
    return u, f


def ks_initial_12b(spec, x):
    """Kassam-Trefethen data cos(z/16)(1 + sin(z/16)), z = x - shift, scaled by amp (defaults: 1 and 0)."""
    z = np.asarray(x, dtype=float)-spec.get("ic_shift", 0.0)
    return spec.get("ic_amp", 1.0)*np.cos(z/16)*(1+np.sin(z/16))


# ---------------------------------------------------------------- Problem 13: Navier-Stokes
def kovasznay_lambda(spec):
    re = 1/spec["nu"]
    return re/2-math.sqrt(re*re/4+4*PI*PI)


def _navier_stokes(spec, x, y, t):
    if spec["problem"] == "13a":  # Taylor-Green vortex with wavenumber k
        k, nu = spec["k"], spec["nu"]
        F = np.exp(-2*nu*k*k*t)
        return (np.cos(k*x)*np.sin(k*y)*F, -np.sin(k*x)*np.cos(k*y)*F,
                -0.25*(np.cos(2*k*x)+np.cos(2*k*y))*F*F)
    lam = kovasznay_lambda(spec)  # 13b, steady
    e = np.exp(lam*x)
    return 1-e*np.cos(2*PI*y), lam/(2*PI)*e*np.sin(2*PI*y), 0.5*(1-np.exp(2*lam*x))+0*y


# ---------------------------------------------------------------- Problem 14: Cahn-Hilliard
def _cahn_hilliard_manufactured(spec, x, y, t):
    """u = A cos(kx) cos(ky) g(t), k = 2 pi / L, for u_t = M Lap(u^3 - u - eps^2 Lap u) + f."""
    A, k, beta, M, eps = spec["A"], 2*PI/spec["b"], spec["beta"], spec["M"], spec["eps"]
    g = 1+tpow(t, beta)
    c = np.cos(k*x)*np.cos(k*y)
    u = A*c*g
    grad2 = (A*g*k)**2*(np.sin(k*x)**2*np.cos(k*y)**2+np.cos(k*x)**2*np.sin(k*y)**2)
    lap_u = -2*k*k*u
    lap_mu = 3*u*u*lap_u+6*u*grad2-lap_u-eps*eps*4*k**4*u
    f = A*c*beta*tpow(t, beta-1)-M*lap_mu
    return u, f


def ch_initial_14b(spec, x, y):
    """Smooth deterministic perturbation of the mixed state: a sum of a few Fourier modes."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    total = 0*x+0*y
    for amplitude, kx, ky, phase in spec["modes"]:
        total = total+amplitude*np.cos(kx*x+ky*y+phase)
    return total


# ---------------------------------------------------------------- Problem 15: Maxwell TE_z
def _maxwell(spec, x, y, t):
    """(Ex, Ey, Hz) and the current (Jx, Jy) for E_t = c curl H - J, H_t = -c curl E on (0, a) x (0, b)."""
    a, b, c = spec["b"], spec["d"], spec["c"]
    if spec["problem"] == "15a":  # resonant cavity mode (m, n); J = 0
        m, n = spec["m"], spec["n"]
        omega = c*PI*math.sqrt((m/a)**2+(n/b)**2)
        ex = -(c*n*PI/(b*omega))*np.cos(m*PI*x/a)*np.sin(n*PI*y/b)*np.sin(omega*t)
        ey = (c*m*PI/(a*omega))*np.sin(m*PI*x/a)*np.cos(n*PI*y/b)*np.sin(omega*t)
        hz = np.cos(m*PI*x/a)*np.cos(n*PI*y/b)*np.cos(omega*t)
        zero = 0*x+0*y+0*t
        return (ex, ey, hz), (zero, zero)
    A, beta = spec["A"], spec["beta"]  # 15b: E = A t^beta (cos(pi x/a) sin(pi y/b), -sin(pi x/a) cos(pi y/b))
    s, ds = tpow(t, beta), beta*tpow(t, beta-1)
    big_s = tpow(t, beta+1)/(beta+1)
    cx, sx, cy, sy = np.cos(PI*x/a), np.sin(PI*x/a), np.cos(PI*y/b), np.sin(PI*y/b)
    ex, ey = A*s*cx*sy, -A*s*sx*cy
    amp = c*A*PI*(1/a+1/b)
    hz = amp*big_s*cx*cy
    hz_x, hz_y = -amp*big_s*(PI/a)*sx*cy, -amp*big_s*(PI/b)*cx*sy
    jx = c*hz_y-A*ds*cx*sy
    jy = -c*hz_x+A*ds*sx*cy
    return (ex, ey, hz), (jx, jy)


# ---------------------------------------------------------------- Problem 16: time-harmonic electromagnetic
def _curl_curl(spec, x, y):
    """E = (A cos(p pi x) sin(n pi y), B sin(m pi x) cos(q pi y)) on (0, 1)^2 and f = curl curl E - k^2 E."""
    A, B, p, n, m, q, k = (spec[key] for key in ("A", "B", "p", "n", "m", "q", "k"))
    ex = A*np.cos(p*PI*x)*np.sin(n*PI*y)
    ey = B*np.sin(m*PI*x)*np.cos(q*PI*y)
    ccx = -B*m*q*PI*PI*np.cos(m*PI*x)*np.sin(q*PI*y)+A*n*n*PI*PI*np.cos(p*PI*x)*np.sin(n*PI*y)
    ccy = B*m*m*PI*PI*np.sin(m*PI*x)*np.cos(q*PI*y)-A*n*p*PI*PI*np.sin(p*PI*x)*np.cos(n*PI*y)
    return (ex, ey), (ccx-k*k*ex, ccy-k*k*ey)


# ---------------------------------------------------------------- Hard-ID forward cases (spec["forward"] true)
# The forcing and initial data of a forward spec never read a hidden coefficient (M, eps, c, k); 12a and 14a have no
# closed form and use evaluator-only references (pdebench_ext_reference.reference_forward).
FORWARD = ("12a", "14a", "15b", "16a", "16b")


def _fourier_modes(modes, length, x, y=None):
    """Sum of amplitude cos(2 pi j x / length + phase) over rows [amplitude, j, phase] (1-D), or of
    amplitude cos(2 pi (j x + l y) / length + phase) over rows [amplitude, j, l, phase] (2-D, square period)."""
    x = np.asarray(x, dtype=float)
    if y is None:
        total = 0*x
        for amplitude, j, phase in modes:
            total = total+amplitude*np.cos(2*PI*j*x/length+phase)
        return total
    y = np.asarray(y, dtype=float)
    total = 0*x+0*y
    for amplitude, j, l, phase in modes:
        total = total+amplitude*np.cos(2*PI*(j*x+l*y)/length+phase)
    return total


def forward_forcing_space(spec, x, y=None):
    """Forward 12a / 14a: the zero-mean spatial factor of f = space(x[, y]) cos(omega t), from spec["forcing_modes"]."""
    return _fourier_modes(spec["forcing_modes"], spec["b"], x, y)


def forward_time_profile(spec, t):
    """Forward 12a / 14a: the time factor cos(omega t) of the forcing."""
    return np.cos(spec["omega"]*np.asarray(t, dtype=float))


def _phi(mu, t):
    """int_0^t exp(i mu s) ds = (sin(mu t) + i (1 - cos(mu t))) / mu, in sinc form (exact at mu = 0)."""
    half = mu*t/(2*PI)
    return t*np.sinc(2*half)+0.5j*mu*t*t*np.sinc(half)**2


def _driven(w0, omega, p, t):
    """int_0^t exp(-i w0 (t - s)) (p0 + p1 cos(omega s) + p2 sin(omega s)) ds, exact also at resonance w0 = omega."""
    rot = np.exp(-1j*w0*t)
    plus, minus = rot*_phi(w0+omega, t), rot*_phi(w0-omega, t)
    return p[0]*rot*_phi(w0, t)+p[1]*(plus+minus)/2-0.5j*p[2]*(plus-minus)


def _current_forward(spec, x, y, t):
    """Forward 15b: J = sum over spec["current_modes"] rows [m, n, omega, jx0, jx1, jx2, jy0, jy1, jy2] of
    (Jx_mn(t) cos(m pi x/a) sin(n pi y/b), Jy_mn(t) sin(m pi x/a) cos(n pi y/b)), with
    Jx_mn(t) = jx0 + jx1 cos(omega t) + jx2 sin(omega t) and Jy_mn likewise."""
    a, b = spec["b"], spec["d"]
    jx = jy = 0*x+0*y+0*t
    for m, n, omega, *p in spec["current_modes"]:
        cosine, sine = np.cos(omega*t), np.sin(omega*t)
        gx, gy = p[0]+p[1]*cosine+p[2]*sine, p[3]+p[4]*cosine+p[5]*sine
        jx = jx+gx*np.cos(m*PI*x/a)*np.sin(n*PI*y/b)
        jy = jy+gy*np.sin(m*PI*x/a)*np.cos(n*PI*y/b)
    return jx, jy


def _maxwell_forward(spec, x, y, t):
    """Forward 15b: (Ex, Ey, Hz), zero at t = 0, driven by _current_forward. Per mode (alpha, beta) = (m pi/a, n pi/b)
    the amplitudes solve ex' = -c beta h - Jx_mn, ey' = c alpha h - Jy_mn, h' = -c (alpha ey - beta ex). Along
    (alpha, beta, 0)/kappa (kappa = |(alpha, beta)|) the field integrates -J; the transverse part s1 (along
    (-beta, alpha, 0)/kappa) and h form an oscillator, w = s1 + i h, w' = -i c kappa w - J_transverse (Duhamel)."""
    a, b, c = spec["b"], spec["d"], spec["c"]
    ex = ey = hz = 0*x+0*y+0*t
    for m, n, omega, *p in spec["current_modes"]:
        alpha, beta = m*PI/a, n*PI/b
        kappa = math.hypot(alpha, beta)
        longitudinal = [(alpha*p[i]+beta*p[i+3])/kappa for i in range(3)]
        transverse = [(alpha*p[i+3]-beta*p[i])/kappa for i in range(3)]
        s0 = -np.real(_driven(0.0, omega, longitudinal, t))
        w = -_driven(c*kappa, omega, transverse, t)
        s1, s2 = np.real(w), np.imag(w)
        ex = ex+(alpha*s0-beta*s1)/kappa*np.cos(m*PI*x/a)*np.sin(n*PI*y/b)
        ey = ey+(beta*s0+alpha*s1)/kappa*np.sin(m*PI*x/a)*np.cos(n*PI*y/b)
        hz = hz+s2*np.cos(m*PI*x/a)*np.cos(n*PI*y/b)
    return ex, ey, hz


def _curl_curl_forcing_forward(spec, x, y):
    """Forward 16a / 16b: f = sum over spec["forcing_modes"] rows [P, N, f_alpha, f_beta] of
    (f_alpha cos(P pi x) sin(N pi y), f_beta sin(P pi x) cos(N pi y)) on (0, 1)^2."""
    fx = fy = 0*x+0*y
    for P, N, f_alpha, f_beta in spec["forcing_modes"]:
        fx = fx+f_alpha*np.cos(P*PI*x)*np.sin(N*PI*y)
        fy = fy+f_beta*np.sin(P*PI*x)*np.cos(N*PI*y)
    return fx, fy


def _curl_curl_forward(spec, x, y):
    """Forward 16a / 16b: E with curl curl E - k^2 E = _curl_curl_forcing_forward. On mode (P, N), curl curl acts on
    (alpha, beta) as pi^2 [[N^2, -P N], [-P N, P^2]], so (alpha, beta) = (K - k^2 I)^-1 (f_alpha, f_beta), with
    det(K - k^2 I) = k^2 (k^2 - pi^2 (P^2 + N^2)) nonzero for k off the cavity eigenvalues."""
    k2 = spec["k"]**2
    ex = ey = 0*x+0*y
    for P, N, f_alpha, f_beta in spec["forcing_modes"]:
        kp, kn, kpn = (P*PI)**2, (N*PI)**2, P*N*PI*PI
        det = k2*(k2-kp-kn)
        alpha, beta = ((kp-k2)*f_alpha+kpn*f_beta)/det, (kpn*f_alpha+(kn-k2)*f_beta)/det
        ex = ex+alpha*np.cos(P*PI*x)*np.sin(N*PI*y)
        ey = ey+beta*np.sin(P*PI*x)*np.cos(N*PI*y)
    return ex, ey


def _exact_forward(spec, x, t, y):
    p = spec["problem"]
    if p == "15b":
        return _stack(*_maxwell_forward(spec, x, y, t))
    if p in ("16a", "16b"):
        return _stack(*_curl_curl_forward(spec, x, y))
    raise ValueError(f"No closed form for forward problem {p!r}")


def _forcing_forward(spec, x, t, y):
    p = spec["problem"]
    if p in ("12a", "14a"):
        return _stack(forward_forcing_space(spec, x, y)*forward_time_profile(spec, t))
    if p == "15b":
        return _stack(*_current_forward(spec, x, y, t))
    if p in ("16a", "16b"):
        return _stack(*_curl_curl_forcing_forward(spec, x, y))
    raise ValueError(f"Unknown forward problem {p!r}")


def _initial_forward(spec, x, y):
    p = spec["problem"]
    if p in ("12a", "14a"):
        return _stack(_fourier_modes(spec["initial_modes"], spec["b"], x, y))
    if p == "15b":  # zero fields, written out so that no hidden coefficient is read
        zero = 0*np.asarray(x, dtype=float)+0*np.asarray(y, dtype=float)
        return _stack(zero, zero, zero)
    raise ValueError(f"No initial data for forward problem {p!r}")


# ---------------------------------------------------------------- dispatch
def has_closed_form(spec):
    if spec.get("forward"):
        if spec["problem"] not in FORWARD:
            raise ValueError(f"Problem {spec['problem']!r} has no forward (Hard-ID) construction")
        return spec["problem"] in ("15b", "16a", "16b")
    return spec["problem"] not in ("12b", "14b")


def exact(spec, x, t, y=None):
    """Closed-form solution at points (x, t[, y]); last axis = components. Not defined for 12b, 14b and forward 12a,
    14a."""
    if spec.get("forward"):
        return _exact_forward(spec, np.asarray(x, dtype=float), np.asarray(t, dtype=float),
                              None if y is None else np.asarray(y, dtype=float))
    p = spec["problem"]
    x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
    y = None if y is None else np.asarray(y, dtype=float)
    if p == "12a":
        return _stack(_ks_manufactured(spec, x, t)[0])
    if p in ("13a", "13b"):
        return _stack(*_navier_stokes(spec, x, y, t))
    if p == "14a":
        return _stack(_cahn_hilliard_manufactured(spec, x, y, t)[0])
    if p in ("15a", "15b"):
        return _stack(*_maxwell(spec, x, y, t)[0])
    if p in ("16a", "16b"):
        return _stack(*_curl_curl(spec, x, y)[0])
    raise ValueError(f"No closed form for problem {p!r}")


def forcing(spec, x, t, y=None):
    """Source term at points; last axis = forcing components (FORCING_COMPONENTS)."""
    if spec.get("forward"):
        return _forcing_forward(spec, np.asarray(x, dtype=float), np.asarray(t, dtype=float),
                                None if y is None else np.asarray(y, dtype=float))
    p = spec["problem"]
    x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
    y = None if y is None else np.asarray(y, dtype=float)
    zero = 0*x+0*t+(0 if y is None else 0*y)
    if p == "12a":
        return _stack(_ks_manufactured(spec, x, t)[1])
    if p in ("12b", "14b"):
        return _stack(zero)
    if p in ("13a", "13b"):
        return _stack(zero, zero)
    if p == "14a":
        return _stack(_cahn_hilliard_manufactured(spec, x, y, t)[1])
    if p in ("15a", "15b"):
        return _stack(*_maxwell(spec, x, y, t)[1])
    if p in ("16a", "16b"):
        return _stack(*_curl_curl(spec, x, y)[1])
    raise ValueError(f"Unknown problem {p!r}")


def initial(spec, x, y=None):
    """Fields at t = 0 (time-dependent cases); last axis = components."""
    if spec.get("forward"):
        return _initial_forward(spec, x, y)
    p = spec["problem"]
    if p == "12b":
        return _stack(ks_initial_12b(spec, x))
    if p == "14b":
        return _stack(ch_initial_14b(spec, x, y))
    return exact(spec, x, 0.0, y)


def boundary(spec, x, y):
    """Dirichlet velocity (u, v) on the boundary of the Kovasznay domain (Case 13b)."""
    u, v, _ = _navier_stokes(spec, np.asarray(x, dtype=float), np.asarray(y, dtype=float), 0.0)
    return _stack(u, v)

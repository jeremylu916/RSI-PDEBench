"""Evaluator-only reference solvers for the pdebench-ext cases without a closed form (12b, 14b).

Both are periodic and solved pseudospectrally with ETDRK4 (Cox-Matthews; coefficients by the contour integrals of
Kassam and Trefethen 2005). The solution is evaluated on the scoring grid by exact Fourier interpolation, so the
only reference errors are the spatial and temporal truncation, which scripts/build_pdebench_ext_references.py
estimates by a second solve at lower resolution.

reference_forward solves the Hard-ID forward cases 12a and 14a (spec["forward"]; docs/hard-id-spec.md) the same way,
with their time-dependent forcing f = space(x) cos(omega t) evaluated at the ETDRK4 stage times.
"""

import numpy as np


def etdrk4_coefficients(L, h, contour_points=64):
    r = np.exp(1j*np.pi*(np.arange(1, contour_points+1)-0.5)/contour_points)
    LR = h*L[..., None]+r
    E, E2 = np.exp(h*L), np.exp(h*L/2)
    Q = h*np.real(np.mean((np.exp(LR/2)-1)/LR, axis=-1))
    f1 = h*np.real(np.mean((-4-LR+np.exp(LR)*(4-3*LR+LR**2))/LR**3, axis=-1))
    f2 = h*np.real(np.mean((2+LR+np.exp(LR)*(-2+LR))/LR**3, axis=-1))
    f3 = h*np.real(np.mean((-4-3*LR-LR**2+np.exp(LR)*(4-LR))/LR**3, axis=-1))
    return E, E2, Q, f1, f2, f3


def etdrk4(v, L, nonlinear, h, steps, coefficients=None):
    E, E2, Q, f1, f2, f3 = coefficients or etdrk4_coefficients(L, h)
    for _ in range(steps):
        Nv = nonlinear(v)
        a = E2*v+Q*Nv
        Na = nonlinear(a)
        b = E2*v+Q*Na
        Nb = nonlinear(b)
        c = E2*a+Q*(2*Nb-Nv)
        Nc = nonlinear(c)
        v = E*v+Nv*f1+2*(Na+Nb)*f2+Nc*f3
    return v


def fourier_matrix(n, length, points):
    """Rows evaluate the length-periodic trigonometric interpolant of n samples at the given points."""
    k = np.fft.fftfreq(n, d=1.0/n)*2*np.pi/length
    if n % 2 == 0:
        k[n//2] = 0.0  # drop the Nyquist mode, which an interpolant evaluated off the grid cannot represent
    return np.exp(1j*np.outer(points, k))/n


def kuramoto_sivashinsky(spec, n, times, x_eval, substeps):
    """u(t, x_eval) for u_t + u u_x + u_xx + u_xxxx = 0 on (0, L), periodic; times equally spaced from 0."""
    from .equations_ext import ks_initial_12b
    length = spec["b"]
    x = length*np.arange(n)/n
    k = np.fft.fftfreq(n, d=1.0/n)*2*np.pi/length
    L = k**2-k**4
    dealias = np.abs(np.fft.fftfreq(n, d=1.0/n)) < n/3
    g = -0.5j*k

    def nonlinear(v):
        return g*np.fft.fft(np.real(np.fft.ifft(v))**2)*dealias
    v = np.fft.fft(ks_initial_12b(spec, x))
    h = (times[1]-times[0])/substeps
    coefficients = etdrk4_coefficients(L, h)
    matrix = fourier_matrix(n, length, x_eval)
    out = [np.real(matrix@v)]
    for _ in range(len(times)-1):
        v = etdrk4(v, L, nonlinear, h, substeps, coefficients)
        out.append(np.real(matrix@v))
    return np.array(out)


def cahn_hilliard(spec, n, times, x_eval, substeps):
    """u(t, y_eval, x_eval) for u_t = M Lap(u^3 - u - eps^2 Lap u) on (0, L)^2, periodic."""
    from .equations_ext import ch_initial_14b
    length, M, eps = spec["b"], spec["M"], spec["eps"]
    x = length*np.arange(n)/n
    X, Y = np.meshgrid(x, x)
    k = np.fft.fftfreq(n, d=1.0/n)*2*np.pi/length
    KX, KY = np.meshgrid(k, k)
    k2 = KX**2+KY**2
    L = M*k2-M*eps*eps*k2**2
    m = np.abs(np.fft.fftfreq(n, d=1.0/n)) < n/3
    dealias = m[None, :] & m[:, None]

    def nonlinear(v):
        u = np.real(np.fft.ifft2(v))
        return -M*k2*np.fft.fft2(u**3)*dealias
    v = np.fft.fft2(ch_initial_14b(spec, X, Y))
    h = (times[1]-times[0])/substeps
    coefficients = etdrk4_coefficients(L, h)
    matrix = fourier_matrix(n, length, x_eval)

    def evaluate(v):
        return np.real(matrix@v@matrix.T)
    out = [evaluate(v)]
    for _ in range(len(times)-1):
        v = etdrk4(v, L, nonlinear, h, substeps, coefficients)
        out.append(evaluate(v))
    return np.array(out)


# ---------------------------------------------------------------- Hard-ID forward cases 12a and 14a
def etdrk4_forced(v, L, nonlinear, h, steps, t0, coefficients=None):
    """etdrk4 for v' = L v + nonlinear(v, t) from time t0: the Cox-Matthews stages see t, t + h/2, t + h."""
    E, E2, Q, f1, f2, f3 = coefficients or etdrk4_coefficients(L, h)
    for step in range(steps):
        t = t0+step*h
        Nv = nonlinear(v, t)
        a = E2*v+Q*Nv
        Na = nonlinear(a, t+h/2)
        b = E2*v+Q*Na
        Nb = nonlinear(b, t+h/2)
        c = E2*a+Q*(2*Nb-Nv)
        Nc = nonlinear(c, t+h)
        v = E*v+Nv*f1+2*(Na+Nb)*f2+Nc*f3
    return v


def _unique_coefficients(L, h):
    """etdrk4_coefficients on the distinct values of L only (L depends on |k|^2), mapped back to L's shape."""
    values, inverse = np.unique(np.ravel(L), return_inverse=True)
    return tuple(c[np.ravel(inverse)].reshape(np.shape(L)) for c in etdrk4_coefficients(values, h))


def _march(v, L, nonlinear, times, substeps, evaluate):
    h = (times[1]-times[0])/substeps
    coefficients = _unique_coefficients(L, h)
    out = [evaluate(v)]
    for i in range(len(times)-1):
        v = etdrk4_forced(v, L, nonlinear, h, substeps, times[0]+i*(times[1]-times[0]), coefficients)
        if not np.all(np.isfinite(v)):
            raise FloatingPointError(f"ETDRK4 diverged before t = {times[i+1]}; use more substeps")
        out.append(evaluate(v))
    return np.array(out)


def kuramoto_sivashinsky_forward(spec, n, times, x_eval, substeps):
    """Forward 12a: u(t, x_eval) for u_t + u u_x + u_xx + u_xxxx = f on (0, L), periodic, from equations_ext's initial
    data and forcing; times equally spaced from 0 (output layout of kuramoto_sivashinsky)."""
    from . import equations_ext as eq
    length = spec["b"]
    x = length*np.arange(n)/n
    k = np.fft.fftfreq(n, d=1.0/n)*2*np.pi/length
    L = k**2-k**4
    dealias = np.abs(np.fft.fftfreq(n, d=1.0/n)) < n/3
    g = -0.5j*k
    F = np.fft.fft(eq.forward_forcing_space(spec, x))

    def nonlinear(v, t):
        return g*np.fft.fft(np.real(np.fft.ifft(v))**2)*dealias+F*eq.forward_time_profile(spec, t)
    matrix = fourier_matrix(n, length, x_eval)
    return _march(np.fft.fft(eq.initial(spec, x)[..., 0]), L, nonlinear, times, substeps,
                  lambda v: np.real(matrix@v))


def cahn_hilliard_forward(spec, n, times, x_eval, substeps):
    """Forward 14a: u(t, y_eval, x_eval) for u_t = M Lap(u^3 - u - eps^2 Lap u) + f on (0, L)^2, periodic, from
    equations_ext's initial data and forcing (output layout of cahn_hilliard; real FFTs, the same discretization)."""
    from . import equations_ext as eq
    length, M, eps = spec["b"], spec["M"], spec["eps"]
    x = length*np.arange(n)/n
    X, Y = np.meshgrid(x, x)
    index_y, index_x = np.fft.fftfreq(n, d=1.0/n), np.fft.rfftfreq(n, d=1.0/n)
    k2 = (index_y[:, None]*2*np.pi/length)**2+(index_x[None, :]*2*np.pi/length)**2
    L = M*k2-M*eps*eps*k2**2
    dealias = (np.abs(index_y) < n/3)[:, None] & (index_x < n/3)[None, :]
    F = np.fft.rfft2(eq.forward_forcing_space(spec, X, Y))

    def nonlinear(v, t):
        u = np.fft.irfft2(v, s=(n, n))
        return -M*k2*np.fft.rfft2(u*u*u)*dealias+F*eq.forward_time_profile(spec, t)  # u*u*u: u**3 is slow for u < 0
    matrix = fourier_matrix(n, length, x_eval)
    return _march(np.fft.rfft2(eq.initial(spec, X, Y)[..., 0]), L, nonlinear, times, substeps,
                  lambda v: np.real(matrix@np.fft.fft2(np.fft.irfft2(v, s=(n, n)))@matrix.T))


def reference_forward(spec, n, times, x_eval, substeps):
    """Reference of a forward Hard-ID 12a or 14a spec, with the signature and output layout of kuramoto_sivashinsky
    (12a: [t, x]) and cahn_hilliard (14a: [t, y, x]); n grid points per direction, substeps ETDRK4 steps per
    output interval."""
    if not spec.get("forward"):
        raise ValueError("reference_forward takes forward (Hard-ID) specs only")
    if spec["problem"] == "12a":
        return kuramoto_sivashinsky_forward(spec, n, times, x_eval, substeps)
    if spec["problem"] == "14a":
        return cahn_hilliard_forward(spec, n, times, x_eval, substeps)
    raise ValueError(f"No computed reference for forward problem {spec['problem']!r}")

"""The independent check: the instance of the figures, implemented from the paper.

Only the numbers of the instance are shared with the code of the parent folder (design, width, spikes,
amplitudes, tilt location); nothing is imported from it. The methods differ on purpose:
  * atoms phi_x = phi(. - x) / ||phi(. - x)||_H and their x-derivatives up to order 5 through the
    log-derivative of the normalized profile (complete Bell polynomials), the derivatives of the
    normalization through physicists' Hermite polynomials (the parent code uses the quotient rule);
  * eta_V = Phi^* p_V as the minimum-norm solution (SVD, numpy.linalg.lstsq) of the underdetermined system
    Gamma^* p = (s; 0) in the variable q = p / sqrt(pi*), not through the normal equations
    (Gamma^* H0 Gamma)^{-1};
  * the GBL solver (solver.py) is a convex l1 problem on a grid of X followed by a continuous Newton
    refinement (the parent code uses sliding Frank-Wolfe);
  * the certification (solver.py) adds, between two close spikes of the same sign, a Hermite argument on
    the fourth derivative of the certificate.

H = L^2(rho_z), rho_z uniform on the N midpoints of [zlo, zhi]: <u, v> = mean(u v).
"""
from __future__ import annotations

from math import comb

import numpy as np
from scipy.special import expit, xlogy


# ----------------------------------------------------------------------------- links
def A(t, link):
    t = np.asarray(t, float)
    return np.logaddexp(0.0, t) if link == "logistic" else 0.5 * t * t


def A1(t, link):
    t = np.asarray(t, float)
    return expit(t) if link == "logistic" else t


def A2(t, link):
    t = np.asarray(t, float)
    return expit(t) * expit(-t) if link == "logistic" else np.ones_like(t)


def A3(t, link):
    t = np.asarray(t, float)
    if link == "logistic":
        e = expit(t)
        return e * expit(-t) * (1.0 - 2.0 * e)
    return np.zeros_like(t)


def kl_bern(u, v):
    """KL(Bern(u) || Bern(v)), u in [0, 1], v in (0, 1); +inf if u is outside [0, 1]."""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    out = np.full(np.broadcast(u, v).shape, np.inf)
    ok = (u >= 0) & (u <= 1)
    uu, vv = np.broadcast_arrays(u, v)
    uu, vv = uu[ok], vv[ok]
    out[ok] = xlogy(uu, uu) - xlogy(uu, vv) + xlogy(1 - uu, 1 - uu) - xlogy(1 - uu, 1 - vv)
    return out


def bregman_A(u, h, link):
    """A^*(u) + A(h) - u h >= 0 (Fenchel-Young loss of A), u a mean, h a logit."""
    if link == "logistic":
        return kl_bern(u, expit(h))
    return 0.5 * (np.asarray(u) - np.asarray(h)) ** 2


# ----------------------------------------------------------------------------- instance
class Inst:
    def __init__(self, c=1.0, link="logistic", N=3000, zlo=-0.25, zhi=1.25, s=0.05,
                 xs=(0.20, 0.50, 0.80), a=(0.60, -0.55, 0.45), xlo=0.0, xhi=1.0):
        self.link = link
        self.N, self.s, self.zlo, self.zhi = int(N), float(s), float(zlo), float(zhi)
        self.z = zlo + (zhi - zlo) * (np.arange(self.N) + 0.5) / self.N
        self.xlo, self.xhi = float(xlo), float(xhi)
        self.xs = np.asarray(xs, float)
        self.a = float(c) * np.asarray(a, float)
        self.c = float(c)
        self.sg = np.sign(self.a)
        self.k = len(self.xs)
        self.g = self.Phi(self.a, self.xs)                # g* = Phi mu*
        self.bstar = float(np.max(np.abs(self.g)))
        self.m = A1(self.g, link)                         # m* = A'(g*): well-specified model
        self.pi = A2(self.g, link)                        # Fisher weight pi* = A''(g*)

    # -- H -----------------------------------------------------------------
    def ip(self, u, v):
        return float(np.mean(np.asarray(u) * np.asarray(v)))

    def nH(self, u):
        return float(np.sqrt(np.mean(np.asarray(u) ** 2)))

    def nH0inv(self, u):
        return float(np.sqrt(np.mean(np.asarray(u) ** 2 / self.pi)))

    # -- atoms -------------------------------------------------------------
    def _ell(self, x, J):
        """ell(x) = log mean_z exp(-((z - x)/s)^2) = log ||phi(. - x)||_H^2 and its derivatives 0..J."""
        t = (self.z[None, :] - x[:, None]) / self.s
        e = np.exp(-t * t)
        H = [np.ones_like(t), 2.0 * t]
        for n in range(1, J):
            H.append(2.0 * t * H[n] - 2.0 * n * H[n - 1])
        g = [np.mean(H[j] * e, axis=1) / self.s ** j for j in range(J + 1)]
        f = [np.log(g[0])]
        for n in range(1, J + 1):
            acc = g[n].copy()
            for k in range(0, n - 1):
                acc -= comb(n - 1, k) * f[k + 1] * g[n - 1 - k]
            f.append(acc / g[0])
        return f

    def atoms(self, x, J=0):
        """[phi_x, d/dx phi_x, ..., d^J/dx^J phi_x], each of shape (len(x), N)."""
        x = np.atleast_1d(np.asarray(x, float))
        t = (self.z[None, :] - x[:, None]) / self.s
        ell = self._ell(x, J)
        phi = np.exp(-0.5 * t * t - 0.5 * ell[0][:, None])
        if J == 0:
            return [phi]
        L = [None, t / self.s - 0.5 * ell[1][:, None]]
        if J >= 2:
            L.append((-1.0 / self.s ** 2 - 0.5 * ell[2])[:, None])
        for j in range(3, J + 1):
            L.append((-0.5 * ell[j])[:, None])
        Y = [np.ones_like(t)]
        for n in range(J):
            acc = np.zeros_like(t)
            for k in range(n + 1):
                acc = acc + comb(n, k) * Y[n - k] * L[k + 1]
            Y.append(acc)
        return [phi * Y[j] for j in range(J + 1)]

    def Phi(self, a, x):
        a = np.atleast_1d(np.asarray(a, float))
        if a.size == 0:
            return np.zeros(self.N)
        return a @ self.atoms(x, 0)[0]

    def adj(self, h, x, orders=(0,), chunk=400):
        """{j: d^j/dx^j <phi_x, h>_H at the points x} for j in orders."""
        x = np.atleast_1d(np.asarray(x, float))
        J = max(orders)
        out = {j: np.empty(len(x)) for j in orders}
        for i0 in range(0, len(x), chunk):
            P = self.atoms(x[i0:i0 + chunk], J)
            for j in orders:
                out[j][i0:i0 + chunk] = P[j] @ h / self.N
        return out

    def deriv_norm_sup(self, j, n=2001):
        """sup_x ||d^j phi_x||_H over X, on a grid of n points, times 1.001 (the map is smooth and
        nearly constant in x: translation invariance up to the edge of the design)."""
        key = ("dns", j, n)
        if not hasattr(self, "_cache"):
            self._cache = {}
        if key not in self._cache:
            xs = np.linspace(self.xlo, self.xhi, n)
            m = 0.0
            for i0 in range(0, n, 400):
                P = self.atoms(xs[i0:i0 + 400], j)[j]
                m = max(m, float(np.max(np.sqrt(np.mean(P * P, axis=1)))))
            self._cache[key] = 1.001 * m
        return self._cache[key]

    # -- risk ----------------------------------------------------------------
    def F(self, h, w):
        """F_w(h) = mean[A(h) - (m* - w) h], the constant c_w dropped."""
        return float(np.mean(A(h, self.link) - (self.m - w) * h))

    def gradF(self, h, w):
        return A1(h, self.link) - self.m + w

    def J(self, a, x, lam, w):
        return self.F(self.Phi(a, x), w) + lam * float(np.sum(np.abs(a)))

    # -- precertificates -----------------------------------------------------
    def gamma(self, x=None):
        x = self.xs if x is None else x
        P = self.atoms(x, 1)
        return np.vstack([P[0], P[1]])            # (2k, N): rows phi_{x_i}, phi'_{x_i}

    def p_min_norm(self, weight):
        """argmin int p^2/weight d rho  s.t.  <phi_{x_i}, p> = s_i, <phi'_{x_i}, p> = 0
        (Definition 3.1 with pi* := weight), via the min-norm solution in q = p / sqrt(weight)."""
        Gam = self.gamma()
        sw = np.sqrt(weight)
        C = Gam * sw[None, :] / self.N
        rhs = np.concatenate([self.sg, np.zeros(self.k)])
        q, *_ = np.linalg.lstsq(C, rhs, rcond=None)
        return sw * q

    def pV(self):
        """The precertificate of Definition 3.1 (Fisher weight pi*)."""
        return self.p_min_norm(self.pi)

    def p_ls(self):
        """The least-squares precertificate (weight 1)."""
        return self.p_min_norm(np.ones(self.N))

    def G_model(self):
        Gam = self.gamma()
        return (Gam * self.pi[None, :]) @ Gam.T / self.N

    def fisher_g(self, n=2001):
        xs = np.linspace(self.xlo, self.xhi, n)
        P = self.atoms(xs, 1)[1]
        return np.mean(P * P, axis=1)           # g(x) = ||phi'_x||^2 = d1 d2 K(x, x)


def tilt_u(inst, x0=0.65):
    """The tilt direction of the figures, u = -pi* phi_{x0} / ||pi* phi_{x0}||_{H_0^{-1}}."""
    v = -inst.pi * inst.atoms([x0], 0)[0][0]
    return v / inst.nH0inv(v)

"""Code of the amplitude scan of Figure 1(b): instance, solver, certificate eta^0 and the localization bound.

This module was written separately from instance.py and solver.py and carries its own implementation of
the same instance (same design, width, spikes and amplitudes; atoms as columns of (N, m) arrays). It
contains:

* `Instance`: design (uniform law on the N midpoints of [-0.25, 1.25]), unit-norm Gaussian atoms with two
  exact x-derivatives, logistic link, well-specified truth m* = sigma(Phi mu*), Fisher-Rao distance of the
  model kernel (arclength of sqrt(g), g(x) = ||d/dx phi_x||_H^2);
* `GBLSolver`: sliding Frank-Wolfe started from mu = 0 (no use of mu*):
    1. eta = -Phi^* grad F_w(Phi mu) / lambda on a grid of X, refined by Newton at its local maxima;
    2. if sup |eta| > 1 + tol, insert a spike at the argmax with the sign of eta;
    3. sliding step: joint minimization over (amplitudes, positions) with the signs fixed (L-BFGS-B, bounds
       a_i s_i >= 0, x_i in [0, 1]), prune zero amplitudes, merge coincident spikes, Newton polish of the
       reduced KKT system (signs fixed, backtracking on the objective);
    4. stop when sup |eta| <= 1 + tol;
  certified by the Fenchel-Young gap of Section 2.1 at the rescaled dual point tau grad F_w(Phi mu),
  tau = min(1, 1 / sup |eta|);
* `hermite_certificate`: the vanishing-derivatives precertificate of Definition 3.1 for a given weight; with
  weight 1 it is the least-squares precertificate eta^0 = Phi^* c^0 used in the bound of Theorem 2.9;
* `margins`: the margins (eps0, eps2) of Definition 2.5 at radius r0, in the Fisher-Rao distance;
* `lhs_terms`: far mass and mass-weighted squared distance to the spikes, the left side of the bound of
  Theorem 2.9.

No randomness.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

Z_LO, Z_HI = -0.25, 1.25
N_DESIGN = 3000
S_WIDTH = 0.05                         # width of the Gaussian profile
SPIKES = np.array([0.20, 0.50, 0.80])
AMPS = np.array([0.60, -0.55, 0.45])   # signed amplitudes a_i* at c = 1
X_LO, X_HI = 0.0, 1.0


def sigmoid(t):
    return 0.5 * (1.0 + np.tanh(0.5 * t))


def log1pexp(t):
    """A(t) = log(1 + e^t), stable."""
    return np.logaddexp(0.0, t)


def A_star(u):
    """Conjugate of A: u log u + (1 - u) log(1 - u) on [0, 1], +inf outside."""
    u = np.asarray(u, dtype=float)
    out = np.full(u.shape, np.inf)
    ok = (u >= 0.0) & (u <= 1.0)
    uu = u[ok]
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(uu > 0, uu * np.log(np.where(uu > 0, uu, 1.0)), 0.0)
        t2 = np.where(uu < 1, (1 - uu) * np.log(np.where(uu < 1, 1 - uu, 1.0)), 0.0)
    out[ok] = t1 + t2
    return out


def kl_bernoulli(p, q):
    """KL(Ber(p) || Ber(q)), q in (0, 1); +inf if p is outside [0, 1]."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.inf)
    ok = (p >= 0.0) & (p <= 1.0)
    pp, qq = p[ok], np.broadcast_to(q, p.shape)[ok]
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(pp > 0, pp * np.log(np.where(pp > 0, pp, 1.0) / qq), 0.0)
        t2 = np.where(pp < 1, (1 - pp) * np.log(np.where(pp < 1, 1 - pp, 1.0) / (1 - qq)), 0.0)
    out[ok] = t1 + t2
    return out


# ================================================================================================ instance
class Instance:
    """Design, atoms (with two x-derivatives), Fisher-Rao distance, truth."""

    def __init__(self, z_lo=Z_LO, z_hi=Z_HI, n_design=N_DESIGN, s=S_WIDTH, spikes=SPIKES, amps=AMPS):
        dz = (z_hi - z_lo) / n_design
        self.z = z_lo + dz * (np.arange(n_design) + 0.5)
        self.N = n_design
        self.s = s
        self.spikes = np.asarray(spikes, float)
        self.amps = np.asarray(amps, float)
        self.signs = np.sign(self.amps)
        self.k = len(self.spikes)
        # truth
        self.g_star = self.Phi(self.spikes, self.amps)
        self.b_star = float(np.max(np.abs(self.g_star)))
        self.m_star = sigmoid(self.g_star)
        self.pi_star = self.m_star * (1 - self.m_star)
        self.tv_star = float(np.sum(np.abs(self.amps)))
        # Fisher-Rao length on a fine grid of X (for the distance d)
        self._fr_grid = np.linspace(X_LO, X_HI, 20001)
        g = np.concatenate([self.ip(*(2 * [self.atoms(xc, order=1)[1]]))
                            for xc in np.array_split(self._fr_grid, 40)])
        self._fr_metric = g                             # g(x) = <phi'_x, phi'_x>_H  (K(x, x) = 1)
        sq = np.sqrt(g)
        self._fr_cum = np.concatenate([[0.0], np.cumsum(0.5 * (sq[1:] + sq[:-1]) * np.diff(self._fr_grid))])

    # -- inner product of H = L^2(rho_z), rho_z uniform on the design points ----------------------
    def ip(self, u, v):
        """Column-wise <u, v>_H when u, v are (N, m) arrays; scalar for 1-D vectors."""
        if u.ndim == 1 and v.ndim == 1:
            return float(np.mean(u * v))
        return np.mean(u * v, axis=0)

    def norm(self, u):
        return float(np.sqrt(np.mean(u * u)))

    # -- atoms ----------------------------------------------------------------------------------
    def atoms(self, x, order=2):
        """phi_x (order 0), or (phi_x, d/dx phi_x, d^2/dx^2 phi_x) as (N, m) arrays (unit-norm atoms, exact
        derivatives of the normalization). Use Phi_adj for long lists of points (chunked)."""
        x = np.atleast_1d(np.asarray(x, float))
        s2 = self.s ** 2
        D = self.z[:, None] - x[None, :]
        psi = np.exp(-D ** 2 / (2 * s2))
        nsq = np.mean(psi * psi, axis=0)
        n = np.sqrt(nsq)
        if order == 0:
            return psi / n
        psi1 = (D / s2) * psi
        P = np.mean(psi * psi1, axis=0)
        dn = P / n
        phi = psi / n
        d1 = psi1 / n - psi * dn / nsq
        if order == 1:
            return phi, d1, None
        psi2 = ((D / s2) ** 2 - 1.0 / s2) * psi
        Q = np.mean(psi1 * psi1, axis=0)
        R = np.mean(psi * psi2, axis=0)
        nn = (Q + R) / n - P ** 2 / n ** 3
        d2 = psi2 / n - 2 * psi1 * dn / nsq - psi * nn / nsq + 2 * psi * dn ** 2 / (nsq * n)
        return phi, d1, d2

    def Phi(self, x, a):
        """Prediction Phi mu of mu = sum a_i delta_{x_i}, an element of H (N-vector)."""
        x = np.atleast_1d(x)
        if x.size == 0:
            return np.zeros(self.N)
        return self.atoms(x, order=0) @ np.asarray(a, float)

    def Phi_adj(self, h, x, order=0, chunk=500):
        """Phi^* h evaluated at the points x (and its first two derivatives if order > 0), chunked over x."""
        x = np.atleast_1d(np.asarray(x, float))
        if order == 0:
            return np.concatenate([self.atoms(xc, order=0).T @ h / self.N
                                   for xc in np.array_split(x, max(1, len(x) // chunk))])
        phi, d1, d2 = self.atoms(x, order=2)
        return self.ip(phi, h[:, None]), self.ip(d1, h[:, None]), self.ip(d2, h[:, None])

    # -- Fisher-Rao distance of the model kernel ---------------------------------------------------
    def fr_coord(self, x):
        """Fisher-Rao arclength coordinate G(x) = int_0^x sqrt(g); d(x, x') = |G(x) - G(x')| (d = 1, X convex)."""
        return np.interp(x, self._fr_grid, self._fr_cum)

    def fr_dist(self, x, xp):
        return np.abs(self.fr_coord(x) - self.fr_coord(xp))

    # -- risk -----------------------------------------------------------------------------------
    def F_w(self, h, w):
        return float(np.mean(log1pexp(h) - (self.m_star - w) * h))

    def grad_F_w(self, h, w):
        """Gradient of F_w in H (Riesz representative): sigma(h) - m* + w."""
        return sigmoid(h) - self.m_star + w

    def F_w_conj(self, p, w):
        """F_w^*(p) = <A^*(p + m* - w)>_rho (constant c_w = 0); +inf if p + m* - w leaves [0, 1]."""
        v = A_star(p + self.m_star - w)
        return float(np.mean(v))


# ================================================================================================ solver
class GBLSolver:
    _cache = {}

    def __init__(self, inst, w, lam, n_grid=4001):
        self.inst = inst
        self.w = np.asarray(w, float)
        self.lam = float(lam)
        self.grid = np.linspace(0.0, 1.0, n_grid)
        key = (id(inst), n_grid)
        if key not in GBLSolver._cache:                      # (N, n_grid) atoms on the search grid, cached
            GBLSolver._cache.clear()
            GBLSolver._cache[key] = np.concatenate([inst.atoms(xc, order=0)
                                                    for xc in np.array_split(self.grid, 20)], axis=1)
        self.phi_grid = GBLSolver._cache[key]

    # -- objective --------------------------------------------------------------------------------
    def J(self, x, a):
        h = self.inst.Phi(x, a)
        return self.inst.F_w(h, self.w) + self.lam * float(np.sum(np.abs(a)))

    def residual(self, x, a):
        return self.inst.grad_F_w(self.inst.Phi(x, a), self.w)

    def eta_grid(self, r):
        return -(self.phi_grid.T @ r) / self.inst.N / self.lam

    def eta_at(self, r, x, order=0):
        if order == 0:
            return -self.inst.Phi_adj(r, x) / self.lam
        e0, e1, e2 = self.inst.Phi_adj(r, x, order=2)
        return -e0 / self.lam, -e1 / self.lam, -e2 / self.lam

    def sup_eta(self, r, n_refine=12):
        """sup_X |eta|: maximum on the search grid, refined by Newton on eta' at the n_refine largest local
        maxima of |eta| (and the endpoints)."""
        e = self.eta_grid(r)
        ae = np.abs(e)
        idx = np.where((ae[1:-1] >= ae[:-2]) & (ae[1:-1] >= ae[2:]))[0] + 1
        idx = np.concatenate([idx, [0, len(ae) - 1]])
        idx = idx[np.argsort(-ae[idx])][:n_refine]
        best_val, best_x = -1.0, None
        cand = []
        for j in idx:
            xj = self.grid[j]
            if 0 < j < len(ae) - 1:
                for _ in range(30):
                    v0, v1, v2 = self.eta_at(r, np.array([xj]), order=2)
                    if v2[0] == 0:
                        break
                    step = v1[0] / v2[0]
                    xn = np.clip(xj - step, self.grid[j - 1], self.grid[j + 1])
                    if abs(xn - xj) < 1e-15:
                        xj = xn
                        break
                    xj = xn
            val = abs(self.eta_at(r, np.array([xj]))[0])
            val = max(val, ae[j])
            cand.append((xj, val))
            if val > best_val:
                best_val, best_x = val, xj
        return best_val, best_x, cand

    # -- sliding step -----------------------------------------------------------------------------
    def _fun_grad(self, theta, signs):
        m = len(signs)
        a, x = theta[:m], theta[m:]
        phi, d1, _ = self.inst.atoms(x, order=1)
        h = phi @ a
        r = self.inst.grad_F_w(h, self.w)
        f = self.inst.F_w(h, self.w) + self.lam * float(signs @ a)
        ga = phi.T @ r / self.inst.N + self.lam * signs
        gx = a * (d1.T @ r / self.inst.N)
        return f, np.concatenate([ga, gx])

    def slide(self, x, a, signs, maxiter=5000):
        m = len(signs)
        bounds = [(0.0, None) if s > 0 else (None, 0.0) for s in signs] + [(0.0, 1.0)] * m
        res = minimize(self._fun_grad, np.concatenate([a, x]), args=(signs,), jac=True, method="L-BFGS-B",
                       bounds=bounds, options=dict(maxiter=maxiter, maxcor=30, ftol=1e-16, gtol=1e-14))
        return res.x[m:], res.x[:m]

    def newton_polish(self, x, a, signs, iters=50):
        """Newton on the reduced KKT system in (a, x), signs fixed, backtracking on J."""
        inst, lam, N = self.inst, self.lam, self.inst.N
        m = len(signs)
        for _ in range(iters):
            phi, d1, d2 = inst.atoms(x, order=2)
            h = phi @ a
            r = inst.grad_F_w(h, self.w)
            sg = 0.5 * (1.0 + np.tanh(0.5 * h))
            D = sg * (1.0 - sg)                                  # A''(h)
            ga = phi.T @ r / N + lam * signs
            gx = a * (d1.T @ r / N)
            g = np.concatenate([ga, gx])
            Haa = phi.T @ (D[:, None] * phi) / N
            Hax = (phi.T @ (D[:, None] * d1) / N) * a[None, :] + np.diag(d1.T @ r / N)
            Hxx = (a[:, None] * a[None, :]) * (d1.T @ (D[:, None] * d1) / N) + np.diag(a * (d2.T @ r / N))
            H = np.block([[Haa, Hax], [Hax.T, Hxx]])
            try:
                step = np.linalg.solve(H, -g)
            except np.linalg.LinAlgError:
                break
            J0 = self.J(x, a)
            t = 1.0
            ok = False
            while t > 1e-12:
                an, xn = a + t * step[:m], x + t * step[m:]
                if np.all(an * signs >= 0) and np.all((xn >= 0) & (xn <= 1)) and self.J(xn, an) <= J0 + 1e-15:
                    ok = True
                    break
                t *= 0.5
            if not ok:
                break
            a, x = an, xn
            if np.max(np.abs(g)) < 1e-15:
                break
        return x, a

    def prune_merge(self, x, a, signs, merge_tol=1e-7, zero_tol=0.0):
        keep = np.abs(a) > zero_tol
        x, a, signs = x[keep], a[keep], signs[keep]
        order = np.argsort(x)
        x, a, signs = x[order], a[order], signs[order]
        out_x, out_a, out_s = [], [], []
        for xi, a_i, si in zip(x, a, signs):
            if out_x and abs(xi - out_x[-1]) < merge_tol and si == out_s[-1]:
                tot = out_a[-1] + a_i
                out_x[-1] = (out_x[-1] * abs(out_a[-1]) + xi * abs(a_i)) / (abs(out_a[-1]) + abs(a_i))
                out_a[-1] = tot
            else:
                out_x.append(xi)
                out_a.append(a_i)
                out_s.append(si)
        return np.array(out_x), np.array(out_a), np.array(out_s)

    def solve(self, tol=1e-9, max_outer=60):
        x, a, signs = np.zeros(0), np.zeros(0), np.zeros(0)
        log = []
        for it in range(max_outer):
            r = self.residual(x, a)
            sup, xs, _ = self.sup_eta(r)
            log.append(dict(it=it, n=len(x), J=self.J(x, a), sup_eta=sup))
            if sup <= 1 + tol:
                break
            s_new = np.sign(self.eta_at(r, np.array([xs]))[0])
            x = np.append(x, xs)
            a = np.append(a, 0.0)
            signs = np.append(signs, s_new)
            x, a = self.slide(x, a, signs)
            x, a, signs = self.prune_merge(x, a, signs)
            x, a = self.newton_polish(x, a, signs)
            x, a, signs = self.prune_merge(x, a, signs)
        # final polish
        for _ in range(3):
            x, a = self.slide(x, a, signs)
            x, a, signs = self.prune_merge(x, a, signs)
            x, a = self.newton_polish(x, a, signs)
            x, a, signs = self.prune_merge(x, a, signs)
        return x, a, log

    # -- certification ---------------------------------------------------------------------------
    def gap(self, x, a):
        """Fenchel-Young gap of Section 2.1 at the rescaled dual point; also returns its two pieces."""
        inst, lam = self.inst, self.lam
        hmu = inst.Phi(x, a)
        hgrad = inst.grad_F_w(hmu, self.w)
        sup, _, _ = self.sup_eta(hgrad)
        tau = min(1.0, 1.0 / sup)
        ht = tau * hgrad
        LF = inst.F_w(hmu, self.w) + inst.F_w_conj(ht, self.w) - inst.ip(ht, hmu)
        eta_t = -inst.Phi_adj(ht, x) / lam if len(x) else np.zeros(0)
        LR = float(np.sum(np.abs(a)) - np.sum(eta_t * a))
        return dict(gap=LF + lam * LR, L_F=LF, lam_L_R=lam * LR, tau=tau, sup_eta=sup)


# ================================================================================================ certificates
def joint_family(inst, x=None):
    """Gamma_{x*} = (Phi_{x*}, Phi'_{x*}) as an (N, 2k) array."""
    x = inst.spikes if x is None else x
    phi, d1, _ = inst.atoms(x, order=1)
    return np.concatenate([phi, d1], axis=1)


def hermite_certificate(inst, weight=None):
    """Minimum-norm vanishing-derivatives interpolant in the norm ||p||^2_{H_0^{-1}} with H_0 = M_weight.

    weight=None: least squares (pi = 1), returns c^0 of the least-squares precertificate eta^0 = Phi^* c^0;
    weight=pi*: the vector p_V* of Definition 3.1. Returns (p, coefficients, Gram matrix)."""
    G = joint_family(inst)
    wgt = np.ones(inst.N) if weight is None else weight
    M = G.T @ (wgt[:, None] * G) / inst.N
    rhs = np.concatenate([inst.signs, np.zeros(inst.k)])
    coef = np.linalg.solve(M, rhs)
    p = wgt * (G @ coef)
    return p, coef, M


def eta_of(inst, p, x):
    return inst.Phi_adj(p, x)


def margins(inst, c0, r0, xgrid=None):
    """Margins (eps0, eps2) of Definition 2.5 at radius r0 (Fisher-Rao units), on a fine grid of X.

    eps0 = 1 - max_{d(x, S) >= r0} |eta^0|,  eps2 = min_i min_{x in B_i, x != x_i*} (1 - |eta^0(x)|) / d(x, x_i*)^2."""
    if xgrid is None:
        xgrid = np.linspace(0.0, 1.0, 20001)
    eta = eta_of(inst, c0, xgrid)
    dS = np.min(np.stack([inst.fr_dist(xgrid, xi) for xi in inst.spikes]), axis=0)
    far = dS >= r0
    eps0 = 1.0 - float(np.max(np.abs(eta[far]))) if np.any(far) else np.nan
    eps2 = np.inf
    for xi in inst.spikes:
        d = inst.fr_dist(xgrid, xi)
        near = (d < r0) & (d > 1e-6)
        if np.any(near):
            eps2 = min(eps2, float(np.min((1.0 - np.abs(eta[near])) / d[near] ** 2)))
    feas = float(np.max(np.abs(eta)))
    interp_err = float(np.max(np.abs(eta_of(inst, c0, inst.spikes) - inst.signs)))
    sep = float(np.min(np.diff(inst.fr_coord(inst.spikes))))
    return dict(r0=r0, eps0=eps0, eps2=eps2, sup_eta=feas, interp_err=interp_err, balls_disjoint=bool(2 * r0 < sep))


def lhs_terms(inst, x, a, r0):
    """Far mass and near term sum_i int_{B_i} d(x, x_i*)^2 d|mu| (balls B_i of Definition 2.5, Fisher-Rao)."""
    far, near = 0.0, 0.0
    per_spike = []
    for xj, aj in zip(x, a):
        d = np.array([inst.fr_dist(xj, xi) for xi in inst.spikes])
        i = int(np.argmin(d))
        if d[i] >= r0:
            far += abs(aj)
            per_spike.append(dict(x=float(xj), a=float(aj), ball=None, d=float(d[i])))
        else:
            near += abs(aj) * d[i] ** 2
            per_spike.append(dict(x=float(xj), a=float(aj), ball=i, d=float(d[i])))
    return far, near, per_spike

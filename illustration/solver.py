"""Off-the-grid GBL solver with Fenchel-Young certification (used for Figure 2).

    min_mu  F_w(Phi mu) + lam ||mu||_TV,     F_w = F_0 + <w, .>     (the GBL of Section 2.1)

Solver: sliding Frank-Wolfe (Denoyelle, Duval, Peyre and Soubies, 2019), started from mu = 0; it uses
neither mu* nor the number of spikes nor their signs:
  1. eta = -Phi^* grad F_w(Phi mu) / lam on a fine grid of X, refined by Newton at its local maxima;
     stop if sup |eta| <= 1 + TOL_ADD;
  2. add a spike at argmax |eta| with amplitude 0;
  3. sliding step: L-BFGS-B on (a+, a-, x) with a+, a- >= 0 and x in X (the l1 term is handled by the
     split, so the step is a smooth bound-constrained problem);
  4. prune zero amplitudes, merge coincident spikes;
  5. Newton polish of the reduced KKT system of Section 3.2 on the current support with the current
     signs (quadratic convergence; residual ||E|| / lam ~ 1e-13).
Certification: the Fenchel-Young gap of Section 2.1 at (mu, tilde h), tilde h = tau grad F_w(Phi mu),
tau = min(1, lam / sup |Phi^* grad F_w(Phi mu)|) (the rescaled dual point, dual feasible by construction),
with the sup over X computed on the grid and refined by Newton at every local maximum. The gap bounds
J(mu) - inf J from above. `certify_rigorous` adds a grid test of sup |eta| <= 1 with Taylor bounds between
the nodes.

`GBL.newton` started from (a*, x*) computes the k-spike branch of Proposition 3.3 (Newton on the reduced
KKT map with the signs of mu*).
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

TOL_ADD = 1e-9        # the sliding Frank-Wolfe stops when sup |eta| <= 1 + TOL_ADD
PRUNE_ABS = 1e-12     # amplitudes below this are removed
MERGE_DIST = 1e-7


class GBL:
    def __init__(self, inst, lam, w=None, n_xgrid=2001, Mx=None):
        self.inst = inst
        self.lam = float(lam)
        self.w = np.zeros(inst.n_z) if w is None else np.asarray(w, dtype=float)
        self.m_w = inst.m_star - self.w
        self.xgrid = np.linspace(inst.x_lo, inst.x_hi, n_xgrid)
        # atoms on the X grid, shared across problems on the same instance
        self.Mx = inst.atoms(self.xgrid) if Mx is None else Mx
        self.N = inst.n_z
        self.link = inst.link

    # -- smooth part ------------------------------------------------------------
    def pred(self, a, x):
        if len(a) == 0:
            return np.zeros(self.N)
        return np.asarray(a) @ self.inst.atoms(x)

    def gradF(self, h):
        return self.link.A1(h) - self.m_w

    def F(self, h):
        return float(np.mean(self.link.A(h) - self.m_w * h))

    def J(self, a, x):
        return self.F(self.pred(a, x)) + self.lam * float(np.sum(np.abs(a)))

    # -- certificate -------------------------------------------------------------
    def eta_grid(self, g):
        return -(self.Mx @ g) / self.N / self.lam

    def eta_at(self, g, xs, order=0):
        return -self.inst.Phi_adj(g, xs, order) / self.lam

    def sup_eta(self, g, extra_pts=()):
        """sup_X |eta|: grid, then Newton on eta' = 0 at every local maximum of |eta|."""
        e = self.eta_grid(g)
        ae = np.abs(e)
        n = len(e)
        idx = np.where((ae[1:-1] >= ae[:-2]) & (ae[1:-1] >= ae[2:]))[0] + 1
        cand = [self.xgrid[0], self.xgrid[-1]] + list(extra_pts)
        h = self.xgrid[1] - self.xgrid[0]
        for i in idx:
            x = self.xgrid[i]
            lo, hi = self.xgrid[max(i - 1, 0)], self.xgrid[min(i + 1, n - 1)]
            for _ in range(20):
                d1 = self.eta_at(g, [x], 1)[0]
                d2 = self.eta_at(g, [x], 2)[0]
                if d2 == 0:
                    break
                xn = float(np.clip(x - d1 / d2, lo, hi))
                if abs(xn - x) < 1e-14 * max(1.0, h):
                    x = xn
                    break
                x = xn
            cand.append(x)
        cand = np.array(cand)
        vals = self.eta_at(g, cand)
        j = int(np.argmax(np.abs(vals)))
        return float(abs(vals[j])), float(cand[j]), float(vals[j]), cand, vals

    # -- Fenchel-Young gap (Section 2.1) ----------------------------------------------
    def gap(self, a, x):
        a = np.asarray(a, dtype=float)
        x = np.asarray(x, dtype=float)
        h = self.pred(a, x)
        g = self.gradF(h)
        sup, xsup, _, cand, vals = self.sup_eta(g, extra_pts=list(x))
        tau = min(1.0, 1.0 / sup) if sup > 0 else 1.0
        u = tau * self.link.A1(h) + (1.0 - tau) * self.m_w
        L_F = float(np.mean(self.link.bregman_conj(u, self.link.A1(h))))
        eta_x = self.eta_at(g, x) if len(x) else np.zeros(0)
        TV = float(np.sum(np.abs(a)))
        L_R = TV - tau * float(np.sum(a * eta_x))
        Jv = self.F(h) + self.lam * TV
        return dict(gap=L_F + self.lam * L_R, L_F=L_F, L_R=L_R, tau=tau,
                    sup_eta=sup, x_sup=xsup, J=Jv)

    # -- reduced KKT map (Section 3.2) and its Jacobian -------------------------------
    def kkt(self, a, x, s):
        inst = self.inst
        P0, P1 = inst.atoms(x), inst.datoms(x)
        h = a @ P0
        g = self.gradF(h)
        E = np.concatenate([P0 @ g / self.N + self.lam * s, P1 @ g / self.N])
        return E, (P0, P1, h, g)

    def kkt_jac(self, a, x, cache, free_x):
        inst = self.inst
        P0, P1, h, g = cache
        P2 = inst.d2atoms(x)
        k = len(a)
        W = self.link.A2(h)
        A00 = (P0 * W) @ P0.T / self.N
        A01 = (P0 * W) @ P1.T / self.N
        A11 = (P1 * W) @ P1.T / self.N
        c01 = P1 @ g / self.N
        c11 = P2 @ g / self.N
        Jm = np.zeros((2 * k, 2 * k))
        Jm[:k, :k] = A00
        Jm[:k, k:] = A01 * a[None, :] + np.diag(c01)
        Jm[k:, :k] = A01.T
        Jm[k:, k:] = A11 * a[None, :] + np.diag(c11)
        # spikes pinned at the boundary: no position unknown, no position equation
        keep = np.concatenate([np.ones(k, bool), free_x])
        return Jm[np.ix_(keep, keep)], keep

    def newton(self, a, x, s=None, max_it=60, tol=1e-13):
        """Newton on the reduced KKT map with fixed signs s (default: the signs of a)."""
        a = np.array(a, dtype=float)
        x = np.array(x, dtype=float)
        s = np.sign(a) if s is None else np.asarray(s, dtype=float)
        k = len(a)
        if k == 0:
            return a, x, dict(res=0.0, it=0, ok=True)
        free_x = (x > self.inst.x_lo + 1e-9) & (x < self.inst.x_hi - 1e-9)
        E, cache = self.kkt(a, x, s)
        keep = np.concatenate([np.ones(k, bool), free_x])
        res = np.linalg.norm(E[keep]) / self.lam
        it = 0
        for it in range(max_it):
            if res < tol:
                break
            Jm, keep = self.kkt_jac(a, x, cache, free_x)
            try:
                step = np.linalg.solve(Jm, -E[keep])
            except np.linalg.LinAlgError:
                break
            full = np.zeros(2 * k)
            full[keep] = step
            t = 1.0
            accepted = False
            for _ in range(30):
                a_n = a + t * full[:k]
                x_n = np.clip(x + t * full[k:], self.inst.x_lo, self.inst.x_hi)
                E_n, cache_n = self.kkt(a_n, x_n, s)
                res_n = np.linalg.norm(E_n[keep]) / self.lam
                if res_n < res and np.all(np.sign(a_n) == s):
                    accepted = True
                    break
                t *= 0.5
            if not accepted:
                break
            a, x, E, cache, res = a_n, x_n, E_n, cache_n, res_n
        return a, x, dict(res=float(res), it=it, ok=bool(res < 1e-9))

    # -- sliding step (L-BFGS-B on the split variables) ------------------------------
    def _slide(self, a, x, move_x=True):
        k = len(a)
        inst = self.inst
        ap0, am0 = np.maximum(a, 0), np.maximum(-a, 0)

        def fg(v):
            ap, am = v[:k], v[k:2 * k]
            xx = v[2 * k:] if move_x else x
            P0 = inst.atoms(xx)
            aa = ap - am
            h = aa @ P0
            g = self.gradF(h)
            f = float(np.mean(self.link.A(h) - self.m_w * h)) + self.lam * float(np.sum(ap + am))
            ga = P0 @ g / self.N
            grad = [ga + self.lam, -ga + self.lam]
            if move_x:
                P1 = inst.datoms(xx)
                grad.append(aa * (P1 @ g) / self.N)
            return f, np.concatenate(grad)

        v0 = np.concatenate([ap0, am0] + ([x] if move_x else []))
        bnds = [(0, None)] * (2 * k) + ([(self.inst.x_lo, self.inst.x_hi)] * k if move_x else [])
        r = minimize(fg, v0, jac=True, method="L-BFGS-B", bounds=bnds,
                     options=dict(maxiter=3000, ftol=1e-16, gtol=1e-14, maxcor=30))
        v = r.x
        a_n = v[:k] - v[k:2 * k]
        x_n = v[2 * k:] if move_x else x.copy()
        return a_n, x_n

    @staticmethod
    def _clean(a, x, rel=0.0, merge=MERGE_DIST):
        if len(a) == 0:
            return a, x
        keep = np.abs(a) > max(PRUNE_ABS, rel * np.max(np.abs(a)))
        a, x = a[keep], x[keep]
        o = np.argsort(x)
        a, x = a[o], x[o]
        out_a, out_x = [], []
        for a_i, xi in zip(a, x):
            if out_x and abs(xi - out_x[-1]) < merge and np.sign(a_i) == np.sign(out_a[-1]):
                # amplitude-weighted merge
                tot = out_a[-1] + a_i
                out_x[-1] = (out_a[-1] * out_x[-1] + a_i * xi) / tot
                out_a[-1] = tot
            else:
                out_a.append(a_i)
                out_x.append(xi)
        return np.array(out_a), np.array(out_x)

    def solve_sfw(self, max_iter=25, a0=None, x0=None):
        t0 = time.time()
        a = np.zeros(0) if a0 is None else np.array(a0, float)
        x = np.zeros(0) if x0 is None else np.array(x0, float)
        hist = []
        for it in range(max_iter):
            g = self.gradF(self.pred(a, x))
            sup, xs, val, _, _ = self.sup_eta(g, extra_pts=list(x))
            hist.append(dict(it=it, n=len(a), sup_eta=sup))
            if sup <= 1 + TOL_ADD:
                break
            # a maximum sitting on the current support is not a new spike: polish only
            if not (len(x) and np.min(np.abs(x - xs)) < MERGE_DIST):
                a = np.append(a, 0.0)
                x = np.append(x, xs)
            a, x = self._slide(a, x, move_x=False)   # amplitudes, fixed positions
            a, x = self._slide(a, x, move_x=True)    # sliding
            a, x = self._clean(a, x, rel=1e-7, merge=1e-5)
            if len(a):
                a_n, x_n, info = self.newton(a, x)
                if info["ok"]:
                    a, x = self._clean(a_n, x_n)
        cert = self.gap(a, x)
        cert.update(n_spikes=int(len(a)), sfw_iters=len(hist), time_s=time.time() - t0)
        E, _ = self.kkt(a, x, np.sign(a)) if len(a) else (np.zeros(0), None)
        cert["kkt_res"] = float(np.linalg.norm(E) / self.lam) if len(a) else 0.0
        return a, x, cert


_DNORM_CACHE = {}


def _deriv_norm_sup(inst, order, h):
    """sup_x ||d^order/dx^order phi_x||_H over a grid of X of step h/4 (times 1.001)."""
    key = (id(inst), order, h)
    if key not in _DNORM_CACHE:
        xs = np.arange(inst.x_lo, inst.x_hi + h / 8, h / 4)
        m = 0.0
        for i0 in range(0, len(xs), 1500):
            M = inst._normalized(xs[i0:i0 + 1500], order)
            m = max(m, float(np.max(np.sqrt(np.mean(M ** 2, axis=1)))))
        _DNORM_CACHE[key] = 1.001 * m
    return _DNORM_CACHE[key]


def certify_rigorous(P, a, x, h=1e-4, r_ball=0.01):
    """Grid test of sup_X |eta| <= 1, eta = -Phi^* grad F_w(Phi mu) / lam.

    Off the balls B(x_i, r_i): |eta| <= max over grid nodes + M2 h^2 / 8, with
    M2 = ||p||_H sup_x ||phi_x''||_H >= sup |eta''| (Cauchy-Schwarz), p = -grad F / lam.
    In each ball: s_i eta'' <= max over nodes + M3 h / 2 < 0 (strict concavity), so
    s_i eta <= s_i eta(x_i) + |eta'(x_i)| r_i (KKT residual), and s_i eta >= -1 at
    the nodes - M2 h^2 / 8. Radii r_i = min(r_ball, 0.45 * distance to the next spike).
    Returns a dict with ok, the bounds and the tolerances."""
    inst = P.inst
    a = np.asarray(a, float)
    x = np.asarray(x, float)
    g = P.gradF(P.pred(a, x))
    p = -g / P.lam
    normp = inst.norm(p)
    M2 = normp * _deriv_norm_sup(inst, 2, h)
    M3 = normp * _deriv_norm_sup(inst, 3, h)
    xs = np.arange(inst.x_lo, inst.x_hi + h / 2, h)
    eta = inst.Phi_adj(p, xs, 0)
    eta2 = inst.Phi_adj(p, xs, 2)
    o = np.argsort(x)
    x, a = x[o], a[o]
    gaps = np.diff(x)
    radii = np.full(len(x), r_ball)
    for i in range(len(x)):
        nb = []
        if i > 0:
            nb.append(gaps[i - 1])
        if i < len(x) - 1:
            nb.append(gaps[i])
        if nb:
            radii[i] = min(r_ball, 0.45 * min(nb))
    # shrink each radius until the curvature bound is negative on the ball
    for i, (xi, a_i) in enumerate(zip(x, a)):
        si = np.sign(a_i)
        while radii[i] > 5 * h:
            m = np.abs(xs - xi) <= radii[i] + h
            if float(np.max(si * eta2[m])) + M3 * h / 2 < 0:
                break
            radii[i] *= 0.8
    in_ball = np.zeros(len(xs), bool)
    curv_bound, low_bound, top_bound = -np.inf, np.inf, -np.inf
    eta_x = inst.Phi_adj(p, x, 0)
    deta_x = inst.Phi_adj(p, x, 1)
    for xi, a_i, ri, ex, dex in zip(x, a, radii, eta_x, deta_x):
        si = np.sign(a_i)
        m = np.abs(xs - xi) <= ri + h          # nodes of the cells meeting the ball
        in_ball |= np.abs(xs - xi) < ri - h     # cells entirely inside the ball
        curv_bound = max(curv_bound, float(np.max(si * eta2[m])) + M3 * h / 2)
        low_bound = min(low_bound, float(np.min(si * eta[m])) - M2 * h * h / 8)
        top_bound = max(top_bound, float(si * ex + abs(dex) * ri))
    off = ~in_ball
    off_bound = float(np.max(np.abs(eta[off]))) + M2 * h * h / 8 if off.any() else 0.0
    # in the balls |eta| <= top_bound = 1 + O(KKT residual): tolerance 1e-9
    ok = (off_bound <= 1.0) and (curv_bound < 0) and (low_bound >= -1.0) and (top_bound <= 1 + 1e-9)
    return dict(ok=bool(ok), off_bound=off_bound, curv_bound=curv_bound, low_bound=low_bound,
                top_bound=top_bound, h=h, M2=M2, M3=M3, M2h2_8=M2 * h * h / 8, M3h_2=M3 * h / 2,
                radii=radii.tolist())


def recovery_error(inst, a, x):
    """The error sum_i |a_i - a_i*| + sum_i |x_i - x_i*| of Theorem 3.4, when the solution has exactly
    k spikes with the signs of mu*; None otherwise."""
    if len(a) != inst.k:
        return None
    o = np.argsort(x)
    a, x = a[o], x[o]
    if not np.all(np.sign(a) == inst.s_star):
        return None
    return float(np.sum(np.abs(a - inst.a_star)) + np.sum(np.abs(x - inst.x_star)))

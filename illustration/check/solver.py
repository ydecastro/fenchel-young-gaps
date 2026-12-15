"""The independent check: GBL solver, certification of a solution, and the two sides of the bound of Theorem 2.9.

min_mu F_w(Phi mu) + lam ||mu||_TV over measures on X (the GBL of Section 2.1), F_w(h) = mean[A(h) - (m* - w) h].

Stage 1 (global, convex): the same problem restricted to measures on a grid of X (step 1e-3), an
  l1-regularized GLM in finite dimension, solved by an exchange (active-set) method: add the grid points
  where |eta| > 1, solve the restricted problem by proximal Newton, the quadratic models by feature-sign
  search (exact, finite). No use of mu*.
Stage 2 (continuous): grid clusters -> spikes; Newton on grad J in (a, x), signs fixed (Levenberg-Marquardt
  damping, backtracking on J); hypotheses "one spike" / "two spikes" per cluster, greedy: a cluster is split
  only if the certificate of the current candidate exceeds 1 next to it.
Certification (`certify`): eta = -Phi^* grad F_w(Phi mu) / lam. On every cell of a non-uniform grid of X:
  (A) |eta| <= max_nodes |eta| + M2 l^2 / 8;
  (B) concavity balls around each spike: s eta'' <= max_nodes s eta'' + M3 l / 2 < 0, hence
      s eta <= s eta(x_i) + |eta'(x_i)| r;
  (C) between two adjacent spikes of the same sign: if s eta'''' <= max_nodes s eta'''' + M5 l / 2 < 0 on
      the whole segment, then s eta - 1 <= (cubic Hermite interpolant of the end data) <= KKT residual
      terms, since f - P3 = f''''(xi) / 24 (x - x_i)^2 (x - x_j)^2;
  Mj = ||p||_H sup_x ||phi_x^(j)||_H. The bound S on sup |eta| is the largest cell bound. Fenchel-Young gap
  of Section 2.1 at h~ = tau grad F_w(Phi mu), tau = min(1, 1 / S) (so h~ is dual feasible).
"""
from __future__ import annotations

import time

import numpy as np

from check.core import A, A1, A2, bregman_A


# ============================================================================ stage 1: grid
def fss(Q, c, lam, b0, max_it=2000, tol=1e-9):
    """Feature-sign search (Lee et al. 2007): argmin_b 1/2 b'Qb + c'b + lam ||b||_1 (Q psd, small)."""
    b = b0.copy()
    th = np.sign(b)

    def obj(v):
        return 0.5 * v @ Q @ v + c @ v + lam * np.sum(np.abs(v))

    def activate(b, th):
        grad = Q @ b + c
        viol = np.where((b == 0) & (np.abs(grad) > lam * (1 + 1e-12)))[0]
        if len(viol) == 0:
            return False
        j = viol[np.argmax(np.abs(grad[viol]))]
        th[j] = -np.sign(grad[j])
        return True
    for _ in range(max_it):
        grad = Q @ b + c
        nz = b != 0
        if np.all(np.abs(grad[nz] + lam * th[nz]) <= tol * lam):
            if not activate(b, th):
                return b
        act = np.where((b != 0) | (th != 0))[0]
        QA = Q[np.ix_(act, act)]
        rhs = -(c[act] + lam * th[act])
        try:
            bn = np.linalg.solve(QA, rhs)
        except np.linalg.LinAlgError:
            bn = np.linalg.lstsq(QA, rhs, rcond=None)[0]
        bA = b[act]
        ts = [1.0]
        for ii in range(len(act)):
            if bA[ii] != 0 and np.sign(bn[ii]) != np.sign(bA[ii]):
                ts.append(bA[ii] / (bA[ii] - bn[ii]))
        bestv, bt_best = np.inf, None
        for t in ts:
            bt = bA + t * (bn - bA)
            full = b.copy()
            full[act] = bt
            if t < 1.0:
                ii = [k for k in range(len(act)) if bA[k] != 0 and abs(bA[k] / (bA[k] - bn[k]) - t) < 1e-15]
                full[act[ii]] = 0.0
            v = obj(full)
            if v < bestv:
                bestv, bt_best = v, full
        if bestv >= obj(b) - 1e-17 * max(1.0, abs(obj(b))):
            # no progress at rounding level: activate a violator if any, else stop
            th = np.sign(b)
            if not activate(b, th):
                return b
            continue
        b = bt_best
        th = np.sign(b)
    return b


def restricted_solve(MA, a0, lam, mw, link, N, tol=1e-12, max_it=200):
    """Proximal Newton for min_a mean[A(a M) - mw (a M)] + lam ||a||_1 on the rows MA (active atoms)."""
    a = a0.copy()

    def obj(v):
        h = v @ MA
        return float(np.mean(A(h, link) - mw * h)) + lam * float(np.sum(np.abs(v)))
    f = obj(a)
    for _ in range(max_it):
        h = a @ MA
        r = A1(h, link) - mw
        W = A2(h, link)
        g = MA @ r / N
        res = np.where(a != 0, g + lam * np.sign(a), np.maximum(np.abs(g) - lam, 0.0))
        if np.max(np.abs(res)) <= tol * lam:
            break
        Q = (MA * W[None, :]) @ MA.T / N
        b = fss(Q, g - Q @ a, lam, a)
        d = b - a
        dec = g @ d + lam * (np.sum(np.abs(b)) - np.sum(np.abs(a)))
        t = 1.0
        while True:
            an = a + t * d
            fn = obj(an)
            if fn <= f + 0.25 * t * dec or t < 1e-10:
                break
            t *= 0.5
        a, f = an, fn
    return a


def grid_solve(inst, lam, w, G=1001, max_outer=60, M=None):
    xg = np.linspace(inst.xlo, inst.xhi, G)
    if M is None:
        M = inst.atoms(xg, 0)[0]                  # (G, N)
    mw = inst.m - w
    a = np.zeros(G)
    act = np.zeros(G, bool)
    eta = None
    for outer in range(max_outer):
        h = a[act] @ M[act] if act.any() else np.zeros(inst.N)
        r = A1(h, inst.link) - mw
        eta = -(M @ r) / inst.N / lam
        ae = np.abs(eta)
        v = (~act) & (ae > 1 + 1e-12)
        if not v.any():
            break
        lm = np.zeros(G, bool)
        lm[1:-1] = (ae[1:-1] >= ae[:-2]) & (ae[1:-1] >= ae[2:])
        lm[0], lm[-1] = ae[0] >= ae[1], ae[-1] >= ae[-2]
        cand = np.where(v & lm)[0]
        if len(cand) == 0:
            cand = np.where(v)[0]
        cand = cand[np.argsort(-ae[cand])][:6]
        act[cand] = True
        idx = np.where(act)[0]
        a[idx] = restricted_solve(M[idx], a[idx], lam, mw, inst.link, inst.N)
        act &= a != 0
        a[~act] = 0.0
    return xg, a, eta, outer, M


def clusters(xg, a):
    idx = np.where(a != 0)[0]
    out = []
    for j in idx:
        if out and j == out[-1][-1] + 1 and np.sign(a[j]) == np.sign(a[out[-1][-1]]):
            out[-1].append(j)
        else:
            out.append([j])
    res = []
    for c in out:
        m = a[c]
        res.append(dict(x=float(np.sum(xg[c] * np.abs(m)) / np.sum(np.abs(m))), mass=float(np.sum(m)),
                        lo=float(xg[c[0]]), hi=float(xg[c[-1]]), n=len(c), sign=float(np.sign(m[0]))))
    return res


# ============================================================================ stage 2: Newton
def kkt_parts(inst, lam, w, a, x, J=2):
    P = inst.atoms(x, J)
    h = a @ P[0]
    r = inst.gradF(h, w)
    return P, h, r


def newton_J(inst, lam, w, a, x, max_it=60, tol=1e-13):
    """Newton (LM-damped) on the gradient of J(a, x) = F_w(sum a_i phi_{x_i}) + lam sum s_i a_i, signs fixed."""
    a, x = np.array(a, float), np.array(x, float)
    sg = np.sign(a)
    N = inst.N
    mu = 0.0
    info = dict(it=0, converged=False)

    def Jv(aa, xx):
        return inst.F(inst.Phi(aa, xx), w) + lam * float(sg @ aa)
    f = Jv(a, x)
    for it in range(max_it):
        P, h, r = kkt_parts(inst, lam, w, a, x, 2)
        phi, d1, d2 = P
        W = A2(h, inst.link)
        ga = phi @ r / N + lam * sg
        e1 = d1 @ r / N
        gx = a * e1
        g = np.concatenate([ga, gx])
        # scale-free KKT residual: |1 - s eta(x_i)| and |eta'(x_i)| / sqrt(200)
        res = max(np.max(np.abs(ga)) / lam, np.max(np.abs(e1)) / lam / 14.142)
        info.update(it=it, res=float(res))
        if res < tol:
            info["converged"] = True
            break
        Haa = (phi * W) @ phi.T / N
        Hax = ((phi * W) @ d1.T / N) * a[None, :] + np.diag(e1)
        Hxx = np.outer(a, a) * ((d1 * W) @ d1.T / N) + np.diag(a * (d2 @ r / N))
        H = np.block([[Haa, Hax], [Hax.T, Hxx]])
        D = np.sqrt(np.maximum(np.abs(np.diag(H)), 1e-300))
        Hs = H / D[:, None] / D[None, :]
        gs = g / D
        ok = False
        gnorm = float(np.linalg.norm(g / D))
        for _ in range(40):
            try:
                st = -np.linalg.solve(Hs + mu * np.eye(len(g)), gs) / D
            except np.linalg.LinAlgError:
                mu = max(10 * mu, 1e-12)
                continue
            t = 1.0
            for _ in range(30):
                an, xn = a + t * st[:len(a)], np.clip(x + t * st[len(a):], inst.xlo, inst.xhi)
                if np.all(np.sign(an) == sg):
                    fn = Jv(an, xn)
                    if fn <= f + 1e-4 * t * float(g @ st):
                        ok = True
                        break
                    if fn <= f + 1e-14 * max(1.0, abs(f)):
                        # rounding regime: accept if the scaled gradient decreases
                        Pn, hn, rn = kkt_parts(inst, lam, w, an, xn, 1)
                        gn = np.concatenate([Pn[0] @ rn / N + lam * sg, an * (Pn[1] @ rn / N)])
                        if np.linalg.norm(gn / D) < gnorm:
                            ok = True
                            break
                t *= 0.5
            if ok:
                break
            mu = max(10 * mu, 1e-10)
        if not ok:
            info["stalled"] = True
            break
        a, x, f = an, xn, fn
        mu = mu / 10 if mu > 1e-14 else 0.0
    if not info["converged"]:
        a, x, info2 = newton_root(inst, lam, w, a, x)
        info.update(root_phase=info2, res=info2["res"], converged=info2["converged"])
    o = np.argsort(x)
    return a[o], x[o], info


def grad_hess(inst, lam, w, a, x):
    N = inst.N
    sg = np.sign(a)
    P, h, r = kkt_parts(inst, lam, w, a, x, 2)
    phi, d1, d2 = P
    W = A2(h, inst.link)
    e1 = d1 @ r / N
    g = np.concatenate([phi @ r / N + lam * sg, a * e1])
    Haa = (phi * W) @ phi.T / N
    Hax = ((phi * W) @ d1.T / N) * a[None, :] + np.diag(e1)
    Hxx = np.outer(a, a) * ((d1 * W) @ d1.T / N) + np.diag(a * (d2 @ r / N))
    H = np.block([[Haa, Hax], [Hax.T, Hxx]])
    res = max(np.max(np.abs(g[:len(a)])) / lam, np.max(np.abs(e1)) / lam / 14.142)
    return g, H, res


def newton_root(inst, lam, w, a, x, max_it=100, tol=1e-13):
    """Damped Newton on grad J = 0 with the merit ||D^{-1} grad J|| (root finding, no descent requirement)."""
    sg = np.sign(a)
    k = len(a)
    g, H, res = grad_hess(inst, lam, w, a, x)
    info = dict(converged=False, res=float(res))
    for it in range(max_it):
        if res < tol:
            info["converged"] = True
            break
        D = np.sqrt(np.maximum(np.abs(np.diag(H)), 1e-300))
        try:
            st = -np.linalg.solve(H / D[:, None] / D[None, :], g / D) / D
        except np.linalg.LinAlgError:
            break
        m0 = np.linalg.norm(g / D)
        t, ok = 1.0, False
        for _ in range(40):
            an, xn = a + t * st[:k], np.clip(x + t * st[k:], inst.xlo, inst.xhi)
            if np.all(np.sign(an) == sg):
                gn, Hn, rn = grad_hess(inst, lam, w, an, xn)
                if np.linalg.norm(gn / D) < (1 - 1e-4 * t) * m0 or rn < tol:
                    ok = True
                    break
            t *= 0.5
        if not ok:
            break
        a, x, g, H, res = an, xn, gn, Hn, rn
        info.update(it=it, res=float(res))
    info["converged"] = bool(res < tol)
    return a, x, info


# ============================================================================ certification
def certify(inst, lam, w, a, x, h=1e-4, h_near=5e-6, r_near=0.006, h_fine=1e-6, r_fine=0.0025, tol_res=1e-9):
    """Certify mu = sum a_i delta_{x_i}: bound S on sup |eta| over X (rules (A), (B), (C) above) and gap."""
    a, x = np.asarray(a, float), np.asarray(x, float)
    o = np.argsort(x)
    a, x = a[o], x[o]
    sg = np.sign(a)
    hpred = inst.Phi(a, x)
    gF = inst.gradF(hpred, w)
    p = -gF / lam
    nP = inst.nH(p)
    M2, M3, M5 = (nP * inst.deriv_norm_sup(j) for j in (2, 3, 5))
    parts = [np.arange(inst.xlo, inst.xhi + h / 2, h), x]
    for xi in x:
        parts.append(np.arange(max(inst.xlo, xi - r_near), min(inst.xhi, xi + r_near), h_near))
        parts.append(np.arange(max(inst.xlo, xi - r_fine), min(inst.xhi, xi + r_fine), h_fine))
    nodes = np.unique(np.concatenate(parts))
    nodes = nodes[(nodes >= inst.xlo) & (nodes <= inst.xhi)]
    v = inst.adj(p, nodes, (0, 1, 2, 4))
    eta, eta1, eta2, eta4 = v[0], v[1], v[2], v[4]
    ell = np.diff(nodes)
    ncell = len(ell)
    bound = np.maximum(np.abs(eta[:-1]), np.abs(eta[1:])) + M2 * ell ** 2 / 8     # (A)
    how = np.zeros(ncell, int)
    spike_node = np.searchsorted(nodes, x)
    ex = eta[spike_node]
    d1x = eta1[spike_node]
    balls = []
    for i, (xi, si, k) in enumerate(zip(x, sg, spike_node)):
        cmax = np.maximum(si * eta2[:-1], si * eta2[1:]) + M3 * ell / 2           # (B) per cell
        lo_lim = spike_node[i - 1] if i > 0 else 0
        hi_lim = spike_node[i + 1] if i < len(x) - 1 else len(nodes) - 1
        jl = k
        while jl > lo_lim and cmax[jl - 1] < 0 and nodes[k] - nodes[jl - 1] <= 0.06:
            jl -= 1
        jr = k
        while jr < hi_lim and cmax[jr] < 0 and nodes[jr + 1] - nodes[k] <= 0.06:
            jr += 1
        rad = max(nodes[k] - nodes[jl], nodes[jr] - nodes[k])
        top = si * ex[i] + abs(d1x[i]) * rad
        cells = np.arange(jl, jr)
        bound[cells] = np.minimum(bound[cells], top)
        how[cells] = 1
        balls.append(dict(x=float(xi), left=float(nodes[k] - nodes[jl]), right=float(nodes[jr] - nodes[k]),
                          curv_bound_at_spike=float(si * eta2[k]), top=float(top)))
    pairs = []
    for i in range(len(x) - 1):
        if sg[i] != sg[i + 1]:
            continue
        k0, k1 = spike_node[i], spike_node[i + 1]
        si = sg[i]
        if k1 <= k0:
            continue
        c4 = np.max(np.maximum(si * eta4[k0:k1], si * eta4[k0 + 1:k1 + 1]) + M5 * ell[k0:k1] / 2)
        L = x[i + 1] - x[i]
        e_end = max(abs(si * ex[i] - 1), abs(si * ex[i + 1] - 1))
        herm_top = 1 + e_end + 4.0 / 27.0 * L * (abs(d1x[i]) + abs(d1x[i + 1]))
        mid = 0.5 * (x[i] + x[i + 1])
        eta_mid = float(inst.adj(p, [mid], (0,))[0][0])
        kappa = -c4
        info = dict(x0=float(x[i]), x1=float(x[i + 1]), sep=float(L), sep_FR=float(L * np.sqrt(200.0)),
                    max_s_eta4_bound=float(c4), dip_mid=float(1 - si * eta_mid),
                    dip_lower_bound_hermite=float(kappa * (L / 2) ** 4 / 24 - e_end) if c4 < 0 else None,
                    hermite_ok=bool(c4 < 0))
        if c4 < 0:
            cells = np.arange(k0, k1)
            bound[cells] = np.minimum(bound[cells], herm_top)
            how[cells] = 2
        # direct minimum of the dip on the segment
        seg = np.linspace(x[i], x[i + 1], 201)[1:-1]
        info["min_dip_on_segment"] = float(np.min(1 - si * inst.adj(p, seg, (0,))[0]))
        pairs.append(info)
    S = float(np.max(bound))
    # far bound: cells outside the balls and the Hermite segments
    far = how == 0
    S_far = float(np.max(bound[far])) if far.any() else 0.0
    # gap at the rescaled dual point, tau = min(1, 1 / S)
    tau = min(1.0, 1.0 / S)
    mw = inst.m - w
    u = tau * A1(hpred, inst.link) + (1 - tau) * mw
    LF = float(np.mean(bregman_A(u, hpred, inst.link)))
    TV = float(np.sum(np.abs(a)))
    LR = TV - tau * float(a @ ex)
    gap = LF + lam * LR
    ok = bool(S <= 1 + tol_res and S_far < 1)
    return dict(ok=ok, S=S, S_far=S_far, gap=gap, L_F=LF, lam_L_R=lam * LR, tau=tau,
                kkt_res=float(max(np.max(np.abs(sg * ex - 1)), np.max(np.abs(d1x)) / 14.142)),
                M2=M2, M3=M3, M5=M5, h=h, h_near=h_near, n_nodes=int(len(nodes)), balls=balls, pairs=pairs,
                J=inst.J(a, x, lam, w), worst_x=float(nodes[np.argmax(np.r_[bound, 0])]) if S > 1 else None,
                a=a.tolist(), x=x.tolist())


def exceed_points(inst, lam, w, a, x, n=4001):
    """Local maxima of |eta| with |eta| > 1 on a grid (for the greedy hypothesis step)."""
    xs = np.linspace(inst.xlo, inst.xhi, n)
    p = -inst.gradF(inst.Phi(a, x), w) / lam
    e = inst.adj(p, xs, (0,))[0]
    ae = np.abs(e)
    lm = np.zeros(n, bool)
    lm[1:-1] = (ae[1:-1] >= ae[:-2]) & (ae[1:-1] >= ae[2:])
    lm[0], lm[-1] = ae[0] >= ae[1], ae[-1] >= ae[-2]
    j = np.where(lm & (ae > 1 + 1e-10))[0]
    return xs[j], e[j]


# ============================================================================ driver
def merge_close(a, x, tol=1e-6, rel0=1e-12):
    """Merge same-sign spikes closer than tol (mass-weighted), drop amplitudes below rel0 * max|a|."""
    o = np.argsort(x)
    a, x = np.asarray(a, float)[o], np.asarray(x, float)[o]
    keep = np.abs(a) > rel0 * np.max(np.abs(a))
    a, x = a[keep], x[keep]
    oa, ox = [], []
    for a_i, xi in zip(a, x):
        if ox and abs(xi - ox[-1]) < tol and np.sign(a_i) == np.sign(oa[-1]):
            ox[-1] = (abs(oa[-1]) * ox[-1] + abs(a_i) * xi) / (abs(oa[-1]) + abs(a_i))
            oa[-1] += a_i
        else:
            oa.append(a_i)
            ox.append(xi)
    return np.array(oa), np.array(ox)


def _try(inst, lam, w, a, x):
    a, x, info = newton_J(inst, lam, w, np.asarray(a, float), np.asarray(x, float))
    for _ in range(3):
        a2, x2 = merge_close(a, x)
        if len(a2) == len(a):
            break
        a, x, info = newton_J(inst, lam, w, a2, x2)
        info["merged"] = True
    return a, x, info


def solve(inst, lam, w=None, G=1001, M=None, verbose=False, max_attempts=8, init=None):
    """Grid solve (global, convex) -> hypotheses from the grid clusters (a cluster of >= 3 grid points is read
    as a pair, else as one spike) -> Newton -> certification. If the certificate exceeds 1, the spike nearest to
    the exceedance is split (several symmetric and asymmetric starts, the converged one of least J is kept), or a
    new spike is inserted when no spike of that sign lies within 0.03."""
    t0 = time.time()
    w = np.zeros(inst.N) if w is None else w
    if init is None:
        xg, ag, eta_g, n_outer, M = grid_solve(inst, lam, w, G=G, M=M)
        cl = clusters(xg, ag)
        a, x = [], []
        for c in cl:
            if c["n"] >= 3:
                a += [c["mass"] / 2, c["mass"] / 2]
                x += [c["lo"], c["hi"]]
            else:
                a.append(c["mass"])
                x.append(c["x"])
        a, x = np.array(a), np.array(x)
    else:
        cl, n_outer = None, 0
        a, x = np.array(init[0], float), np.array(init[1], float)
    tries = []
    res = None
    a, x, info = _try(inst, lam, w, a, x)
    for attempt in range(max_attempts):
        cert = certify(inst, lam, w, a, x)
        tries.append(dict(n=len(a), x=x.tolist(), a=a.tolist(), J=cert["J"], S=cert["S"], ok=cert["ok"],
                          gap=cert["gap"], newton=info))
        if verbose:
            print(f"   try {attempt}: n={len(a)} S={cert['S']:.12f} ok={cert['ok']} gap={cert['gap']:.1e} "
                  f"J={cert['J']:.15f} res={info.get('res', 0):.1e} x={np.round(x, 5).tolist()}", flush=True)
        res = (a, x, cert, info)
        if cert["ok"]:
            break
        xe, ee = exceed_points(inst, lam, w, a, x)
        if len(xe) == 0 and cert["S"] < 1 + 1e-6:
            # no exceedance visible: refine the certification grid near the spikes before any split
            cert = certify(inst, lam, w, a, x, h_near=2e-6, r_near=0.006, h_fine=2.5e-7, r_fine=0.0015)
            tries[-1].update(S_refined=cert["S"], ok_refined=cert["ok"])
            res = (a, x, cert, info)
            if verbose:
                print(f"   refined certification: S={cert['S']:.12f} ok={cert['ok']}", flush=True)
            if cert["ok"]:
                break
        if len(xe) == 0:
            xe = np.array([cert["worst_x"]])
            ee = np.sign(inst.adj(-inst.gradF(inst.Phi(a, x), w) / lam, xe, (0,))[0])
        # the largest exceedance decides the move
        jmax = int(np.argmax([abs(v) for v in ee]))
        xv, ev = float(xe[jmax]), float(np.sign(ee[jmax]))
        same = [j for j in range(len(x)) if np.sign(a[j]) == ev]
        j = min(same, key=lambda jj: abs(x[jj] - xv)) if same else None
        cands = []
        if j is not None and abs(x[j] - xv) < 0.03:
            starts = [(x[j], xv)] if abs(xv - x[j]) > 1e-4 else []
            starts += [(x[j] - d, x[j] + d) for d in (3e-4, 1e-3, 3e-3)]
            for (x1, x2) in starts:
                a2 = np.r_[np.delete(a, j), a[j] / 2, a[j] / 2]
                x2_ = np.r_[np.delete(x, j), x1, x2]
                an, xn, inf = _try(inst, lam, w, a2, x2_)
                if inf["converged"] and len(an) == len(a2):
                    cands.append((inst.J(an, xn, lam, w), an, xn, inf))
            if verbose:
                print("      split candidates:", [(len(c_[1]), f"{c_[0]:.15f}", np.round(c_[2], 5).tolist()) for c_ in cands])
        if not cands:
            an, xn, inf = _try(inst, lam, w, np.r_[a, ev * 1e-6], np.r_[x, xv])
            cands.append((inst.J(an, xn, lam, w), an, xn, inf))
        cands.sort(key=lambda t: t[0])
        _, a, x, info = cands[0]
        if verbose:
            print("      chosen:", np.round(x, 5).tolist())
    a, x, cert, info = res
    return dict(a=a, x=x, cert=cert, newton=info, grid_clusters=cl, grid_outer=n_outer, tries=tries,
                time_s=time.time() - t0, M=M)


# ============================================================================ the bound of Theorem 2.9
def ls_certificate(inst):
    """eta^0 = Phi^* c^0, c^0 the least-squares vanishing-derivatives interpolant (weight 1)."""
    return inst.p_ls()


def margins_eta0(inst, c0, r0=1.0, n=20001):
    """Margins (eps0, eps2) of Definition 2.5 for eta^0 at radius r0, in the Fisher-Rao distance."""
    g = float(np.mean(inst.fisher_g()))
    xs = np.linspace(inst.xlo, inst.xhi, n)
    e = inst.adj(c0, xs, (0,))[0]
    dS = np.min(np.abs(xs[:, None] - inst.xs[None, :]), axis=1) * np.sqrt(g)
    far = dS >= r0
    near = (dS < r0) & (dS > 1e-6)
    return dict(r0=r0, eps0=float(1 - np.max(np.abs(e[far]))),
                eps2=float(np.min((1 - np.abs(e[near])) / dS[near] ** 2)), g=g,
                sup_eta0=float(np.max(np.abs(e))))


def localization_sides(inst, lam, w, a, x, c0, marg):
    """The two sides of the bound of Theorem 2.9 for mu = sum a_i delta_{x_i} and the certificate eta^0 = Phi^* c^0.

    Left side: eps0 |mu|(far region) + eps2 sum_i int_{B_i} d(x, x_i*)^2 d|mu|; right side:
    L_{F_w}(Phi mu* || h^0) / lam with h^0 = -lam c^0, in closed form (Bernoulli KL). Also checks the
    domain condition m* - w - lam c^0 in [0, 1] and J_w(mu) <= J_w(mu*)."""
    g = marg["g"]
    d = np.abs(np.asarray(x)[:, None] - inst.xs[None, :]) * np.sqrt(g)
    dmin = np.min(d, axis=1)
    far = dmin >= marg["r0"]
    lhs = marg["eps0"] * float(np.sum(np.abs(a)[far])) + marg["eps2"] * float(np.sum(np.abs(a)[~far] * dmin[~far] ** 2))
    eta0_x = inst.adj(c0, np.asarray(x), (0,))[0]
    breg = float(np.sum(np.abs(a)) - np.sum(np.asarray(a) * eta0_x))   # R_{eta0}(mu | mu*), eta0 interpolates
    q = inst.m - w - lam * c0
    in_dom = bool(np.all((q >= 0) & (q <= 1)))
    if inst.link == "logistic":
        LF = float(np.mean(bregman_A(q, inst.g, "logistic")))
    else:
        LF = float(np.mean(0.5 * (q - inst.g) ** 2))
    J_hat = inst.J(np.asarray(a), np.asarray(x), lam, w)
    J_star = inst.J(inst.a, inst.xs, lam, w)
    return dict(lhs=lhs, far_mass=float(np.sum(np.abs(a)[far])), max_d_FR=float(np.max(dmin)), breg=breg,
                rhs=LF / lam, in_dom=in_dom, q_range=[float(q.min()), float(q.max())],
                J_star_minus_J_hat=J_star - J_hat, ratio=LF / lam / lhs if lhs > 0 else np.inf)

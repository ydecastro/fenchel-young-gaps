"""The precertificate eta_V, the NDSC test, the constants of Theorem 3.4 and the first-order predictions.

* `ndsc_report`: the vanishing-derivatives precertificate of Definition 3.1,
      eta_V = Phi^* p_V*,   p_V* = H0 Gamma (Gamma^* H0 Gamma)^{-1} (s*; 0),
  and the Non-Degenerate Source Condition of Definition 3.2: interpolation and vanishing derivative at the
  spikes (by construction, verified to rounding); strict feasibility |eta_V| < 1 off the spikes on a fine
  grid refined by Newton steps at the local maxima of |eta_V|; curvature s_i eta_V''(x_i*) < 0; injectivity
  of Gamma through sigma_min(Gamma^* H0 Gamma); the margins (delta, r, rho) of Section 3.2.
* `theorem_constants`: the constants c_J, C_theta, C', M_1, L_J, C_cert, C_omega and the "for instance"
  choice of (alpha, lambda_0) in Theorem 3.4.
* `first_order`: the first-order expansion of Proposition 3.3(ii),
      d theta / d lambda = -J0^{-1} (s*; 0),   d theta / dw [u] = -J0^{-1} Gamma^* u,
  and the first-order edge of the region of exact recovery in the direction u: with
  psi = Phi^*(I - Pi) u, the certificate of the branch is eta ~ eta_V - (||w|| / lambda) psi, and beta_c is
  the largest ratio ||w|| / lambda for which |eta_V - beta psi| <= 1 off the spikes.
"""

from __future__ import annotations

import time

import numpy as np


def eta_fn(inst, p, xs, order=0):
    return inst.Phi_adj(p, xs, order)


def local_max_abs(inst, p, grid, vals, n_newton=30):
    """Refine every local maximum of |Phi^* p| on the grid by Newton on its derivative."""
    a = np.abs(vals)
    idx = [i for i in range(1, len(grid) - 1) if a[i] >= a[i - 1] and a[i] >= a[i + 1]]
    pts = []
    for i in idx:
        x = grid[i]
        for _ in range(n_newton):
            d1 = eta_fn(inst, p, [x], 1)[0]
            d2 = eta_fn(inst, p, [x], 2)[0]
            if d2 == 0:
                break
            step = d1 / d2
            xn = np.clip(x - step, grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)])
            if abs(xn - x) < 1e-15:
                x = xn
                break
            x = xn
        pts.append(x)
    # endpoints of X too
    pts += [grid[0], grid[-1]]
    pts = np.array(pts)
    return pts, eta_fn(inst, p, pts, 0)


def ndsc_report(inst, weight=None, n_grid=20001):
    """Definition 3.2 for the precertificate of Definition 3.1 (Fisher weight pi*, or `weight`)."""
    t0 = time.time()
    p_V, G = inst.precertificate(weight)
    grid = np.linspace(inst.x_lo, inst.x_hi, n_grid)
    eta = eta_fn(inst, p_V, grid)
    eta_s = eta_fn(inst, p_V, inst.x_star)
    deta_s = eta_fn(inst, p_V, inst.x_star, 1)
    d2eta_s = eta_fn(inst, p_V, inst.x_star, 2)
    eigG = np.linalg.eigvalsh(G)
    # varrho_X of Section 3.2
    dist_bd = min(np.min(inst.x_star - inst.x_lo), np.min(inst.x_hi - inst.x_star))
    sep = np.min(np.diff(np.sort(inst.x_star))) if inst.k > 1 else np.inf
    rho_X = min(dist_bd, sep, np.min(np.abs(inst.a_star))) / 3.0
    # local maxima of |eta_V| off the support
    pts, vals = local_max_abs(inst, p_V, grid, eta)
    off = np.min(np.abs(pts[:, None] - inst.x_star[None, :]), axis=1) > 1e-6
    sup_off = float(np.max(np.abs(vals[off]))) if off.any() else 0.0
    x_sup_off = float(pts[off][np.argmax(np.abs(vals[off]))]) if off.any() else None
    # margins: largest delta <= varrho_X with s_i eta_V >= 1/2 on the balls, and
    # rho = min over the balls of -s_i eta_V''; r = 1 - sup_{K_delta} |eta_V|
    d2 = eta_fn(inst, p_V, grid, 2)
    best = None
    for delta in np.linspace(rho_X, rho_X / 50, 50):
        ok = True
        rho = np.inf
        for xi, si in zip(inst.x_star, inst.s_star):
            m = np.abs(grid - xi) <= delta
            if np.min(si * eta[m]) < 0.5 or np.max(si * d2[m]) >= 0:
                ok = False
                break
            rho = min(rho, -np.max(si * d2[m]))
        if not ok:
            continue
        K = np.min(np.abs(grid[:, None] - inst.x_star[None, :]), axis=1) >= delta
        r = 1.0 - np.max(np.abs(eta[K]))
        best = dict(delta=float(delta), rho=float(rho), r=float(r))
        break
    # strict feasibility near the spikes: min of (1 - |eta_V|) / (x - x_i)^2
    dist = np.min(np.abs(grid[:, None] - inst.x_star[None, :]), axis=1)
    m = dist > 1e-4
    ratio_near = float(np.min((1 - np.abs(eta[m])) / dist[m] ** 2))
    rep = dict(
        link=inst.link_name, b_star=inst.b_star,
        pi_min=float(inst.pi_star.min()), pi_max=float(inst.pi_star.max()),
        interp_err=float(np.max(np.abs(eta_s - inst.s_star))),
        deriv_err=float(np.max(np.abs(deta_s))),
        curvature=(inst.s_star * d2eta_s).tolist(),
        curvature_FR=(inst.s_star * d2eta_s / inst.fisher_g).tolist(),
        sup_off_support=sup_off, x_sup_off_support=x_sup_off,
        sup_abs_eta_V=float(np.max(np.abs(eta))),
        min_ratio_near=ratio_near,
        sigma_min_G=float(eigG[0]), cond_G=float(eigG[-1] / eigG[0]),
        rho_X=float(rho_X), margins=best,
        ndsc=bool(sup_off < 1 and np.all(inst.s_star * d2eta_s < 0) and ratio_near > 0),
        time_s=time.time() - t0,
    )
    return rep, grid, eta, p_V


def theorem_constants(inst, margins):
    """Constants of Theorem 3.4 (Section 3.2), and the "for instance" choice of (alpha, lambda_0)."""
    k = inst.k
    xs = np.linspace(inst.x_lo, inst.x_hi, 2001)
    P0, P1, P2 = inst.atoms(xs), inst.datoms(xs), inst.d2atoms(xs)
    nH = lambda M: np.sqrt(np.mean(M ** 2, axis=1))  # noqa: E731
    C_phi = float(np.max(nH(P0) + nH(P1) + nH(P2)))
    C_inf = float(np.max(np.abs(P0)))
    C_inf1 = float(np.max(np.abs(P1)))
    b = inst.b_star
    tt = np.linspace(-b, b, 4001)
    pi_min = float(np.min(inst.link.A2(tt)))
    pi_max = float(np.max(inst.link.A2(tt)))
    _, G = inst.precertificate()
    sig = float(np.linalg.eigvalsh(G)[0])
    amin, amax = float(np.min(np.abs(inst.a_star))), float(np.max(np.abs(inst.a_star)))
    c_a = max(1.0, 1.0 / amin)
    c_J = c_a / sig
    C_theta = 2 * c_a * max(np.sqrt(k) / sig, 1 / np.sqrt(sig))
    C_prime = np.sqrt(2 * k) * C_theta
    M1 = np.sqrt(pi_max) * C_phi
    abar = 4.0 / 3.0 * amax
    gam = np.sqrt(2 * k) * C_phi
    L_inf = np.sqrt(2 * k) * max(C_inf, amax * C_inf1)
    L_H = np.sqrt(2 * k) * max(1.0, amax * C_phi)
    b_rho = b + L_inf * amin / 3.0
    tt = np.linspace(-b_rho, b_rho, 4001)
    A2b = float(np.max(inst.link.A2(tt)))
    A3b = float(np.max(np.abs(inst.link.A3(tt))))
    L_J = gam ** 2 * ((1 + abar) * (2 * A2b + A3b * L_inf) + A2b) + C_phi * A2b * L_H
    C_cert = M1 * max(gam * A2b * L_H / np.sqrt(sig)
                      + 0.5 * (np.sqrt(pi_max) * C_phi * (1 + abar) + A3b * L_inf * L_H / np.sqrt(pi_min)),
                      gam * np.sqrt(pi_max) / np.sqrt(sig))
    C_omega = C_cert * C_theta * (C_theta + 1)
    dist_bd = min(np.min(inst.x_star - inst.x_lo), np.min(inst.x_hi - inst.x_star))
    sep = np.min(np.diff(np.sort(inst.x_star)))
    rho_X = min(dist_bd, sep, amin) / 3.0
    varrho = min(rho_X, 1.0 / (4 * c_J * L_J))
    delta, r, rho = margins["delta"], margins["r"], margins["rho"]
    mm = min(r, rho, 1.0)
    alpha = mm / (4 * M1)
    lam0 = min(mm / (4 * C_omega * (1 + alpha) ** 2),
               min(varrho, delta) / (2 * C_theta * (1 + alpha)),
               1.0 / (2 * c_J))
    return dict(C_phi=C_phi, C_inf=C_inf, C_inf_prime=C_inf1, pi_min=pi_min, pi_max=pi_max,
                sigma_min_model=sig, c_a=c_a, c_J=c_J, C_theta=C_theta, C_prime=C_prime,
                M1=M1, L_J=L_J, C_cert=C_cert, C_omega=C_omega, rho_X=rho_X, varrho=varrho,
                b_rho=b_rho, A2bar=A2b, A3bar=A3b,
                margins=margins, alpha_thm=alpha, lambda0_thm=lam0)


def first_order(inst, u):
    """First-order drift of the branch (Proposition 3.3(ii)) and first-order edge in the direction u."""
    k = inst.k
    Gam = inst.Gamma()
    p_V, G = inst.precertificate()
    S = np.diag(np.concatenate([np.ones(k), inst.a_star]))
    J0 = G @ S
    dtheta_dlam = -np.linalg.solve(J0, np.concatenate([inst.s_star, np.zeros(k)]))
    Gw = Gam @ u / inst.n_z
    dtheta_dw = -np.linalg.solve(J0, Gw)
    # (I - Pi) u, Pi = H0 Gamma G^{-1} Gamma^*
    Pw = inst.pi_star * (np.linalg.solve(G, Gw) @ Gam)
    rw = u - Pw
    xs = np.linspace(inst.x_lo, inst.x_hi, 20001)
    etaV = inst.Phi_adj(p_V, xs)
    psi = inst.Phi_adj(rw, xs)
    dist = np.min(np.abs(xs[:, None] - inst.x_star[None, :]), axis=1)
    m = dist > 2e-3
    best = np.inf
    xbest = None
    for sgn in (1.0, -1.0):
        num = 1 - sgn * etaV[m]
        den = -sgn * psi[m]
        ok = den > 0
        if ok.any():
            q = num[ok] / den[ok]
            j = int(np.argmin(q))
            if q[j] < best:
                best, xbest = float(q[j]), float(xs[m][ok][j])
    l1 = lambda v: float(np.sum(np.abs(v)))  # noqa: E731  the error norm of Theorem 3.4
    return dict(dtheta_dlam=dtheta_dlam.tolist(), dtheta_dw=dtheta_dw.tolist(),
                slope_lam_l1=l1(dtheta_dlam), slope_w_l1=l1(dtheta_dw),
                beta_c=best, x_first_touch=xbest,
                norm_H0inv_resid=inst.norm_H0inv(rw), norm_H0inv_proj=inst.norm_H0inv(Pw),
                psi_sup=float(np.max(np.abs(psi))))

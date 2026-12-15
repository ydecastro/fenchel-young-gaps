"""The independent check: the NDSC of Definition 3.2 and its margins (Section 3.2), with explicit Taylor bounds.

eta_V = Phi^* p_V, p_V the minimum-norm vector of Definition 3.1 (core.Inst.p_min_norm).
Margins (delta, r, rho): s_i eta_V >= 1/2 and s_i eta_V'' <= -rho on the closed balls B(x_i*, delta),
delta <= varrho_X; r = 1 - sup_{K_delta} |eta_V|.
Bounds between grid nodes: |f| <= max_nodes |f| + M2 h^2 / 8 (f = eta_V), and
s eta'' <= max_nodes s eta'' + M3 h / 2, with Mj = ||p||_H sup_x ||phi_x^(j)||_H (Cauchy-Schwarz).
"""
from __future__ import annotations

import numpy as np


def varrho_X(inst):
    dist_bd = min(np.min(inst.xs - inst.xlo), np.min(inst.xhi - inst.xs))
    sep = np.min(np.diff(np.sort(inst.xs))) if inst.k > 1 else np.inf
    return min(dist_bd, sep, np.min(np.abs(inst.a))) / 3.0


def ndsc_check(inst, p, delta=None, h=1e-4):
    """Check of Definition 3.2 for eta = Phi^* p (up to rounding), and its margins at radius delta."""
    delta = varrho_X(inst) if delta is None else delta
    nodes = np.unique(np.concatenate([np.arange(inst.xlo, inst.xhi + h / 2, h), inst.xs,
                                      inst.xs - delta, inst.xs + delta]))
    nodes = nodes[(nodes >= inst.xlo) & (nodes <= inst.xhi)]
    v = inst.adj(p, nodes, (0, 2))
    eta, eta2 = v[0], v[2]
    nP = inst.nH(p)
    M2 = nP * inst.deriv_norm_sup(2)
    M3 = nP * inst.deriv_norm_sup(3)
    ell = np.diff(nodes)
    at = inst.adj(p, inst.xs, (0, 1, 2, 3, 4))
    out = dict(interp_err=float(np.max(np.abs(at[0] - inst.sg))), deriv_err=float(np.max(np.abs(at[1]))),
               curvature=(inst.sg * at[2]).tolist(), third=(inst.sg * at[3]).tolist(),
               fourth=(inst.sg * at[4]).tolist(), M2=M2, M3=M3, h=h, delta=delta)
    # balls: cells contained in [x_i - delta, x_i + delta]
    in_ball = np.zeros(len(ell), bool)
    rho, low = np.inf, np.inf
    for xi, si in zip(inst.xs, inst.sg):
        cells = (nodes[:-1] >= xi - delta - 1e-15) & (nodes[1:] <= xi + delta + 1e-15)
        in_ball |= cells
        cb = np.maximum(si * eta2[:-1][cells], si * eta2[1:][cells]) + M3 * ell[cells] / 2
        rho = min(rho, float(-np.max(cb)))
        lb = np.minimum(si * eta[:-1][cells], si * eta[1:][cells]) - M2 * ell[cells] ** 2 / 8
        low = min(low, float(np.min(lb)))
    far = ~in_ball
    cellmax = np.maximum(np.abs(eta[:-1]), np.abs(eta[1:])) + M2 * ell ** 2 / 8
    sup_far = float(np.max(cellmax[far]))
    out.update(rho=rho, min_s_eta_on_balls=low, sup_far_bound=sup_far, r=1.0 - sup_far,
               sup_far_nodes=float(np.max(np.maximum(np.abs(eta[:-1]), np.abs(eta[1:]))[far])))
    out["ndsc_with_margins"] = bool(rho > 0 and low >= 0.5 and sup_far < 1)
    return out


def curvature_at(inst, p, i=None):
    d2 = inst.adj(p, inst.xs, (2,))[2]
    v = inst.sg * d2
    return v if i is None else v[i]


def local_excess(inst, p, i, half=0.07, h=2e-5):
    """max over x in [x_i - half, x_i + half], |x - x_i| > 2h, of s_i eta(x) - 1, computed as
    <phi_x - phi_{x_i}, p> + (eta(x_i) - s_i) to reduce cancellation; refined by Newton."""
    xi, si = inst.xs[i], inst.sg[i]
    xg = np.arange(xi - half, xi + half + h / 2, h)
    xg = xg[np.abs(xg - xi) > 2 * h]
    phi_i = inst.atoms([xi], 0)[0][0]
    e_i = float(phi_i @ p / inst.N) - si
    best = -np.inf
    xbest = None
    for i0 in range(0, len(xg), 400):
        P = inst.atoms(xg[i0:i0 + 400], 0)[0]
        val = si * ((P - phi_i[None, :]) @ p / inst.N) + si * e_i
        j = int(np.argmax(val))
        if val[j] > best:
            best, xbest = float(val[j]), float(xg[i0 + j])
    # Newton refinement of the best point
    x = xbest
    for _ in range(30):
        v = inst.adj(p, [x], (1, 2))
        if v[2][0] == 0:
            break
        xn = x - v[1][0] / v[2][0]
        if abs(xn - x) > h or abs(xn - xi) <= 2 * h:
            break
        x = xn
    P = inst.atoms([x], 0)[0][0]
    val = si * float((P - phi_i) @ p / inst.N) + si * e_i
    if val > best:
        best, xbest = val, x
    return best, xbest

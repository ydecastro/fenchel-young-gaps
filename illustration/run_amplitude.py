"""Figure 1(b): GBL solutions along the amplitude scale c, at lambda = 1e-3 and w = 0, and the bound of Theorem 2.9.

The amplitudes are c (0.60, -0.55, 0.45), so b* = 2.468 c. For each c:
  * the GBL solution, computed without mu*:
      - for the 33 amplitudes of C_SFW, by the sliding Frank-Wolfe of localization.py started from mu = 0,
        with the counting rule: same-sign spikes closer than 1e-6 are merged and amplitudes below
        1e-15 ||a||_1 (rounding level) are dropped, then Newton polish and the same rule again;
      - for the six amplitudes of C_CHECK (c = 1.41 to 1.419, b* = 3.48 to 3.50, around the birth of the
        fourth spike), by the solver of the independent check (check/solver.py): there the new spike has a
        small mass next to x = 0.2 and the sliding Frank-Wolfe above returns three spikes at c = 1.418 and
        1.419, which are not solutions (their certificate exceeds 1), whereas the greedy split step of the
        check resolves the pair;
      - if the sliding Frank-Wolfe returns a measure that fails its own test (sup |eta| <= 1 + 1e-9, gap
        <= 1e-12), the solver of the independent check is used at that amplitude as well;
      - every solution is then brought to its shortest writing (function `consolidate`): near the birth of a
        spike the certificate is almost flat next to the new spike, and a solver can return its small mass
        as a cloud of same-sign atoms a few 1e-5 apart, which passes the test at 1e-9 but is not the
        solution. The same-sign neighbours closer than a threshold are merged (masses added, mass-weighted
        position), the measure is polished (sliding step, Newton) and the merge is kept if the result
        passes the test. The thresholds tried are the gaps between same-sign neighbours themselves, from
        the largest to the smallest, so no length is chosen by hand; the first writing that passes is kept;
  * diagnostics of the solution with the code of localization.py: Fenchel-Young gap, sup |eta| (grid of 4001
    points, every local maximum refined by Newton), number of points where |eta| >= 1 - 1e-8;
  * the two sides of the bound of Theorem 2.9 with the least-squares precertificate eta^0 = Phi^* c^0 (it does
    not depend on c), r0 = 1, margins (eps0, eps2) of Definition 2.5 in the Fisher-Rao distance of the model
    kernel: left side eps0 |mu|(far) + eps2 sum_i int_{B_i} d(x, x_i*)^2 d|mu|, right side
    L_{F_w}(Phi mu* || h^0) / lambda in closed form; the domain condition m* - w - lambda c^0 in [0, 1] and
    J(mu_hat) <= J(mu*);
  * the NDSC of the Fisher-weighted precertificate eta_V (Definition 3.2) at this c.
Also the curvature threshold of the NDSC: c at which max_i s_i eta_V''(x_i*) crosses 0 (bisection).
The plotted spike counts and sides of the bound are recomputed by `certify.py amplitude` with the
certification of the independent check.

Usage: python run_amplitude.py [--data DIR]      writes DIR/amplitude_solutions.json (default: data/)
Machine time: about 1.5 minutes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from localization import AMPS, GBLSolver, Instance, eta_of, hermite_certificate, kl_bernoulli, lhs_terms, margins  # noqa: E402

LAM = 1e-3
R0 = 1.0
C_SFW = tuple(np.unique(np.round(np.concatenate([np.arange(0.4, 3.21, 0.1), [1.35, 1.38, 1.42, 1.45]]), 4)))
C_CHECK = (1.41, 1.415, 1.416, 1.417, 1.418, 1.419)
MERGE_TOL = 1e-6        # same-sign spikes closer than this (in x, i.e. 1.4e-5 Fisher-Rao units) are merged
ZERO_REL = 1e-15        # amplitudes below ZERO_REL * ||a||_1 (rounding level) are removed
CERT_TOL = 1e-9         # test of a solution: sup |eta| <= 1 + CERT_TOL (the stopping rule of the solvers) ...
GAP_TOL = 1e-12         # ... and Fenchel-Young gap <= GAP_TOL


def refined_local_max(inst, p, grid, scale=1.0):
    """All local maxima of |Phi^* p| (times scale) on the grid, refined by Newton on the derivative."""
    vals = scale * inst.Phi_adj(p, grid)
    a = np.abs(vals)
    idx = np.where((a[1:-1] >= a[:-2]) & (a[1:-1] >= a[2:]))[0] + 1
    out = []
    for j in np.concatenate([idx, [0, len(grid) - 1]]):
        x = grid[j]
        if 0 < j < len(grid) - 1:
            for _ in range(40):
                v0, v1, v2 = inst.Phi_adj(p, np.array([x]), order=2)
                if v2[0] == 0:
                    break
                xn = float(np.clip(x - v1[0] / v2[0], grid[j - 1], grid[j + 1]))
                if abs(xn - x) < 1e-15:
                    x = xn
                    break
                x = xn
        v = scale * inst.Phi_adj(p, np.array([x]))[0]
        out.append((float(x), float(max(abs(v), a[j])), float(np.sign(v))))
    return out


def ndsc(inst, grid):
    """Definition 3.2 at this c: curvature of eta_V at the spikes (Fisher-Rao units) and sup off the spikes."""
    pV, _, _ = hermite_certificate(inst, weight=inst.pi_star)
    _, _, d2 = inst.Phi_adj(pV, inst.spikes, order=2)
    curv_fr = inst.signs * d2 / 200.0                 # s_i eta_V''(x_i*) / g, g = 1 / (2 s^2) = 200
    lm = refined_local_max(inst, pV, grid)
    off = [v for (x, v, _) in lm if np.min(np.abs(x - inst.spikes)) > 1e-6]
    return dict(curv_fr=curv_fr.tolist(), max_curv_fr=float(np.max(curv_fr)), sup_off=float(max(off)),
                ndsc=bool(np.max(curv_fr) < 0 and max(off) < 1))


def c_crit_bisection(lo=1.2, hi=1.6, iters=40):
    """Amplitude scale at which max_i s_i eta_V''(x_i*) crosses 0 (curvature part of the NDSC)."""
    def f(c):
        inst = Instance(amps=c * AMPS)
        pV, _, _ = hermite_certificate(inst, weight=inst.pi_star)
        return float(np.max(inst.signs * inst.Phi_adj(pV, inst.spikes, order=2)[2]))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_sfw(S):
    """Sliding Frank-Wolfe from mu = 0, then the counting rule (merge, drop, Newton polish, again)."""
    x, a, log = S.solve()
    n_raw = len(x)
    x, a, sg = S.prune_merge(x, a, np.sign(a), merge_tol=MERGE_TOL, zero_tol=ZERO_REL * float(np.sum(np.abs(a))))
    x, a = S.newton_polish(x, a, sg)
    x, a, sg = S.prune_merge(x, a, sg, merge_tol=MERGE_TOL, zero_tol=ZERO_REL * float(np.sum(np.abs(a))))
    return x, a, dict(n_raw_sfw=int(n_raw), n_outer=len(log))


def passes(S, x, a):
    """The test of a solution: sup |eta| <= 1 + CERT_TOL and Fenchel-Young gap <= GAP_TOL."""
    if len(x) == 0:
        return False
    g = S.gap(x, a)
    return bool(g["sup_eta"] <= 1 + CERT_TOL and g["gap"] <= GAP_TOL)


def consolidate(S, x, a):
    """Shortest writing of the measure (x, a) among the merges of same-sign neighbours that pass the test.

    The gaps between neighbours of the same sign are sorted; for each gap d, from the largest to the smallest,
    each chain of same-sign neighbours with successive gaps <= d is merged (masses added, mass-weighted position), the
    measure is polished (sliding step, Newton, counting rule) and kept if it passes the test. A measure with
    no pair of same-sign neighbours, or whose merges all fail, is returned unchanged."""
    order = np.argsort(x)
    x, a = np.asarray(x, float)[order], np.asarray(a, float)[order]
    sg = np.sign(a)
    gaps = sorted({float(x[i + 1] - x[i]) for i in range(len(x) - 1) if sg[i] == sg[i + 1]}, reverse=True)
    info = dict(n_before=int(len(x)), n_after=int(len(x)), tried=0, merged_below=None)
    for d in gaps:
        info["tried"] += 1
        # chains of same-sign neighbours whose successive gaps are all <= d (single linkage)
        cut = [0] + [i + 1 for i in range(len(x) - 1) if sg[i] != sg[i + 1] or x[i + 1] - x[i] > d] + [len(x)]
        am = np.array([np.sum(a[i:j]) for i, j in zip(cut[:-1], cut[1:])])
        xm = np.array([np.sum(x[i:j] * np.abs(a[i:j])) / np.sum(np.abs(a[i:j])) for i, j in zip(cut[:-1], cut[1:])])
        sm = np.array([sg[i] for i in cut[:-1]])
        xm, am = S.slide(xm, am, sm)
        xm, am, sm = S.prune_merge(xm, am, sm, merge_tol=MERGE_TOL, zero_tol=ZERO_REL * float(np.sum(np.abs(am))))
        xm, am = S.newton_polish(xm, am, sm)
        xm, am, sm = S.prune_merge(xm, am, sm, merge_tol=MERGE_TOL, zero_tol=ZERO_REL * float(np.sum(np.abs(am))))
        if passes(S, xm, am):
            info.update(n_after=int(len(xm)), merged_below=float(d))
            return xm, am, info
    return x, a, info


def solve_check(c):
    """The solver of the independent check (grid solve, then Newton, greedy split)."""
    from check.core import Inst
    from check.solver import solve
    r = solve(Inst(c=c), LAM)
    return np.asarray(r["x"]), np.asarray(r["a"]), dict(check_S=r["cert"]["S"], check_ok=r["cert"]["ok"])


def diagnostics(inst, S, x, a, c0, marg, sup_phi2, grid, w, lam):
    """Gap, sup |eta|, and the two sides of the bound of Theorem 2.9 for the solution (x, a)."""
    gap = S.gap(x, a)
    r = S.residual(x, a)
    lm = refined_local_max(inst, r, grid, scale=-1.0 / lam)
    sup_hat = max(v for (_, v, _) in lm)
    n_sat = sum(1 for (_, v, _) in lm if v >= 1 - 1e-8)
    M2 = inst.norm(r) * sup_phi2 / lam
    h = grid[1] - grid[0]
    far, near, per_spike = lhs_terms(inst, x, a, marg["r0"])
    lhs = marg["eps0"] * far + marg["eps2"] * near
    middle = float(np.sum(np.abs(a)) - np.sum(a * eta_of(inst, c0, x)))
    q = inst.m_star - lam * c0 - w
    in_dom = bool(np.all((q >= 0) & (q <= 1)))
    LF = float(np.mean(kl_bernoulli(q, inst.m_star)))
    J_hat, J_star = S.J(x, a), S.J(inst.spikes, inst.amps)
    return dict(n_spikes=int(len(x)), n_saturation=int(n_sat), x=x.tolist(), a=a.tolist(),
                min_abs_amp=float(np.min(np.abs(a))) if len(a) else None, per_spike=per_spike,
                gap=gap, sup_eta_refined=float(sup_hat), grid_step=float(h), grid_tol_M2h2_8=float(M2 * h * h / 8),
                J_hat=J_hat, J_star=J_star, J_star_minus_J_hat=J_star - J_hat,
                far_mass=far, near_term=near, lhs=lhs, middle=middle, rhs=LF / lam,
                in_dom=in_dom, q_range=[float(q.min()), float(q.max())])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Figure 1(b): solutions along the amplitude scale.")
    ap.add_argument("--data", default=str(HERE / "data"), help="output folder (default: data/)")
    args = ap.parse_args()
    T0 = time.perf_counter()
    grid = np.linspace(0.0, 1.0, 4001)
    base = Instance()
    c0, _, _ = hermite_certificate(base)              # least-squares precertificate: independent of c
    marg = margins(base, c0, R0)
    _, _, d2 = base.atoms(np.linspace(0, 1, 401), order=2)
    sup_phi2 = float(np.max(np.sqrt(np.mean(d2 ** 2, axis=0))))
    c_crit = c_crit_bisection()
    b_crit = float(np.max(np.abs(Instance(amps=c_crit * AMPS).g_star)))
    print(f"margins of eta^0: {marg}", flush=True)
    print(f"curvature threshold of the NDSC: c = {c_crit:.6f}, b* = {b_crit:.6f}", flush=True)
    out = dict(lam=LAM, w="0", r0=R0, margins=marg, c_crit=c_crit, b_crit=b_crit, norm_c0_H=base.norm(c0),
               norm_c0_inf=float(np.max(np.abs(c0))), sup_phi2=sup_phi2, rows=[])
    for c in sorted(C_SFW + C_CHECK):
        t0 = time.perf_counter()
        inst = Instance(amps=c * AMPS)
        w = np.zeros(inst.N)
        S = GBLSolver(inst, w, LAM)
        if c in C_CHECK:
            x, a, info = solve_check(c)
            solver = "check_grid_newton"
        else:
            x, a, info = solve_sfw(S)
            solver = "sliding_frank_wolfe"
            if not passes(S, x, a):
                info_sfw = info
                x, a, info = solve_check(c)
                info["sfw_failed"] = info_sfw
                solver = "check_grid_newton"
        x, a, info["consolidation"] = consolidate(S, x, a)
        r = diagnostics(inst, S, x, a, c0, marg, sup_phi2, grid, w, LAM)
        r.update(c=float(c), b_star=inst.b_star, solver=solver, solver_info=info, ndsc=ndsc(inst, grid),
                 elapsed_s=time.perf_counter() - t0)
        out["rows"].append(r)
        print(f"c={c:.3f} b*={inst.b_star:.4f} {solver:19s} NDSC={r['ndsc']['ndsc']} n={r['n_spikes']} "
              f"gap={r['gap']['gap']:.1e} sup-1={r['sup_eta_refined'] - 1:+.1e} lhs={r['lhs']:.3e} "
              f"rhs={r['rhs']:.3e} right/left={r['rhs'] / r['lhs']:.3g} ({r['elapsed_s']:.1f}s) "
              f"x={np.round(r['x'], 4).tolist()}", flush=True)
    out["total_time_s"] = time.perf_counter() - T0
    Path(args.data).mkdir(parents=True, exist_ok=True)
    (Path(args.data) / "amplitude_solutions.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"written {Path(args.data) / 'amplitude_solutions.json'} ({out['total_time_s']:.1f} s)")

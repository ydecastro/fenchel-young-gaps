"""Figure 2(b): the region of exact recovery in the plane (lambda, ||w||_{H_0^{-1}}), for w = t u, at c = 1.

u is the tilt direction of the figures (||u||_{H_0^{-1}} = 1), so that ||w||_{H_0^{-1}} = t. Theorem 3.4 predicts
a cone ||w|| <= alpha lambda of exact recovery.
  scan   25 x 25 geometric grid, lambda in [1e-4, 0.07] and t in [1e-5, 0.2] (the largest t with m* - t u in
         [0, 1] is t_max = 0.241); at each point, sliding Frank-Wolfe from mu = 0 (no use of mu*), Fenchel-Young
         gap and sup |eta|. Class 'exact': three spikes with the signs of mu*, each within 0.05 of a spike of
         mu*; 'extra': more than three spikes; 'missing': fewer; 'other': three spikes otherwise.
  edge   for 36 values of lambda, the largest t for which the three-spike branch of Proposition 3.3 exists,
         keeps the signs of mu* and has a certificate with sup |eta| <= 1 + 1e-9 (bisection in t).
  first_order   the first-order edge of precertificate.first_order: the line ||w|| = beta_c lambda.

Usage: python run_cone.py [--data DIR]       writes DIR/cone.json (default: data/)
Machine time: about 1.5 minute.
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

from instance import SCALE_NDSC, make_instance  # noqa: E402
from precertificate import first_order  # noqa: E402
from solver import GBL, recovery_error  # noqa: E402

VIOL = 1e-9


def classify(inst, a, x):
    n = len(a)
    if n == inst.k:
        o = np.argsort(x)
        if np.all(np.sign(a[o]) == inst.s_star) and np.all(np.abs(x[o] - inst.x_star) < 0.05):
            return "exact"
        return "other"
    return "extra" if n > inst.k else "missing"


def branch_ok(inst, lam, w, theta, Mx):
    P = GBL(inst, lam, w, Mx=Mx)
    a, x, info = P.newton(theta[0], theta[1], s=inst.s_star)
    if not info["ok"] or np.any(np.sign(a) != inst.s_star):
        return False, (a, x), None, "lost"
    sup = P.sup_eta(P.gradF(P.pred(a, x)), extra_pts=list(x))[0]
    return sup <= 1 + VIOL, (a, x), sup, ("ok" if sup <= 1 + VIOL else "viol")


def edge(inst, lam, u, Mx, t_hi):
    """Largest t in [0, t_hi] with the branch certified (bisection)."""
    P = GBL(inst, lam, None, Mx=Mx)
    a, x, info = P.newton(inst.a_star, inst.x_star, s=inst.s_star)
    ok0, th0, _, why0 = branch_ok(inst, lam, None, (a, x), Mx)
    if not ok0:
        return 0.0, why0
    # march in t (geometric) to bracket, keeping a warm start
    th = th0
    t_ok, t_bad, why = 0.0, None, None
    for t in np.geomspace(1e-6, t_hi, 60):
        ok, th_n, sup, why = branch_ok(inst, lam, t * u, th, Mx)
        if ok:
            t_ok, th = t, th_n
        else:
            t_bad = t
            break
    if t_bad is None:
        return t_hi, "none"
    lo, hi = t_ok, t_bad
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        ok, th_n, sup, why_m = branch_ok(inst, lam, mid * u, th, Mx)
        if ok:
            lo, th = mid, th_n
        else:
            hi, why = mid, why_m
        if hi - lo < 1e-6 * hi:
            break
    return lo, why


def t_max_bernoulli(inst, u):
    """Largest t such that the tilted mean m* - t u stays in [0, 1]."""
    up = u < 0     # m* - t u increases
    dn = u > 0
    t1 = np.min((1 - inst.m_star[up]) / (-u[up])) if up.any() else np.inf
    t2 = np.min(inst.m_star[dn] / u[dn]) if dn.any() else np.inf
    return float(min(t1, t2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Figure 2(b): region of exact recovery.")
    ap.add_argument("--data", default=str(HERE / "data"), help="output folder (default: data/)")
    args = ap.parse_args()
    T0 = time.time()
    inst = make_instance("logistic", scale=SCALE_NDSC)
    Mx = GBL(inst, 1.0).Mx
    u = inst.tilt_direction()
    tm = t_max_bernoulli(inst, u)
    fo = first_order(inst, u)
    print(f"first-order edge: ||w|| = {fo['beta_c']:.6f} lambda (first contact at x = {fo['x_first_touch']:.4f})",
          flush=True)
    # ---------------- edge by bisection --------------------------------------------
    lam_max = float(np.max(np.abs(Mx @ (inst.link.A1(np.zeros(inst.n_z)) - inst.m_star))) / inst.n_z)
    lams = np.geomspace(1e-4, 0.98 * lam_max, 36)
    t_hi = min(tm, 2.0) if np.isfinite(tm) else 2.0
    edges, whys = [], []
    for lam in lams:
        tc, why = edge(inst, lam, u, Mx, t_hi)
        edges.append(tc)
        whys.append(why)
        print(f"edge: lambda={lam:.3e} t_c={tc:.4e} t_c/lambda={tc / lam:.4f} ({why})", flush=True)
    print(f"edges done ({time.time() - T0:.0f} s)", flush=True)
    # ---------------- scan -----------------------------------------------------------
    scan = []
    lams_s = np.geomspace(1e-4, 0.07, 25)
    ts = np.geomspace(1e-5, 0.2, 25)
    for lam in lams_s:
        for t in ts:
            t0 = time.time()
            P = GBL(inst, lam, t * u, Mx=Mx)
            a, x, c = P.solve_sfw(max_iter=30)
            o = np.argsort(x)
            a, x = a[o], x[o]
            cls = classify(inst, a, x)
            err = recovery_error(inst, a, x)
            scan.append(dict(lam=float(lam), t=float(t), cls=cls, n=int(len(a)), a=a.tolist(),
                             x=x.tolist(), err=err, gap=c["gap"], J=c["J"], sup_eta=c["sup_eta"],
                             kkt_res=c["kkt_res"], time_s=time.time() - t0))
            print(f"scan: lambda={lam:.2e} t/lambda={t / lam:8.3f} {cls:7s} n={len(a)} gap={c['gap']:.1e} "
                  f"kkt={c['kkt_res']:.1e} x={np.round(x, 4)} ({time.time() - t0:.2f}s)", flush=True)
    out = dict(scan=dict(lams=lams_s.tolist(), ts=ts.tolist(), t_max_bernoulli=tm, rows=scan),
               edge=dict(lam=lams.tolist(), lam_max=lam_max, t_c=edges, why=whys, t_max_bernoulli=tm),
               first_order=dict(beta_c=fo["beta_c"], x_first_touch=fo["x_first_touch"]))
    Path(args.data).mkdir(parents=True, exist_ok=True)
    (Path(args.data) / "cone.json").write_text(json.dumps(out, indent=1))
    print(f"written {Path(args.data) / 'cone.json'} ({time.time() - T0:.1f} s)")

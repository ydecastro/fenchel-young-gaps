"""Figure 2(a): error of the solution along w = lambda u at c = 1 (b* = 2.47), and the first-order expansion.

u is the tilt direction of the figures (u proportional to -pi* phi_{0.65}, ||u||_{H_0^{-1}} = 1), so that
||w||_{H_0^{-1}} = lambda. For 25 values of lambda, geometric in [1e-5, 0.1]:
  * the three-spike branch of Proposition 3.3, by Newton continuation in lambda from (a*, x*) on the reduced
    KKT map; its error sum |a - a*| + sum |x - x*| (Theorem 3.4), its Fenchel-Young gap and the grid test of
    its certificate (solver.certify_rigorous);
  * an independent solve by sliding Frank-Wolfe started from mu = 0 (solver.GBL.solve_sfw), which uses
    neither mu* nor the number of spikes: this is the plotted solution;
  * certified = the branch certificate passes the grid test, its gap is at most 1e-14, and the sliding
    Frank-Wolfe returns three spikes with the same objective (|J_sfw - J_branch| <= 1e-12).
Also the first-order expansion of Proposition 3.3(ii) (precertificate.first_order): along w = lambda u the
error is first_order_coeff * lambda + O(lambda^2).

Usage: python run_error_path.py [--data DIR]       writes DIR/error_path.json (default: data/)
Machine time: about 1 minute.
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
from solver import GBL, certify_rigorous, recovery_error  # noqa: E402

ALPHA = 1.0     # w = ALPHA * lambda * u


def t_max_bernoulli(inst, u):
    """Largest t such that the tilted mean m* - t u stays in [0, 1]."""
    up, dn = u < 0, u > 0
    t1 = np.min((1 - inst.m_star[up]) / (-u[up])) if up.any() else np.inf
    t2 = np.min(inst.m_star[dn] / u[dn]) if dn.any() else np.inf
    return float(min(t1, t2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Figure 2(a): error along w = lambda u.")
    ap.add_argument("--data", default=str(HERE / "data"), help="output folder (default: data/)")
    args = ap.parse_args()
    T0 = time.time()
    inst = make_instance("logistic", scale=SCALE_NDSC)
    Mx = GBL(inst, 1.0).Mx
    u = inst.tilt_direction()
    tmax = t_max_bernoulli(inst, u)
    fo = first_order(inst, u)
    coef = float(np.sum(np.abs(np.array(fo["dtheta_dlam"]) + ALPHA * np.array(fo["dtheta_dw"]))))
    print(f"first order: error ~ {coef:.6f} lambda along w = lambda u ({fo['slope_lam_l1']:.6f} lambda at w = 0)",
          flush=True)
    rows = []
    th = (inst.a_star.copy(), inst.x_star.copy())
    for lam in np.geomspace(1e-5, 0.1, 25):
        t = ALPHA * lam
        if t > 0.97 * tmax:
            continue
        t0 = time.time()
        w = t * u
        P = GBL(inst, lam, w, Mx=Mx)
        ab, xb, binfo = P.newton(th[0], th[1], s=inst.s_star)
        if binfo["ok"]:
            th = (ab, xb)
        err_b = recovery_error(inst, ab, xb) if binfo["ok"] else None
        cb = P.gap(ab, xb)
        rig = certify_rigorous(P, ab, xb) if binfo["ok"] else dict(ok=False)
        a, x, cs = P.solve_sfw(max_iter=30)
        o = np.argsort(x)
        a, x = a[o], x[o]
        same = (len(a) == 3 and abs(cs["J"] - cb["J"]) <= 1e-12)
        cert = bool(binfo["ok"] and rig["ok"] and cb["gap"] <= 1e-14 and same)
        rows.append(dict(lam=float(lam), t=float(t), err_branch=err_b, branch_ok=binfo["ok"],
                         branch_gap=cb["gap"], branch_sup_eta=cb["sup_eta"],
                         grid_certificate_ok=rig["ok"], grid_certificate_off_bound=rig.get("off_bound"),
                         sfw_n=int(len(a)), sfw_x=x.tolist(), sfw_a=a.tolist(),
                         sfw_gap=cs["gap"], J_sfw_minus_branch=cs["J"] - cb["J"],
                         certified=cert, err_sfw=recovery_error(inst, a, x),
                         time_s=time.time() - t0))
        print(f"lambda={lam:.2e} error={err_b} certified={cert} branch gap={cb['gap']:.1e} "
              f"sfw: n={len(a)} x={np.round(x, 3)} gap={cs['gap']:.1e} dJ={cs['J'] - cb['J']:.1e} "
              f"({time.time() - t0:.2f}s)", flush=True)
    out = dict(scale=SCALE_NDSC, b_star=inst.b_star, alpha=ALPHA, t_max_bernoulli=tmax,
               first_order=fo, first_order_coeff=coef, first_order_coeff_w0=fo["slope_lam_l1"], rows=rows)
    Path(args.data).mkdir(parents=True, exist_ok=True)
    (Path(args.data) / "error_path.json").write_text(json.dumps(out, indent=1))
    print(f"written {Path(args.data) / 'error_path.json'} ({time.time() - T0:.1f} s)")

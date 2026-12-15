"""Figure 1(a): the precertificate eta_V of Definition 3.1 and the NDSC of Definition 3.2.

Three curves on 4001 points of X = [0, 1]:
  least_squares   least squares at c = 1 (the precertificate with weight 1, which depends only on the signs
                  and the positions of the spikes; it is also the certificate eta^0 of Figure 1(b));
  logistic_c1     logistic link at c = 1, b* = 2.47: the NDSC holds;
  logistic_c2.5   logistic link at c = 2.5, b* = 6.17: the NDSC fails.
For each curve, the NDSC report of precertificate.ndsc_report (grid of 20001 points, every local maximum of
|eta_V| refined by Newton): curvature at the spikes, sup |eta_V| off the spikes, margins (delta, r, rho).
For the logistic link at c = 1, the constants of Theorem 3.4 with these margins (C', alpha, lambda_0).

Usage: python run_precertificate.py [--data DIR]      writes DIR/precertificate.json (default: data/)
Machine time: about 15 seconds.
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

from instance import SCALE_FAIL, SCALE_NDSC, make_instance  # noqa: E402
from precertificate import ndsc_report, theorem_constants  # noqa: E402

CURVES = (("least_squares", "gaussian", SCALE_NDSC), ("logistic_c1", "logistic", SCALE_NDSC),
          ("logistic_c2.5", "logistic", SCALE_FAIL))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Figure 1(a): the precertificate eta_V.")
    ap.add_argument("--data", default=str(HERE / "data"), help="output folder (default: data/)")
    args = ap.parse_args()
    T0 = time.time()
    xs = np.linspace(0, 1, 4001)
    curves = {}
    for tag, ln, c in CURVES:
        inst = make_instance(ln, scale=c)
        rep, *_ = ndsc_report(inst, n_grid=20001)
        p_V, _ = inst.precertificate()
        curves[tag] = dict(link=ln, scale=c, b_star=inst.b_star, eta=inst.Phi_adj(p_V, xs).tolist(), ndsc=rep)
        print(f"{tag}: b*={inst.b_star:.4f} NDSC={rep['ndsc']} margins={rep['margins']} "
              f"curvature={np.round(rep['curvature'], 2)} sup|eta_V|={rep['sup_abs_eta_V']:.4f}", flush=True)
    inst = make_instance("logistic", scale=SCALE_FAIL)
    p_V, _ = inst.precertificate()
    curves["logistic_c2.5"]["sup_eta_V_global"] = float(np.max(np.abs(inst.Phi_adj(p_V, np.linspace(0, 1, 20001)))))
    inst = make_instance("logistic", scale=SCALE_NDSC)
    th = theorem_constants(inst, curves["logistic_c1"]["ndsc"]["margins"])
    print(f"constants of Theorem 3.4 at b* = {inst.b_star:.2f}: C' = {th['C_prime']:.3f}, "
          f"alpha = {th['alpha_thm']:.3e}, lambda_0 = {th['lambda0_thm']:.3e}", flush=True)
    out = dict(xs=xs.tolist(), curves=curves, theorem_constants=th)
    Path(args.data).mkdir(parents=True, exist_ok=True)
    (Path(args.data) / "precertificate.json").write_text(json.dumps(out, indent=1))
    print(f"written {Path(args.data) / 'precertificate.json'} ({time.time() - T0:.1f} s)")

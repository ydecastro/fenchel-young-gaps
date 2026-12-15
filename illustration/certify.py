"""Certification of every plotted solution with the code of the independent check. No GBL problem is solved here.

The solutions are read from the files written by the run_*.py scripts, and each one is checked with
check/solver.certify, written independently of the solvers that computed them:
  * eta = -Phi^* grad F_w(Phi mu) / lambda is evaluated on a grid of X of step 1e-4, refined to steps 5e-6 and
    1e-6 near the spikes, with its derivatives of orders 1, 2 and 4;
  * between two nodes at distance l, |eta| <= max of the two node values + M2 l^2 / 8, with
    M2 = ||p||_H sup_x ||phi_x''||_H >= sup |eta''| (Cauchy-Schwarz);
  * around each spike, a ball on which s eta'' < 0 (node values + M3 l / 2), so that
    s eta <= s eta(x_i) + |eta'(x_i)| r there;
  * between two close spikes of the same sign, if s eta'''' < 0 on the segment, eta lies below the cubic Hermite
    interpolant of its end values (a Hermite argument), which bounds the dip from below;
  * S = the largest of these bounds bounds sup_X |eta|; the solution is certified ('ok') when S <= 1 + 1e-9
    and the bound away from the spikes is below 1;
  * the Fenchel-Young gap of Section 2.1 at the rescaled dual point tau grad F_w(Phi mu), tau = min(1, 1/S),
    which bounds J(mu) - inf J.
Spike count. A count is 'established' when, besides 'ok', the curvature at every spike and the lower bound of
every dip between two close spikes of the same sign (distance below 0.05) exceed the KKT residual by a factor
of at least 1e3: then no two of the spikes can be merged at the precision of the computation.

Parts (one per run; each takes 1 to 4 minutes):
  path       Figure 2(a): the solutions along w = lambda u, from error_path.json       -> certified_path.json
  cone       Figure 2(b): in each column of the scan, the last cell with three spikes and the first cell with
             more (the cells next to the edge), from cone.json                         -> certified_cone_edge.json
  cone_many  Figure 2(b): the cells of the scan with five spikes or more, from cone.json
                                                                                       -> certified_cone_many.json
  amplitude  Figure 1(b): the solutions along c, from amplitude_solutions.json, with both sides of the bound of
             Theorem 2.9 for the least-squares precertificate eta^0 (r0 = 1)          -> certified_amplitude.json

Usage: python certify.py path|cone|cone_many|amplitude [--data DIR]   (reads and writes DIR, default: data/)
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

from check.core import Inst, tilt_u  # noqa: E402
from check.solver import certify, localization_sides, ls_certificate, margins_eta0  # noqa: E402

LAM_AMPLITUDE = 1e-3
RULE = 1e3


def summary(ce):
    """Compact record of a certification, with the rule for an established spike count."""
    kkt = max(ce["kkt_res"], 1e-16)
    curv = min(-b["curv_bound_at_spike"] for b in ce["balls"]) if ce["balls"] else np.inf
    herm_all = all(p.get("hermite_ok") for p in ce["pairs"])
    # only close pairs (same sign, distance below 0.05) matter for the count
    close = [p for p in ce["pairs"] if p["sep"] < 0.05]
    dips_close = [p["dip_lower_bound_hermite"] for p in close if p.get("hermite_ok")]
    min_dip = min(dips_close) if dips_close else None
    count_ok = bool(ce["ok"] and curv >= RULE * kkt and all(p.get("hermite_ok") for p in close)
                    and (min_dip is None or min_dip >= RULE * kkt))
    return dict(ok=bool(ce["ok"]), S_minus_1=float(ce["S"] - 1), S_far=float(ce["S_far"]), gap=float(ce["gap"]),
                kkt_res=float(ce["kkt_res"]), min_curv=float(curv), min_dip_close_pair=min_dip,
                n_close_pairs=len(close), hermite_all=bool(herm_all), count_established=count_ok,
                n=len(ce["a"]), x=ce["x"], a=ce["a"])


def part_path(data):
    """Figure 2(a): the solutions along w = lambda u at c = 1."""
    src = json.loads((data / "error_path.json").read_text())
    I = Inst(c=1.0)
    u = tilt_u(I, 0.65)
    out = []
    for r in src["rows"]:
        t0 = time.time()
        if not r.get("certified"):
            out.append(dict(lam=r["lam"], skipped=True,
                            reason="not certified by run_error_path.py (n = %d)" % r["sfw_n"]))
            continue
        ce = certify(I, r["lam"], r["lam"] * u, np.array(r["sfw_a"]), np.array(r["sfw_x"]))
        s = summary(ce)
        o = np.argsort(s["x"])
        err = float(np.sum(np.abs(np.array(s["a"])[o] - I.a)) + np.sum(np.abs(np.array(s["x"])[o] - I.xs))) \
            if s["n"] == 3 else None
        s.update(lam=r["lam"], t=r["lam"], err=err, err_solver=r["err_branch"], time_s=time.time() - t0)
        out.append(s)
        print(f"lambda={r['lam']:.3e} n={s['n']} ok={s['ok']} S-1={s['S_minus_1']:.1e} gap={s['gap']:.1e} "
              f"kkt={s['kkt_res']:.1e} error={err:.6e} ({time.time() - t0:.1f}s)", flush=True)
    return dict(rows=out, u_norm_H0inv=I.nH0inv(u))


def part_cone(data):
    """Figure 2(b): in each column of lambda, the last cell with three spikes and the first with more."""
    scan = json.loads((data / "cone.json").read_text())["scan"]
    I = Inst(c=1.0)
    u = tilt_u(I, 0.65)
    out = []
    for lam in scan["lams"]:
        col = sorted([r for r in scan["rows"] if r["lam"] == lam], key=lambda r: r["t"])
        ex = [r for r in col if r["cls"] == "exact"]
        xt = [r for r in col if r["cls"] == "extra"]
        picks = ([ex[-1]] if ex else []) + ([xt[0]] if xt else [])
        for r in picks:
            t0 = time.time()
            ce = certify(I, r["lam"], r["t"] * u, np.array(r["a"]), np.array(r["x"]))
            s = summary(ce)
            s.update(lam=r["lam"], t=r["t"], cls=r["cls"], gap_solver=r["gap"], time_s=time.time() - t0)
            out.append(s)
            print(f"lambda={lam:.3e} t/lambda={r['t'] / lam:6.3f} {r['cls']:6s} n={s['n']} ok={s['ok']} "
                  f"S-1={s['S_minus_1']:.1e} gap={s['gap']:.1e} kkt={s['kkt_res']:.1e} "
                  f"x={np.round(s['x'], 4).tolist()} ({time.time() - t0:.1f}s)", flush=True)
    return dict(rows=out)


def part_cone_many(data):
    """Figure 2(b): the cells with five spikes or more (far above the edge), columns lambda < 0.09."""
    scan = json.loads((data / "cone.json").read_text())["scan"]
    I = Inst(c=1.0)
    u = tilt_u(I, 0.65)
    out = []
    for r in scan["rows"]:
        if r["lam"] > 0.09 or r["n"] < 5:
            continue
        t0 = time.time()
        ce = certify(I, r["lam"], r["t"] * u, np.array(r["a"]), np.array(r["x"]))
        s = summary(ce)
        s.update(lam=r["lam"], t=r["t"], cls=r["cls"], gap_solver=r["gap"], time_s=time.time() - t0)
        out.append(s)
        print(f"lambda={r['lam']:.3e} t/lambda={r['t'] / r['lam']:8.1f} n={s['n']} ok={s['ok']} "
              f"established={s['count_established']} S-1={s['S_minus_1']:.1e} gap={s['gap']:.1e} "
              f"kkt={s['kkt_res']:.1e} min|a|={np.min(np.abs(s['a'])):.1e} ({time.time() - t0:.1f}s)", flush=True)
    return dict(rows=out)


def part_amplitude(data):
    """Figure 1(b): lambda = 1e-3, w = 0, along c; both sides of the bound of Theorem 2.9 recomputed."""
    src = json.loads((data / "amplitude_solutions.json").read_text())["rows"]
    I1 = Inst(c=1.0)
    c0 = ls_certificate(I1)                    # least-squares precertificate: does not depend on c
    marg = margins_eta0(I1, c0)
    out = []
    for r in sorted(src, key=lambda r: r["c"]):
        t0 = time.time()
        I = Inst(c=r["c"])
        w = np.zeros(I.N)
        ce = certify(I, LAM_AMPLITUDE, w, np.array(r["a"]), np.array(r["x"]))
        s = summary(ce)
        sd = localization_sides(I, LAM_AMPLITUDE, w, np.array(s["a"]), np.array(s["x"]), c0, marg)
        s.update(solver=r["solver"], c=r["c"], bstar=I.bstar, lhs=sd["lhs"], rhs=sd["rhs"], far_mass=sd["far_mass"],
                 max_d_FR=sd["max_d_FR"], breg=sd["breg"], in_dom=sd["in_dom"],
                 J_star_minus_J_hat=sd["J_star_minus_J_hat"], time_s=time.time() - t0)
        out.append(s)
        print(f"c={r['c']:.3f} b*={I.bstar:.4f} n={s['n']} ok={s['ok']} established={s['count_established']} "
              f"S-1={s['S_minus_1']:.1e} gap={s['gap']:.1e} kkt={s['kkt_res']:.1e} left={sd['lhs']:.4e} "
              f"right={sd['rhs']:.4e} ({time.time() - t0:.1f}s)", flush=True)
    return dict(rows=out, margins=marg, lam=LAM_AMPLITUDE, norm_c0_H=I1.nH(c0), norm_c0_inf=float(np.max(np.abs(c0))))


PARTS = dict(path=(part_path, "certified_path.json"), cone=(part_cone, "certified_cone_edge.json"),
             cone_many=(part_cone_many, "certified_cone_many.json"),
             amplitude=(part_amplitude, "certified_amplitude.json"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Certify the plotted solutions with the independent check.")
    ap.add_argument("part", choices=list(PARTS))
    ap.add_argument("--data", default=str(HERE / "data"), help="folder read and written (default: data/)")
    args = ap.parse_args()
    data = Path(args.data)
    T0 = time.time()
    fn, name = PARTS[args.part]
    res = fn(data)
    res["total_time_s"] = time.time() - T0
    (data / name).write_text(json.dumps(res, indent=1, default=float))
    print(f"written {data / name} ({res['total_time_s']:.0f} s)")

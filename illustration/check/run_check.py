"""Entry script of the independent check: re-derives the numbers quoted in the paper from scratch.

Usage (from any folder):
    python check/run_check.py [threshold] [constants] [rate] [amplitude]
With no part, the four parts run one after the other. Machine time on a laptop, two threads:
threshold 5 s, constants 1 s, rate 1.5 min, amplitude 3 min.

Every GBL solution here is computed by check/solver.py (grid solve, then Newton, no use of mu*) and
certified by its own certification; nothing is imported from the code of the parent folder. For each
number, the script prints the value quoted in the paper, the value found here and whether they agree,
and it compares its solutions with the stored solutions of the figures (data/) where both exist.

  threshold  the NDSC threshold of Figure 1: curvature threshold of each spike (root in c of
             s_i eta_V''(x_i*), with the logit at that spike) and the feasibility threshold (bisection in c
             on "eta_V exceeds 1 next to the first spike"). Writes data/ndsc_threshold.json, the vertical line
             of Figure 1(b).
  constants  the constants C', alpha, lambda_0 of Theorem 3.4 with the margins (delta, r, rho) of Section
             3.2 bounded between grid nodes.
  rate       at c = 1: the first-order expansion of Proposition 3.3(ii) along w = alpha lambda u and the
             first-order edge of the region of exact recovery; certified solutions along w = lambda u for
             lambda from 1e-5 to 0.1; solutions on both sides of the edge; the edge by bisection.
  amplitude  at lambda = 1e-3, w = 0: certified solutions along the amplitude scale c, their spike counts,
             and the two sides of the bound of Theorem 2.9 with the least-squares precertificate.
Full outputs are written to out/check_<part>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from check.core import A2, A3, Inst, tilt_u  # noqa: E402
from check.ndsc import curvature_at, local_excess, ndsc_check, varrho_X  # noqa: E402
from check.solver import certify, localization_sides, ls_certificate, margins_eta0, newton_J, solve  # noqa: E402

ROWS = []


def report(part, what, paper, found, ok):
    ROWS.append((part, what, paper, found, ok))
    print(f"[{part}] {what:<62s} paper: {paper:<16s} check: {found:<26s} {'agrees' if ok else 'DIFFERS'}",
          flush=True)


def load(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


# ================================================================================ threshold
def local_logit(I, i):
    """|g*(x_i*)| = |sum_j a_j phi(x_i* - x_j) / ||phi(. - x_j)||_H| (the atoms as functions on R)."""
    n = np.sqrt(np.mean(np.exp(-((I.z[None, :] - I.xs[:, None]) / I.s) ** 2), axis=1))
    return float(abs(np.sum(I.a * np.exp(-0.5 * ((I.xs[i] - I.xs) / I.s) ** 2) / n)))


def curv_c(c, i):
    I = Inst(c=c)
    return float(curvature_at(I, I.pV(), i))


def part_threshold(args):
    out = dict(curvature_thresholds={})
    for i, (lo, hi) in enumerate([(1.3, 1.5), (1.45, 1.65), (1.7, 2.0)]):
        ci = brentq(lambda c: curv_c(c, i), lo, hi, xtol=1e-12)
        I = Inst(c=ci)
        out["curvature_thresholds"][f"spike{i}"] = dict(c=ci, bstar=I.bstar, local_logit=local_logit(I, i))
    c_curv = out["curvature_thresholds"]["spike0"]["c"]

    # feasibility: bisection in c on "s_1 eta_V - 1 > 0 somewhere next to x_1*", below the curvature threshold
    def excess(c):
        I = Inst(c=c)
        return local_excess(I, I.pV(), 0, half=0.01, h=5e-6)
    lo, hi = c_curv - 3e-4, c_curv - 1e-6
    assert excess(lo)[0] < 0 < excess(hi)[0]
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if excess(mid)[0] > 0:
            hi = mid
        else:
            lo = mid
    c_feas = 0.5 * (lo + hi)
    I = Inst(c=c_feas)
    at = I.adj(I.pV(), I.xs[:1], (2, 3, 4))
    A_, B_, C_ = float(at[2][0]), float(at[3][0]), float(at[4][0])
    # local Taylor prediction: f(t) = A t^2/2 + B t^3/6 + C t^4/24 > 0 somewhere iff A > B^2/(3C) when C < 0
    out.update(c_curv=c_curv, c_feas=c_feas, bstar_feas=I.bstar, bstar_curv=Inst(c=c_curv).bstar,
               x_touch=excess(hi)[1], taylor_A=A_, taylor_B=B_, taylor_C=C_, predicted_A_at_feas=B_ ** 2 / (3 * C_))
    (Path(args.data) / "ndsc_threshold.json").write_text(json.dumps(out, indent=1, default=float))

    I1, I25 = Inst(c=1.0), Inst(c=2.5)
    report("threshold", "largest logit b* = ||Phi mu*||_inf at c = 1", "2.468 c", f"{I1.bstar:.6f}",
           f"{I1.bstar:.3f}" == "2.468")
    report("threshold", "b* at c = 1 and c = 2.5 (legend of Figure 1(a))", "2.47, 6.17",
           f"{I1.bstar:.4f}, {I25.bstar:.4f}", f"{I1.bstar:.2f}, {I25.bstar:.2f}" == "2.47, 6.17")
    report("threshold", "NDSC fails for b* > (eta_V first exceeds 1)", "3.463", f"{out['bstar_feas']:.6f}",
           f"{out['bstar_feas']:.3f}" == "3.463")
    report("threshold", "... next to the first spike, at x =", "(near 0.2)", f"{out['x_touch']:.5f}",
           abs(out["x_touch"] - 0.2) < 0.01)
    ll = [out["curvature_thresholds"][f"spike{i}"]["local_logit"] for i in range(3)]
    report("threshold", "curvature of eta_V at a spike vanishes at the logit there", "about 3.47",
           ", ".join(f"{v:.4f}" for v in ll), all(abs(v - 3.47) < 0.01 for v in ll))
    return out


# ================================================================================ constants
def constants(I, r, rho, delta):
    """Constants of Section 3.2 and the "for instance" choice of (alpha, lambda_0) of Theorem 3.4."""
    k = I.k
    xs = np.linspace(I.xlo, I.xhi, 2001)
    P = I.atoms(xs, 2)
    nrm = [np.sqrt(np.mean(Pj * Pj, axis=1)) for Pj in P]
    C_phi = float(np.max(nrm[0] + nrm[1] + nrm[2]))
    C_inf = float(np.max(np.abs(P[0])))
    C_inf1 = float(np.max(np.abs(P[1])))
    tt = np.linspace(-I.bstar, I.bstar, 20001)
    pi_min, pi_max = float(np.min(A2(tt, I.link))), float(np.max(A2(tt, I.link)))
    sig = float(np.linalg.eigvalsh(I.G_model())[0])
    amin, amax = float(np.min(np.abs(I.a))), float(np.max(np.abs(I.a)))
    c_a = max(1.0, 1.0 / amin)
    c_J = c_a / sig
    C_th = 2 * c_a * max(np.sqrt(k) / sig, 1 / np.sqrt(sig))
    Cp = np.sqrt(2 * k) * C_th
    M1 = np.sqrt(pi_max) * C_phi
    abar = 4.0 / 3.0 * amax
    gam = np.sqrt(2 * k) * C_phi
    L_inf = np.sqrt(2 * k) * max(C_inf, amax * C_inf1)
    L_H = np.sqrt(2 * k) * max(1.0, amax * C_phi)
    b_rho = I.bstar + L_inf * amin / 3
    tt = np.linspace(-b_rho, b_rho, 200001)
    A2b, A3b = float(np.max(A2(tt, I.link))), float(np.max(np.abs(A3(tt, I.link))))
    L_J = gam ** 2 * ((1 + abar) * (2 * A2b + A3b * L_inf) + A2b) + C_phi * A2b * L_H
    C_cert = M1 * max(gam * A2b * L_H / np.sqrt(sig)
                      + 0.5 * (np.sqrt(pi_max) * C_phi * (1 + abar) + A3b * L_inf * L_H / np.sqrt(pi_min)),
                      gam * np.sqrt(pi_max) / np.sqrt(sig))
    C_om = C_cert * C_th * (C_th + 1)
    vX = varrho_X(I)
    vr = min(vX, 1 / (4 * c_J * L_J))
    mm = min(r, rho, 1.0)
    alpha = mm / (4 * M1)
    lam0_terms = [mm / (4 * C_om * (1 + alpha) ** 2), min(vr, delta) / (2 * C_th * (1 + alpha)), 1 / (2 * c_J)]
    return dict(C_phi=C_phi, C_inf=C_inf, C_inf_prime=C_inf1, pi_min=pi_min, pi_max=pi_max, sigma_min_model=sig,
                c_a=c_a, c_J=c_J, C_theta=C_th, C_prime=Cp, M1=M1, gamma=gam, L_inf=L_inf, L_H=L_H, b_rho=b_rho,
                A2bar=A2b, A3bar=A3b, L_J=L_J, C_cert=C_cert, C_omega=C_om, varrho_X=vX, varrho=vr,
                margins=dict(delta=delta, r=r, rho=rho), alpha=alpha, lambda0=min(lam0_terms),
                lambda0_terms=lam0_terms,
                check_validity=dict(first=4 * c_J * M1 * alpha * min(lam0_terms),
                                    second=C_th * (1 + alpha) * min(lam0_terms) / min(vr, delta),
                                    third=(M1 * alpha + C_om * (1 + alpha) ** 2 * min(lam0_terms)) / (0.5 * mm)))


def part_constants(args):
    I = Inst(c=1.0)
    nd = ndsc_check(I, I.pV())
    c = constants(I, nd["r"], nd["rho"], nd["delta"])
    out = dict(ndsc=nd, constants=c)
    m = c["margins"]
    report("constants", "NDSC at b* = 2.47 with margins (delta, r, rho)", "holds",
           f"{m['delta']:.4f}, {m['r']:.4f}, {m['rho']:.2f}", nd["ndsc_with_margins"])
    report("constants", "C' of Theorem 3.4", "176", f"{c['C_prime']:.3f}", f"{c['C_prime']:.0f}" == "176")
    report("constants", "lambda_0 of the 'for instance' choice of Theorem 3.4", "1.6e-13",
           f"{c['lambda0']:.4e}", f"{c['lambda0']:.1e}" == "1.6e-13")
    return out


# ================================================================================ rate and cone
def first_order(I, u):
    Gam = I.gamma()
    G = I.G_model()
    S = np.diag(np.r_[np.ones(I.k), I.a])
    J0 = G @ S
    d_lam = -np.linalg.solve(J0, np.r_[I.sg, np.zeros(I.k)])
    Gu = Gam @ u / I.N
    d_w = -np.linalg.solve(J0, Gu)
    # psi = Phi^*(I - Pi) u, Pi = H0 Gamma G^{-1} Gamma^*
    Piu = I.pi * (np.linalg.solve(G, Gu) @ Gam)
    ru = u - Piu
    pV = I.pV()
    xs = np.linspace(0, 1, 100001)
    e = I.adj(pV, xs, (0,))[0]
    psi = I.adj(ru, xs, (0,))[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        r_up = np.where(psi < 0, (1 - e) / (-psi), np.inf)
        r_lo = np.where(psi > 0, (1 + e) / psi, np.inf)
    d = np.min(np.abs(xs[:, None] - I.xs[None, :]), axis=1)
    rr = np.minimum(r_up, r_lo)
    rr[d < 1e-6] = np.inf
    j = int(np.argmin(rr))
    # limits at the spikes: s(1 - s eta) ~ -s eta''/2 d^2, psi ~ psi''/2 d^2
    at_e = I.adj(pV, I.xs, (2,))[2]
    at_p = I.adj(ru, I.xs, (2,))[2]
    lim = [float(-s * e2 / (s * p2)) if s * p2 > 0 else np.inf for s, e2, p2 in zip(I.sg, at_e, at_p)]
    l1 = lambda v: float(np.sum(np.abs(v)))  # noqa: E731
    return dict(d_lam=d_lam.tolist(), d_w=d_w.tolist(), coef_alpha0=l1(d_lam), coef_alpha1=l1(d_lam + d_w),
                coef_alpha4=l1(d_lam + 4 * d_w), beta_c=float(rr[j]), x_first_touch=float(xs[j]),
                beta_limits_at_spikes=lim, norm_resid_H0inv=I.nH0inv(ru)), d_lam, d_w


def err_rate(I, a, x):
    """The error sum |a - a*| + sum |x - x*| of Theorem 3.4 (None unless three spikes with the signs of mu*)."""
    if len(a) != I.k or np.any(np.sign(a) != I.sg):
        return None
    return float(np.sum(np.abs(a - I.a)) + np.sum(np.abs(x - I.xs)))


def sup_off(I, lam, w, a, x, n=20001):
    p = -I.gradF(I.Phi(a, x), w) / lam
    xs = np.linspace(0, 1, n)
    e = I.adj(p, xs, (0,))[0]
    d = np.min(np.abs(xs[:, None] - np.asarray(x)[None, :]), axis=1)
    m = d > 0.004
    j = int(np.argmax(np.abs(e[m])))
    return float(np.abs(e[m])[j]), float(xs[m][j])


def part_rate(args):
    I = Inst(c=1.0)
    u = tilt_u(I, 0.65)
    fo, d_lam, d_w = first_order(I, u)
    out = dict(first_order=fo, alpha1=[], edge=[], bisection={})
    M = None
    pred = lambda lam, al: lam * float(np.sum(np.abs(d_lam + al * d_w)))  # noqa: E731
    for al, lams, key in ((1.0, [1e-5, 1e-4, 1e-3, 1e-2, 0.068, 0.1], "alpha1"),
                          (1.90, [1e-3], "edge"), (1.94, [1e-3, 1e-4], "edge"), (1.98, [1e-3, 1e-4], "edge"),
                          (2.02, [1e-3], "edge")):
        for lam in lams:
            t0 = time.time()
            w = al * lam * u
            r = solve(I, lam, w, M=M)
            M = r["M"]
            a, x, ce = r["a"], r["x"], r["cert"]
            e = err_rate(I, a, x)
            row = dict(alpha=al, lam=lam, n=len(a), x=x.tolist(), a=a.tolist(), ok=ce["ok"], S=ce["S"],
                       S_far=ce["S_far"], gap=ce["gap"], kkt=ce["kkt_res"], err=e, pred=pred(lam, al),
                       ratio=(e / pred(lam, al)) if e is not None else None, w_H0inv=I.nH0inv(w),
                       time_s=time.time() - t0)
            out[key].append(row)
            print(f"   alpha={al} lam={lam:.0e}: n={len(a)} ok={ce['ok']} S-1={ce['S'] - 1:+.1e} gap={ce['gap']:.1e} "
                  f"error={e} first order={pred(lam, al):.4e} ({row['time_s']:.1f}s)", flush=True)
    # edge of the three-spike solution by bisection on alpha (continuation of the KKT point in alpha)
    for lam in (1e-3, 1e-4):
        lo, hi = 1.5, 2.5
        a, x = I.a.copy(), I.xs.copy()
        a, x, _ = newton_J(I, lam, 1.5 * lam * u, a, x)
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            w = mid * lam * u
            a2, x2, info = newton_J(I, lam, w, a, x)
            s, xs_ = sup_off(I, lam, w, a2, x2)
            if s <= 1.0 and len(a2) == 3:
                lo, a, x = mid, a2, x2
            else:
                hi = mid
        out["bisection"][str(lam)] = dict(alpha_edge=0.5 * (lo + hi), x_touch=xs_)

    a1 = {r["lam"]: r for r in out["alpha1"]}
    report("rate", "first-order line of Figure 2(a), w = lambda u", "24.68 lambda", f"{fo['coef_alpha1']:.6f}",
           f"{fo['coef_alpha1']:.2f}" == "24.68")
    three = [l for l in (1e-5, 1e-4, 1e-3, 1e-2, 0.068) if a1[l]["n"] == 3 and a1[l]["ok"]]
    report("rate", "three spikes, certified, for 1e-5 <= lambda <= 0.068", "yes",
           f"{len(three)}/5; n = {a1[0.1]['n']} at 0.1", len(three) == 5)
    slope = float(np.log10(a1[1e-3]["err"] / a1[1e-5]["err"]) / 2)
    report("rate", "slope of the error on [1e-5, 1e-3]", "0.998", f"{slope:.4f}", f"{slope:.3f}" == "0.998")
    rat = [a1[l]["ratio"] for l in (1e-5, 1e-4, 1e-3)]
    report("rate", "error / first order at lambda = 1e-5, 1e-4, 1e-3", "within 1 %",
           ", ".join(f"{v:.5f}" for v in rat), max(abs(v - 1) for v in rat) < 0.01)
    obs = max(a1[l]["err"] / (a1[l]["lam"] + a1[l]["w_H0inv"]) for l in (1e-5, 1e-4, 1e-3, 1e-2, 0.068))
    report("rate", "error / (lambda + ||w||): w = 0 as lambda -> 0; w = lambda u", "at most 24.5",
           f"{fo['coef_alpha0']:.3f}; {obs:.3f}", max(fo["coef_alpha0"], obs) <= 24.5)
    report("rate", "first-order edge ||w||_{H_0^{-1}} / lambda (Figure 2(b))", "1.96", f"{fo['beta_c']:.6f}",
           f"{fo['beta_c']:.2f}" == "1.96")
    be = out["bisection"]["0.001"]["alpha_edge"]
    report("rate", "edge by bisection at lambda = 1e-3", "(1.96)", f"{be:.5f}", f"{be:.2f}" == "1.96")
    below = [r for r in out["edge"] if r["alpha"] < 1.96]
    above = [r for r in out["edge"] if r["alpha"] > 1.96]
    report("rate", "three spikes below the line, more above (alpha 1.90..2.02)", "yes",
           f"{[r['n'] for r in below]} | {[r['n'] for r in above]}",
           all(r["n"] == 3 and r["ok"] for r in below) and all(r["n"] > 3 and r["ok"] for r in above))
    sols = out["alpha1"] + out["edge"]
    report("rate", "these solutions: gap and certificate - 1", "< 1e-15, < 1e-11",
           f"{max(r['gap'] for r in sols):.1e}, {max(r['S'] - 1 for r in sols):.1e}",
           max(r["gap"] for r in sols) < 1e-15 and max(r["S"] - 1 for r in sols) < 1e-11 and all(r["ok"] for r in sols))
    stored = load(Path(args.data) / "certified_path.json")
    if stored is not None:
        rows = [r for r in stored["rows"] if not r.get("skipped")]
        diffs = []
        for lam in (1e-5, 1e-4, 1e-3, 1e-2):
            j = int(np.argmin([abs(np.log(r["lam"] / lam)) for r in rows]))
            diffs.append(abs(rows[j]["err"] - a1[lam]["err"]) / a1[lam]["err"])
        report("rate", "error against the stored solutions of Figure 2(a)", "(same)", f"rel. diff {max(diffs):.1e}",
               max(diffs) < 1e-6)
    return out


# ================================================================================ amplitude
C_AMPLITUDE = (1.0, 1.38, 1.4, 1.41, 1.415, 1.416, 1.417, 1.418, 1.419, 1.42, 1.45, 1.5, 1.6, 1.7, 1.8, 1.9, 2.5, 3.2)


def merged_alternative(inst, lam, w, a, x):
    """For each adjacent same-sign pair, merge it (mass-weighted) and re-solve the KKT system by Newton: the
    certificate of the merged point exceeds 1, which shows that the pair, not one spike, is the solution."""
    out = []
    for i in range(len(x) - 1):
        if np.sign(a[i]) != np.sign(a[i + 1]):
            continue
        am = a[i] + a[i + 1]
        xm = (abs(a[i]) * x[i] + abs(a[i + 1]) * x[i + 1]) / (abs(a[i]) + abs(a[i + 1]))
        a2 = np.r_[a[:i], am, a[i + 2:]]
        x2 = np.r_[x[:i], xm, x[i + 2:]]
        a3, x3, info = newton_J(inst, lam, w, a2, x2)
        ce = certify(inst, lam, w, a3, x3)
        out.append(dict(pair=[float(x[i]), float(x[i + 1])], merged_x=float(xm), n=len(a3), S=ce["S"],
                        ok=ce["ok"], J_minus_J_sol=ce["J"] - inst.J(a, x, lam, w)))
    return out


def part_amplitude(args):
    lam = 1e-3
    base = Inst(c=1.0)
    c0 = ls_certificate(base)
    marg = margins_eta0(base, c0, r0=1.0)
    out = dict(lam=lam, margins=marg, rows=[])
    for c in C_AMPLITUDE:
        t0 = time.time()
        I = Inst(c=c)
        w = np.zeros(I.N)
        r = solve(I, lam, w)
        a, x, ce = r["a"], r["x"], r["cert"]
        sides = localization_sides(I, lam, w, a, x, c0, marg)
        alt = merged_alternative(I, lam, w, a, x) if ce["ok"] else []
        out["rows"].append(dict(c=c, bstar=I.bstar, n=len(a), x=x.tolist(), a=a.tolist(), ok=ce["ok"], S=ce["S"],
                                gap=ce["gap"], kkt=ce["kkt_res"], pairs=ce["pairs"], sides=sides,
                                merged_alternatives=alt, time_s=time.time() - t0))
        print(f"   c={c:.3f} b*={I.bstar:.4f}: n={len(a)} ok={ce['ok']} S-1={ce['S'] - 1:+.1e} gap={ce['gap']:.1e} "
              f"right/left={sides['ratio']:.3g} merged pairs certified: {[al['ok'] for al in alt]} "
              f"({time.time() - t0:.1f}s)", flush=True)
    rows = {r["c"]: r for r in out["rows"]}
    report("amplitude", "three spikes at b* = 3.4953 (c = 1.416)", "3", f"{rows[1.416]['n']} (b* {rows[1.416]['bstar']:.4f})",
           rows[1.416]["n"] == 3 and f"{rows[1.416]['bstar']:.4f}" == "3.4953")
    report("amplitude", "a fourth spike before b* = 3.4978 (c = 1.417)", "4",
           f"{rows[1.417]['n']} (b* {rows[1.417]['bstar']:.4f}, x = {min(rows[1.417]['x']):.5f})",
           rows[1.417]["n"] == 4 and f"{rows[1.417]['bstar']:.4f}" == "3.4978")
    counts = [(r["bstar"], r["n"]) for r in out["rows"] if r["c"] >= 1.417]
    seq = [n for _, n in counts]
    report("amplitude", "then four, five, six spikes as b* grows", "4, 5, 6",
           ", ".join(str(n) for n in sorted(set(seq))), seq == sorted(seq) and sorted(set(seq)) == [4, 5, 6])
    six = min(b for b, n in counts if n == 6)
    report("amplitude", "six spikes (two near each spike of mu*) from b* =", "4.69", f"{six:.4f}", f"{six:.2f}" == "4.69")
    r3 = [r["sides"]["ratio"] for r in out["rows"] if r["n"] == 3]
    report("amplitude", "right side / left side while three spikes", "about 1e8",
           f"{min(r3):.2e} .. {max(r3):.2e}", min(r3) > 5e7 and max(r3) < 5e8)
    big = [r["sides"]["ratio"] for r in out["rows"] if round(r["bstar"], 2) >= 3.95]   # from b* = 3.9495 (c = 1.6)
    report("amplitude", "right side / left side for b* >= 3.95", "8 to 34", f"{min(big):.2f} .. {max(big):.2f}",
           f"{min(big):.0f}" == "8" and f"{max(big):.0f}" == "34")
    report("amplitude", "no mass of the solution outside the balls B_i", "none",
           f"far mass {max(r['sides']['far_mass'] for r in out['rows']):.0e}",
           all(r["sides"]["far_mass"] == 0 for r in out["rows"]))
    report("amplitude", "bound applies: domain and J(mu_hat) <= J(mu*)", "yes",
           f"{all(r['sides']['in_dom'] for r in out['rows'])}, "
           f"min J* - J = {min(r['sides']['J_star_minus_J_hat'] for r in out['rows']):.1e}",
           all(r["sides"]["in_dom"] and r["sides"]["J_star_minus_J_hat"] >= 0 for r in out["rows"]))
    report("amplitude", "these solutions: gap and certificate - 1", "< 1e-15, < 1e-11",
           f"{max(r['gap'] for r in out['rows']):.1e}, {max(r['S'] - 1 for r in out['rows']):.1e}",
           max(r["gap"] for r in out["rows"]) < 1e-15 and max(r["S"] - 1 for r in out["rows"]) < 1e-11
           and all(r["ok"] for r in out["rows"]))
    stored = load(Path(args.data) / "certified_amplitude.json")
    if stored is not None:
        st = {r["c"]: r for r in stored["rows"]}
        common = [c for c in C_AMPLITUDE if c in st]
        same_n = all(st[c]["n"] == rows[c]["n"] for c in common)
        dx = max(float(np.max(np.abs(np.array(st[c]["x"]) - np.array(rows[c]["x"])))) for c in common
                 if st[c]["n"] == rows[c]["n"])
        report("amplitude", f"against the stored solutions of Figure 1(b) ({len(common)} amplitudes)", "(same)",
               f"same counts {same_n}, max |dx| {dx:.1e}", same_n and dx < 1e-6)
    return out


PARTS = dict(threshold=part_threshold, constants=part_constants, rate=part_rate, amplitude=part_amplitude)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("parts", nargs="*", help="parts to run: " + ", ".join(PARTS) + " (default: all)")
    ap.add_argument("--data", default=str(HERE.parent / "data"), help="folder of the stored data")
    ap.add_argument("--out", default=str(HERE.parent / "out"), help="folder for the full outputs")
    args = ap.parse_args()
    for name in args.parts:
        if name not in PARTS:
            ap.error(f"unknown part {name!r}; choose among {', '.join(PARTS)}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for name in (args.parts or list(PARTS)):
        t0 = time.time()
        print(f"== {name}", flush=True)
        res = PARTS[name](args)
        res["time_s"] = time.time() - t0
        (Path(args.out) / f"check_{name}.json").write_text(json.dumps(res, indent=1, default=float))
        print(f"== {name}: {time.time() - t0:.0f} s", flush=True)
    bad = [r for r in ROWS if not r[4]]
    print(f"\n{len(ROWS) - len(bad)} of {len(ROWS)} numbers agree with the paper.")
    for r in bad:
        print("  DIFFERS:", r[0], r[1], "paper", r[2], "check", r[3])

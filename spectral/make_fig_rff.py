"""Statistics and figure from saved runs of run_rff_sweep.py.

Reads one or several `<tag>_runs_detail.json` files (merged by n, duplicates by (n, rep) removed), recomputes the
cluster metric from the stored active particles and checks it against the stored values, then prints the
detection rate, the position error conditional on detecting every spike (mean and 95 % CI over the draws), the
power-law fit on the sizes where every draw detects every spike (bootstrap 95 % CI on the slope), and saves the
figure of the campaign (not in the paper).

Usage:
    python make_fig_rff.py --detail OUT/rff_runs_detail.json [more files] --params OUT/rff_params.json \
        --fig OUT/fig_rff_rate_ci.pdf --summary OUT/rff_merged_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))  # the gbl package at the repository root
from gbl import cluster_recovery_error  # noqa: E402


def load_runs(files):
    runs_by_n = {}
    seen = set()
    for f in files:
        R = json.load(open(f))
        for n_str, runs in R.items():
            for r in runs:
                key = (int(n_str), r["rep"])
                if key in seen:
                    continue
                seen.add(key)
                runs_by_n.setdefault(int(n_str), []).append(r)
    return dict(sorted(runs_by_n.items()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", nargs="+", required=True)
    ap.add_argument("--params", required=True, help="the <tag>_params.json of (one of) the runs; spikes, amplitudes, cluster radius")
    ap.add_argument("--fig", default=None)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--n_boot", type=int, default=4000)
    args = ap.parse_args(argv)

    P = json.load(open(args.params))
    spikes = torch.tensor(P["spikes"]).unsqueeze(-1)
    amps = torch.tensor(P["amps_effective"])
    signs = torch.tensor(P["signs"])
    radius = P["cluster_radius_effective"]
    thr = P["activity_threshold"]

    runs_by_n = load_runs(args.detail)
    n_grid = list(runs_by_n.keys())
    pos, missed, amp_err, gaps = {}, {}, {}, {}
    for n, runs in runs_by_n.items():
        pos[n], missed[n], amp_err[n], gaps[n] = [], [], [], []
        for r in runs:
            a = torch.tensor(r["active_amp"], dtype=torch.float32)
            S = types.SimpleNamespace(amplitudes=a.abs(), signs=torch.sign(a),
                                      positions=torch.tensor(r["active_pos"], dtype=torch.float32).reshape(-1, 1))
            err = cluster_recovery_error(S, spikes, amps, signs, cluster_radius=radius, activity_threshold=thr)
            assert abs(err["pos_err"] - r["pos_err"]) < 1e-5 and abs(err["amp_err"] - r["amp_err"]) < 1e-4, (n, r["rep"])
            pos[n].append(r["pos_err"]); missed[n].append(err["n_missed"]); amp_err[n].append(r["amp_err"]); gaps[n].append(r["gap"])
    total = sum(len(v) for v in pos.values())
    print(f"loaded {total} runs; recomputed errors match the stored ones")

    z95 = 1.96
    ns = np.array(n_grid, dtype=float)
    det_rate = np.array([np.mean(np.array(missed[n]) == 0) for n in n_grid])
    pos_ok = {n: np.array([e for e, m in zip(pos[n], missed[n]) if m == 0]) for n in n_grid}
    pos_ok_mean = np.array([pos_ok[n].mean() if len(pos_ok[n]) else np.nan for n in n_grid])
    pos_ok_ci = np.array([z95 * pos_ok[n].std(ddof=1) / math.sqrt(len(pos_ok[n])) if len(pos_ok[n]) > 1 else np.nan for n in n_grid])
    amp_mean = np.array([np.mean(amp_err[n]) for n in n_grid])
    out = dict(n_grid=n_grid, n_runs={str(n): len(pos[n]) for n in n_grid},
               detection_rate=dict(zip(map(str, n_grid), det_rate.tolist())),
               pos_err_found_mean=dict(zip(map(str, n_grid), pos_ok_mean.tolist())),
               pos_err_found_ci95=dict(zip(map(str, n_grid), pos_ok_ci.tolist())),
               amp_err_mean=dict(zip(map(str, n_grid), amp_mean.tolist())),
               gap_max=dict(zip(map(str, n_grid), [max(gaps[n]) for n in n_grid])))
    print("detection rate by n:", dict(zip(n_grid, np.round(det_rate, 3))))
    print("conditional position mean by n: " + ", ".join(f"{n}: {m:.4f} +/- {c:.4f} ({r:.0%} found)"
                                                         for n, m, c, r in zip(n_grid, pos_ok_mean, pos_ok_ci, det_rate)))
    print("max final FY gap by n: " + ", ".join(f"{n}: {max(gaps[n]):.1e}" for n in n_grid))

    full = det_rate == 1.0
    slope_full = intercept_full = None
    if full.sum() >= 2:
        slope_full, intercept_full = np.polyfit(np.log(ns[full]), np.log(pos_ok_mean[full]), 1)
        rng = np.random.default_rng(1)
        boot = [np.polyfit(np.log(ns[full]),
                           np.log([rng.choice(pos_ok[n], len(pos_ok[n])).mean() for n, f in zip(n_grid, full) if f]), 1)[0]
                for _ in range(args.n_boot)]
        ci = np.percentile(boot, [2.5, 97.5])
        out.update(slope_full_detection=float(slope_full), slope_ci95=[float(ci[0]), float(ci[1])],
                   slope_fit_sizes=[int(v) for v in ns[full]])
        print(f"slope on sizes where every draw finds every spike {[int(v) for v in ns[full]]}: {slope_full:.3f}, "
              f"bootstrap 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
    else:
        print("fewer than two sizes with full detection: no slope fit")

    if args.summary:
        Path(args.summary).write_text(json.dumps(out, indent=1))
        print("saved", args.summary)

    if args.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 1, figsize=(6.4, 4.0))
        ok = ~np.isnan(pos_ok_mean)
        if np.any(~np.isnan(pos_ok_ci)):
            ax.fill_between(ns[ok], np.nan_to_num(pos_ok_mean - pos_ok_ci)[ok], np.nan_to_num(pos_ok_mean + pos_ok_ci)[ok],
                            color="C0", alpha=0.20, label="95% CI on the mean")
        ax.plot(ns[ok], pos_ok_mean[ok], "o-", color="C0", linewidth=2, markersize=6, label="position error, runs finding all spikes")
        if slope_full is not None:
            ax.plot(ns[full], np.exp(intercept_full) * ns[full] ** slope_full, color="0.25", linestyle="--", linewidth=1.5,
                    label=rf"fit on $n \geq {int(ns[full][0])}$, slope ${slope_full:.2f}$")
        if ok.sum() >= 1:
            ax.plot(ns, pos_ok_mean[ok][-1] * np.sqrt(ns[ok][-1] / ns), color="C3", linestyle=":", linewidth=2, label=r"reference slope $-1/2$")
        for n_, m_, r_ in zip(ns, pos_ok_mean, det_rate):
            if not np.isnan(m_):
                ax.annotate((f"{r_:.0%}" if round(100 * r_, 6) == round(100 * r_) else f"{r_:.1%}"), (n_, m_), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color="C0")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("sample size $n$")
        ax.set_ylabel(r"$\sum_j |\hat x_j - x_j^\star|$ (cluster-aggregated)")
        ax.set_title(rf"spectral design, $\kappa_\Psi = {P['kappa_psi']}$, $\|a\|_1 = {P['l1_mass']:.3g}$", fontsize=9)
        ax.grid(True, which="both", alpha=0.3); ax.legend(loc="lower left", fontsize=8)
        fig.tight_layout()
        fig.savefig(args.fig)
        print("saved", args.fig)


if __name__ == "__main__":
    main()

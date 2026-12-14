"""Rate sweep for the empirical logistic GBL with the spectral design (random Fourier features).

Adapted from the rate sweep of the first version of Paper II (Gaussian design, in `experiments.py`).
Same algorithm (CPGD = ConicOptimizer + MirrorRetraction from the companion package), same
seeds (sample seed 314 + rep, particle seed 42 + rep), same metric (cluster_recovery_error), same
Fenchel-Young gap certificate (FYTracker). Only the design and the atoms change: see rff_gbl.py.

Usage (run from this folder, without `python -I`):
    python run_rff_sweep.py --n_grid 500 --n_reps 3 --T 300 --tag smoke --out OUTDIR
All parameters are logged in OUTDIR/<tag>_params.json; per-run raw output in OUTDIR/<tag>_runs_detail.json;
per-n statistics in OUTDIR/<tag>_summary.json. Progress and raw numbers are printed to stdout.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "5")
os.environ.setdefault("MKL_NUM_THREADS", "5")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "5")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "5")

import numpy as np
import torch

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))  # the gbl package at the repository root

from gbl import ConicOptimizer, FYTracker, MirrorRetraction, cluster_recovery_error, initialize_gaussian_particles  # noqa: E402
from rff_gbl import (BoxMirrorRetraction, LogisticRFFBlasso, fisher_rao_unit, logit_sup_norm,  # noqa: E402
                     sample_logistic_rff, sinc4_model_kernel)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # ground truth
    p.add_argument("--spikes", type=float, nargs="+", default=[0.20, 0.50, 0.80])
    p.add_argument("--amps", type=float, nargs="+", default=[1.5, 1.5, 1.0], help="non-negative amplitudes (paper: 1.5 1.5 1.0)")
    p.add_argument("--signs", type=float, nargs="+", default=[+1.0, -1.0, +1.0])
    p.add_argument("--amp_scale", type=float, default=1.0,
                   help="multiplies --amps; 0.25 gives ||a||_1 = 1 for the paper amplitudes (b* = sqrt2)")
    # design
    p.add_argument("--kappa_psi", type=float, default=0.03, help="resolution of the sinc-4 spectrum (omega in [-1/kappa_psi, 1/kappa_psi])")
    # sweep
    p.add_argument("--n_grid", type=int, nargs="+", default=[500, 1000, 2000, 5000, 10000])
    p.add_argument("--n_reps", type=int, default=200)
    p.add_argument("--rep_start", type=int, default=0,
                   help="first draw index; draws rep_start .. rep_start + n_reps - 1 (to split a campaign across processes)")
    p.add_argument("--lam_c", type=float, default=0.7, help="lambda_n = lam_c / sqrt(n)")
    p.add_argument("--T", type=int, default=10_000, help="max CPGD iterations")
    # CPGD
    p.add_argument("--n_particles", type=int, default=60)
    p.add_argument("--eta_w", type=float, default=0.10, help="weight (mirror) step alpha")
    p.add_argument("--eta", type=float, default=0.05, help="position step beta")
    p.add_argument("--weight_scale", type=float, default=5.0, help="initial weights = weight_scale / n_particles")
    p.add_argument("--init_domain", type=float, nargs=2, default=[0.0, 1.0])
    p.add_argument("--clamp_positions", action=argparse.BooleanOptionalAction, default=True,
                   help="project particle positions on X = [0, 1] after each step (CPGD on M(X)); "
                        "--no-clamp_positions reproduces the unconstrained positions of the paper's Gaussian run")
    # certificate / early stopping
    p.add_argument("--check_every", type=int, default=500, help="iterations between Fenchel-Young gap evaluations")
    p.add_argument("--gap_tol", type=float, default=0.0, help="stop when the FY gap <= gap_tol (0 = never stop early, as in the paper)")
    p.add_argument("--grid_points", type=int, default=1001, help="grid on X = [0, 1] for sup_x |eta(x)|")
    # metric
    p.add_argument("--cluster_radius", type=float, default=None, help="default 4 * kappa_psi (about the half width at half max of sinc^4)")
    p.add_argument("--activity_threshold", type=float, default=1e-3)
    # seeds
    p.add_argument("--seed_sample", type=int, default=314, help="sample seed = seed_sample + rep")
    p.add_argument("--seed_particles", type=int, default=42, help="particle seed = seed_particles + rep")
    # io
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--tag", type=str, default="rff")
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])
    return p.parse_args(argv)


def run_one(n, rep, args, spikes_t, amps_t, signs_t, lam_n, grid, cluster_radius):
    """One draw: sample, CPGD, certificate checks, metric. Returns a JSON-serialisable dict."""
    t0 = time.perf_counter()
    sample = sample_logistic_rff(spikes_t, amps_t, signs_t, kappa_psi=args.kappa_psi,
                                 n_samples=n, seed=args.seed_sample + rep)
    problem = LogisticRFFBlasso(kappa=lam_n, design_points=sample.design_points, y=sample.y, kappa_psi=args.kappa_psi)
    particles = initialize_gaussian_particles(n_particles=args.n_particles, domain=tuple(args.init_domain), dim=1,
                                              seed=args.seed_particles + rep, signed=True, weight_scale=args.weight_scale)
    retraction = BoxMirrorRetraction(0.0, 1.0) if args.clamp_positions else MirrorRetraction()
    opt = ConicOptimizer(particles=particles, alpha=args.eta_w, beta=args.eta, retraction=retraction)
    tracker = FYTracker(problem=problem, grid=grid, activity_threshold=args.activity_threshold)

    gap_trace = []
    T_stop = args.T
    k = 0
    while k < args.T:
        ev = problem(particles)
        ev.Jp_backward
        opt.step()
        k += 1
        if k % args.check_every == 0 or k == args.T:
            rec = tracker.record(k, particles, lam=lam_n)
            gap_trace.append(dict(it=k, delta=float(rec.delta), L_F=float(rec.L_F), L_R=float(rec.L_R),
                                  tau=float(rec.tau_k), sup_eta=float(rec.sup_norm_eta), F=float(rec.F_val),
                                  TV=float(rec.TV), n_active=int(rec.n_active)))
            if not math.isfinite(rec.delta):
                T_stop = k
                break
            if args.gap_tol > 0 and rec.delta <= args.gap_tol:
                T_stop = k
                break
    if not gap_trace or gap_trace[-1]["it"] != k:
        rec = tracker.record(k, particles, lam=lam_n)
        gap_trace.append(dict(it=k, delta=float(rec.delta), L_F=float(rec.L_F), L_R=float(rec.L_R),
                              tau=float(rec.tau_k), sup_eta=float(rec.sup_norm_eta), F=float(rec.F_val),
                              TV=float(rec.TV), n_active=int(rec.n_active)))
    final = gap_trace[-1]

    err = cluster_recovery_error(particles, spikes_t, amps_t, signs_t,
                                 cluster_radius=cluster_radius, activity_threshold=args.activity_threshold)
    with torch.no_grad():
        m = particles.amplitudes.detach() > args.activity_threshold
        active_pos = particles.positions[m].detach().reshape(-1).tolist()
        active_amp = (particles.amplitudes[m] * particles.signs[m].float()).detach().tolist()
    elapsed = time.perf_counter() - t0
    return dict(
        n=n, rep=rep, seed_sample=args.seed_sample + rep, seed_particles=args.seed_particles + rep,
        lambda_n=lam_n, T_stop=T_stop, elapsed_s=elapsed,
        gap=final["delta"], tau=final["tau"], sup_eta=final["sup_eta"], F_final=final["F"], TV_final=final["TV"],
        n_active=int(m.sum()), active_pos=active_pos, active_amp=active_amp,
        cluster_amps=[float(v) for v in err["cluster_amps"]], cluster_pos=[float(v) for v in err["cluster_pos"]],
        spurious_mass=float(err["spurious_mass"]), pos_err=float(err["pos_err"]), amp_err=float(err["amp_err"]),
        n_missed=int(err["n_missed"]), missed=list(err["missed"]),
        frac_y_plus=float((sample.y > 0).float().mean()), p_star_min=float(sample.p_star.min()),
        p_star_max=float(sample.p_star.max()),
        gap_trace=gap_trace,
    )


def summarize(runs_by_n, n_grid):
    """Per-n statistics; the position error is read conditionally on detecting every spike (as in the sweep of experiments.py)."""
    z95 = 1.96
    summary = {}
    for n in n_grid:
        runs = runs_by_n[n]
        pos = np.array([r["pos_err"] for r in runs])
        amp = np.array([r["amp_err"] for r in runs])
        gaps = np.array([r["gap"] for r in runs])
        missed = np.array([r["n_missed"] for r in runs])
        ok = missed == 0
        times = np.array([r["elapsed_s"] for r in runs])
        s = dict(
            n_runs=len(runs), detection_rate=float(ok.mean()), n_all_found=int(ok.sum()),
            pos_err_all_mean=float(pos.mean()), amp_err_mean=float(amp.mean()),
            amp_err_ci95=float(z95 * amp.std(ddof=1) / math.sqrt(len(amp))) if len(amp) > 1 else None,
            gap_max=float(gaps.max()), gap_median=float(np.median(gaps)),
            spurious_mass_mean=float(np.mean([r["spurious_mass"] for r in runs])),
            n_active_mean=float(np.mean([r["n_active"] for r in runs])),
            T_stop_mean=float(np.mean([r["T_stop"] for r in runs])),
            time_per_run_s_mean=float(times.mean()), time_per_run_s_total=float(times.sum()),
        )
        if ok.sum() > 0:
            s["pos_err_found_mean"] = float(pos[ok].mean())
            s["pos_err_found_ci95"] = float(z95 * pos[ok].std(ddof=1) / math.sqrt(ok.sum())) if ok.sum() > 1 else None
        else:
            s["pos_err_found_mean"] = None
            s["pos_err_found_ci95"] = None
        summary[str(n)] = s
    # power-law fit on the sizes where every run finds every spike (same rule as the sweep of experiments.py)
    ns = np.array(n_grid, dtype=float)
    full = np.array([summary[str(n)]["detection_rate"] == 1.0 for n in n_grid])
    if full.sum() >= 2:
        y = np.array([summary[str(n)]["pos_err_found_mean"] for n in n_grid])
        slope, intercept = np.polyfit(np.log(ns[full]), np.log(y[full]), 1)
        summary["slope_pos_full_detection"] = float(slope)
        summary["slope_fit_sizes"] = [int(v) for v in ns[full]]
    else:
        summary["slope_pos_full_detection"] = None
        summary["slope_fit_sizes"] = [int(v) for v in ns[full]]
    return summary


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float64 if args.dtype == "float64" else torch.float32)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    spikes_t = torch.tensor(args.spikes).unsqueeze(-1)
    amps_t = torch.tensor(args.amps) * args.amp_scale
    signs_t = torch.tensor(args.signs)
    cluster_radius = args.cluster_radius if args.cluster_radius is not None else 4.0 * args.kappa_psi
    grid = torch.linspace(0.0, 1.0, args.grid_points).unsqueeze(-1)

    signed = (signs_t * amps_t).tolist()
    spacing = float(np.diff(np.sort(args.spikes)).min())
    params = dict(
        vars(args),
        amps_effective=amps_t.tolist(), signed_amps=signed, l1_mass=float(amps_t.sum()),
        b_star=logit_sup_norm(args.spikes, signed, args.kappa_psi),
        fisher_rao_unit=fisher_rao_unit(args.kappa_psi), min_spacing=spacing,
        min_spacing_fr_units=spacing / fisher_rao_unit(args.kappa_psi),
        rho_at_min_spacing=float(sinc4_model_kernel(spacing, args.kappa_psi)),
        cluster_radius_effective=cluster_radius,
        torch=torch.__version__, numpy=np.__version__, python=platform.python_version(), machine=platform.machine(),
        threads=torch.get_num_threads(), started=time.strftime("%Y-%m-%d %H:%M:%S %z"),
    )
    (out / f"{args.tag}_params.json").write_text(json.dumps(params, indent=1))
    print("PARAMS " + json.dumps(params))

    runs_by_n = {n: [] for n in args.n_grid}
    t_all = time.perf_counter()
    for n in args.n_grid:
        lam_n = args.lam_c / math.sqrt(n)
        for rep in range(args.rep_start, args.rep_start + args.n_reps):
            r = run_one(n, rep, args, spikes_t, amps_t, signs_t, lam_n, grid, cluster_radius)
            runs_by_n[n].append(r)
            print(f"RUN n={n} rep={rep} seeds=({r['seed_sample']},{r['seed_particles']}) T_stop={r['T_stop']} "
                  f"time={r['elapsed_s']:.1f}s gap={r['gap']:.3e} tau={r['tau']:.3f} sup_eta={r['sup_eta']:.3f} "
                  f"F={r['F_final']:.4f} TV={r['TV_final']:.3f} n_active={r['n_active']} "
                  f"cluster_pos={[round(v, 4) for v in r['cluster_pos']]} cluster_amps={[round(v, 3) for v in r['cluster_amps']]} "
                  f"spurious={r['spurious_mass']:.3e} pos_err={r['pos_err']:.4f} amp_err={r['amp_err']:.4f} n_missed={r['n_missed']}",
                  flush=True)
            # save after every run so that progress survives an interruption
            (out / f"{args.tag}_runs_detail.json").write_text(json.dumps({str(k): v for k, v in runs_by_n.items()}))
        s = summarize(runs_by_n, [m for m in args.n_grid if runs_by_n[m]])[str(n)]
        print(f"SUMMARY n={n} lambda_n={lam_n:.4f} detection_rate={s['detection_rate']:.3f} "
              f"pos_err_found_mean={s['pos_err_found_mean']} amp_err_mean={s['amp_err_mean']:.4f} "
              f"gap_max={s['gap_max']:.2e} time/run={s['time_per_run_s_mean']:.1f}s", flush=True)

    summary = summarize(runs_by_n, args.n_grid)
    summary["total_wall_time_s"] = time.perf_counter() - t_all
    (out / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=1))
    print("FINAL " + json.dumps(summary))


if __name__ == "__main__":
    main()

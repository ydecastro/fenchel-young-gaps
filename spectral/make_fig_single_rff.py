"""Single draw of the spectral (random Fourier feature) empirical logistic GBL: Figure 1 of Paper II (Section 3.4),
outside the theory of the paper.

Two panels (figs/fig_logistic_spectral_single.pdf):
  (a) the objective J(mu_k) = F_n(Phi mu_k) + lambda_n ||mu_k||_TV and the lower bound J(mu_k) - Delta_k along CPGD,
      where Delta_k = L_F + lambda_n L_R is the Fenchel-Young gap at the rescaled dual (FYTracker of the companion
      package); the optimal value lies in the band between the two curves;
  (b) the recovered measure, aggregated per cluster of radius 4 kappa_Psi around each spike, against the truth.

Defaults = the configuration of run_campaign.sh, draw 0: kappa_Psi = 0.010 (spacing 0.30 =
8.66 Fisher-Rao units), amp_scale 0.20 (||a||_1 = 0.8), position step 0.0167, T = 20000, n = 2000, lambda_n = 0.7/sqrt(n),
seeds 314 (sample) and 42 (particles). Same sampler, problem, optimizer, retraction and metric as run_rff_sweep.py; the
only difference is the recording schedule of the gap (log-spaced iterations plus every --check_every), for the log axis.

Usage (run from this folder, without `python -I`, one thread):
    OMP_NUM_THREADS=1 nice -n 15 python make_fig_single_rff.py --out OUTDIR
Writes OUTDIR/fig_single_inside_n{n}.pdf and OUTDIR/fig_single_inside_n{n}.json (the trace and the final numbers);
n = 2000 by default.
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

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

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
    # ground truth (as run_rff_sweep.py)
    p.add_argument("--spikes", type=float, nargs="+", default=[0.20, 0.50, 0.80])
    p.add_argument("--amps", type=float, nargs="+", default=[1.5, 1.5, 1.0])
    p.add_argument("--signs", type=float, nargs="+", default=[+1.0, -1.0, +1.0])
    p.add_argument("--amp_scale", type=float, default=0.20, help="inside the hypotheses: ||a||_1 = 0.8")
    p.add_argument("--kappa_psi", type=float, default=0.010, help="inside the hypotheses: spacing 8.66 Fisher-Rao units")
    # the draw
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--rep", type=int, default=0, help="draw index: seeds = seed_sample + rep, seed_particles + rep")
    p.add_argument("--lam_c", type=float, default=0.7, help="lambda_n = lam_c / sqrt(n)")
    p.add_argument("--T", type=int, default=20_000)
    # CPGD (as run_campaign_inside.sh)
    p.add_argument("--n_particles", type=int, default=60)
    p.add_argument("--eta_w", type=float, default=0.10)
    p.add_argument("--eta", type=float, default=0.0167, help="position step scaled with the kernel width")
    p.add_argument("--weight_scale", type=float, default=5.0)
    p.add_argument("--init_domain", type=float, nargs=2, default=[0.0, 1.0])
    p.add_argument("--clamp_positions", action=argparse.BooleanOptionalAction, default=True)
    # certificate recording
    p.add_argument("--check_every", type=int, default=500, help="regular recording of the gap, on top of the log-spaced points")
    p.add_argument("--n_log_points", type=int, default=120, help="log-spaced recording iterations between 1 and T")
    p.add_argument("--grid_points", type=int, default=1001)
    # metric
    p.add_argument("--cluster_radius", type=float, default=None, help="default 4 kappa_psi")
    p.add_argument("--activity_threshold", type=float, default=1e-3)
    # seeds
    p.add_argument("--seed_sample", type=int, default=314)
    p.add_argument("--seed_particles", type=int, default=42)
    # io
    p.add_argument("--out", type=str, default=str(HERE / "out"))
    p.add_argument("--name", type=str, default=None, help="output basename; default fig_single_inside_n{n}")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])
    # figure
    p.add_argument("--plot_from", type=int, default=100,
                   help="first iteration shown in panel (a); the first iterations have a wide band that hides its closing. "
                        "The JSON keeps the whole trace.")
    p.add_argument("--from_json", type=str, default=None, help="redraw the figure from a saved JSON, without recomputing")
    args = p.parse_args(argv)
    if args.name is None:
        args.name = f"fig_single_inside_n{args.n}"
    return args


def recording_iterations(T: int, check_every: int, n_log: int) -> set:
    ks = set(np.unique(np.round(np.logspace(0, math.log10(T), n_log)).astype(int)).tolist())
    ks |= set(range(check_every, T + 1, check_every))
    ks.add(T)
    return ks


def run_draw(args):
    """The draw: sample, CPGD with the gap recorded along the way, metric. Same objects as run_rff_sweep.run_one."""
    spikes_t = torch.tensor(args.spikes).unsqueeze(-1)
    amps_t = torch.tensor(args.amps) * args.amp_scale
    signs_t = torch.tensor(args.signs)
    cluster_radius = args.cluster_radius if args.cluster_radius is not None else 4.0 * args.kappa_psi
    grid = torch.linspace(0.0, 1.0, args.grid_points).unsqueeze(-1)
    lam_n = args.lam_c / math.sqrt(args.n)

    t0 = time.perf_counter()
    sample = sample_logistic_rff(spikes_t, amps_t, signs_t, kappa_psi=args.kappa_psi,
                                 n_samples=args.n, seed=args.seed_sample + args.rep)
    problem = LogisticRFFBlasso(kappa=lam_n, design_points=sample.design_points, y=sample.y, kappa_psi=args.kappa_psi)
    particles = initialize_gaussian_particles(n_particles=args.n_particles, domain=tuple(args.init_domain), dim=1,
                                              seed=args.seed_particles + args.rep, signed=True,
                                              weight_scale=args.weight_scale)
    retraction = BoxMirrorRetraction(0.0, 1.0) if args.clamp_positions else MirrorRetraction()
    opt = ConicOptimizer(particles=particles, alpha=args.eta_w, beta=args.eta, retraction=retraction)
    tracker = FYTracker(problem=problem, grid=grid, activity_threshold=args.activity_threshold)

    record_at = recording_iterations(args.T, args.check_every, args.n_log_points)
    tracker.record(0, particles, lam=lam_n)
    for k in range(1, args.T + 1):
        ev = problem(particles)
        ev.Jp_backward
        opt.step()
        if k in record_at:
            rec = tracker.record(k, particles, lam=lam_n)
            if not math.isfinite(rec.delta):
                print(f"non-finite gap at iteration {k}; stopping", flush=True)
                break
    elapsed = time.perf_counter() - t0

    err = cluster_recovery_error(particles, spikes_t, amps_t, signs_t,
                                 cluster_radius=cluster_radius, activity_threshold=args.activity_threshold)
    with torch.no_grad():
        m = particles.amplitudes.detach() > args.activity_threshold
        active_pos = particles.positions[m].detach().reshape(-1).tolist()
        active_amp = (particles.amplitudes[m] * particles.signs[m].float()).detach().tolist()

    trace = [dict(it=r.iteration, J=r.J, delta=r.delta, L_F=r.L_F, L_R=r.L_R, tau=r.tau_k, sup_eta=r.sup_norm_eta,
                  F=r.F_val, TV=r.TV, n_active=r.n_active) for r in tracker.history]
    signed = (signs_t * amps_t).tolist()
    spacing = float(np.diff(np.sort(args.spikes)).min())
    result = dict(
        params=dict(vars(args), lambda_n=lam_n, amps_effective=amps_t.tolist(), signed_amps=signed,
                    l1_mass=float(amps_t.sum()), b_star=logit_sup_norm(args.spikes, signed, args.kappa_psi),
                    fisher_rao_unit=fisher_rao_unit(args.kappa_psi), min_spacing=spacing,
                    min_spacing_fr_units=spacing / fisher_rao_unit(args.kappa_psi),
                    rho_at_min_spacing=float(sinc4_model_kernel(spacing, args.kappa_psi)),
                    cluster_radius_effective=cluster_radius,
                    seed_sample_effective=args.seed_sample + args.rep, seed_particles_effective=args.seed_particles + args.rep,
                    torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                    machine=platform.machine(), threads=torch.get_num_threads(),
                    started=time.strftime("%Y-%m-%d %H:%M:%S %z")),
        elapsed_s=elapsed,
        final=dict(it=trace[-1]["it"], J=trace[-1]["J"], gap=trace[-1]["delta"], L_F=trace[-1]["L_F"], L_R=trace[-1]["L_R"],
                   tau=trace[-1]["tau"], sup_eta=trace[-1]["sup_eta"], F=trace[-1]["F"], TV=trace[-1]["TV"],
                   n_active=int(m.sum()), active_pos=active_pos, active_amp=active_amp,
                   cluster_pos=[float(v) for v in err["cluster_pos"]], cluster_amps=[float(v) for v in err["cluster_amps"]],
                   spurious_mass=float(err["spurious_mass"]), pos_err=float(err["pos_err"]), amp_err=float(err["amp_err"]),
                   n_missed=int(err["n_missed"]), missed=list(err["missed"]),
                   frac_y_plus=float((sample.y > 0).float().mean())),
        trace=trace,
    )
    return result


def make_figure(res: dict, path: Path, plot_from: int = 100):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = res["params"]
    tr = [r for r in res["trace"] if r["it"] >= max(1, plot_from)]
    it = np.array([r["it"] for r in tr], dtype=float)
    J = np.array([r["J"] for r in tr])
    lo = J - np.array([r["delta"] for r in tr])
    fin = res["final"]
    spikes = np.array(P["spikes"])
    truth = np.array(P["signed_amps"])
    lam_str = rf"$\lambda_n = {P['lam_c']}/\sqrt{{n}}$"

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 3.9))

    # (a) J(mu_k) and the lower bound J(mu_k) - Delta_k: the optimal value lies in the band
    ax = axL
    ax.plot(it, J, color="C0", linewidth=2, label=r"$J(\mu_k)$")
    ax.plot(it, lo, color="C3", linewidth=2, label=r"$J(\mu_k) - \Delta_k$")
    ax.fill_between(it, lo, J, color="C0", alpha=0.15,
                    label=r"$J^\star \in [\,J(\mu_k) - \Delta_k,\, J(\mu_k)\,]$")
    ax.set_xscale("log")
    if lo.min() > 0:
        ax.set_yscale("log")
        ax.set_ylim(lo.min() * 0.995, J.max() * 1.005)
    ax.set_xlabel("CPGD iteration $k$")
    ax.set_ylabel("objective value")
    ax.set_title(rf"(a) $J^\star$ bracketed by the FY gap (spectral design, {lam_str})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right")

    # (b) recovered measure, aggregated per cluster, against the truth
    ax = axR
    pos = np.array(fin["active_pos"])
    amp = np.array(fin["active_amp"])
    ax.scatter(spikes, truth, color="C3", marker="*", s=200, zorder=5, label=r"$\mu^\star$ (truth)")
    if pos.size:
        ax.vlines(pos, 0.0, amp, color="C0", linewidth=0.8, alpha=0.35, zorder=2)
        ax.scatter(pos, np.zeros_like(pos), color="C0", s=8, alpha=0.4, zorder=3)
    first = True
    for j in range(len(spikes)):
        if j in fin["missed"]:
            continue
        cx, ca = fin["cluster_pos"][j], fin["cluster_amps"][j]
        ax.vlines(cx, 0.0, ca, color="C0", linewidth=2.0, alpha=0.9, zorder=4)
        ax.scatter(cx, ca, color="C0", s=70, zorder=4,
                   label=(r"$\hat\mu_{\lambda,n}$ (cluster mass)" if first else None))
        first = False
    ax.axhline(0, color="black", linewidth=0.5)
    ymax = 1.45 * max(np.abs(truth).max(), np.abs(amp).max() if amp.size else 0.0)
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-ymax, ymax)
    ax.set_xlabel(r"$x \in \mathcal{X}$"); ax.set_ylabel("signed amplitude")
    ax.set_title(rf"(b) Recovered measure ($n = {P['n']}$, {lam_str})")
    ax.grid(True, alpha=0.3); ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float64 if args.dtype == "float64" else torch.float32)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if args.from_json:
        res = json.loads(Path(args.from_json).read_text())
        fig_path = out / f"{args.name}.pdf"
        make_figure(res, fig_path, plot_from=args.plot_from)
        print("redrawn from", args.from_json)
        print("saved", fig_path)
        return

    res = run_draw(args)
    fin, P = res["final"], res["params"]
    print(f"PARAMS n={P['n']} rep={args.rep} seeds=({P['seed_sample_effective']},{P['seed_particles_effective']}) "
          f"kappa_psi={P['kappa_psi']} l1_mass={P['l1_mass']:.3f} b_star={P['b_star']:.3f} "
          f"spacing_fr={P['min_spacing_fr_units']:.2f} lambda_n={P['lambda_n']:.4f} T={P['T']} eta={P['eta']} "
          f"cluster_radius={P['cluster_radius_effective']}")
    print(f"FINAL it={fin['it']} time={res['elapsed_s']:.1f}s J={fin['J']:.6f} gap={fin['gap']:.3e} "
          f"L_F={fin['L_F']:.3e} lam*L_R={P['lambda_n'] * fin['L_R']:.3e} tau={fin['tau']:.4f} sup_eta={fin['sup_eta']:.4f} "
          f"F={fin['F']:.4f} TV={fin['TV']:.4f} n_active={fin['n_active']} "
          f"cluster_pos={[round(v, 4) for v in fin['cluster_pos']]} cluster_amps={[round(v, 4) for v in fin['cluster_amps']]} "
          f"spurious={fin['spurious_mass']:.3e} pos_err={fin['pos_err']:.4f} amp_err={fin['amp_err']:.4f} "
          f"n_missed={fin['n_missed']}", flush=True)
    for r in res["trace"]:
        if r["it"] in (0, 1, 10, 100, 1000, 5000, 10000, P["T"]):
            print(f"TRACE it={r['it']:6d} J={r['J']:.6f} J-delta={r['J'] - r['delta']:.6f} delta={r['delta']:.3e} "
                  f"tau={r['tau']:.4f} n_active={r['n_active']}")

    (out / f"{args.name}.json").write_text(json.dumps(res, indent=1))
    fig_path = out / f"{args.name}.pdf"
    make_figure(res, fig_path, plot_from=args.plot_from)
    print("saved", fig_path)
    print("saved", out / f"{args.name}.json")


if __name__ == "__main__":
    main()

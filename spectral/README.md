# Spectral design: the experiment of Section 3.4 of Paper II

Empirical logistic GBL with random Fourier features, solved by Conic Particle Gradient Descent (CPGD) with the
Fenchel–Young gap as certificate. Code for Figure 1 of Paper II, `fig_logistic_spectral_single.pdf` (one draw).
The paper treats the logistic GBL in population (Remark 3.15); the empirical problem of the figure lies outside its
theory, and the total variation 0.8 is beyond the explicit radius of Theorem 3.11.

The scripts use the `gbl` package at the root of this repository (particles, CPGD, Fenchel–Young tracker,
cluster metric); `rff_gbl.py` adds the spectral design.

## Model

- Design point z = (ω, b), with ω drawn from the sinc-4 spectrum at scale κ_Ψ = 0.010 and b uniform on [0, 2π);
  atoms √2 cos(ωx + b) on X = [0, 1]; model kernel sinc⁴; Fisher–Rao unit 2√3 κ_Ψ.
- Target: spikes at 0.20, 0.50, 0.80 with signed amplitudes +0.30, −0.30, +0.20 (total variation 0.8),
  so the spacing 0.30 is 8.66 Fisher–Rao units. Labels y ∈ {−1, +1} with P(y = 1 | z) = σ(g*(z)).
- Estimator: logistic loss plus λ_n times the total variation norm, λ_n = 0.7/√n.
- CPGD: 60 particles, positions uniform in [0, 1] and projected on [0, 1] after each step, random signs,
  initial weights 5/60, weight step 0.10, position step 0.0167, T = 20 000 iterations.
- A spike is recovered when particles lie within 4κ_Ψ of it; these particles are aggregated into one cluster.

## Seeds

Draw `rep` uses seed `314 + rep` for the sample and `42 + rep` for the particles. The figure of one draw uses
draw 0 (seeds 314 and 42) at n = 2000.

## Commands

Requirements: `pip install -r requirements.txt` (torch, numpy, matplotlib). Run from this folder.

One draw (Figure 1 of Paper II), about 20 s on one core:

    OMP_NUM_THREADS=1 python make_fig_single_rff.py --out OUTDIR
    # writes OUTDIR/fig_single_inside_n2000.pdf and .json (the name follows --n)

Additional experiment, not in the paper: a campaign of 200 draws per n in {500, 1000, 2000, 5000, 10000}:

    bash run_campaign.sh OUTDIR
    # writes OUTDIR/fig_logistic_spectral_rate_ci.pdf and OUTDIR/campaign_inside_merged_summary.json

Machine time (Apple silicon, one thread per process): 6 s per draw at n = 500, 9 s at 1000, 16 s at 2000,
37 s at 5000, 73 s at 10 000; about 4 hours for the campaign with two processes.

Self-checks of the spectral design (Monte-Carlo kernel against sinc⁴, Fisher–Rao tensor, gradient against finite
differences): `python rff_gbl.py`.

## Files

| File | Role |
| --- | --- |
| `rff_gbl.py` | Spectrum sampler, Fourier atoms and their derivative, logistic sampler, problem class, projection on [0, 1]. |
| `run_rff_sweep.py` | One sweep over n with the paper's loop, seeds and metric; raw per-draw output in JSON. |
| `make_fig_rff.py` | Statistics and the figure of the campaign (not in the paper) from saved draws; merges several output files. |
| `make_fig_single_rff.py` | Figure 1 of Paper II: one draw, objective and Fenchel–Young lower bound along CPGD, recovered measure. |
| `run_campaign.sh` | The campaign (not in the paper). |

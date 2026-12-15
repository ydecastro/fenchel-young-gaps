# Fenchel–Young duality gaps — companion experiments

Numerical experiments for the two-paper series by **Pierre-Cyril
Aubin-Frankowski and Yohann De Castro (2026)**:

1. **Paper I** — *Fenchel–Young Duality Gaps: Certified Early Stopping for
   Regularized Inverse Problems*.
2. **Paper II** — *Localization and Exact Support Recovery for the
   Generalized Beurling–Lasso*.

One notebook, `experiments.ipynb` (source of truth: `experiments.py` in
[jupytext](https://jupytext.readthedocs.io/) percent format), reproduces the
three figures of Paper I, the two figures of a first, unpublished version of
Paper II (Gaussian design) and the in-text verification checks quoted in their
experiment sections. The two figures of Paper II come from `illustration/`.

## Figures ↔ papers

| Part | Paper | Figure | File |
|---|---|---|---|
| I | Paper I, Fig 1 (§5.2) | Certifiability of Lion-K and Muon | `fig_lion_muon_delta.pdf` |
| I | Paper I, Fig 2 (§5.1) | Dual certificate evolution along CPGD | `fig_certificate_evolution.pdf` |
| I | Paper I, Fig 3 (§5.1) | Fenchel–Young duality-gap decomposition | `fig_fy_decomposition_synthetic.pdf` |
| II | Paper II, Fig 1 (§1) | Population logistic GBL on one instance: precertificate of the NDSC (a); localization error and its bound against the largest logit, with the number of spikes (b) | `fig_gbl_teaser.pdf` |
| II | Paper II, Fig 2 (§3.2) | Same instance where the NDSC holds: error against λ with the first-order expansion (a); region of exact recovery in the plane (λ, noise norm) (b) | `fig_gbl_noise.pdf` |

The two figures of Paper II come from `illustration/`: a population logistic GBL with Gaussian shifted atoms,
three spikes, and the amplitude scale as the only knob. `make_figures.py` draws both figures from the stored
data in a few seconds; one script per panel recomputes the data from scratch, every plotted solution is
certified numerically, and `check/` is an independent re-implementation that re-derives the numbers quoted in
the paper. See `illustration/README.md`.

## Structure

```
fenchel-young-gaps/
├── README.md
├── LICENSE                  # MIT
├── requirements.txt
├── experiments.py           # the notebook in jupytext "percent" format (source of truth)
├── experiments.ipynb        # the same notebook in .ipynb form
├── figs/                    # the figures of the two papers
├── illustration/            # Figures 1 and 2 of Paper II (see illustration/README.md)
│   ├── instance.py          # the instance: design, Gaussian atoms, links, precertificate
│   ├── solver.py            # sliding Frank–Wolfe, reduced KKT system, Fenchel–Young gap (Figure 2)
│   ├── precertificate.py    # NDSC test, constants of Theorem 3.4, first-order expansion
│   ├── localization.py      # solver and bound of Theorem 2.9 for the amplitude scan (Figure 1(b))
│   ├── run_*.py             # one script per panel
│   ├── certify.py           # certification of every plotted solution
│   ├── make_figures.py      # the two figures, from data/ only
│   ├── check/               # independent re-implementation; entry script check/run_check.py
│   ├── data/                # stored results (JSON, 0.8 MB)
│   └── out/                 # output folder of the scripts (kept empty)
└── gbl/                     # shared utilities imported by the notebook
    ├── particles.py         # Particles, MirrorRetraction
    ├── problems.py          # GaussianBlasso, LogisticGaussianBlasso, ...
    ├── optimizers.py        # ConicOptimizer (CPGD)
    ├── fy.py                # FYTracker: the Fenchel–Young gap diagnostic
    ├── kernels.py           # feature maps / kernels
    ├── utils.py             # data synthesis, initialisation, recovery metrics
    └── plotting.py          # figure helpers
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook experiments.ipynb        # or: open experiments.py in VSCode/PyCharm
```

Figures are written to `./figs/` by default; set `FYG_FIGS_DIR` to redirect
them (e.g. into a LaTeX project):

```bash
FYG_FIGS_DIR=/path/to/latex/figs jupyter nbconvert --to notebook --execute experiments.ipynb
```

The two figures of Paper II do not use the notebook:

```bash
python illustration/make_figures.py        # a few seconds, from the stored data; writes to illustration/out/
```

Recomputing their data from scratch takes about 15 minutes, and the independent check about 5 minutes
(commands in `illustration/README.md`). These scripts need numpy, scipy and matplotlib only.

A full run takes roughly 1.5 to 2 hours on a laptop. Most of it is the logistic
rate sweep of the first version of Paper II (Gaussian design): five sample sizes up to n = 10 000,
200 random draws each, 10 000 CPGD iterations per run (about one hour). Set
`FYG_N_REPS` to a smaller number for a quick check, e.g. `FYG_N_REPS=12`
(about 4 minutes for the sweep, with wider confidence intervals). The other
parts take 10–40 minutes (the CPGD trajectories use 30 000 iterations, plus a
doubled-horizon reference run).

## Citation

```bibtex
@misc{aubinfrankowski2026fenchelyoungdualitygapscertified,
      title={Fenchel-Young Duality Gaps: Certified Early Stopping for Regularized Inverse Problems},
      author={Pierre-Cyril Aubin-Frankowski and Yohann de Castro},
      year={2026},
      eprint={2609.17629},
      archivePrefix={arXiv},
      primaryClass={math.OC},
      url={https://arxiv.org/abs/2609.17629},
}

@article{aubin2026localization,
  author  = {Aubin-Frankowski, Pierre-Cyril and De Castro, Yohann},
  title   = {Localization and Exact Support Recovery for the Generalized Beurling--Lasso},
  journal = {arXiv preprint},
  year    = {2026},
  note    = {arXiv identifier to appear}
}
```

## Disclosure of AI use

In line with the Leiden Declaration on Artificial Intelligence and Mathematics, AI agents (Claude Code, Anthropic) were used in preparing this notebook and its documentation, to audit the code and cross-references and for editorial tasks. The authors produced and checked the experiments themselves and take sole responsibility for the code and its results.

## License

MIT — see [LICENSE](LICENSE).

# Numerical illustration of Paper II: Figures 1 and 2

Code and data for the two figures of *Localization and Exact Support Recovery for the Generalized
Beurling–Lasso* (Paper II): Figure 1 (`fig_gbl_teaser.pdf`) and Figure 2 (`fig_gbl_noise.pdf`), and for the
numbers quoted in its paragraph "Numerical illustration" at the end of Section 3.2. Every plotted point is a
GBL solution computed without using μ\* and then certified numerically.

## The instance

- Population logistic GBL, Instance 1 of Section 2.1 (shifted atoms), in dimension one, on X = [0, 1].
- Design law: uniform on the 3000 midpoints of [−0.25, 1.25], so H = L²(ρ\_z) = R³⁰⁰⁰ with the mean as inner
  product. No label is sampled: the fidelity is the population logistic risk, well specified at μ\*.
- Atoms: Gaussian profile of width 0.05, normalized to unit norm in H.
- Target: μ\* = c (0.60 δ\_{0.2} − 0.55 δ\_{0.5} + 0.45 δ\_{0.8}). The amplitude scale c is the only knob; the
  largest logit is b\* = ‖Φμ\*‖∞ = 2.468 c.
- Noise: a deterministic tilt w = t u, with u ∝ −π\* φ\_{0.65} and ‖u‖\_{H₀⁻¹} = 1 (the first-order effect of a
  missing positive spike at 0.65), so that ‖w‖\_{H₀⁻¹} = t.

## Quick start: the two figures from the stored data

Requirements: Python 3 with numpy, scipy and matplotlib (tested with Python 3.14, numpy 2.4, scipy 1.17,
matplotlib 3.10). From this folder (or give the path of the script from any other):

```bash
python make_figures.py      # a few seconds; writes out/fig_gbl_teaser.pdf and out/fig_gbl_noise.pdf
```

All paths are resolved from the location of the scripts. The two PDFs drawn from `data/` are those of the paper:
same drawing streams, pixel-identical renderings; only the creation date is left out. Figures and other
outputs go to `out/`, which the repository keeps empty; copies of the two figures are in `../figs/`.

## From panel to code

| Panel | Computed by (time) | Data | Certified by (time) | Drawn by |
|---|---|---|---|---|
| Fig. 1(a): precertificate η\_V (Definition 3.1) for least squares and for the logistic link at b\* = 2.47 and 6.17 | `run_precertificate.py` (10 s) | `precertificate.json` | none needed: η\_V is explicit; NDSC test of Definition 3.2 in `precertificate.py` | `make_figures.py` |
| Fig. 1(b): at λ = 10⁻³, w = 0, both sides of the bound of Theorem 2.9 and the spike count, against b\* | `run_amplitude.py` (2 min) | `amplitude_solutions.json` | `certify.py amplitude` (2 min) → `certified_amplitude.json` | `make_figures.py` |
| Fig. 1(b): vertical line, the NDSC threshold b\* = 3.463 | `check/run_check.py threshold` (5 s) | `ndsc_threshold.json` | | `make_figures.py` |
| Fig. 2(a): error of Theorem 3.4 along w = λu, and the first-order line of Proposition 3.3(ii) | `run_error_path.py` (30 s) | `error_path.json` | `certify.py path` (1 min) → `certified_path.json` | `make_figures.py` |
| Fig. 2(b): scan of the plane (λ, ‖w‖\_{H₀⁻¹}), and the first-order edge 1.96 λ | `run_cone.py` (1 min) | `cone.json` | `certify.py cone` (2 min) → `certified_cone_edge.json`; `certify.py cone_many` (1 min) → `certified_cone_many.json` | `make_figures.py` |

Data files are in `data/` (JSON, 0.8 MB in all). Times are machine times on a desktop computer (Apple M4, two
threads).

## Recomputing from scratch

```bash
python run_precertificate.py
python run_error_path.py
python run_cone.py
python run_amplitude.py
python certify.py path
python certify.py cone
python certify.py cone_many
python certify.py amplitude
python check/run_check.py threshold
python make_figures.py
```

About 9 minutes in all. Each script overwrites its files in `data/`; pass `--data DIR` to every script to work
in another folder (it must then hold the outputs of the earlier steps). Nothing is random. The files of `data/`
come from one run of these commands (2026-12-17; Apple M4, Python 3.14.5, numpy 2.4.2, scipy 1.17.1, two threads).
Run again on the same machine, these steps reproduce every stored number exactly (timing fields aside) and the
same two PDF files; a second run was made to check it. On another machine, or with other versions of numpy and
scipy, expect differences at the level of rounding. The classes and the numbers of spikes did not change in the
environments that were tried: the scan of Figure 2(b) and the 39 solutions of Figure 1(b) with Python 3.13.3,
numpy 2.3.3, scipy 1.16.1 and with Python 3.12.3, numpy 1.26.4, scipy 1.15.2 (there, the second solver takes
over at c = 1.42); and the whole chain against a run of 2026-12-15 on another computer (numpy 2.4.2,
scipy 1.17.1), with positions within 10⁻¹⁰ and amplitudes within 10⁻⁸ at the points of Figure 1(b).

## How a solution is computed and certified

**Solvers.** Two sliding Frank–Wolfe solvers, both started from μ = 0 and using neither μ\* nor the number or
signs of its spikes: `solver.py` (Figure 2) and `localization.py` (Figure 1(b)), written separately, each with
its own implementation of the instance and each ending with a Newton polish of the reduced KKT system of
Section 3.2. Around the birth of the fourth spike (c = 1.41 to 1.419, six of the 39 amplitudes of Figure 1(b))
the new spike has a small mass at distance 10⁻³ of the spike at 0.2, and `localization.py` misses it: at
c = 1.418 and 1.419 it returns three spikes whose certificate exceeds 1 by 2·10⁻⁶ and 6·10⁻⁶. These six
solutions are computed by the solver of the independent check (`check/solver.py`), as for the published figure.
The same solver takes over at any other amplitude where the sliding Frank–Wolfe returns a measure that fails its
own test (sup |η| ≤ 1 + 10⁻⁹ and gap ≤ 10⁻¹²); this does not happen in the stored run.

**Shortest writing** (Figure 1(b), function `consolidate` of `run_amplitude.py`). Near the birth of a spike the
certificate is almost flat next to the new spike, and a solver can return the small mass of that spike as a cloud
of atoms of the same sign a few 10⁻⁵ apart. Such a measure passes a test at 10⁻⁹, but it is not the solution.
Every solution is therefore brought to its shortest writing: each chain of neighbours of the same sign with
successive gaps at most d is merged (masses added, mass-weighted position), the measure is polished again
(sliding step, Newton), and the merge is kept if the result passes the test above. The values of d that are tried
are the gaps between neighbours of the same sign in the solution itself, from the largest to the smallest, and
the first writing that passes is kept: no length is chosen by hand. In the stored run this changes one solution:
at c = 1.418 the second solver returns 11 atoms, eight of them within 2·10⁻⁴ of one another, with a certificate
of 1 + 9·10⁻¹⁰; the step brings it to four spikes, with a gap of 5·10⁻¹⁷. The 38 other solutions are unchanged:
every merge tried on them (53 in all) fails the test.

**Certification** (`certify.py`, with the code of `check/solver.py`; no problem is solved there). For a solution
μ, the certificate η = −Φ\*∇F\_w(Φμ)/λ is evaluated on a grid of X of step 10⁻⁴, refined to steps 5·10⁻⁶ and
10⁻⁶ near the spikes. Between two nodes at distance ℓ, |η| is at most the larger node value plus M₂ℓ²/8, with
M₂ = ‖p‖\_H sup\_x ‖φ\_x″‖\_H ≥ sup |η″| (Cauchy–Schwarz). Around each spike, a ball on which sη″ < 0 (bounded between
nodes in the same way) gives sη ≤ sη(xᵢ) + |η′(xᵢ)| r. Between two close spikes of the same sign, a Hermite
argument on the fourth derivative bounds the dip of η from below. The solution is certified when the resulting
bound on sup\_X |η| is at most 1 + 10⁻⁹ and is below 1 away from the spikes; the Fenchel–Young gap at the rescaled
dual point then bounds J(μ) − inf J. For every certified point of the figures, the gap is below 10⁻¹⁵ and the
certificate is at most 1 + 10⁻¹¹.

**Spike count.** The number of spikes is the number of atoms left after merging very close spikes of the same
sign and dropping negligible amplitudes (in `localization.py`: closer than 10⁻⁶, below 10⁻¹⁵‖a‖₁; in
`solver.py`: closer than 10⁻⁵ and below 10⁻⁷ max|aᵢ| during the iterations), and, for Figure 1(b), after the
step "shortest writing" above. A count is *established* when, besides the
certificate, the curvature of η at every spike and the lower bound on every dip between two close spikes of the
same sign exceed the KKT residual by a factor of at least 10³, so that no two spikes could be merged at the
precision of the computation. All 39 points of Figure 1(b) and all 24 points of Figure 2(a) are certified with
an established count (filled markers).

**Figure 2(b).** The 625 cells of the scan (25 values of λ in [10⁻⁴, 0.07] by 25 values of ‖w‖\_{H₀⁻¹} in
[10⁻⁵, 0.2], both geometric) are solved by `solver.py` and checked by its own certificate (gap and sup |η| at the local maxima
refined from a grid of 2001 points, without bounds between the nodes). The 50 cells next to the edge (in each
column, the last cell with three spikes and the first with more) and the 18 cells with five spikes or more are
certified as above.

## The independent check

`check/` is a second implementation, written from the paper and sharing only the numbers of the instance:
atoms and their derivatives through Hermite and Bell polynomials, η\_V as a minimum-norm least-squares solution
(SVD) instead of the normal equations, a convex grid solve followed by Newton instead of sliding Frank–Wolfe,
and the certification described above. Its entry script re-derives the numbers quoted in the paper from
scratch (about 4.5 minutes; parts can be run alone):

```bash
python check/run_check.py                 # or: threshold, constants, rate, amplitude
```

| Number in the paper | Re-derived by the check |
|---|---|
| b\* = 2.468 c; b\* = 2.47 and 6.17 at c = 1 and 2.5 | 2.468420; 2.4684 and 6.1710 |
| NDSC fails for b\* > 3.463, where η\_V first exceeds 1 next to the first spike | 3.463112, at x = 0.19891 |
| curvature of η\_V at a spike vanishes when the logit there reaches about 3.47 | 3.4633, 3.4790, 3.4731 |
| C′ = 176, λ₀ ≈ 1.6·10⁻¹³ (Theorem 3.4) | 176.256, 1.583·10⁻¹³ |
| three spikes along w = λu for 10⁻⁵ ≤ λ ≤ 0.068 (two at λ = 0.1) | yes (5 values of λ certified) |
| slope 0.998 on [10⁻⁵, 10⁻³], within 1 % of the first-order line 24.68 λ | 0.9981; ratios 0.99991, 0.99909, 0.99097 |
| error / (λ + ‖w‖) at most 24.5 | 24.47 (w = 0, λ → 0); 12.34 (w = λu) |
| edge of the cone at 1.96 λ (first order) | 1.96034 (first order), 1.96058 (bisection at λ = 10⁻³) |
| at λ = 10⁻³: three spikes at b\* = 3.4953, four at 3.4978; then five, six; six from b\* = 4.69 | yes; same counts as the stored solutions at its 18 amplitudes, positions within 1.3·10⁻¹⁰ |
| right side of the bound about 10⁸ times the left with three spikes; factor 8 to 34 for b\* ≥ 3.95 | 1.38·10⁸ to 2.37·10⁸; 8.41 to 34.4 (8.32 to 34.4 over the 39 plotted points) |

It also compares its own solutions with the stored solutions of Figures 1(b) and 2(a).

## Limits

- One instance, in dimension one, with one direction of noise. That the NDSC fails at large amplitudes is an
  observation on this instance, not a result.
- The fidelity is the population risk of a finite design law; no label is sampled.
- The certification is carried out in floating-point arithmetic, not in interval arithmetic: the bounds between
  grid nodes are rigorous given the computed node values, but the rounding errors in those values (of order
  10⁻¹⁵) are not bounded.
- In Figure 2(b), 557 of the 625 cells are checked only by the certificate of the solver that computed them.
- In Figure 2(b), the noise axis stops at 0.2, below the largest t for which the tilted mean m\* − t u stays in
  [0, 1] (t\_max = 0.241). At t = 0.97 t\_max and λ = 1.31·10⁻⁴, neither solver reached the precision of the
  other cells: both stop at 11 spikes with a certificate above 1 by about 10⁻⁶.
- Figure 1(b): the step "shortest writing" keeps a merge on the strength of the test of the solver. The
  certification of `certify.py` is run afterwards on the result, and the 39 points pass it with an established
  count. Without this step, the solution at c = 1.418 comes back with 11 atoms on the machine of the stored run.
- The explicit constants of Theorem 3.4 (C′ = 176, λ₀ ≈ 1.6·10⁻¹³) say nothing in the range of the figures.

## Files

| File | Role |
|---|---|
| `instance.py` | The instance: design, atoms with three exact x-derivatives, logistic and least-squares links, precertificate p\_V of Definition 3.1, tilt direction u. |
| `solver.py` | Sliding Frank–Wolfe, Newton on the reduced KKT map (the branch of Proposition 3.3), Fenchel–Young gap, grid test of the certificate. |
| `precertificate.py` | NDSC test (Definition 3.2) and margins; constants of Theorem 3.4; first-order expansion (Proposition 3.3(ii)) and first-order edge. |
| `localization.py` | Code of the amplitude scan: its own copy of the instance, a sliding Frank–Wolfe with signs fixed during each sliding step, the least-squares certificate η⁰ with the margins of Definition 2.5, the left side of the bound of Theorem 2.9. |
| `run_precertificate.py`, `run_amplitude.py`, `run_error_path.py`, `run_cone.py` | One script per panel (see the table above). |
| `certify.py` | Certification of every plotted solution with the code of the independent check. |
| `make_figures.py` | The two figures, from `data/` only. |
| `check/core.py`, `check/solver.py`, `check/ndsc.py`, `check/__init__.py` | The independent check: instance, solver and certification, NDSC test. |
| `check/run_check.py` | Entry script of the independent check. |
| `data/` | Stored results, as listed in the table above. |
| `out/` | Output folder of `make_figures.py` and of the check (kept empty). |

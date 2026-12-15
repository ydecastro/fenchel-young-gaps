"""Draw the two figures of the paper from the stored data alone (no solve, no new number).

  fig_gbl_teaser.pdf  Figure 1. (a) the precertificate eta_V of Definition 3.1 for least squares and for the
                      logistic link at b* = 2.47 and 6.17 (precertificate.json); (b) at lambda = 1e-3 and w = 0,
                      both sides of the bound of Theorem 2.9 against the largest logit b*, with the number of
                      spikes of each certified solution (certified_amplitude.json) and the NDSC threshold
                      (ndsc_threshold.json); inset in linear scale around the birth of the fourth spike.
  fig_gbl_noise.pdf   Figure 2. (a) the error of Theorem 3.4 along w = lambda u (certified_path.json) and the
                      first-order expansion of Proposition 3.3(ii) (error_path.json); (b) the classes of the
                      scan of the plane (lambda, ||w||_{H_0^{-1}}) (cone.json) and the first-order edge.
Filled markers: certified solutions with an established spike count (see certify.py); open markers would
mark the others (there are none).

Usage: python make_figures.py [--data DIR] [--out DIR]     (defaults: data/ and out/); a few seconds.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)   # silence notes on the timestamps of the embedded font
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent

BLUE = "#0072B2"
VERM = "#D55E00"
GREY = "#6E6E6E"
LBLUE = "#CFE3F1"
LGREY = "#E3E3E3"
INK = "0.1"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.minor.size": 1.7, "ytick.minor.size": 1.7, "xtick.direction": "out", "ytick.direction": "out",
    "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK,
    "legend.frameon": False, "legend.handlelength": 1.8, "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3,
    "lines.linewidth": 1.2, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 150,
})
X_STAR, S_STAR = np.array([0.2, 0.5, 0.8]), np.array([1.0, -1.0, 1.0])


def load(p):
    return json.loads(Path(p).read_text())


def panel_label(ax, s):
    ax.text(-0.02, 1.035, r"$\mathbf{(%s)}$" % s, transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5)


# ------------------------------------------------------------------------- Figure 1(a): precertificate
def draw_precertificate(ax, lab, pre):
    xs = np.array(pre["xs"])
    cur = pre["curves"]
    for v in (1.0, -1.0):
        ax.axhline(v, color=INK, lw=0.5, zorder=1)
    ax.plot(xs, cur["least_squares"]["eta"], color=GREY, ls=(0, (4, 2)), lw=1.1, label="least squares", zorder=2)
    ax.plot(xs, cur["logistic_c1"]["eta"], color=BLUE, lw=1.3,
            label=r"logistic, $b^\star=%.2f$" % cur["logistic_c1"]["b_star"], zorder=3)
    ax.plot(xs, cur["logistic_c2.5"]["eta"], color=VERM, lw=1.3,
            label=r"logistic, $b^\star=%.2f$" % cur["logistic_c2.5"]["b_star"], zorder=3)
    ax.plot(X_STAR, S_STAR, "o", ms=4, color="k", zorder=4)
    ax.set_xlim(0, 1)
    ax.set_ylim(-2.35, 1.75)
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel(r"$x$", labelpad=1)
    ax.set_ylabel("precertificate", labelpad=2)
    ax.legend(loc="lower left", handlelength=1.7, borderaxespad=0.25, labelspacing=0.2)
    panel_label(ax, lab)


# ------------------------------------------------------------------------- Figure 1(b): amplitude scan
def draw_amplitude(ax, lab, cert, b_ndsc):
    rd = sorted(cert["rows"], key=lambda r: r["bstar"])
    bs = np.array([r["bstar"] for r in rd])
    lhs = np.array([r["lhs"] for r in rd])
    rhs = np.array([r["rhs"] for r in rd])
    nn = np.array([r["n"] for r in rd])
    est = np.array([r["ok"] and r["count_established"] for r in rd])
    MK = {3: "o", 4: "s", 5: "D", 6: "^"}
    MS = {3: 4.0, 4: 3.7, 5: 3.5, 6: 4.2}
    ax.plot(bs, rhs, color="k", lw=1.1, zorder=2)
    ax.axvline(b_ndsc, color=INK, lw=0.7, ls=(0, (1.2, 1.6)), zorder=1)
    for b, l, n, e in zip(bs, lhs, nn, est):
        col = BLUE if b < b_ndsc else VERM
        ax.plot([b], [l], MK[n], ms=MS[n], color=col, mec=col, mfc=col if e else "white", zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(0.75, 8.15)
    ax.set_ylim(1e-11, 3)
    ax.set_yticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1])
    ax.set_xlabel(r"largest logit $b^\star$", labelpad=1)
    ax.set_ylabel("localization error and bound", labelpad=2)
    ax.text(1.0, 1.3e-2 * 2.6, "bound", ha="left", va="bottom", fontsize=8.5)
    ax.text(1.0, 4e-10, "localization\nerror", ha="left", va="bottom", fontsize=8.5, color=BLUE, linespacing=1.05)
    ax.text(b_ndsc - 0.08, 0.7, "NDSC holds", ha="right", va="center", fontsize=8, color=BLUE)
    ax.text(b_ndsc + 0.08, 0.7, "NDSC fails", ha="left", va="center", fontsize=8, color=VERM)
    hd = [Line2D([], [], ls="none", marker=MK[n], ms=MS[n], color=GREY, label="%d spikes" % n) for n in (3, 4, 5, 6)]
    ax.legend(handles=hd, loc="center left", bbox_to_anchor=(0.0, 0.5), ncol=1, handletextpad=0.1,
              borderaxespad=0.3, labelspacing=0.15)
    panel_label(ax, lab)
    # inset in linear scale around the birth of the fourth spike
    ins = ax.inset_axes([0.615, 0.12, 0.36, 0.36])
    win = (bs > 3.44) & (bs < 3.515)
    for b, l, n, e in zip(bs[win], lhs[win], nn[win], est[win]):
        col = BLUE if b < b_ndsc else VERM
        ins.plot([b], [l * 1e5], MK[n], ms=MS[n] - 0.9, color=col, mec=col, mfc=col if e else "white", zorder=3)
    ins.axvline(b_ndsc, color=INK, lw=0.7, ls=(0, (1.2, 1.6)), zorder=1)
    ins.set_xlim(3.448, 3.512)
    ins.set_ylim(-0.12, 1.45)
    ins.set_xticks([3.46, 3.48, 3.50])
    ins.set_xticklabels(["3.46", "3.48", "3.50"])
    ins.set_yticks([0, 1])
    ins.tick_params(labelsize=7.5, length=2, pad=1.5)
    ins.text(0.03, 0.96, r"$\times10^{-5}$", transform=ins.transAxes, ha="left", va="top", fontsize=7.5)
    for s_ in ins.spines.values():
        s_.set_linewidth(0.5)


# ------------------------------------------------------------------------- Figure 2(a): error along w = lambda u
def draw_error_path(ax, lab, cert, coef):
    rows = [r for r in cert["rows"] if not r.get("skipped")]
    lam = np.array([r["lam"] for r in rows])
    err = np.array([r["err"] for r in rows])
    ok = np.array([r["ok"] and r["count_established"] and r["n"] == 3 for r in rows])
    lg = np.geomspace(7e-6, 0.13, 50)
    ax.plot(lam[ok], err[ok], "o", ms=4.2, color=BLUE, mec=BLUE, zorder=2, label=r"certified solution, $w=\lambda u$")
    if (~ok).any():
        ax.plot(lam[~ok], err[~ok], "o", ms=4.2, mfc="white", mec=BLUE, zorder=2, label="not certified")
    ax.plot(lg, coef * lg, color="k", lw=0.8, zorder=3, label=r"first order, $%.2f\,\lambda$" % coef)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(7e-6, 0.13)
    ax.set_ylim(1.2e-4, 4)
    ax.set_xlabel(r"$\lambda$", labelpad=1)
    ax.set_ylabel(r"$\|\hat a-a^\star\|_1+\|\hat x-x^\star\|_1$", labelpad=2)
    ax.legend(loc="upper left")
    panel_label(ax, lab)


# ------------------------------------------------------------------------- Figure 2(b): region of exact recovery
def edges(v):
    r = np.sqrt(v[1:] / v[:-1])
    return np.r_[v[0] / r[0], v[:-1] * r, v[-1] * r[-1]]


def draw_cone(fig, ax, lab, cone):
    sc = cone["scan"]
    lams = np.array(sc["lams"])
    ts = np.array(sc["ts"])
    keep = lams < 0.09            # the column lambda = 0.1, where a spike has vanished, is left out
    lamk = lams[keep]
    cls = {(r["lam"], r["t"]): r["cls"] for r in sc["rows"]}
    code = {"exact": 0, "extra": 1}
    Z = np.array([[code[cls[(l, t)]] for l in lamk] for t in ts], float)
    ax.pcolormesh(edges(lamk), edges(ts), Z, cmap=ListedColormap([LBLUE, LGREY]), vmin=0, vmax=1,
                  shading="flat", antialiased=False, linewidth=0.3, edgecolors="face")
    beta = cone["first_order"]["beta_c"]
    xl = edges(lamk)[[0, -1]]
    yl = edges(ts)[[0, -1]]
    lc = np.geomspace(xl[0], xl[1], 10)
    ax.plot(lc, beta * lc, color="k", lw=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_xlabel(r"$\lambda$", labelpad=1)
    ax.set_ylabel(r"$\|w\|_{H_0^{-1}}$", labelpad=2)
    ax.text(0.96, 0.06, "three spikes,\n" + r"signs of $\mu^\star$", transform=ax.transAxes, ha="right", va="bottom",
            color=BLUE, fontsize=8.5, linespacing=1.15)
    ax.text(0.04, 0.94, "more than three spikes", transform=ax.transAxes, ha="left", va="top", color=INK, fontsize=8.5)
    fig.canvas.draw()
    p0, p1 = ax.transData.transform([(1e-3, beta * 1e-3), (1e-2, beta * 1e-2)])
    ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    xt = 1.3e-3
    ax.text(xt, beta * xt * 1.9, r"$\|w\|_{H_0^{-1}}=%.2f\,\lambda$" % beta, rotation=ang, rotation_mode="anchor",
            ha="left", va="bottom", fontsize=8.5, color="k")
    panel_label(ax, lab)


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None})
    print("written", path)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Draw the two figures from the stored data.")
    ap.add_argument("--data", default=str(HERE / "data"), help="folder of the stored data (default: data/)")
    ap.add_argument("--out", default=str(HERE / "out"), help="folder of the figures (default: out/)")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Figure 1: (a) precertificate, (b) localization along the amplitude
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.2))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.20, top=0.905, wspace=0.30)
    draw_precertificate(a1, "a", load(data / "precertificate.json"))
    draw_amplitude(a2, "b", load(data / "certified_amplitude.json"), load(data / "ndsc_threshold.json")["bstar_feas"])
    save(fig, out / "fig_gbl_teaser.pdf")

    # Figure 2: (a) error along w = lambda u, (b) region of exact recovery
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.2))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.20, top=0.905, wspace=0.30)
    draw_error_path(a1, "a", load(data / "certified_path.json"), load(data / "error_path.json")["first_order_coeff"])
    draw_cone(fig, a2, "b", load(data / "cone.json"))
    save(fig, out / "fig_gbl_noise.pdf")

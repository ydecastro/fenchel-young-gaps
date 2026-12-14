"""Spectral design (random Fourier features) for the empirical logistic GBL, d = 1.

Design point  z = (omega, b),  omega ~ Lambda,  b ~ Unif[0, 2 pi), independent.
Atom          phi_x(omega, b) = sqrt(2) cos(omega x + b),  x in X = [0, 1].
Lambda        normalized spectrum of the sinc-4 kernel at resolution kappa_Psi:
              omega = w / kappa_Psi,  w with density 2 M4(2 w) on [-1, 1],
              M4 = centered cubic B-spline (support [-2, 2], unit mass).
Model kernel  rho(x - x') = E[phi_x phi_x'] = sinc^4((x - x') / (4 kappa_Psi)),
              sinc(t) = sin(t) / t.  Fisher-Rao tensor g = E[omega^2] = 1 / (12 kappa_Psi^2),
              Fisher-Rao distance |x - x'| / kappa with kappa = 2 sqrt(3) kappa_Psi.
Logit         g*(z) = sum_l a_l phi_{x_l}(z),  P(y = +1 | z) = sigmoid(g*(z)).
Loss          F_n(h) = (1/n) sum_i log(1 + exp(-y_i h(z_i))),  h(z_i) = sum_j a_j phi_{x_j}(z_i).

Everything else (particles, conic optimizer, Fenchel-Young tracker, cluster metric) is
reused unchanged from the companion package `gbl` (copied next to this file).

Only two things differ from `gbl.problems.LogisticGaussianBlasso`:
  * the atom evaluation phi[j, i] = sqrt(2) cos(omega_i x_j + b_i) and its x-derivative
    d/dx phi = -sqrt(2) omega_i sin(omega_i x_j + b_i)  (used by Jp_grad);
  * the design sampling (omega, b) instead of z ~ Unif[0, 1].
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import Optional

import numpy as np
import torch
from torch import Tensor

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the gbl package at the repository root

from gbl.problems import BlassoProblem, ModelEvaluation
from gbl.particles import MirrorRetraction, Particles

SQRT2 = math.sqrt(2.0)


class BoxMirrorRetraction(MirrorRetraction):
    """Mirror step on the weights, Euclidean step on the positions, then projection of the positions on X = [lo, hi].

    The RFF atom phi_x is defined for every x in R and the data do not pin particles to X = [0, 1] (unlike the
    Gaussian atoms of the spatial design, whose design points lie in [0, 1]). Without the projection, a few
    particles drift outside X (observed at n = 10000: active particles at -0.08, 1.11, 1.40), where the
    certificate sup_{x in X} |eta(x)| does not control them. The projection implements CPGD on M(X).
    """

    def __init__(self, lo: float = 0.0, hi: float = 1.0):
        self.lo, self.hi = float(lo), float(hi)

    def __call__(self, positions: Tensor, weights: Tensor, dpositions: Tensor, dweights: Tensor) -> None:
        super().__call__(positions, weights, dpositions, dweights)
        positions.clamp_(self.lo, self.hi)


# -----------------------------------------------------------------------------
# Spectrum Lambda: cubic B-spline, closed forms and sampler
# -----------------------------------------------------------------------------

def M4(t):
    """Centered cubic B-spline (unit mass, support [-2, 2]); numpy or torch input."""
    at = abs(t)
    if isinstance(t, Tensor):
        return torch.where(at <= 1, 2 / 3 - at ** 2 + at ** 3 / 2,
                           torch.where(at <= 2, (2 - at) ** 3 / 6, torch.zeros_like(at)))
    at = np.asarray(at, dtype=float)
    return np.where(at <= 1, 2 / 3 - at ** 2 + at ** 3 / 2,
                    np.where(at <= 2, (2 - at) ** 3 / 6, 0.0))


def lambda_density(omega, kappa_psi: float):
    """Density of Lambda at omega: (1/kappa_Psi) * 2 M4(2 omega kappa_Psi), support [-1/kappa_Psi, 1/kappa_Psi]."""
    return 2.0 * M4(2.0 * omega * kappa_psi) / kappa_psi


def sample_omega(n: int, kappa_psi: float, gen: torch.Generator) -> Tensor:
    """omega ~ Lambda.  M4 is the law of a sum of 4 iid Unif[-1/2, 1/2]; w = t/2 has density 2 M4(2w)."""
    t = (torch.rand(n, 4, generator=gen) - 0.5).sum(dim=1)     # density M4 on [-2, 2]
    return (t / 2.0) / kappa_psi                                # density 2 M4(2w) on [-1, 1], then / kappa_Psi


def sinc4_model_kernel(u, kappa_psi: float):
    """rho(u) = sinc^4(u / (4 kappa_Psi)), sinc(t) = sin t / t (numpy)."""
    u = np.asarray(u, dtype=float)
    t = u / (4.0 * kappa_psi)
    s = np.where(np.abs(t) < 1e-12, 1.0, np.sin(np.where(np.abs(t) < 1e-12, 1.0, t)) / np.where(np.abs(t) < 1e-12, 1.0, t))
    return s ** 4


def fisher_rao_unit(kappa_psi: float) -> float:
    """kappa = 2 sqrt(3) kappa_Psi: Euclidean length of one Fisher-Rao unit (g = 1/kappa^2)."""
    return 2.0 * math.sqrt(3.0) * kappa_psi


def logit_sup_norm(spikes, signed_amps, kappa_psi: float, n_omega: int = 200_001) -> float:
    """b* = ||g*||_inf = sqrt(2) sup_{|omega| <= 1/kappa_Psi} |sum_l a_l exp(i omega x_l)| (grid search)."""
    spikes = np.asarray(spikes, dtype=float).reshape(-1)
    a = np.asarray(signed_amps, dtype=float).reshape(-1)
    om = np.linspace(0.0, 1.0 / kappa_psi, n_omega)
    c = np.abs(np.exp(1j * np.outer(om, spikes)) @ a)
    return float(SQRT2 * c.max())


# -----------------------------------------------------------------------------
# Sample synthesis
# -----------------------------------------------------------------------------

@dataclass
class RFFLogisticSample:
    design_points: Tensor      # (N, 2): column 0 = omega, column 1 = b
    y: Tensor                  # (N,) in {-1, +1}
    g_star: Tensor             # (N,) noiseless logit g*(z_i)
    p_star: Tensor             # (N,) sigmoid(g_star)
    spike_locations: Tensor    # (k, 1)
    spike_amplitudes: Tensor   # (k,) non-negative
    spike_signs: Tensor        # (k,) in {-1, +1}
    kappa_psi: float


def rff_features(positions: Tensor, design_points: Tensor) -> Tensor:
    """phi[j, i] = sqrt(2) cos(omega_i x_j + b_i) for positions (P, 1) and design (N, 2)."""
    omega = design_points[:, 0]                       # (N,)
    b = design_points[:, 1]                           # (N,)
    x = positions.reshape(-1, 1)                      # (P, 1)
    return SQRT2 * torch.cos(x * omega.unsqueeze(0) + b.unsqueeze(0))   # (P, N)


def rff_features_dx(positions: Tensor, design_points: Tensor) -> Tensor:
    """d/dx phi[j, i] = -sqrt(2) omega_i sin(omega_i x_j + b_i)."""
    omega = design_points[:, 0]
    b = design_points[:, 1]
    x = positions.reshape(-1, 1)
    return -SQRT2 * omega.unsqueeze(0) * torch.sin(x * omega.unsqueeze(0) + b.unsqueeze(0))


def sample_logistic_rff(
    spike_locations: Tensor,       # (k, 1) or (k,)
    spike_amplitudes: Tensor,      # (k,) non-negative
    spike_signs: Tensor,           # (k,) in {-1, +1}
    kappa_psi: float,
    n_samples: int,
    seed: Optional[int] = None,
) -> RFFLogisticSample:
    """Draw (omega_i, b_i) ~ Lambda x Unif[0, 2 pi), then y_i ~ {-1, +1} with P(+1) = sigmoid(g*(z_i)).

    A dedicated torch.Generator seeded with `seed` is used (the global RNG is not touched).
    Draw order: omega (n x 4 uniforms), b (n uniforms), label uniforms (n).
    """
    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(int(seed))
    if spike_locations.dim() == 1:
        spike_locations = spike_locations.unsqueeze(-1)
    omega = sample_omega(n_samples, kappa_psi, gen)
    b = 2.0 * math.pi * torch.rand(n_samples, generator=gen)
    z = torch.stack([omega, b], dim=1)                                     # (N, 2)
    phi = rff_features(spike_locations, z)                                 # (k, N)
    g_star = (spike_signs * spike_amplitudes) @ phi                        # (N,)
    p_star = torch.sigmoid(g_star)
    u = torch.rand(n_samples, generator=gen)
    y = torch.where(u < p_star, torch.ones(n_samples), -torch.ones(n_samples))
    return RFFLogisticSample(design_points=z, y=y, g_star=g_star, p_star=p_star,
                             spike_locations=spike_locations, spike_amplitudes=spike_amplitudes,
                             spike_signs=spike_signs, kappa_psi=kappa_psi)


# -----------------------------------------------------------------------------
# The problem class: same structure as gbl.problems.LogisticGaussianBlasso
# -----------------------------------------------------------------------------

@dataclass
class LogisticRFFBlasso(BlassoProblem):
    r"""Empirical logistic GBL with random Fourier feature atoms (d = 1).

    design_points: (N, 2) tensor of (omega_i, b_i);  y: (N,) labels in {-1, +1};
    kappa: the TV regularization weight lambda_n.
    """

    design_points: Tensor = field(default=None)
    y: Tensor = field(default=None)
    kappa_psi: float = 1.0        # kept for bookkeeping only (the design already encodes it)

    def __post_init__(self):
        if self.design_points is None or self.y is None:
            raise ValueError("design_points and y must both be provided")
        if self.design_points.dim() != 2 or self.design_points.shape[1] != 2:
            raise ValueError("design_points must have shape (N, 2) = (omega, b)")

    @dataclass
    class Evaluation(ModelEvaluation["LogisticRFFBlasso"]):
        @cached_property
        def phi(self) -> Tensor:                       # (P, N)
            return rff_features(self.particles.positions, self.problem.design_points)

        @cached_property
        def signed_amps(self) -> Tensor:               # (P,)
            return self.particles.signs * self.amplitudes

        @cached_property
        def h_pred(self) -> Tensor:                    # (N,)  h_i = sum_j a_j phi_{x_j}(z_i)
            return (self.signed_amps[:, None] * self.phi).sum(dim=0)

        @cached_property
        def proximity(self) -> Tensor:
            """F_n(Phi mu) = mean_i softplus(-y_i h_i)."""
            yh = self.problem.y * self.h_pred
            return torch.nn.functional.softplus(-yh).mean()

        @cached_property
        def grad_F(self) -> Tensor:                    # (N,)  nabla_h F_n(h)_i = -y_i sigmoid(-y_i h_i) / N
            yh = self.problem.y * self.h_pred
            return -self.problem.y * torch.sigmoid(-yh) / self.problem.y.numel()

        @cached_property
        def Jp(self) -> Tensor:                        # (P,)  J'(x_j) = kappa + (Phi^* nabla F_n)(x_j)
            return self.problem.kappa + self.phi @ self.grad_F

        @cached_property
        def Jp_grad(self) -> Tensor:                   # (P, 1)  d/dx J'(x_j) = sum_i grad_F[i] d/dx phi_{x_j}(z_i)
            dphi = rff_features_dx(self.particles.positions, self.problem.design_points)   # (P, N)
            return (dphi @ self.grad_F).unsqueeze(-1)

    def eta_on_grid(self, particles: Particles, grid: Tensor, lam: float) -> Tensor:
        """Pre-dual certificate eta(x) = -(Phi^* nabla F_n)(x) / lam at the rows of `grid` (G, 1) or (G,)."""
        if grid.dim() == 1:
            grid = grid.unsqueeze(-1)
        ev = self(particles)
        phi_g = rff_features(grid, self.design_points)            # (G, N)
        return -(phi_g @ ev.grad_F) / lam

    def L_F_rescaled(self, particles: Particles, tau: float) -> float:
        """L_F(Phi mu || tau nabla F_n(Phi mu)); identical to LogisticGaussianBlasso (the loss is the same)."""
        with torch.no_grad():
            ev = self(particles)
            F_val = float(ev.proximity)
            h_pred = ev.h_pred
            grad_F = ev.grad_F
            h_tilde = tau * grad_F
            N = self.y.numel()
            p = torch.sigmoid(-self.y * h_pred)
            tp = tau * p
            F_star = float((torch.special.xlogy(tp, tp) + torch.special.xlogy(1.0 - tp, 1.0 - tp)).sum() / N)
            inner = float((h_pred * h_tilde).sum())
            return max(0.0, F_val + F_star - inner)


# -----------------------------------------------------------------------------
# Self-checks (run `python rff_gbl.py`)
# -----------------------------------------------------------------------------

def _self_check(kappa_psi: float = 0.03, n: int = 400_000, seed: int = 0) -> dict:
    """Monte-Carlo check of the model kernel and of the Fisher-Rao tensor, plus an autograd check of Jp_grad."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    omega = sample_omega(n, kappa_psi, gen)
    b = 2 * math.pi * torch.rand(n, generator=gen)
    z = torch.stack([omega, b], 1)
    us = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5])
    x0 = torch.zeros(1, 1)
    phi0 = rff_features(x0, z)[0]
    mc = np.array([float((phi0 * rff_features(torch.tensor([[u]]), z)[0]).mean()) for u in us])
    exact = sinc4_model_kernel(us, kappa_psi)
    g_mc = float((omega ** 2).mean())
    g_exact = 1.0 / (12.0 * kappa_psi ** 2)
    # autograd check of Jp_grad on a tiny problem
    zs = z[:2000]
    y = torch.where(torch.rand(2000, generator=gen) < 0.5, 1.0, -1.0)
    pb = LogisticRFFBlasso(kappa=0.1, design_points=zs, y=y, kappa_psi=kappa_psi)
    pos = torch.rand(7, 1)
    w = torch.rand(7) * 0.3
    s = torch.where(torch.rand(7) < 0.5, 1.0, -1.0)
    P = Particles(h=lambda r: r, positions=pos.clone(), weights=w.clone(), signs=s)
    ev = pb(P)
    Jp_grad = ev.Jp_grad.detach().reshape(-1)
    # finite differences of Jp wrt each particle position (Jp_j depends on x_j only)
    eps = 1e-4
    fd = []
    for j in range(7):
        pp = pos.clone(); pp[j, 0] += eps
        pm = pos.clone(); pm[j, 0] -= eps
        Pp = Particles(h=lambda r: r, positions=pp, weights=w.clone(), signs=s)
        Pm = Particles(h=lambda r: r, positions=pm, weights=w.clone(), signs=s)
        # hold h_pred fixed: J'(x) = kappa + sum_i grad_F[i] phi_x(z_i), grad_F evaluated at the current iterate
        gF = ev.grad_F.detach()
        fd.append(float(((rff_features(pp[j:j + 1], zs) - rff_features(pm[j:j + 1], zs)) @ gF) / (2 * eps)))
    fd = np.array(fd)
    return dict(us=us.tolist(), kernel_mc=mc.tolist(), kernel_exact=exact.tolist(),
                kernel_max_abs_err=float(np.abs(mc - exact).max()),
                g_mc=g_mc, g_exact=g_exact, g_rel_err=abs(g_mc - g_exact) / g_exact,
                Jp_grad=Jp_grad.tolist(), Jp_grad_fd=fd.tolist(),
                Jp_grad_max_abs_err=float(np.abs(Jp_grad.numpy() - fd).max()))


if __name__ == "__main__":
    import json
    out = _self_check()
    print(json.dumps(out, indent=1))

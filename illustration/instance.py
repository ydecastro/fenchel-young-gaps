"""The instance of the two figures: a population GBL with Gaussian shifted atoms.

Setting of Section 2.1 of the paper (Instance 1, shifted atoms), in dimension one:

* Design. The law rho_z of the design point is the uniform law on the N_Z midpoints z_j of
  Z = [Z_LO, Z_HI]. Z is a finite (hence compact) metric space and H = L^2(rho_z) = R^{N_Z} with
  <u, v> = (1/N_Z) sum_j u_j v_j. Nothing is sampled: the fidelity is the population risk of this law.
* Atoms. Gaussian profile of width s, phi(z - x) = exp(-(z - x)^2 / (2 s^2)), normalized to unit norm
  in H: phi_x = phi(. - x) / ||phi(. - x)||_H, x in X = [0, 1]. The normalization is differentiated
  exactly (quotient rule), so phi_x and its first three x-derivatives are exact on the design.
* Model kernel K(x, x') = <phi_x, phi_x'> ~ exp(-(x - x')^2 / (4 s^2)); Fisher-Rao tensor 1 / (2 s^2).
* Link. Bernoulli family with the logit link, A(t) = log(1 + e^t), or the Gaussian family A(t) = t^2/2
  (least squares, used as a reference in Figure 1(a)).
* Target mu* = c * sum_i a_i delta_{x_i}, well specified: m* = A'(Phi mu*); Fisher weight pi* = A''(Phi mu*).
  The amplitude scale c is the only knob of the figures; b* = ||Phi mu*||_inf = 2.468 c.
* Noise. A deterministic tilt w in H: F_w = F_0 + <w, .>. For the Bernoulli family the tilted mean
  m* - w must stay in [0, 1].

All quantities are numpy float64. No randomness.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Z_LO, Z_HI, N_Z = -0.25, 1.25, 3000     # design: uniform law on N_Z midpoints of [Z_LO, Z_HI]
X_LO, X_HI = 0.0, 1.0                    # spike domain X
WIDTH_S = 0.05                           # width s of the Gaussian profile
X_STAR = np.array([0.20, 0.50, 0.80])    # spike positions
A_STAR = np.array([0.60, -0.55, 0.45])   # signed amplitudes at c = 1
X0_TILT = 0.65                           # the tilt direction u is proportional to -pi* phi_{X0_TILT}
SCALE_NDSC = 1.0                         # amplitude scale where the NDSC holds (b* = 2.47)
SCALE_FAIL = 2.5                         # amplitude scale where it fails (b* = 6.17)


# ----------------------------------------------------------------------------
# Links (canonical exponential families)
# ----------------------------------------------------------------------------
def _sigmoid(t):
    t = np.asarray(t, dtype=float)
    out = np.empty_like(t)
    pos = t >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-t[pos]))
    e = np.exp(t[~pos])
    out[~pos] = e / (1.0 + e)
    return out


class Logistic:
    name = "logistic"
    Abar = 0.25

    @staticmethod
    def A(t):
        t = np.asarray(t, dtype=float)
        return np.logaddexp(0.0, t)

    @staticmethod
    def A1(t):
        return _sigmoid(t)

    @staticmethod
    def A2(t):
        s = _sigmoid(t)
        return s * (1.0 - s)

    @staticmethod
    def A3(t):
        s = _sigmoid(t)
        return s * (1.0 - s) * (1.0 - 2.0 * s)

    @staticmethod
    def bregman_conj(u, p):
        """A*(u) + A(t) - u t with p = A'(t): KL(Bern(u) || Bern(p)), u in [0, 1]."""
        u = np.asarray(u, dtype=float)
        p = np.asarray(p, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = np.where(u > 0, u * (np.log(u) - np.log(p)), 0.0)
            t2 = np.where(u < 1, (1 - u) * (np.log1p(-u) - np.log1p(-p)), 0.0)
        return t1 + t2


class Gaussian:
    name = "gaussian"
    Abar = 1.0

    @staticmethod
    def A(t):
        return 0.5 * np.asarray(t, dtype=float) ** 2

    @staticmethod
    def A1(t):
        return np.asarray(t, dtype=float)

    @staticmethod
    def A2(t):
        return np.ones_like(np.asarray(t, dtype=float))

    @staticmethod
    def A3(t):
        return np.zeros_like(np.asarray(t, dtype=float))

    @staticmethod
    def bregman_conj(u, p):
        """A*(u) + A(t) - u t with p = A'(t) = t: (u - p)^2 / 2."""
        return 0.5 * (np.asarray(u) - np.asarray(p)) ** 2


LINKS = {"logistic": Logistic, "gaussian": Gaussian}


# ----------------------------------------------------------------------------
# Instance
# ----------------------------------------------------------------------------
@dataclass
class Instance:
    link_name: str = "logistic"
    x_star: np.ndarray = field(default_factory=lambda: X_STAR.copy())
    a_star: np.ndarray = field(default_factory=lambda: A_STAR.copy())
    s: float = WIDTH_S
    z_lo: float = Z_LO
    z_hi: float = Z_HI
    n_z: int = N_Z
    x_lo: float = X_LO
    x_hi: float = X_HI

    def __post_init__(self):
        self.link = LINKS[self.link_name]
        self.x_star = np.asarray(self.x_star, dtype=float)
        self.a_star = np.asarray(self.a_star, dtype=float)
        self.k = len(self.x_star)
        self.s_star = np.sign(self.a_star)
        dz = (self.z_hi - self.z_lo) / self.n_z
        self.z = self.z_lo + dz * (np.arange(self.n_z) + 0.5)
        self.g_star = self.Phi(self.a_star, self.x_star)
        self.m_star = self.link.A1(self.g_star)
        self.pi_star = self.link.A2(self.g_star)
        self.b_star = float(np.max(np.abs(self.g_star)))
        self.kappa = np.sqrt(2.0) * self.s          # resolution of the model kernel
        self.fisher_g = 1.0 / (2.0 * self.s ** 2)   # Fisher-Rao tensor of the model kernel

    # -- inner product of H = L^2(rho_z) ---------------------------------------
    def ip(self, u, v):
        return np.mean(np.asarray(u) * np.asarray(v), axis=-1)

    def norm(self, u):
        return float(np.sqrt(self.ip(u, u)))

    def norm_H0inv(self, w):
        """||w||_{H_0^{-1}} = (int w^2 / pi* d rho_z)^{1/2}, the noise norm of Definition 3.1."""
        return float(np.sqrt(np.mean(np.asarray(w) ** 2 / self.pi_star)))

    # -- atoms and their x-derivatives, exactly normalized ---------------------
    def _raw(self, x):
        x = np.atleast_1d(np.asarray(x, dtype=float))[:, None]
        d = self.z[None, :] - x
        u = np.exp(-0.5 * d ** 2 / self.s ** 2)
        u1 = d / self.s ** 2 * u                              # d/dx u
        u2 = (d ** 2 / self.s ** 4 - 1.0 / self.s ** 2) * u   # d2/dx2 u
        u3 = (d ** 3 / self.s ** 6 - 3.0 * d / self.s ** 4) * u
        return u, u1, u2, u3

    def _normalized(self, x, order):
        u, u1, u2, u3 = self._raw(x)
        # sq = ||phi(. - x)||_H^2 and its first three x-derivatives
        sq = np.mean(u * u, axis=1)[:, None]
        sq1 = 2.0 * np.mean(u * u1, axis=1)[:, None]
        sq2 = 2.0 * np.mean(u1 * u1 + u * u2, axis=1)[:, None]
        sq3 = 2.0 * np.mean(3.0 * u1 * u2 + u * u3, axis=1)[:, None]
        # c(x) = sq^{-1/2} and its derivatives
        c = sq ** -0.5
        c1 = -0.5 * sq ** -1.5 * sq1
        c2 = 0.75 * sq ** -2.5 * sq1 ** 2 - 0.5 * sq ** -1.5 * sq2
        c3 = (-1.875 * sq ** -3.5 * sq1 ** 3 + 2.25 * sq ** -2.5 * sq1 * sq2
              - 0.5 * sq ** -1.5 * sq3)
        if order == 0:
            return c * u
        if order == 1:
            return c * u1 + c1 * u
        if order == 2:
            return c * u2 + 2 * c1 * u1 + c2 * u
        if order == 3:
            return c * u3 + 3 * c1 * u2 + 3 * c2 * u1 + c3 * u
        raise ValueError(order)

    def atoms(self, x):
        return self._normalized(x, 0)

    def datoms(self, x):
        return self._normalized(x, 1)

    def d2atoms(self, x):
        return self._normalized(x, 2)

    def d3atoms(self, x):
        return self._normalized(x, 3)

    # -- forward operator and its pre-adjoint ----------------------------------
    def Phi(self, a, x):
        a = np.atleast_1d(np.asarray(a, dtype=float))
        if a.size == 0:
            return np.zeros(self.n_z)
        return a @ self.atoms(x)

    def Phi_adj(self, h, xs, order=0):
        """x -> d^order/dx^order <phi_x, h>_H evaluated at the points xs."""
        xs = np.atleast_1d(np.asarray(xs, dtype=float))
        h = np.asarray(h)
        out = np.empty((len(xs),) + h.shape[1:])
        for i0 in range(0, len(xs), 1500):           # chunks: bounded memory
            M = self._normalized(xs[i0:i0 + 1500], order)
            out[i0:i0 + 1500] = M @ h / self.n_z
        return out

    # -- tilted risk -------------------------------------------------------------
    def grad_F(self, h, w=None):
        g = self.link.A1(h) - self.m_star
        return g if w is None else g + w

    def F(self, h, w=None):
        """F_w(h) = int [A(h) - (m* - w) h] d rho_z (the constant c_w is dropped)."""
        mw = self.m_star if w is None else self.m_star - w
        return float(np.mean(self.link.A(h) - mw * h))

    # -- joint family Gamma_{x*} and the vanishing-derivatives precertificate --
    def Gamma(self, x=None):
        x = self.x_star if x is None else np.asarray(x, dtype=float)
        return np.vstack([self.atoms(x), self.datoms(x)])   # (2k, N_Z), d = 1

    def precertificate(self, weight=None):
        """p_V* = H0 Gamma (Gamma* H0 Gamma)^{-1} (s*; 0), the precertificate of Definition 3.1.

        weight=None uses the Fisher weight pi*; weight=1 gives the least-squares precertificate.
        Returns (p_V, G) with G = Gamma* H0 Gamma."""
        pi = self.pi_star if weight is None else weight
        Gam = self.Gamma()
        G = (Gam * pi[None, :]) @ Gam.T / self.n_z
        rhs = np.concatenate([self.s_star, np.zeros(self.k)])
        c = np.linalg.solve(G, rhs)
        p_V = pi * (c @ Gam)
        return p_V, G

    # -- tilt direction ----------------------------------------------------------
    def tilt_direction(self, x0=X0_TILT, sign=-1.0):
        """The direction u of the figures: u proportional to -pi* phi_{x0}, with ||u||_{H_0^{-1}} = 1.

        It is the first-order tilt of an unmodelled positive spike at x0:
        P(y=1|z) = A'(g* + eps phi_x0) ~ m* + eps pi* phi_x0, i.e. w = -eps pi* phi_x0."""
        v = sign * self.pi_star * self.atoms([x0])[0]
        return v / self.norm_H0inv(v)


def make_instance(link="logistic", scale=1.0, **kw):
    """The instance with amplitudes scale * A_STAR (the amplitude scale c of the figures)."""
    a = kw.pop("a_star", A_STAR) * scale
    return Instance(link_name=link, a_star=a, **kw)


if __name__ == "__main__":
    for ln in ("logistic", "gaussian"):
        inst = make_instance(ln)
        print(ln, "b* =", round(inst.b_star, 4),
              "pi* range =", (round(inst.pi_star.min(), 4), round(inst.pi_star.max(), 4)),
              "kappa =", inst.kappa,
              "min separation (Fisher-Rao units) =", np.min(np.diff(inst.x_star)) / inst.kappa)

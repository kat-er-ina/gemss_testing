"""Plan sec. 50.48: the spike-and-slab LASSO prior (option D of sec. 50.46) as a GEMSS prior.

Prior (Rockova & George 2018, JASA 113, doi:10.1080/01621459.2016.1260469; library key rockova2018_spike-slab-lasso,
metadata verified via Crossref), independent over coordinates:
    p(z_j) = theta * psi(z_j; lam1) + (1 - theta) * psi(z_j; lam0),   psi(z; lam) = lam / 2 * exp(-lam |z|),
with a Laplace slab (small lam1) and a Laplace spike (large lam0); theta fixed (default D / p, expected size D, as the
standard spike-and-slab of sec. 50). We use the prior inside GEMSS's variational mixture, not the authors' estimator.

Declared treatment of the kink at 0: |z| is smoothed as a(z) = sqrt(z^2 + eps^2) - eps (so a(0) = 0), eps = eps_rel / lam0;
(default eps_rel 0.1 here; sec. 50.48 runs use eps_rel 1.0, smoothing at the spike scale: with 0.1 the curvature near 0
(lam0 / eps ~ 2e4) froze the 1/L steps at ~4e-6 and the components never left their random start). The natural-gradient step needs a Hessian diagonal; the
exact Laplace log density has zero curvature away from 0 and a delta at 0. The densities are not renormalised after
smoothing (the change is O(eps) and constant in z only to first order; the ELBO is reported for completeness only).

Closed form, with l_k = log w_k + log(lam_k / 2) - lam_k a(z), r = sigmoid(l1 - l0) (slab responsibility):
    log p = logaddexp(l1, l0)
    d l_k / dz = -lam_k z / s,  d2 l_k / dz2 = -lam_k eps^2 / s^3,  s = sqrt(z^2 + eps^2)
    g = r l1' + (1 - r) l0',   H = r l1'' + (1 - r) l0'' + r (1 - r) (l1' - l0')^2
Checked against autograd in diagnostics/ssl_prior_check.py.
"""
import math

import torch


class SSLPrior:
    """Spike-and-slab LASSO prior with closed-form terms; plugs into WeightFixRunner via `closed_form`."""

    closed_form = True

    def __init__(self, n_features: int, lam0: float, lam1: float, theta: float, eps_rel: float = 0.1):
        if not (lam0 > lam1 > 0 and 0 < theta < 1):
            raise ValueError("SSL prior: need lam0 > lam1 > 0 and 0 < theta < 1")
        self.n_features, self.lam0, self.lam1, self.theta = n_features, float(lam0), float(lam1), float(theta)
        self.eps = float(eps_rel) / float(lam0)

    def _parts(self, z):
        s = torch.sqrt(z ** 2 + self.eps ** 2)
        a = s - self.eps
        c1 = math.log(self.theta) + math.log(self.lam1 / 2)
        c0 = math.log(1 - self.theta) + math.log(self.lam0 / 2)
        l1, l0 = c1 - self.lam1 * a, c0 - self.lam0 * a
        return s, l1, l0

    def log_prob(self, z: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        _, l1, l0 = self._parts(z)
        return torch.logaddexp(l1, l0).sum(-1)

    def slab_responsibility(self, z: torch.Tensor) -> torch.Tensor:
        _, l1, l0 = self._parts(z)
        return torch.sigmoid(l1 - l0)

    def terms(self, z: torch.Tensor):
        s, l1, l0 = self._parts(z)
        lp = torch.logaddexp(l1, l0).sum(-1)
        r = torch.sigmoid(l1 - l0)
        d1, d0 = -self.lam1 * z / s, -self.lam0 * z / s
        e = self.eps ** 2 / s ** 3
        g = r * d1 + (1 - r) * d0
        H = -(r * self.lam1 + (1 - r) * self.lam0) * e + r * (1 - r) * (d1 - d0) ** 2
        return lp, g, H

    def crossover(self) -> float:
        """|z| where the equal-weight (unsmoothed) slab and spike densities cross: ln(lam0 / lam1) / (lam0 - lam1)."""
        return math.log(self.lam0 / self.lam1) / (self.lam0 - self.lam1)


def make_ssl(sel, lam0: float, lam1: float, theta: float = None, eps_rel: float = 0.1):
    """Replace a GEMSS selector's prior by the SSL prior. theta defaults to D / p (the selector's sss_sparsity / p)."""
    p = sel.mixture.mu.shape[1]
    if theta is None:
        D = getattr(sel, "sss_sparsity", None) or getattr(getattr(sel, "prior", None), "sparsity", None) or 10
        theta = D / p
    sel.prior = SSLPrior(p, lam0, lam1, theta, eps_rel)
    return sel

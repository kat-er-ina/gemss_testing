"""Plan sec. 50.53: a non-local spike-and-slab prior (option J of sec. 50.46) as a GEMSS prior.

Per coordinate, a Gaussian spike and a first-order moment (MOM) slab:
    p(z) = theta * MOM(z; tau) + (1 - theta) * N(z; 0, s^2),   MOM(z; tau) = (z^2 / tau^2) N(z; 0, tau^2),
the MOM density integrating to 1 and vanishing at 0 (a non-local prior: a coefficient is either at spike scale or
clearly away from 0; Johnson & Rossell's MOM family, cited from memory: verify before citing). theta fixed (default
D / p). s = spike s.d. (as GEMSS's var_spike, a standard deviation), tau = slab scale (MOM mode at sqrt(2) tau).

log MOM uses log(z^2 + eps^2) for log z^2 (eps = 1e-3 * s), so the terms stay finite at z = 0; the slab responsibility
there is ~ (eps / tau)^2 and the slab's large derivatives are multiplied by it.
With l1 = log theta + log(z^2 + eps^2) - 3 log tau - z^2 / (2 tau^2) - log sqrt(2 pi),
     l0 = log(1 - theta) - log s - z^2 / (2 s^2) - log sqrt(2 pi),  r = sigmoid(l1 - l0):
    l1' = 2 z / (z^2 + eps^2) - z / tau^2,   l1'' = 2 (eps^2 - z^2) / (z^2 + eps^2)^2 - 1 / tau^2
    l0' = -z / s^2,                          l0'' = -1 / s^2
    g = r l1' + (1 - r) l0',  H = r l1'' + (1 - r) l0'' + r (1 - r) (l1' - l0')^2
Checked against autograd in diagnostics/nonlocal_prior_check.py.
"""
import math

import torch

_HL2PI = 0.5 * math.log(2 * math.pi)


class MOMSpikeSlabPrior:
    closed_form = True

    def __init__(self, n_features: int, s: float, tau: float, theta: float, eps_rel: float = 1e-3):
        if not (tau > 0 and s > 0 and 0 < theta < 1):
            raise ValueError("MOM prior: need s > 0, tau > 0, 0 < theta < 1")
        self.n_features, self.s, self.tau, self.theta = n_features, float(s), float(tau), float(theta)
        self.eps = float(eps_rel) * float(s)

    def _parts(self, z):
        q = z ** 2 + self.eps ** 2
        l1 = math.log(self.theta) + torch.log(q) - 3 * math.log(self.tau) - z ** 2 / (2 * self.tau ** 2) - _HL2PI
        l0 = math.log(1 - self.theta) - math.log(self.s) - z ** 2 / (2 * self.s ** 2) - _HL2PI
        return q, l1, l0

    def log_prob(self, z: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        _, l1, l0 = self._parts(z)
        return torch.logaddexp(l1, l0).sum(-1)

    def terms(self, z: torch.Tensor):
        q, l1, l0 = self._parts(z)
        lp = torch.logaddexp(l1, l0).sum(-1)
        r = torch.sigmoid(l1 - l0)
        d1 = 2 * z / q - z / self.tau ** 2
        d0 = -z / self.s ** 2
        h1 = 2 * (self.eps ** 2 - z ** 2) / q ** 2 - 1 / self.tau ** 2
        h0 = -1.0 / self.s ** 2
        g = r * d1 + (1 - r) * d0
        H = r * h1 + (1 - r) * h0 + r * (1 - r) * (d1 - d0) ** 2
        return lp, g, H

    def crossover(self) -> float:
        """|z| > 0 where the equal-weight MOM slab and Gaussian spike densities cross (bisection above the spike)."""
        f = lambda z: (2 * math.log(z) - 3 * math.log(self.tau) - z ** 2 / (2 * self.tau ** 2)) - \
            (-math.log(self.s) - z ** 2 / (2 * self.s ** 2))
        lo, hi = self.s, 10 * self.tau
        if f(lo) > 0:                                   # spike negligible already at its own s.d.
            return lo
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return 0.5 * (lo + hi)


def make_mom(sel, s: float, tau: float, theta: float = None, eps_rel: float = 1e-3):
    p = sel.mixture.mu.shape[1]
    if theta is None:
        D = getattr(sel, "sss_sparsity", None) or 10
        theta = D / p
    sel.prior = MOMSpikeSlabPrior(p, s, tau, theta, eps_rel)
    return sel

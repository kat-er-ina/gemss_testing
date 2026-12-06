"""Weight-gradient fixes for GEMSS (special-issue comparison plan, sec. 14).

GEMSS (gemss 1.1.0) draws the mixture component with ``torch.multinomial``, so
autograd only sees the mixture weights through -log q(z) at fixed z, whose
expectation is zero: the weights random-walk (plan sec. 13). This module keeps
GEMSS's model -- its prior, its unit-noise Gaussian likelihood and its
mixture of diagonal Gaussians, as built by ``BayesianFeatureSelector`` -- and
swaps only the optimisation loop:

  current     GEMSS's own loop (``sel.optimize``), unchanged                    [F0]
  frozen      as current, weights held at their initial value 1/K           [control]
  strat       stratified ELBO: n draws from EVERY component and
              ELBO = sum_k a_k mean_b h(z_kb); autograd then gives the exact
              weight gradient and no component goes without draws. Adam.        [F1]
  score       GEMSS's sampler; weight gradient by the score function
              mean_b (h_b - leave-one-out mean) * d log q(z_b) / d logits
              (Euclidean form of Lin, Khan & Schmidt 2019, App. B.3). Adam.     [F2]
  ngvi        natural-gradient VI for a diagonal mixture of Gaussians, the updates of
              Lin, Khan & Schmidt (2019, ICML, arXiv 1906.02914) eq. 16:
                prec_c  <- prec_c + b E_qc[H] (+ b^2 E_qc[H]^2 / (2 prec_c))
                mu_c    <- mu_c - b E_qc[g] / prec_c
                logit_c <- logit_c - b_w (E_qc[h] - E_qK[h])
              with g / H the gradient / Hessian diagonal of h = log q - log p(y, z) in
              closed form. Expectations are taken with draws from EACH component
              (their derivation's E_{q(z|w=c)} form). The b^2 term is the positive-
              definite correction of the improved Bayesian learning rule, which
              keeps precisions positive.                                          [F3]
  ngvi_mix    the same updates estimated as in their paper, from mixture draws
              weighted by d_c = q_c(z)/q(z). Diverges on our problems: a rarely
              drawn low-weight component gets d_c ~ 1/a_c, an effective step > 1,
              and the b^2 term then explodes. Kept to document that.
  fixedpoint  GEMSS's sampler with the weights held fixed between updates; every
              ``fp_every`` steps a_k <- a_k exp(eta (E_qk[f] - E_q[f])) from
              ``fp_draws`` draws per component, f = log p(y, z) - log q(z). With
              eta = 1 and separated components this is the closed form
              a_k ∝ exp(component ELBO).                                         [F4]

Every estimator except ``current`` / ``frozen`` uses a numerically stable softmax
for the weights (GEMSS's ``get_alpha`` exponentiates raw logits and silently falls
back to uniform weights on overflow).
"""

import math
import time
import types
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from gemss.feature_selection.inference import BayesianFeatureSelector
from gemss.feature_selection.models import SpikeAndSlabPrior, StructuredSpikeAndSlabPrior, StudentTPrior

from .mechanism_gemss import MechanismGEMSSWrapper, _elbo_plateau_iter

ESTIMATORS = ("current", "frozen", "strat", "score", "ngvi", "ngvi_mix", "fixedpoint", "ngvi_frozen",
              "f0_joint", "f0_dec", "f0_ind", "ngvi_dec")
# Coupling test (plan sec. 18):
#   f0_joint  F0's step (multinomial draws, Adam, published get_alpha) through the generic path, so that
#             f0_dec differs from it only in log q.
#   f0_dec    as f0_joint, but each draw's log q uses its own component only: log a_k + log N_k(z).
#             Removes exactly the entropy coupling between components.
#   f0_ind    K independent one-component fits: strat_draws (default ceil(16/K)) draws per component,
#             objective sum_k E_qk[log p - log N_k], weights fixed (irrelevant). One Adam over all
#             parameters is equivalent to K separate Adams (Adam is elementwise).
#   ngvi_dec  ngvi with the own-component log q terms (= independent NGD fits; the weights converge to
#             a_k ~ exp(per-component ELBO), i.e. a post-hoc weighting).
F0_GENERIC = ("f0_joint", "f0_dec", "f0_ind")
# ngvi_frozen (plan sec. 16): the ngvi updates for means and precisions with the weight step set to 0,
# i.e. weights stay at their uniform start; separates "NGD components" from "learned weights".
LOG2PI = math.log(2 * math.pi)


# ----------------------------------------------------------------------------- mixture helpers
def log_alpha(mix) -> torch.Tensor:
    """log weights, stable: log_softmax([logits, 0])."""
    la = mix._log_alpha
    return F.log_softmax(torch.cat([la, la.new_zeros(1)]), dim=0)


def _stable_get_alpha(self) -> torch.Tensor:
    la = self._log_alpha
    return F.softmax(torch.cat([la, la.new_zeros(1)]), dim=0)


def comp_logpdf(z: torch.Tensor, mu: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """log N(z | mu_k, diag var_k) for every draw and component: (B, K). Same
    expression as GaussianMixture.log_prob."""
    return -0.5 * torch.sum(torch.log(2 * torch.pi * var)[None] + (z[:, None, :] - mu[None]) ** 2 / var[None], dim=-1)


def logq_terms(z, mu, var, la):
    """log q(z), its gradient and Hessian diagonal for a diagonal Gaussian mixture,
    plus responsibilities r (B, K). Closed form, no autograd."""
    lpk = comp_logpdf(z, mu, var) + la[None]
    lq = torch.logsumexp(lpk, -1)
    r = torch.softmax(lpk, -1)
    sk = -(z[:, None, :] - mu[None]) / var[None]                    # d log q_k / dz
    g = (r[..., None] * sk).sum(1)
    H = (r[..., None] * (-1.0 / var[None] + sk ** 2)).sum(1) - g ** 2
    return lq, g, H, r


def sss_scaled_terms(z, ls, ll, P, sup=None):
    """Plan sec. 50.18: GEMSS's structured spike-and-slab estimator (log-mean-exp over supports drawn afresh, the
    same draw as RegressionTarget._prior_terms) with PER-DRAW spike and slab s.d. s = exp(ls), v = exp(ll), each (B,),
    and the NORMALISED Gaussian density -1/2 (z/s)^2 - log s - 1/2 log 2 pi. gemss's -1/2 log s is a constant only
    while s is fixed; with a learned or noise-scaled width it would bias the width.
    Returns lp (B,); d lp / dz and its Hessian diagonal (B, p); and the gradient and Hessian of lp in (ls, ll):
    g_s, g_l, H_ss, H_ll, H_sl (B,). Exact, including the variance over supports
    (d^2 LSE = E[d^2 a] + Var[d a])."""
    p, D = z.shape[-1], P.sparsity
    if sup is None:
        if P._all_supports is not None:
            sup = torch.tensor(P._all_supports, dtype=torch.long, device=z.device)
        else:
            S = int(np.round(100 * P.sample_more_priors_coeff)) if P.sample_more_priors_coeff else 100
            sup = torch.topk(torch.rand(S, p, device=z.device), k=D, dim=1).indices
    m = torch.zeros(sup.shape[0], p, device=z.device, dtype=z.dtype)
    m.scatter_(1, sup, 1.0)
    s, v = ls.exp()[:, None], ll.exp()[:, None]
    qs, qv = (z / s) ** 2, (z / v) ** 2
    spike = -0.5 * qs - ls[:, None] - 0.5 * LOG2PI
    slab = -0.5 * qv - ll[:, None] - 0.5 * LOG2PI
    a = spike.sum(-1, keepdim=True) + (slab - spike) @ m.T              # (B, S)
    lp = torch.logsumexp(a, -1) - math.log(sup.shape[0])
    pi = torch.softmax(a, -1)
    pj = pi @ m                                                         # P_w(j in S)
    d1 = -z / v ** 2 + z / s ** 2
    d2 = -1.0 / v ** 2 + 1.0 / s ** 2
    gz = -z / s ** 2 + pj * d1
    Hz = -1.0 / s ** 2 + pj * d2 + d1 ** 2 * pj * (1 - pj)
    k, l = qs - 1.0, qv - 1.0                                           # d spike_j / d ls, d slab_j / d ll
    Mk, Ml = k @ m.T, l @ m.T                                           # (B, S) sums over the support
    Ek, El = (pi * Mk).sum(-1), (pi * Ml).sum(-1)
    ck, cl = Mk - Ek[:, None], Ml - El[:, None]                         # centred (no cancellation in float32)
    g_s = k.sum(-1) - Ek                                                # E sum_{j not in S} k_j
    g_l = El
    H_ss = -2.0 * (qs * (1 - pj)).sum(-1) + (pi * ck ** 2).sum(-1)
    H_ll = -2.0 * (qv * pj).sum(-1) + (pi * cl ** 2).sum(-1)
    H_sl = -(pi * ck * cl).sum(-1)
    return lp, gz, Hz, g_s, g_l, H_ss, H_ll, H_sl


# ----------------------------------------------------------------------------- targets
class Target:
    """log p(y, z) up to a constant. ``logp`` is autograd-able; ``terms`` returns
    (logp, grad, hess_diag) in closed form (needed by ngvi only)."""

    def logp(self, z: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def terms(self, z: torch.Tensor):  # pragma: no cover - interface
        raise NotImplementedError


class RegressionTarget(Target):
    """GEMSS's model: its prior object plus -1/2 ||X z - y||^2."""

    def __init__(self, sel: BayesianFeatureSelector):
        if sel._has_missing_X:
            raise ValueError("weightfix estimators do not handle missing X")
        self.sel, self.prior, self.X, self.y = sel, sel.prior, sel.X, sel.y
        self.colsq = (self.X ** 2).sum(0)
        self.omega = 1.0                              # likelihood tempering (plan sec. 19, annealing)

    lik_curv = 1.0                                    # bound on the likelihood Hessian: lik_curv * X^T X

    def curv_matvec(self, V):
        """Rows of V (K, p) times the likelihood curvature bound omega * lik_curv * X^T X (plan sec. 37)."""
        return self.omega * self.lik_curv * ((V @ self.X.T) @ self.X)

    def logp(self, z):
        P = self.sel.prior
        if isinstance(P, SpikeAndSlabPrior) and torch.is_tensor(P.w_slab):
            # per-coordinate weights (plan sec. 24): GEMSS's log(w1 N1 + w2 N2) underflows to log 0 for a pure-spike
            # coordinate at |z| > ~1.3 in float32; the same density in logaddexp form (scalar path unchanged)
            return self._prior_terms(z)[0] + self.omega * self.sel.log_likelihood(z)
        return self.sel.prior.log_prob(z) + self.omega * self.sel.log_likelihood(z)

    def _prior_terms(self, z):
        P = self.prior
        if getattr(P, "exact", False):                # plan sec. 47: exact structured spike-and-slab density
            return P.terms(z)
        if getattr(P, "closed_form", False):          # plan sec. 50.48: priors with their own closed-form terms (SSL)
            return P.terms(z)
        if isinstance(P, SpikeAndSlabPrior):          # p_j = w1 N(z; 0, s1) + w2 N(z; 0, s2), s = s.d.
            s1, s2, w1, w2 = P.var_slab, P.var_spike, P.w_slab, P.w_spike
            # weights may be per-coordinate tensors (plan sec. 24: Gaussian-nuisance control, slab weight 0 on
            # nuisance coordinates -> log 0 = -inf -> pure spike); the scalar path is unchanged (bit-identical)
            lw = lambda w: torch.log(w.to(z)) if torch.is_tensor(w) else math.log(w)
            l1 = lw(w1) - 0.5 * (z / s1) ** 2 - math.log(s1)
            l2 = lw(w2) - 0.5 * (z / s2) ** 2 - math.log(s2)
            lp = torch.logaddexp(l1, l2).sum(-1)
            r = torch.sigmoid(l1 - l2)
            a1, a2 = 1.0 / s1 ** 2, 1.0 / s2 ** 2
            prec = r * a1 + (1 - r) * a2
            return lp, -z * prec, -prec + z ** 2 * r * (1 - r) * (a1 - a2) ** 2
        if isinstance(P, StructuredSpikeAndSlabPrior):
            # Same estimator as P.log_prob (log-mean-exp over supports drawn afresh),
            # same RNG calls, same (non-standard) normalisation -0.5 (z/v)^2 - 0.5 log v.
            p, D = z.shape[-1], P.sparsity
            if P._all_supports is not None:
                sup = torch.tensor(P._all_supports, dtype=torch.long, device=z.device)
            else:
                S = int(np.round(100 * P.sample_more_priors_coeff)) if P.sample_more_priors_coeff else 100
                sup = torch.topk(torch.rand(S, p, device=z.device), k=D, dim=1).indices
            m = torch.zeros(sup.shape[0], p, device=z.device, dtype=z.dtype)
            m.scatter_(1, sup, 1.0)
            vl, vs = P.var_slab, P.var_spike
            spike = -0.5 * ((z / vs) ** 2 + math.log(vs))
            slab = -0.5 * ((z / vl) ** 2 + math.log(vl))
            delta = slab - spike
            a = spike.sum(-1, keepdim=True) + delta @ m.T              # (B, S)
            lp = torch.logsumexp(a, -1) - math.log(sup.shape[0])
            pj = torch.softmax(a, -1) @ m                               # P_w(j in S)
            d1 = -z / vl ** 2 + z / vs ** 2
            d2 = -1.0 / vl ** 2 + 1.0 / vs ** 2
            g = -z / vs ** 2 + pj * d1
            H = -1.0 / vs ** 2 + pj * d2 + d1 ** 2 * pj * (1 - pj)
            return lp, g, H
        if isinstance(P, StudentTPrior):              # plan sec. 50: same (unnormalised) density as P.log_prob
            nu, s2 = float(P.df), float(P.scale) ** 2
            u = nu * s2 + z ** 2
            lp = (-0.5 * (nu + 1) * torch.log1p(z ** 2 / (nu * s2))).sum(-1)
            return lp, -(nu + 1) * z / u, -(nu + 1) * (nu * s2 - z ** 2) / u ** 2
        raise ValueError(f"ngvi: no closed form for prior {type(P).__name__}")

    def terms(self, z):
        lp, gp, Hp = self._prior_terms(z)
        res = z @ self.X.T - self.y[None]
        w = self.omega
        self.last_rss = (res ** 2).sum(-1)              # per draw; the noise-variance estimate reads it (sec. 50.8)
        return lp - 0.5 * w * self.last_rss, gp - w * (res @ self.X), Hp - w * self.colsq[None]


class LogisticTarget(RegressionTarget):
    """GEMSS's prior plus the Bernoulli likelihood of LogisticBayesianFeatureSelector (logits = X z, no intercept).
    Plan sec. 30: the ngvi estimators need the likelihood's gradient and Hessian diagonal in closed form;
    RegressionTarget.terms would silently use the Gaussian (L2) ones. logp is inherited (it calls the selector's own
    Bernoulli log_likelihood), so logp and terms describe the same model."""

    lik_curv = 0.25                                   # sigma (1 - sigma) <= 1/4: the logistic smoothness bound

    def terms(self, z):
        lp, gp, Hp = self._prior_terms(z)
        y = self.y.reshape(1, -1)
        logits = z @ self.X.T                                         # (B, n)
        s = torch.sigmoid(logits)
        ll = -F.binary_cross_entropy_with_logits(logits, y.expand_as(logits), reduction="none").sum(-1)
        w = self.omega
        return lp + w * ll, gp + w * ((y - s) @ self.X), Hp - w * ((s * (1 - s)) @ (self.X ** 2))


class GaussMixTarget(Target):
    """Unnormalised target sum_m w_m N(z | c_m, s^2 I) (for the known-weight check)."""

    def __init__(self, centers: torch.Tensor, weights, sd: float):
        self.c = centers
        self.var = torch.full_like(centers, sd ** 2)
        self.la = torch.log(torch.as_tensor(weights, dtype=centers.dtype))

    def logp(self, z):
        return torch.logsumexp(comp_logpdf(z, self.c, self.var) + self.la[None], -1)

    def terms(self, z):
        lq, g, H, _ = logq_terms(z, self.c, self.var, self.la)
        return lq, g, H


# ----------------------------------------------------------------------------- runner
class WeightFixRunner:
    """Runs one of ESTIMATORS on a GaussianMixture ``mix`` against ``target``.

    For the regression model, ``current`` and ``frozen`` call ``sel.optimize`` so
    that ``current`` is GEMSS's code path bit for bit. ``run(n)`` can be called
    repeatedly (trajectory checkpoints); optimiser state persists."""

    def __init__(self, mix, target: Target, estimator: str, batch_size: int = 16, lr: float = 0.01,
                 sel: Optional[BayesianFeatureSelector] = None, strat_draws: Optional[int] = None,
                 ngvi_beta: float = 0.02, ngvi_beta_w: Optional[float] = None,
                 fp_every: int = 100, fp_draws: int = 64, fp_eta: float = 1.0, logit_clip: float = 80.0,
                 anneal: Optional[tuple] = None, tie: Optional[torch.Tensor] = None,
                 spike_path: Optional[tuple] = None, step_rule: str = "fixed", pow_iters0: int = 30,
                 eb_student: Optional[Dict[str, Any]] = None, noise: Optional[Dict[str, Any]] = None,
                 latent: Optional[Dict[str, Any]] = None):
        if estimator not in ESTIMATORS:
            raise ValueError(f"unknown estimator {estimator}")
        self.mix, self.target, self.est, self.sel = mix, target, estimator, sel
        self.B, self.K, self.p = batch_size, mix.mu.shape[0], mix.mu.shape[1]
        self.strat_n = strat_draws or max(1, math.ceil(batch_size / self.K))
        self.beta, self.beta_w = ngvi_beta, (ngvi_beta if ngvi_beta_w is None else ngvi_beta_w)
        if estimator == "ngvi_frozen":
            self.beta_w = 0.0
        self.fp_every, self.fp_draws, self.fp_eta, self.clip = fp_every, fp_draws, fp_eta, logit_clip
        self.t = 0
        # annealing (plan sec. 19): likelihood weight omega(t) = omega0 ** (1 - t / T) for t < T, then 1
        self.anneal = tuple(anneal) if anneal and anneal[0] is not None and anneal[0] < 1 else None
        if self.anneal and estimator in ("current", "frozen") and sel is not None:
            raise ValueError("annealing needs the generic loop: use f0_joint instead of current")
        if estimator not in ("current", "frozen") + F0_GENERIC:
            mix.get_alpha = types.MethodType(_stable_get_alpha, mix)
        if estimator in ("frozen", "fixedpoint", "f0_ind"):
            mix._log_alpha.requires_grad_(False)
        if estimator in ("current", "frozen", "strat", "score", "fixedpoint") + F0_GENERIC:
            self.opt = sel.opt if sel is not None else torch.optim.Adam(
                [q for q in mix.parameters()], lr=lr)
        if estimator in ("ngvi", "ngvi_mix", "ngvi_frozen", "ngvi_dec"):
            with torch.no_grad():
                self.mu = mix.mu.detach().clone()
                self.prec = 1.0 / mix.get_variance().detach().clone()
                self.logit = mix._log_alpha.detach().clone()
        # step-size rule (plan sec. 37): 'fixed' = ngvi_beta for every component (unchanged); 'invL' = per
        # component min(ngvi_beta, 1 / L_k), L_k = largest eigenvalue of S_k^-1/2 A_k S_k^-1/2 with S_k the
        # component's precision and A_k = likelihood curvature bound + the prior's diagonal curvature; L_k by power
        # iteration (pow_iters0 at the first step, then one warm-started iteration per step). The textbook stable
        # step for a preconditioned gradient step; in the natural-gradient (mirror-descent) view, the KL trust region.
        if step_rule not in ("fixed", "invL"):
            raise ValueError(f"unknown step_rule {step_rule}")
        if step_rule == "invL" and (estimator not in ("ngvi", "ngvi_dec", "ngvi_frozen") or tie is not None
                                    or not hasattr(target, "curv_matvec")):
            raise ValueError("step_rule invL: ngvi / ngvi_dec / ngvi_frozen on a regression or logistic target, no tie")
        self.step_rule, self.pow_iters0, self.pow_v = step_rule, int(pow_iters0), None
        self.step_hist: List[float] = []                # mean effective step per call (diagnostics)
        # spike-width path (plan sec. 28): spike s.d. s(t) = s_end * (s0 / s_end) ** (1 - t / T) for t < T, then
        # s_end (the prior's value at construction). Geometric, like the likelihood annealing.
        self.spike_path = None
        if spike_path and spike_path[0] is not None:
            if sel is None or not isinstance(sel.prior, SpikeAndSlabPrior):
                raise ValueError("spike_path needs GEMSS's standard spike-and-slab prior")
            self.spike_path = (float(spike_path[0]), int(spike_path[1]), float(sel.prior.var_spike))
            if estimator in ("current", "frozen"):
                raise ValueError("spike_path needs the generic loop")
        # localised coupling (plan sec. 27): coordinates with tie[j] = True share one mean and precision across
        # components (the mixture's components differ only on the others). Started at component 0's values.
        self.tie = None
        if tie is not None and bool(torch.as_tensor(tie).any()):
            if estimator != "ngvi":
                raise ValueError("tie (localised coupling) is implemented for ngvi only")
            self.tie = torch.as_tensor(tie, dtype=torch.bool, device=self.mu.device)
            with torch.no_grad():
                self.mu[:, self.tie] = self.mu[0, self.tie]
                self.prec[:, self.tie] = self.prec[0, self.tie]

        # empirical-Bayes Student-t (plan sec. 50.4): the prior's global df and/or scale are fitted inside the loop by
        # Adam on (log df, log scale), maximising the ELBO's prior term sum_k alpha_k E_qk[log t(z; df, scale)] with
        # the NORMALISED density (gemss's log_prob drops the constant). Started at the prior's df and scale, so a
        # wide start scale gives a data-driven narrowing path (cf. the spike-width path, sec. 28 / 36).
        self.eb = None
        if eb_student:
            if sel is None or not isinstance(sel.prior, StudentTPrior):
                raise ValueError("eb_student needs GEMSS's Student-t prior")
            if estimator not in ("ngvi", "ngvi_dec"):
                raise ValueError("eb_student is implemented for ngvi / ngvi_dec")
            P = sel.prior
            self.eb = dict(fit_df=bool(eb_student.get("fit_df", True)), fit_scale=bool(eb_student.get("fit_scale", True)),
                           lo=torch.log(torch.tensor([eb_student.get("df_min", 0.2), eb_student.get("scale_min", 1e-4)])),
                           hi=torch.log(torch.tensor([eb_student.get("df_max", 50.0), eb_student.get("scale_max", 10.0)])),
                           every=int(eb_student.get("hist_every", 100)))
            self.eb_theta = torch.log(torch.tensor([float(P.df), float(P.scale)])).requires_grad_(True)
            self.eb_opt = torch.optim.Adam([self.eb_theta], lr=float(eb_student.get("lr", 0.005)))
            self.eb_hist: List[tuple] = [(0, float(P.df), float(P.scale))]

        # noise variance (plan sec. 50.8): GEMSS fixes it at 1. The likelihood weight omega = 1 / sigma^2 enters the
        # value, gradient, curvature and the 1/L bound, so a noise variance is a weight. 'fixed': sigma^2 = var (an
        # oracle in diagnostics); 'eb': empirical Bayes, the closed-form M-step sigma^2 = E_q ||y - X z||^2 / N,
        # smoothed (sigma^2 <- (1 - rho) sigma^2 + rho * estimate), started at `start` (GEMSS's 1), so the likelihood
        # sharpens as the fit improves. 'temper' (plan sec. 50.10): a fixed geometric path sigma^2(t) =
        # start * (var / start) ** (t / T) for t < T, then var -- likelihood tempering from GEMSS's unit noise towards
        # an externally estimated noise variance (the endpoint is not taken from the fit). Regression only.
        self.noise = None
        if noise:
            if not isinstance(target, RegressionTarget) or isinstance(target, LogisticTarget):
                raise ValueError("noise: regression only")
            if self.anneal:
                raise ValueError("noise and likelihood annealing both set omega")
            if estimator not in ("ngvi", "ngvi_dec"):
                raise ValueError("noise is implemented for ngvi / ngvi_dec")
            mode = noise.get("mode", "eb")
            if mode not in ("fixed", "eb", "temper"):
                raise ValueError(f"unknown noise mode {mode}")
            v0 = float(noise["var"]) if mode == "fixed" else float(noise.get("start", 1.0))
            self.noise = dict(mode=mode, rho=float(noise.get("rho", 0.01)), vmin=float(noise.get("var_min", 1e-4)),
                              vmax=float(noise.get("var_max", 100.0)), every=int(noise.get("hist_every", 100)),
                              N=int(target.y.shape[0]))
            if mode == "temper":
                self.noise.update(start=v0, end=float(noise["var"]), T=int(noise.get("T", 4000)))
            self.noise_var = v0
            target.omega = 1.0 / v0
            self.noise_hist: List[tuple] = [(0, v0)]

        # per-component latent noise and spike width (plan sec. 50.18): the noise variance sigma^2 (and, for width
        # 'free', the spike s.d. s) become extra coordinates of the latent vector, u = log sigma^2 and w = log s, with
        # a diagonal Gaussian factor in EVERY component, updated by the same natural-gradient step as the
        # coefficients. Model: y ~ N(X z, sigma^2 I) (normalised), z ~ GEMSS's structured spike-and-slab estimator
        # with the normalised density (sss_scaled_terms), u ~ N(u_prior), w ~ N(w_prior). Widths:
        #   'fixed'  spike s.d. tau, slab s.d. var_slab: priors independent of the noise (Moran, Rockova & George
        #            2019, doi:10.1214/19-BA1149)
        #   'prop'   spike s.d. tau * sigma, slab s.d. var_slab * sigma (conjugate scaling: width proportional to
        #            the noise; tau and var_slab are the widths at sigma = 1, GEMSS's unit noise)
        #   'free'   spike s.d. s latent (started at tau), slab s.d. var_slab
        #   'ratio'  (sec. 50.24) spike s.d. r * sigma with the RATIO r latent (w = log r, started at tau), slab
        #            var_slab * sigma: the prior-to-noise ratio adapts, the model stays scale-equivariant
        # noise (sec. 50.24): 'learn' (u latent, as sec. 50.18) or 'fixed' (sigma^2 = noise_start, not a coordinate).
        # shared (sec. 50.24): the latent scales are ONE factor shared by all components (q = q(scales) x mixture over
        # z; the tie mechanism of sec. 27: one draw for all components, mixture-weighted gradient and curvature).
        # tau defaults to the prior's var_spike. Started at sigma^2 = noise_start (GEMSS's 1); sigma^2 kept in
        # [noise_min, noise_max] = [1e-4, 1e4] (1e2 bound on latent r10, var y ~ 400), s / r in [1e-3, 10]. ngvi and
        # GEMSS's sss estimator prior only; regression, or (sec. 50.30) the logistic target with the noise fixed at 1.
        # Sec. 50.38: also ngvi_dec (K independent fits, own-component log q), each component with its own (unshared)
        # latent scales, so that the joint fit can be compared with independent fits of the same model.
        self.lat = None
        if latent:
            P = sel.prior if sel is not None else None
            if estimator not in ("ngvi", "ngvi_dec") or not isinstance(target, RegressionTarget):
                raise ValueError("latent: ngvi / ngvi_dec on a regression or logistic target only")
            if estimator == "ngvi_dec" and latent.get("shared", False):
                raise ValueError("latent: ngvi_dec fits are independent; a shared scale would couple them")
            if isinstance(target, LogisticTarget) and (latent.get("noise", "learn") != "fixed"
                                                       or float(latent.get("noise_start", 1.0)) != 1.0):
                # sec. 50.30: the logit has no noise variance (the logistic scale is 1), so sigma is fixed at 1 and
                # 'ratio' / 'free' learn the spike s.d. itself on the logit scale
                raise ValueError("latent on a logistic target: noise must be 'fixed' at noise_start 1")
            if not isinstance(P, StructuredSpikeAndSlabPrior) or getattr(P, "exact", False):
                raise ValueError("latent: GEMSS's structured spike-and-slab estimator prior only")
            if self.noise or self.eb or self.anneal or self.spike_path or self.tie is not None:
                raise ValueError("latent: not combinable with noise / eb_student / anneal / spike_path / tie")
            width, nmode = latent.get("width", "fixed"), latent.get("noise", "learn")
            if width not in ("fixed", "prop", "free", "ratio"):
                raise ValueError(f"latent: unknown width {width}")
            if nmode not in ("learn", "fixed"):
                raise ValueError(f"latent: unknown noise mode {nmode}")
            tau = float(latent.get("tau", P.var_spike))
            u0 = math.log(float(latent.get("noise_start", 1.0)))
            iu = 0 if nmode == "learn" else None
            iw = (1 if nmode == "learn" else 0) if width in ("free", "ratio") else None
            d = (iu is not None) + (iw is not None)
            if d == 0:
                raise ValueError("latent: nothing latent (noise fixed and width fixed / prop) - use the plain fit")
            th0 = ([u0] if iu is not None else []) + ([math.log(tau)] if iw is not None else [])
            lo = ([math.log(float(latent.get("noise_min", 1e-4)))] if iu is not None else []) + ([math.log(1e-3)] if iw is not None else [])
            hi = ([math.log(float(latent.get("noise_max", 1e4)))] if iu is not None else []) + ([math.log(10.0)] if iw is not None else [])
            var0 = float(latent.get("var0", 0.1))
            self.lat = dict(width=width, noise=nmode, tau=tau, u0=u0, iu=iu, iw=iw, d=d, vl=float(P.var_slab),
                            kappa=width in ("prop", "ratio"), shared=bool(latent.get("shared", False)),
                            up=tuple(latent.get("u_prior", (0.0, 3.0))),
                            wp=tuple(latent.get("w_prior", (math.log(0.1), 2.0))),
                            lo=torch.tensor(lo), hi=torch.tensor(hi), every=int(latent.get("hist_every", 100)))
            with torch.no_grad():
                th = torch.tensor(th0, dtype=self.mu.dtype, device=self.mu.device)
                self.mu = torch.cat([self.mu, th[None].expand(self.K, d)], 1)
                self.prec = torch.cat([self.prec, torch.full((self.K, d), 1.0 / var0, dtype=self.prec.dtype,
                                                             device=self.prec.device)], 1)
            self.lat_hist: List[tuple] = []

    def _lat_uw(self, x):
        """Sec. 50.18 / 50.24: per-row log sigma^2 and w from the extended rows x (K or B rows); w None if not latent."""
        p, L = self.p, self.lat
        u = x[:, p + L["iu"]] if L["iu"] is not None else torch.full_like(x[:, 0], L["u0"])
        w = x[:, p + L["iw"]] if L["iw"] is not None else None
        return u, w

    def _lat_scales(self, u, w):
        """(log spike s.d., log slab s.d.) per row for the width mode."""
        L = self.lat
        if L["width"] == "prop":
            return math.log(L["tau"]) + 0.5 * u, math.log(L["vl"]) + 0.5 * u
        if L["width"] == "ratio":
            return w + 0.5 * u, math.log(L["vl"]) + 0.5 * u
        ls = w if L["width"] == "free" else torch.full_like(u, math.log(L["tau"]))
        return ls, torch.full_like(u, math.log(L["vl"]))

    def lat_state(self) -> Dict[str, Any]:
        """Sec. 50.18 / 50.24: per-component posterior medians of sigma^2 and the spike s.d., the spike-to-noise ratio
        s / sigma, the s.d. of log sigma^2 (0 when fixed), weights."""
        p, L = self.p, self.lat
        u, w = self._lat_uw(self.mu)
        su = (1.0 / self.prec[:, p + L["iu"]]).sqrt() if L["iu"] is not None else torch.zeros_like(u)
        s = self._lat_scales(u, w)[0].exp()
        a = F.softmax(torch.cat([self.logit, self.logit.new_zeros(1)]), 0)
        return dict(sigma2=u.exp().tolist(), sd_log_sigma2=su.tolist(), spike=s.tolist(),
                    ratio=(s / (0.5 * u).exp()).tolist(), alpha=a.tolist())

    def lat_terms(self, x, sup=None):
        """Sec. 50.18 / 50.24: log p(y, z, scales) of the extended latent x = (z, [u], [w]) (B, p + d), its gradient and
        Hessian diagonal, closed form. Also returns the coefficient prior's Hessian diagonal (for the 1/L bound).
        Sec. 50.30: on a logistic target the likelihood is Bernoulli (logits X z) and sigma is fixed at 1."""
        p, L = self.p, self.lat
        z = x[:, :p]
        u, w = self._lat_uw(x)
        tg = self.target
        om = torch.exp(-u)                                                   # per-draw likelihood weight 1 / sigma^2
        ls, ll = self._lat_scales(u, w)
        lpz, gz, Hz, g_s, g_l, H_ss, H_ll, H_sl = sss_scaled_terms(z, ls, ll, self.sel.prior, sup)
        if isinstance(tg, LogisticTarget):                                  # sec. 50.30: Bernoulli likelihood, sigma 1
            yv = tg.y.reshape(1, -1)
            logits = z @ tg.X.T
            sg = torch.sigmoid(logits)
            ll_b = -F.binary_cross_entropy_with_logits(logits, yv.expand_as(logits), reduction="none").sum(-1)
            lp = lpz + ll_b
            gth, Hth = [], []
            if L["iw"] is not None:
                wm, ws = L["wp"]
                lp = lp - 0.5 * ((w - wm) / ws) ** 2
                gth.append(g_s - (w - wm) / ws ** 2); Hth.append(H_ss - 1.0 / ws ** 2)
            gp = torch.cat([gz + (yv - sg) @ tg.X, torch.stack(gth, 1)], 1)
            Hp = torch.cat([Hz - (sg * (1 - sg)) @ (tg.X ** 2), torch.stack(Hth, 1)], 1)
            return lp, gp, Hp, Hz
        res = z @ tg.X.T - tg.y[None]
        rss = (res ** 2).sum(-1)
        N = tg.y.shape[0]
        lp = lpz - 0.5 * N * u - 0.5 * om * rss - 0.5 * N * LOG2PI
        gth, Hth = [], []
        if L["iu"] is not None:
            m0, s0 = L["up"]
            lp = lp - 0.5 * ((u - m0) / s0) ** 2
            g_u = -0.5 * N + 0.5 * om * rss - (u - m0) / s0 ** 2
            H_u = -0.5 * om * rss - 1.0 / s0 ** 2
            if L["kappa"]:                                                   # ls, ll both carry + u/2
                g_u = g_u + 0.5 * (g_s + g_l)
                H_u = H_u + 0.25 * (H_ss + 2.0 * H_sl + H_ll)
            gth.append(g_u); Hth.append(H_u)
        if L["iw"] is not None:                                              # d ls / d w = 1 ('free' and 'ratio')
            wm, ws = L["wp"]
            lp = lp - 0.5 * ((w - wm) / ws) ** 2
            gth.append(g_s - (w - wm) / ws ** 2); Hth.append(H_ss - 1.0 / ws ** 2)
        gp = torch.cat([gz - om[:, None] * (res @ tg.X), torch.stack(gth, 1)], 1)
        Hp = torch.cat([Hz - om[:, None] * tg.colsq[None], torch.stack(Hth, 1)], 1)
        return lp, gp, Hp, Hz

    @torch.no_grad()
    def _step_ngvi_latent(self):
        """One ngvi step on the extended latent (z, [u], [w]) of sec. 50.18 / 50.24 (see __init__)."""
        K, n, p, L = self.K, self.strat_n, self.p, self.lat
        d = L["d"]
        la = F.log_softmax(torch.cat([self.logit, self.logit.new_zeros(1)]), 0)
        var = 1.0 / self.prec
        eps = torch.randn(K, n, p + d, device=var.device)
        if L["shared"]:                                                      # one draw of the shared scales
            eps[:, :, p:] = eps[:1, :, p:]
        x = (self.mu[:, None, :] + eps * var.sqrt()[:, None, :]).reshape(K * n, p + d)
        if self.est == "ngvi_dec":                                           # sec. 50.38: own component only
            c = torch.arange(K, device=var.device).repeat_interleave(n)
            dx, vc = x - self.mu[c], var[c]
            lq = la[c] - 0.5 * (torch.log(2 * torch.pi * vc) + dx ** 2 / vc).sum(-1)
            gq, Hq = -dx / vc, -1.0 / vc
        else:
            lq, gq, Hq, _ = logq_terms(x, self.mu, var, la)
        lp, gp, Hp, Hz = self.lat_terms(x)
        tg = self.target
        h = (lq - lp).view(K, n).mean(1)
        gc = (gq - gp).view(K, n, p + d).mean(1)
        Hc = (Hq - Hp).view(K, n, p + d).mean(1)
        curv = (-Hp[:, p:].view(K, n, d).mean(1)).clamp_min(1e-12)
        if L["shared"]:                                                      # expectations under the whole mixture
            wk = la.exp()[:, None]
            gc[:, p:] = (wk * gc[:, p:]).sum(0)
            Hc[:, p:] = (wk * Hc[:, p:]).sum(0)
            curv = (wk * curv).sum(0, keepdim=True).expand(K, d)
        # steps: coefficients by the 1/L rule with each component's E_q[1/sigma^2] in the likelihood bound; the
        # latent scales by their own diagonal bound min(beta, prec / curvature) (diagonal q: separate blocks allowed)
        if L["iu"] is not None:
            om_k = torch.exp(-self.mu[:, p + L["iu"]] + 0.5 / self.prec[:, p + L["iu"]])[:, None]
        else:
            om_k = torch.full((K, 1), math.exp(-L["u0"]), dtype=self.mu.dtype, device=self.mu.device)
        tg.omega = om_k
        b_z = self._inv_L((-Hz.view(K, n, p).mean(1)).clamp_min(0), self.prec[:, :p])
        tg.omega = 1.0
        b_th = torch.clamp(self.prec[:, p:] / curv, max=self.beta)
        self._ngvi_update(Hc, gc, h[:-1] - h[-1], torch.cat([b_z.expand(K, p), b_th], 1))
        self.mu[:, p:] = torch.maximum(torch.minimum(self.mu[:, p:], L["hi"].to(self.mu)), L["lo"].to(self.mu))
        if (self.t + 1) % L["every"] == 0:
            st = self.lat_state()
            self.lat_hist.append((self.t + 1, st["sigma2"], st["spike"], st["alpha"]))
        return float(-(la.exp() * h).sum())

    def noise_at(self, t: int) -> float:
        nz = self.noise
        return nz["end"] if t >= nz["T"] else float(nz["start"] * (nz["end"] / nz["start"]) ** (t / nz["T"]))

    def _noise_temper(self, t: int):
        """Tempering path (sec. 50.10): set sigma^2(t) and omega = 1 / sigma^2 before the step at time t."""
        self.noise_var = self.noise_at(t)
        self.target.omega = 1.0 / self.noise_var
        if t > 0 and t % self.noise["every"] == 0:
            self.noise_hist.append((t, self.noise_var))

    def _noise_step(self, wk):
        """Empirical-Bayes noise variance from the draws of this step (target.last_rss), then omega = 1 / sigma^2."""
        K = wk.shape[0]
        rss = self.target.last_rss.view(K, -1).mean(1)
        est = float((wk * rss).sum()) / self.noise["N"]
        v = (1 - self.noise["rho"]) * self.noise_var + self.noise["rho"] * est
        self.noise_var = min(max(v, self.noise["vmin"]), self.noise["vmax"])
        self.target.omega = 1.0 / self.noise_var
        if (self.t + 1) % self.noise["every"] == 0:
            self.noise_hist.append((self.t + 1, self.noise_var))

    def _eb_step(self, z, wk):
        """One Adam step on (log df, log scale); z (K, n, p) detached draws, wk (K,) component weights."""
        with torch.enable_grad():
            th = self.eb_theta
            nu, sc = th[0].exp(), th[1].exp()
            lp = (torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu * math.pi) - torch.log(sc)
                  - 0.5 * (nu + 1) * torch.log1p(z ** 2 / (nu * sc ** 2)))
            obj = (wk * lp.sum(-1).mean(1)).sum()
            self.eb_opt.zero_grad(); (-obj).backward()
            if not self.eb["fit_df"]:
                th.grad[0] = 0.0
            if not self.eb["fit_scale"]:
                th.grad[1] = 0.0
            self.eb_opt.step()
            with torch.no_grad():
                th.copy_(torch.maximum(torch.minimum(th, self.eb["hi"]), self.eb["lo"]))
        P = self.sel.prior
        P.df, P.scale = float(th[0].exp()), float(th[1].exp())
        if (self.t + 1) % self.eb["every"] == 0:
            self.eb_hist.append((self.t + 1, P.df, P.scale))

    # -- helpers
    def _h_own(self, z):
        """h = log p(y, z) - log q(z), with a stable log q (autograd w.r.t. all mixture params)."""
        var = self.mix.get_variance()
        lq = torch.logsumexp(comp_logpdf(z, self.mix.mu, var) + log_alpha(self.mix)[None], -1)
        return self.target.logp(z) - lq

    def _clip_logits(self):
        with torch.no_grad():
            self.mix._log_alpha.clamp_(-self.clip, self.clip)

    def sync(self):
        """Write ngvi state back into the mixture (readouts use the mixture)."""
        if self.est not in ("ngvi", "ngvi_mix", "ngvi_frozen", "ngvi_dec"):
            return
        with torch.no_grad():
            self.mix.mu.copy_(self.mu[:, :self.p])               # sec. 50.18: latent scales are not in the mixture
            v = 1.0 / self.prec[:, :self.p]
            self.mix._log_var.copy_(torch.where(v > 20, v, torch.log(torch.expm1(v))))
            self.mix._log_alpha.copy_(self.logit)

    # -- steps
    def _step_generic_current(self):
        z, _ = self.mix.sample(self.B)
        lq = self.mix.log_prob(z)
        h = self.target.logp(z) - lq
        self.opt.zero_grad(); (-h.mean()).backward(); self.opt.step()
        return float(h.mean())

    def _step_f0(self, decoupled: bool):
        z, idx = self.mix.sample(self.B)
        if decoupled:
            var = self.mix.get_variance()
            lq = (comp_logpdf(z, self.mix.mu, var).gather(1, idx[:, None]).squeeze(1)
                  + torch.log(self.mix.get_alpha())[idx])
        else:
            lq = self.mix.log_prob(z)
        h = self.target.logp(z) - lq
        self.opt.zero_grad(); (-h.mean()).backward(); self.opt.step()
        return float(h.mean())

    def _step_f0_ind(self):
        K, n, p = self.K, self.strat_n, self.p
        mu, var = self.mix.mu, self.mix.get_variance()
        z = mu[:, None, :] + torch.randn(K, n, p, device=var.device) * var.sqrt()[:, None, :]
        lq = -0.5 * (torch.log(2 * torch.pi * var)[:, None, :] + (z - mu[:, None, :]) ** 2 / var[:, None, :]).sum(-1)
        h = self.target.logp(z.reshape(K * n, p)).view(K, n) - lq
        self.opt.zero_grad(); (-h.mean(1).sum()).backward(); self.opt.step()
        return float(h.mean())

    def _step_strat(self):
        K, n, p = self.K, self.strat_n, self.p
        var = self.mix.get_variance()
        z = self.mix.mu[:, None, :] + torch.randn(K, n, p, device=var.device) * var.sqrt()[:, None, :]
        h = self._h_own(z.reshape(K * n, p)).view(K, n).mean(1)
        obj = (log_alpha(self.mix).exp() * h).sum()
        self.opt.zero_grad(); (-obj).backward(); self.opt.step(); self._clip_logits()
        return float(obj)

    def _step_score(self):
        z, _ = self.mix.sample(self.B)
        var = self.mix.get_variance()
        lpk = comp_logpdf(z, self.mix.mu, var)
        la = log_alpha(self.mix)
        h = self.target.logp(z) - torch.logsumexp(lpk + la.detach()[None], -1)     # mu/var paths
        lq_alpha = torch.logsumexp(lpk.detach() + la[None], -1)                     # weight path
        hd = h.detach()
        loo = (hd.sum() - hd) / (self.B - 1)
        obj = h.mean() + ((hd - loo) * lq_alpha).mean()
        self.opt.zero_grad(); (-obj).backward(); self.opt.step(); self._clip_logits()
        return float(hd.mean())

    def _ngvi_update(self, Hc, gc, dlogit, b=None):
        b = self.beta if b is None else b
        prec = self.prec + b * Hc + b ** 2 * Hc ** 2 / (2 * self.prec)
        self.mu = self.mu - b * gc / prec
        self.prec = prec
        self.logit = (self.logit - self.beta_w * dlogit).clamp(-self.clip, self.clip)

    @torch.no_grad()
    def _step_ngvi(self):
        if self.lat is not None:
            return self._step_ngvi_latent()
        K, n, p = self.K, self.strat_n, self.p
        la = F.log_softmax(torch.cat([self.logit, self.logit.new_zeros(1)]), 0)
        var = 1.0 / self.prec
        eps = torch.randn(K, n, p, device=var.device)
        if self.tie is not None:                             # shared coordinates: one draw for all components
            eps[:, :, self.tie] = eps[:1, :, self.tie]
        z = (self.mu[:, None, :] + eps * var.sqrt()[:, None, :]).reshape(K * n, p)
        if self.est == "ngvi_dec":                           # own component only (no coupling)
            c = torch.arange(K, device=var.device).repeat_interleave(n)
            d, vc = z - self.mu[c], var[c]
            lq = la[c] - 0.5 * (torch.log(2 * torch.pi * vc) + d ** 2 / vc).sum(-1)
            gq, Hq = -d / vc, -1.0 / vc
        else:
            lq, gq, Hq, _ = logq_terms(z, self.mu, var, la)
        lp, gp, Hp = self.target.terms(z)
        if self.eb is not None:
            self._eb_step(z.view(K, n, p), la.exp())
        if self.noise is not None and self.noise["mode"] == "eb":
            self._noise_step(la.exp())
        h = (lq - lp).view(K, n).mean(1)
        gc = (gq - gp).view(K, n, p).mean(1)
        Hc = (Hq - Hp).view(K, n, p).mean(1)
        if self.tie is not None:
            # a shared factor's expected gradient / curvature is taken under the whole mixture: the
            # weight-averaged per-component expectations (identical inputs keep the shared values identical)
            wk = la.exp()[:, None]
            gc[:, self.tie] = (wk * gc[:, self.tie]).sum(0)
            Hc[:, self.tie] = (wk * Hc[:, self.tie]).sum(0)
        b = None
        if self.step_rule == "invL":
            # prior's diagonal curvature: -Hp minus the likelihood bound's diagonal, clamped at 0 (upper bound on L)
            D = (-Hp.view(K, n, p).mean(1) - self.target.omega * self.target.lik_curv * self.target.colsq).clamp_min(0)
            b = self._inv_L(D)
        self._ngvi_update(Hc, gc, h[:-1] - h[-1], b)
        return float(-(la.exp() * h).sum())

    def _inv_L(self, D, prec=None):
        """Per-component step min(beta, 1 / L_k) (plan sec. 37), L_k by warm-started power iteration. prec: the
        coefficient block's precision (sec. 50.18 passes it without the latent scales); default self.prec."""
        si = (self.prec if prec is None else prec).rsqrt()
        M = lambda V: si * (self.target.curv_matvec(si * V) + D * (si * V))
        if self.pow_v is None:
            V = torch.randn_like(si); V = V / V.norm(dim=1, keepdim=True)
            for _ in range(self.pow_iters0 - 1):
                W = M(V); V = W / W.norm(dim=1, keepdim=True).clamp_min(1e-30)
        else:
            V = self.pow_v
        W = M(V)
        L = (V * W).sum(1)                                   # Rayleigh quotient of the unit vector V
        self.pow_v = W / W.norm(dim=1, keepdim=True).clamp_min(1e-30)
        b = torch.clamp(1.0 / L.clamp_min(1e-30), max=self.beta)
        self.step_hist.append(float(b.mean()))
        return b[:, None]

    @torch.no_grad()
    def _step_ngvi_mix(self):
        la = F.log_softmax(torch.cat([self.logit, self.logit.new_zeros(1)]), 0)
        var = 1.0 / self.prec
        idx = torch.multinomial(la.exp(), self.B, replacement=True)
        z = self.mu[idx] + torch.randn(self.B, self.p, device=var.device) * var[idx].sqrt()
        lq, gq, Hq, r = logq_terms(z, self.mu, var, la)
        lp, gp, Hp = self.target.terms(z)
        h, g, H = lq - lp, gq - gp, Hq - Hp                  # h = -(ELBO integrand)
        d = r / la.exp()[None]                                # q_c(z) / q(z), (B, K)
        Hc = (d[..., None] * H[:, None, :]).mean(0)
        gc = (d[..., None] * g[:, None, :]).mean(0)
        hb = h - (h.sum() - h) / (self.B - 1)
        self._ngvi_update(Hc, gc, ((d[:, :-1] - d[:, -1:]) * hb[:, None]).mean(0))
        return float(-h.mean())

    @torch.no_grad()
    def _fixedpoint_update(self):
        K, n, p = self.K, self.fp_draws, self.p
        var = self.mix.get_variance()
        z = self.mix.mu[:, None, :] + torch.randn(K, n, p, device=var.device) * var.sqrt()[:, None, :]
        Ef = self._h_own(z.reshape(K * n, p)).view(K, n).mean(1)
        la = log_alpha(self.mix)
        la = la + self.fp_eta * (Ef - (la.exp() * Ef).sum())
        la = (la - torch.logsumexp(la, 0)).clamp(min=-self.clip / 2)
        la = la - torch.logsumexp(la, 0)
        self.mix._log_alpha.copy_(la[:-1] - la[-1])

    def spike_at(self, t: int) -> float:
        s0, T, s1 = self.spike_path
        return s1 if t >= T else float(s1 * (s0 / s1) ** (1.0 - t / T))

    def omega_at(self, t: int) -> float:
        if not self.anneal:
            return 1.0
        w0, T = self.anneal
        return 1.0 if t >= T else float(w0 ** (1.0 - t / T))

    def run(self, n_steps: int) -> List[float]:
        hist: List[float] = []
        if self.est in ("current", "frozen") and self.sel is not None:
            self.sel.n_iter = n_steps
            hist = list(self.sel.optimize(regularize=False, verbose=False).get("elbo", []))
            self.t += n_steps
            return hist
        for _ in range(n_steps):
            if self.anneal:
                self.target.omega = self.omega_at(self.t)
            if self.spike_path:
                self.sel.prior.var_spike = self.spike_at(self.t)
            if self.noise is not None and self.noise["mode"] == "temper":
                self._noise_temper(self.t)
            if self.est in ("current", "frozen"):
                hist.append(self._step_generic_current())
            elif self.est == "strat":
                hist.append(self._step_strat())
            elif self.est == "score":
                hist.append(self._step_score())
            elif self.est in ("f0_joint", "f0_dec"):
                hist.append(self._step_f0(self.est == "f0_dec"))
            elif self.est == "f0_ind":
                hist.append(self._step_f0_ind())
            elif self.est in ("ngvi", "ngvi_frozen", "ngvi_dec"):
                hist.append(self._step_ngvi())
            elif self.est == "ngvi_mix":
                hist.append(self._step_ngvi_mix())
            elif self.est == "fixedpoint":
                hist.append(self._step_generic_current())
                if (self.t + 1) % self.fp_every == 0:
                    self._fixedpoint_update()
            self.t += 1
        if self.anneal:
            self.target.omega = self.omega_at(self.t)
        if self.spike_path:
            self.sel.prior.var_spike = self.spike_at(self.t)
        if self.noise is not None and self.noise["mode"] == "temper":
            self._noise_temper(self.t)
        self.sync()
        return hist


INITS = ("default", "common_zero", "common_screen", "overlap", "screen_diverse")


def screen_scores(X, y):
    """|corr(X_j, y)| (as in init_probe screen_conf)."""
    Xf = np.nan_to_num(np.asarray(X, float), nan=0.0); yc = np.asarray(y, float) - np.mean(y)
    return np.abs((Xf - Xf.mean(0)).T @ yc / len(yc)) / (Xf.std(0) * yc.std() + 1e-12)


@torch.no_grad()
def apply_init(mix, mode: str, X, y, D: int, seed: int, jitter: float = 0.01, overlap_scale: float = 0.1,
               mag: float = 2.0, conf_var: float = 0.1):
    """Starting point options for the coupling test (plan sec. 18); call BEFORE make_runner.
    default        GEMSS: mu ~ N(0, 1), var = softplus(0), uniform weights (no change)
    common_zero    every component at 0 + jitter * N(0, 1)            (full overlap; default var)
    common_screen  every component at one screen point + jitter       (top-D |corr| features = mag)
    overlap        mu ~ N(0, overlap_scale^2): distinct but overlapping starts (default var)
    screen_diverse init_probe screen_conf: per component D features drawn from the top-|corr| pool,
                   prob. proportional to score, set to mag; var = conf_var"""
    if mode == "default":
        return
    K, p = mix.mu.shape
    g = torch.Generator().manual_seed(10_000 + seed)
    rng = np.random.default_rng(10_000 + seed)
    if mode == "common_zero":
        mu = jitter * torch.randn(K, p, generator=g)
    elif mode == "common_screen":
        mu0 = torch.zeros(p); mu0[np.argsort(screen_scores(X, y))[::-1][:D].copy()] = mag
        mu = mu0[None] + jitter * torch.randn(K, p, generator=g)
    elif mode == "overlap":
        mu = overlap_scale * torch.randn(K, p, generator=g)
    elif mode == "screen_diverse":
        sc = screen_scores(X, y); M = min(p, max(K * D, 4 * D))
        pool = np.argsort(sc)[::-1][:M]; w = sc[pool] / sc[pool].sum()
        mu = torch.zeros(K, p)
        for k in range(K):
            mu[k, rng.choice(pool, size=D, replace=False, p=w)] = mag
        mix._log_var.fill_(math.log(math.expm1(conf_var)))
    else:
        raise ValueError(f"unknown init {mode}")
    mix.mu.copy_(mu.to(mix.mu))


def make_target(sel: BayesianFeatureSelector) -> RegressionTarget:
    """The target matching the selector's likelihood (Bernoulli for the logistic selector, plan sec. 30)."""
    from .logistic_gemss import LogisticBayesianFeatureSelector     # local import: logistic_gemss imports wrappers
    return LogisticTarget(sel) if isinstance(sel, LogisticBayesianFeatureSelector) else RegressionTarget(sel)


def make_runner(sel: BayesianFeatureSelector, estimator: str, **opts) -> WeightFixRunner:
    return WeightFixRunner(sel.mixture, make_target(sel), estimator, batch_size=sel.batch_size,
                           sel=sel, **opts)


# ----------------------------------------------------------------------------- benchmark wrapper
class WeightFixGEMSSWrapper(MechanismGEMSSWrapper):
    """MechanismGEMSSWrapper('joint') with the optimisation loop replaced by one of
    ESTIMATORS. Same attributes after fit: elbo_, mu_, var_, alpha_, fit_seconds_."""

    def __init__(self, task: str = "regression", estimator: str = "strat", n_components: int = 6,
                 sparsity: int = 5, estimator_opts: Optional[Dict[str, Any]] = None, exact_sss: bool = False,
                 init_mu: Optional[np.ndarray] = None, ssl_prior: Optional[Dict[str, Any]] = None,
                 mom_prior: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        if task not in ("regression", "classification"):
            raise ValueError(f"weightfix estimators: unknown task {task}")
        super().__init__(task, "joint", n_components, sparsity, **kwargs)
        self.exact_sss = exact_sss                  # plan sec. 47: exact sss density instead of GEMSS's estimator
        self.ssl_prior = dict(ssl_prior) if ssl_prior else None     # plan sec. 50.48: spike-and-slab LASSO prior
        self.mom_prior = dict(mom_prior) if mom_prior else None     # plan sec. 50.53: non-local (MOM) slab
        self.init_mu = init_mu                      # plan sec. 50.8: start the component means here (K, p)
        self.estimator, self.estimator_opts = estimator, dict(estimator_opts or {})

    def fit(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Dict[str, List[int]]]:
        sel_kwargs = {k: v for k, v in self.params.items() if k in self._SELECTOR_KEYS}
        if self.task == "classification":                  # Bernoulli likelihood (plan sec. 30); LogisticTarget
            from .logistic_gemss import LogisticBayesianFeatureSelector as cls
        else:
            cls = BayesianFeatureSelector
        sel = cls(n_features=X.shape[1], n_components=self.n_components, X=X, y=y,
                  sss_sparsity=self.sparsity, **sel_kwargs)
        if self.exact_sss:
            from .exact_sss import make_exact
            make_exact(sel)
        if self.ssl_prior:
            from .ssl_prior import make_ssl
            make_ssl(sel, **self.ssl_prior)
        if self.mom_prior:
            from .nonlocal_prior import make_mom
            make_mom(sel, **self.mom_prior)
        if self.init_mu is not None:
            with torch.no_grad():
                sel.mixture.mu.copy_(torch.as_tensor(self.init_mu, dtype=sel.mixture.mu.dtype))
        runner = make_runner(sel, self.estimator, **self.estimator_opts)
        t0 = time.perf_counter()
        elbo_hist = runner.run(sel.n_iter)
        self.fit_seconds_ = time.perf_counter() - t0
        self.n_iter_ = len(elbo_hist)
        self.n_iter_converged_ = _elbo_plateau_iter(elbo_hist) if elbo_hist else self.n_iter_
        with torch.no_grad():
            z_eval, _ = sel.mixture.sample(max(256, sel.batch_size))
            self.elbo_ = float(sel.elbo(z_eval).item())
        self.eb_hist_ = list(getattr(runner, "eb_hist", []))
        self.noise_hist_ = list(getattr(runner, "noise_hist", []))
        self.latent_ = runner.lat_state() if getattr(runner, "lat", None) else None     # sec. 50.18
        self.latent_hist_ = list(getattr(runner, "lat_hist", []))
        if self.latent_ is not None:                       # its objective is already the normalised model's ELBO
            self.elbo_model_ = float(np.mean(elbo_hist[-100:]))
            self.mu_ = sel.mixture.mu.detach().cpu().numpy()
            self.var_ = sel.mixture.get_variance().detach().cpu().numpy()
            self.alpha_ = np.asarray(self.latent_["alpha"])
            D = self.sparsity
            return {f"component_{k}": {"support": np.argsort(np.abs(self.mu_[k]))[::-1][:D].tolist()}
                    for k in range(self.n_components)}
        # the run's objective under the fitted model (likelihood weight omega = 1 / sigma^2), mean of the last 100
        # steps, plus the Gaussian normaliser N/2 log omega so that runs with different sigma^2 compare
        om = float(getattr(runner.target, "omega", 1.0))
        self.elbo_model_ = (float(np.mean(elbo_hist[-100:])) + 0.5 * len(y) * math.log(om)) if elbo_hist else float("nan")
        self.mu_ = sel.mixture.mu.detach().cpu().numpy()
        self.var_ = sel.mixture.get_variance().detach().cpu().numpy()
        self.alpha_ = sel.mixture.get_alpha().detach().cpu().numpy()
        D = self.sparsity
        return {f"component_{k}": {"support": np.argsort(np.abs(self.mu_[k]))[::-1][:D].tolist()}
                for k in range(self.n_components)}

"""P1: eq. 26 (stats, log_post_all) against the Gaussian density of Y. P2: the entropy difference of a flip against its definition.
P3: the objective (eq. 6) never falls over the outer iterations. P4: one particle, lambda 0 = plain EM to a local optimum."""
import numpy as np
from scipy.stats import multivariate_normal as mvn
from scipy.special import betaln
import pem
rng = np.random.default_rng(0); X = rng.normal(size=(30, 6)); X[:, 1] = X[:, 0] + 0.3 * X[:, 1]; y = X[:, 0] + rng.normal(size=30)
m = pem.Model(X, y, 0.1, 100.0, sigma2=0.7)
def dens(g):
    z = m.bits(g); k = z.sum()
    return mvn(np.zeros(30), 0.7 * np.eye(30) + X @ np.diag(np.where(z == 1, 100.0, 0.1)) @ X.T).logpdf(y) + betaln(1 + k, 12 - k)
a = np.array([dens(g) for g in range(64)]); a -= np.log(np.exp(a - a.max()).sum()) + a.max()
b = m.log_post_all(); c = np.array([m.stats(g)[0] for g in range(64)]); c -= np.log(np.exp(c - c.max()).sum()) + c.max()
print("P1", np.abs(a - b).max(), np.abs(a - c).max())
h = lambda x: 0.0 if x <= 0 else -x * np.log(x)
d = max(abs(pem.rise(s, w) - (h(s + w) - h(s)) / w) for s in (0, 1e-6, .2, .7) for w in (1e-4, .05, .3)); print("P2", d)
def obj(G, w, lam):
    W = {}
    for g, x in zip(G, w): W[g] = W.get(g, 0) + x
    return sum(x * m.stats(g)[0] for g, x in W.items()) + lam * sum(h(x) for x in W.values())
for lam in (1.0, 2.0):
    worst = 0
    for s in range(20):
        r = np.random.default_rng(s); G = [int(x) for x in r.integers(0, 64, 8)]
        v = [obj(*pem.particle_em(m, G, lam, max_iter=t)[:2], lam) for t in range(1, 12)]
        worst = min(worst, np.diff(v).min())
    print("P3 lambda", lam, "largest fall", worst)
G, w, it = pem.particle_em(m, [0], 0.0); print("P4", bin(G[0]), it, "rank of the set found", int((b > b[G[0]]).sum()) + 1)

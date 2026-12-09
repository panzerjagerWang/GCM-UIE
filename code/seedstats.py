"""Seed-level inference for paired comparisons of training configurations.

d is a seeds x images matrix of paired differences (configuration A minus B, same seed index, same test image).
Seeds and images are treated as crossed random factors: the standard error of the mean difference is
    SE^2 = var(seed means) / S + var(image means) / N,
which counts the variation between training runs and the sampling of test images (it slightly overestimates the
variance by the residual term divided by S*N). The 95% interval and the two-sided p value use Student's t with the
Welch-Satterthwaite degrees of freedom of the two components, which lie between S - 1 and S + N - 2; with few seeds
the seed component dominates, so the training run, not the test image, is the replicate."""
import numpy as np
from scipy.stats import t as _t


def _finish(mu, comps, alpha):
    """comps: list of (variance of the mean contributed by a component, its degrees of freedom)."""
    var = sum(v for v, _ in comps)
    se = np.sqrt(var)
    den = sum(v ** 2 / df for v, df in comps if df > 0)
    df = var ** 2 / den if den > 0 else 1.0
    q = _t.ppf(1 - alpha / 2, df)
    p = 2 * _t.sf(abs(mu) / se, df) if se > 0 else (0.0 if mu != 0 else 1.0)
    return float(mu), float(mu - q * se), float(mu + q * se), float(p)


def seed_level(d, alpha=0.05):
    d = np.asarray(d, float)
    S, N = d.shape
    return _finish(d.mean(), [(d.mean(1).var(ddof=1) / S, S - 1), (d.mean(0).var(ddof=1) / N, N - 1)], alpha)


def seed_level_sets(ds, alpha=0.05):
    """Equal weight per test set: ds is a list of seeds x N_k matrices with the same seeds."""
    ds = [np.asarray(d, float) for d in ds]
    S, K = ds[0].shape[0], len(ds)
    m = np.mean([d.mean(1) for d in ds], 0)
    comps = [(m.var(ddof=1) / S, S - 1)] + [(d.mean(0).var(ddof=1) / d.shape[1] / K ** 2, d.shape[1] - 1) for d in ds]
    return _finish(m.mean(), comps, alpha)

"""Shared definitions for the peer-review replications."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from study import ECB_PANEL, PANELS, RESULTS, TOL

REVIEW = RESULTS / 'review'
PANELS_ALL = (*PANELS, ECB_PANEL)
ALPHA = .025
BUDGET = 21
WINDOW = 756
MATERIAL = .05
SEED = 42178351


def random_generator(*keys):
    return np.random.default_rng(np.random.SeedSequence([SEED, *keys]))


def circular_blocks(size, block, draws, rng):
    starts = rng.integers(size, size=(draws, (size + block - 1) // block))
    return ((starts[:, :, None] + np.arange(block)) % size).reshape(draws, -1)[:, :size]


def rate_interval(numerator, denominator, picks):
    den = denominator[picks].sum(axis=1)
    num = numerator[picks].sum(axis=1)
    ratio = num[den > 0] / den[den > 0]
    if not len(ratio):
        return np.nan, np.nan
    return tuple(np.quantile(ratio, [.025, .975]))


def auc(y, x):
    y = np.asarray(y, dtype=bool)
    n = y.sum()
    if not n or n == len(y):
        return np.nan
    return float((rankdata(x)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def logit_predict(x, y, test):
    """Fixed ridge penalty, with feature standardization fit on training data."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1
    x = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    test = np.column_stack((np.ones(len(test)), (test - mean) / scale))
    penalty = np.r_[0., np.ones(x.shape[1] - 1)]

    def objective(beta):
        linear = x @ beta
        loss = np.sum(np.logaddexp(0., linear) - y * linear)
        value = loss + .5 * np.dot(penalty, beta * beta)
        gradient = x.T @ (expit(linear) - y) + penalty * beta
        return value, gradient

    model = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B')
    if not model.success:
        raise RuntimeError(model.message)
    return expit(test @ model.x).clip(1e-12, 1 - 1e-12)


def gains(exact, days, winner, runner=None):
    """Nonnegative largest advantage and first strict reversal length."""
    best = 0.
    first = len(exact) + 1
    for length, values in enumerate(exact, 1):
        possible = values[:days - length + 1]
        comparison = possible.min(axis=1) if runner is None else possible[:, runner]
        gain = float(np.max(possible[:, winner] - comparison))
        if gain > TOL and first > len(exact):
            first = length
        best = max(best, gain)
    return best, first

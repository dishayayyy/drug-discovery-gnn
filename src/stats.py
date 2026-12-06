# notes to self: all bootstrap helpers for the extension, numpy only, fixed seeds so reruns match
import numpy as np


def bootstrap_ci(values, n_resamples=10000, seed=0):
    # note to self: resample over seeds, percentile 95% interval around the mean
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_resamples, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def paired_diff_ci(a, b, n_resamples=10000, seed=0):
    # note to self: seed i of model a is paired with seed i of model b, difference is a minus b
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, "a and b need the same number of seeds"
    return bootstrap_ci(a - b, n_resamples=n_resamples, seed=seed)


def test_set_bootstrap(y_true, pred_a, pred_b, metric, n_resamples=10000, seed=0):
    # note to self: resample test molecules (same rows for both models), one seed's predictions only
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_resamples):
        i = rng.integers(0, n, size=n)
        try:
            diffs.append(metric(y_true[i], pred_a[i]) - metric(y_true[i], pred_b[i]))
        except ValueError:
            continue  # a resample with one class only makes AUC undefined, skip it
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(metric_a=float(metric(y_true, pred_a)), metric_b=float(metric(y_true, pred_b)),
                diff=float(metric(y_true, pred_a) - metric(y_true, pred_b)),
                lo=float(lo), hi=float(hi), n_used=len(diffs))
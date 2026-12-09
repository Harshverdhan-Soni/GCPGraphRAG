"""
research/stats.py — statistical rigor helpers required by
GCP-GraphRAG_Experimental_Design.md Section 6 ('Protocol Details'):

  - mean +/- std over >=3 seeds (never single-run point estimates)
  - bootstrap confidence intervals
  - a paired significance test (t-test, with a bootstrap fallback/complement)
    between GCP-GraphRAG and the strongest baseline on the primary metric
"""
import math
import numpy as np

try:
    from scipy import stats as _scipy_stats
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


def mean_std(values):
    """Returns (mean, std) ignoring None entries; std uses ddof=1 (sample std),
    matching how a paper would report variance over seeds. Returns (None, None)
    if there is no usable data."""
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    arr = np.asarray(vals, dtype=float)
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=42):
    """Percentile bootstrap CI for the mean of `values`."""
    vals = np.asarray([v for v in values if v is not None], dtype=float)
    if len(vals) == 0:
        return None, None
    rng = np.random.default_rng(seed)
    boot_means = np.array([
        rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n_boot)
    ])
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return lo, hi


def paired_ttest(a_values, b_values):
    """Paired t-test between two systems' per-query scores (a and b must be
    aligned to the same query order). Uses scipy if available, else a
    dependency-free normal-approximation fallback."""
    n = min(len(a_values), len(b_values))
    if n < 2:
        return None
    a = np.asarray(a_values[:n], dtype=float)
    b = np.asarray(b_values[:n], dtype=float)

    if _HAS_SCIPY:
        stat, p = _scipy_stats.ttest_rel(a, b)
        return {"method": "paired_t_test", "statistic": float(stat), "p_value": float(p), "n": n}

    diffs = a - b
    mean_d = diffs.mean()
    sd_d = diffs.std(ddof=1) if n > 1 else 0.0
    if sd_d == 0:
        return {"method": "paired_t_test_manual", "statistic": 0.0, "p_value": 1.0, "n": n}
    t = mean_d / (sd_d / math.sqrt(n))
    p = 2 * (1 - _norm_cdf(abs(t)))
    return {"method": "paired_t_test_normal_approx", "statistic": float(t), "p_value": float(p), "n": n}


def paired_bootstrap_test(a_values, b_values, n_boot=5000, seed=42):
    """Non-parametric paired bootstrap test on the mean difference (a - b).
    A useful complement to the t-test when per-query score distributions are
    skewed (e.g. F1/EM are bounded in [0,1] and often not normal)."""
    n = min(len(a_values), len(b_values))
    if n < 2:
        return None
    a = np.asarray(a_values[:n], dtype=float)
    b = np.asarray(b_values[:n], dtype=float)
    diffs = a - b
    rng = np.random.default_rng(seed)
    boot = np.array([
        rng.choice(diffs, size=n, replace=True).mean() for _ in range(n_boot)
    ])
    observed = float(diffs.mean())
    p = float(2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    return {"method": "paired_bootstrap", "observed_diff": observed, "p_value": min(p, 1.0),
            "n_boot": n_boot, "n": n}


def significance_stars(p_value):
    if p_value is None:
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def _norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

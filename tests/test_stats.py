# notes to self: quick checks that the statistics code behaves on inputs where I know the answer
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stats import bootstrap_ci, paired_diff_ci


def test_bootstrap_ci_contains_mean():
    m, lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert m == 3.0 and lo <= m <= hi


def test_paired_diff_zero_for_identical_inputs():
    x = [0.5, 0.7, 0.6, 0.9]
    d, lo, hi = paired_diff_ci(x, x)
    assert d == 0.0 and lo == 0.0 and hi == 0.0
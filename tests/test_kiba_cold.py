# notes to self: cold split must keep every drug in exactly one set, skips if the split file is missing
import os
import numpy as np
import pytest

SPLIT = os.path.join(os.path.dirname(__file__), "..", "results", "extension", "kiba_cold_split.npz")


def test_kiba_cold_split_has_no_drug_overlap():
    if not os.path.exists(SPLIT):
        pytest.skip("split file not found")
    s = np.load(SPLIT)
    tr, va, te = set(s["train_drugs"].tolist()), set(s["val_drugs"].tolist()), set(s["test_drugs"].tolist())
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr) + len(va) + len(te) == 2111
# notes to self: scaffold split must have no overlap and the sizes I reported, skips itself if the cached data is missing
import os, sys
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
PROC = os.path.join(ROOT, "data", "processed")

EXPECTED = {"esol": (893, 112, 112), "bbbp": (1572, 197, 197)}


@pytest.mark.parametrize("name", ["esol", "bbbp"])
def test_scaffold_split_has_no_overlap(name):
    path = os.path.join(PROC, f"{name}.pt")
    if not os.path.exists(path):
        pytest.skip("cached data not found, run this in Colab where data/processed lives")
    import torch
    out = torch.load(path, weights_only=False)
    tr, va, te = set(out["train"]), set(out["val"]), set(out["test"])
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert (len(tr), len(va), len(te)) == EXPECTED[name]
    assert len(tr) + len(va) + len(te) == len(out["graphs"])
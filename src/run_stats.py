# notes to self: builds summary_ext.csv from the 10-seed runs, baselines and saved predictions
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import mean_squared_error, roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from stats import bootstrap_ci, paired_diff_ci, test_set_bootstrap

EXT = os.path.join(os.path.dirname(__file__), "..", "results", "extension")
runs = pd.read_csv(f"{EXT}/runs_10seed.csv")
base = pd.read_csv(f"{EXT}/baselines.csv")

# (dataset, headline metric column, name for the test-set metric)
HEAD = {"esol": "rmse", "bbbp": "auc"}
rows = []

def vals(ds, model, col):
    df = runs if model in ("gcn", "gat") else base
    d = df[(df.dataset == ds) & (df.model == model)].sort_values("seed")
    assert len(d) == 10, (ds, model, len(d))
    return d[col].to_numpy()

def val_mean(ds, model):
    # note to self: "best" model is chosen on validation only, never on test
    if model in ("gcn", "gat"):
        return vals(ds, model, "val_loss").mean()      # lower is better
    v = vals(ds, model, "val_score").mean()
    return v if ds == "esol" else -v                    # esol rmse lower, bbbp auc higher

def metric_fn(ds):
    if ds == "esol":
        return lambda y, p: float(np.sqrt(mean_squared_error(y, p)))
    return lambda y, p: float(roc_auc_score(y, p))

for ds, col in HEAD.items():
    for model in ["gcn", "gat", "rf", "xgb"]:
        m, lo, hi = bootstrap_ci(vals(ds, model, col))
        rows.append(dict(dataset=ds, metric=col, comparison=model, kind="model_mean",
                         estimate=m, lo=lo, hi=hi, excludes_zero=""))

    best_gnn = min(["gcn", "gat"], key=lambda k: val_mean(ds, k))
    best_fp = min(["rf", "xgb"], key=lambda k: val_mean(ds, k))
    pairs = [("gat", "gcn"), (best_gnn, best_fp)]
    for a, b in pairs:
        d, lo, hi = paired_diff_ci(vals(ds, a, col), vals(ds, b, col))
        rows.append(dict(dataset=ds, metric=col, comparison=f"{a} minus {b}", kind="paired_seed_diff",
                         estimate=d, lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
        pa = np.load(f"{EXT}/preds/{ds}_{a}_s0.npz")
        pb = np.load(f"{EXT}/preds/{ds}_{b}_s0.npz")
        t = test_set_bootstrap(pa["y_true"], pa["y_pred"], pb["y_pred"], metric_fn(ds))
        rows.append(dict(dataset=ds, metric=col, comparison=f"{a} minus {b}", kind="test_set_bootstrap_seed0",
                         estimate=t["diff"], lo=t["lo"], hi=t["hi"],
                         excludes_zero=bool(t["lo"] > 0 or t["hi"] < 0)))
    print(ds, "best GNN:", best_gnn, "| best fingerprint:", best_fp)

out = pd.DataFrame(rows)
out.to_csv(f"{EXT}/summary_ext.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(4).to_string(index=False))
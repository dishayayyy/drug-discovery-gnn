# notes to self: self-contained version of the two Colab cells, same grids, same seeds, same split indices as the GNN runs
import os, sys, itertools, argparse
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score, roc_auc_score,
                             accuracy_score, precision_score, recall_score, f1_score)
from xgboost import XGBRegressor, XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data  # existing course code, reused so the split is identical

GRIDS = {
    "rf":  [dict(n=n, d=d) for n, d in itertools.product([200, 500], [10, 20, None])],
    "xgb": [dict(n=n, d=d, lr=l) for n, d, l in itertools.product([200, 500], [3, 6], [0.05, 0.1])],
}
_GEN = rdkit_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp_matrix(smiles):
    # note to self: Morgan radius 2, 2048 bits, same as the protocol
    X = np.zeros((len(smiles), 2048), dtype=np.uint8)
    for i, s in enumerate(smiles):
        fp = _GEN.GetFingerprint(Chem.MolFromSmiles(s))
        arr = np.zeros((2048,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        X[i] = arr
    return X


def split_xy(D, name):
    o = D[name]
    X = fp_matrix(o["smiles"])
    y = np.array([g.y.item() for g in o["graphs"]])
    ix = {k: np.array(o[k]) for k in ["train", "val", "test"]}
    return X, y, ix


def make_model(name, algo, p, seed, ytr):
    reg = name == "esol"
    if algo == "rf":
        kw = dict(n_estimators=p["n"], max_depth=p["d"], min_samples_leaf=1, random_state=seed, n_jobs=-1)
        if reg:
            return RandomForestRegressor(max_features=1.0, **kw)
        return RandomForestClassifier(max_features="sqrt", class_weight="balanced", **kw)
    kw = dict(n_estimators=p["n"], max_depth=p["d"], learning_rate=p["lr"], subsample=0.8,
              colsample_bytree=0.8, random_state=seed, n_jobs=-1)
    if reg:
        return XGBRegressor(**kw)
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    return XGBClassifier(scale_pos_weight=spw, eval_metric="logloss", **kw)


def val_score(name, m, X, y):
    if name == "esol":
        return float(np.sqrt(mean_squared_error(y, m.predict(X))))
    return float(roc_auc_score(y, m.predict_proba(X)[:, 1]))


def main(root, out_dir):
    D = {n: data.get_data(n, os.path.join(root, "data/raw"), os.path.join(root, "data/processed"))
         for n in ["esol", "bbbp"]}
    os.makedirs(os.path.join(out_dir, "preds"), exist_ok=True)
    tune_rows, run_rows, chosen = [], [], {}
    for name in ["esol", "bbbp"]:
        X, y, ix = split_xy(D, name)
        for algo, grid in GRIDS.items():
            res = []
            for p in grid:  # tuning on validation only, seed 100
                m = make_model(name, algo, p, 100, y[ix["train"]]).fit(X[ix["train"]], y[ix["train"]])
                s = val_score(name, m, X[ix["val"]], y[ix["val"]])
                res.append((s, p)); tune_rows.append(dict(dataset=name, model=algo, **p, val_score=s))
            pick = min(res, key=lambda t: t[0]) if name == "esol" else max(res, key=lambda t: t[0])
            chosen[(name, algo)] = pick[1]
            print(name, algo, "chosen:", pick[1], "val:", round(pick[0], 4))
            for seed in range(10):  # final runs, test set used once per model
                m = make_model(name, algo, pick[1], seed, y[ix["train"]]).fit(X[ix["train"]], y[ix["train"]])
                vs = val_score(name, m, X[ix["val"]], y[ix["val"]])
                yt = y[ix["test"]]
                if name == "esol":
                    pt = m.predict(X[ix["test"]])
                    met = dict(mae=mean_absolute_error(yt, pt), rmse=float(np.sqrt(mean_squared_error(yt, pt))),
                               r2=r2_score(yt, pt))
                else:
                    pt = m.predict_proba(X[ix["test"]])[:, 1]
                    lab = (pt >= 0.5).astype(int)
                    met = dict(acc=accuracy_score(yt, lab), precision=precision_score(yt, lab, zero_division=0),
                               recall=recall_score(yt, lab), f1=f1_score(yt, lab), auc=roc_auc_score(yt, pt))
                run_rows.append(dict(dataset=name, model=algo, seed=seed, val_score=vs, **met))
                np.savez(os.path.join(out_dir, "preds", f"{name}_{algo}_s{seed}.npz"), y_true=yt, y_pred=pt)
    pd.DataFrame(tune_rows).to_csv(os.path.join(out_dir, "baseline_tuning.csv"), index=False)
    pd.DataFrame(run_rows).to_csv(os.path.join(out_dir, "baselines.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="project folder that holds data/")
    ap.add_argument("--out", default="results/extension_rerun", help="where to write, never the committed folder")
    a = ap.parse_args()
    main(a.root, a.out)
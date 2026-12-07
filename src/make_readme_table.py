# notes to self: builds the markdown tables for the README straight from summary_ext.csv, no hand-typed numbers
import os
import pandas as pd

EXT = os.path.join(os.path.dirname(__file__), "..", "results", "extension")
s = pd.read_csv(f"{EXT}/summary_ext.csv")
s["clear"] = s["excludes_zero"].astype(str) == "True"
NAME = {"gcn": "GCN", "gat": "GAT", "rf": "Random forest", "xgb": "XGBoost"}
META = {"esol": ("RMSE", "lower is better"), "bbbp": ("ROC-AUC", "higher is better")}

out = []
for ds, (metric, note) in META.items():
    out.append(f"### {ds.upper()} test {metric} ({note}), 10 seeds, 95% bootstrap interval over seeds\n")
    out.append(f"| Model | Mean {metric} | 95% interval |")
    out.append("|---|---|---|")
    for m in ["gcn", "gat", "rf", "xgb"]:
        r = s[(s.dataset == ds) & (s.comparison == m) & (s.kind == "model_mean")].iloc[0]
        out.append(f"| {NAME[m]} | {r.estimate:.3f} | [{r.lo:.3f}, {r.hi:.3f}] |")
    out.append("")
    out.append(f"Paired differences on {ds.upper()} {metric} (first model minus second):\n")
    out.append("| Comparison | Across seeds | Verdict (seeds) | Test-set bootstrap, seed 0 | Verdict (test set) |")
    out.append("|---|---|---|---|---|")
    pd_ = s[(s.dataset == ds) & (s.kind == "paired_seed_diff")]
    for _, r in pd_.iterrows():
        t = s[(s.dataset == ds) & (s.comparison == r.comparison) & (s.kind == "test_set_bootstrap_seed0")].iloc[0]
        a, b = r.comparison.split(" minus ")
        v1 = "clear difference" if r.clear else "no clear difference"
        v2 = "clear difference" if t.clear else "no clear difference"
        out.append(f"| {NAME[a]} minus {NAME[b]} | {r.estimate:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {v1} "
                   f"| {t.estimate:+.3f} [{t.lo:+.3f}, {t.hi:+.3f}] | {v2} |")
    out.append("")

text = "\n".join(out)
open(f"{EXT}/readme_tables.md", "w", encoding="utf-8").write(text)
print(text)
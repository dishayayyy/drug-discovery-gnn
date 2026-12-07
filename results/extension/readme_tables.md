### ESOL test RMSE (lower is better), 10 seeds, 95% bootstrap interval over seeds

| Model | Mean RMSE | 95% interval |
|---|---|---|
| GCN | 1.100 | [1.079, 1.119] |
| GAT | 1.056 | [1.031, 1.081] |
| Random forest | 1.639 | [1.630, 1.649] |
| XGBoost | 1.594 | [1.578, 1.606] |

Paired differences on ESOL RMSE (first model minus second):

| Comparison | Across seeds | Verdict (seeds) | Test-set bootstrap, seed 0 | Verdict (test set) |
|---|---|---|---|---|
| GAT minus GCN | -0.044 [-0.075, -0.009] | clear difference | +0.067 [-0.037, +0.169] | no clear difference |
| GAT minus XGBoost | -0.537 [-0.571, -0.500] | clear difference | -0.468 [-0.699, -0.249] | clear difference |

### BBBP test ROC-AUC (higher is better), 10 seeds, 95% bootstrap interval over seeds

| Model | Mean ROC-AUC | 95% interval |
|---|---|---|
| GCN | 0.680 | [0.672, 0.687] |
| GAT | 0.684 | [0.672, 0.695] |
| Random forest | 0.701 | [0.699, 0.704] |
| XGBoost | 0.692 | [0.688, 0.696] |

Paired differences on BBBP ROC-AUC (first model minus second):

| Comparison | Across seeds | Verdict (seeds) | Test-set bootstrap, seed 0 | Verdict (test set) |
|---|---|---|---|---|
| GAT minus GCN | +0.004 [-0.010, +0.015] | no clear difference | +0.017 [-0.016, +0.051] | no clear difference |
| GAT minus Random forest | -0.018 [-0.027, -0.008] | clear difference | -0.025 [-0.076, +0.028] | no clear difference |

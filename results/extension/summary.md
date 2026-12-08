# Extension summary: GCN, GAT and fingerprint baselines

**Author:** Disha Sharma. Carried out after the course submission. The course project (GCN vs GAT on ESOL, BBBP and KIBA) was a joint project with Kinjal Nigam and is preserved unchanged at tag `v1-course`.

## Question

The course project found that GAT was slightly ahead of GCN on molecular property prediction, but the gaps were as large as the seed-to-seed noise, so no claim could be made. This extension asks: are the differences between GCN and GAT real, and do graph models beat simple fingerprint baselines under the same splits and evaluation protocol?

## Method

The protocol (seeds, hyperparameter grids, metrics and statistics) was written and committed before any new run. GCN and GAT were rerun for ten seeds each on ESOL (water solubility, regression) and BBBP (blood-brain barrier penetration, classification), using the tuned settings from the course project and the same scaffold split. Random forest and XGBoost on Morgan fingerprints were added as baselines, with small grids chosen on validation data only, and the same class weighting as the GNNs for BBBP. Because the split is fixed, seeds change only each model's own randomness. Uncertainty is reported as 95 percent bootstrap intervals over seeds and, separately, as a bootstrap over test molecules. "Clear difference" is used only when an interval excludes zero. The test set was never used to choose a setting.

## Results

| Dataset and metric | GCN | GAT | Random forest | XGBoost |
|---|---|---|---|---|
| ESOL test RMSE (lower is better) | 1.100 [1.079, 1.119] | 1.056 [1.031, 1.081] | 1.639 [1.630, 1.649] | 1.594 [1.578, 1.606] |
| BBBP test ROC-AUC (higher is better) | 0.680 [0.672, 0.687] | 0.684 [0.672, 0.695] | 0.701 [0.699, 0.704] | 0.692 [0.688, 0.696] |

Mean over 10 seeds with 95 percent bootstrap interval over seeds.

**Cold-drug KIBA (3 seeds, 11,619 test pairs).** When the 2,111 KIBA drugs were split by drug so that test drugs are never seen in training, GCN+CNN reached RMSE 0.772 +/- 0.019 and GAT+CNN 0.755 +/- 0.016 (CI 0.7005 and 0.7073), against 0.714 and 0.701 on the warm-start course run. RMSE rises by about 0.05 to 0.06, while CI barely changes. GAT is ahead in all three seeds, but the gap is about the size of the seed spread, so there is no clear difference. These are reduced-data baselines (10,000 training pairs, 15 epochs), proteins are shared between train and test, and the warm-start comparison is on a different test set, so it is indicative only.

## Findings

- **GAT against GCN on ESOL:** GAT is better by about 0.044 RMSE across seeds (interval -0.075 to -0.009, excludes zero). With only 112 test molecules, the same comparison on seed 0 gives an interval that includes zero, so this is a small, modest difference and not a strong claim.
- **GAT against GCN on BBBP:** no clear difference (+0.004, interval -0.010 to +0.015).
- **GNNs against fingerprints on ESOL:** a clear difference. GAT is better than XGBoost by about 0.54 RMSE, and the interval excludes zero both across seeds and over test molecules.
- **GNNs against fingerprints on BBBP:** the random forest is slightly ahead of GAT (about 0.018 ROC-AUC across seeds, interval excludes zero), but this is not distinguishable from test-set sampling noise with 197 test molecules. A simple fingerprint model matches or slightly beats the GNNs here.

## Limitations

- The intervals reflect model randomness on one fixed scaffold split, not a different choice of split.
- The test sets are small (112 and 197 molecules), and the test-set bootstrap uses seed 0 only.
- GPU training is not exactly repeatable: rerunning seed 0 differed from the course result by up to 0.051 RMSE, so all ten seeds were rerun rather than reusing the course seeds.
- The baseline grids are small and were chosen on validation only.
- These results concern prediction accuracy on two benchmark datasets. They say nothing about drug efficacy, safety or clinical use.

## Where to find everything

Repository: github.com/dishayayyy/drug-discovery-gnn, branch `extension`. Protocol: `results/extension/protocol.md`. All numbers: `results/extension/summary_ext.csv`. Figures: `results/extension/figures/`.
# Extension protocol (fixed before any new run)

Written: 2026-12-06. Branch: extension. Course version frozen at tag v1-course.

## Environment (Colab, T4)
Python 3.13.16, torch 2.14.1+cu130, torch_geometric 2.8.1, rdkit 2026.09.3,
scikit-learn 1.6.1, xgboost 3.4.1, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3

## Question
Are the GCN vs GAT differences real, and do graph models beat Morgan-fingerprint
baselines under the same splits and protocol?

## Data and split
- Datasets: ESOL (regression), BBBP (binary classification), cleaned by src/data.py.
- Split: the existing Murcko scaffold split from src/data.py (ESOL 893/112/112,
  BBBP 1,572/197/197). No second splitter. The split is fixed, so seeds change
  only each model's own randomness (initialisation, batching, tree sampling).

## Seeds
0 to 9 for every model and dataset. Seeds are not added or dropped after results.
Hyperparameter tuning for the baselines uses seed 100 (same as GNN tuning).

## Models
- GCN and GAT: tuned settings from results/tuning.csv, NOT re-tuned.
  Architecture, optimizer, epoch cap and early stopping unchanged.
- Random forest (regressor for ESOL, classifier for BBBP).
- XGBoost (regressor for ESOL, classifier for BBBP).
- Fingerprints: Morgan, radius 2, 2048 bits, from the cleaned SMILES.

## BBBP class imbalance
GNN used BCEWithLogitsLoss(pos_weight = n_neg / n_pos on the training split).
Baselines match it: RF class_weight="balanced", XGBoost scale_pos_weight = n_neg / n_pos.

## Baseline grids (small, chosen on validation only, seed 100)
- RF: n_estimators {200, 500} x max_depth {10, 20, None}; min_samples_leaf 1; max_features "sqrt" (classifier) / 1.0 (regressor).
- XGBoost: n_estimators {200, 500} x max_depth {3, 6} x learning_rate {0.05, 0.1};
  subsample 0.8 and colsample_bytree 0.8 fixed so that seeds have an effect.
- Selection metric: validation RMSE (ESOL), validation ROC-AUC (BBBP).
- The chosen setting is then fixed for seeds 0 to 9. The test set is evaluated once per final model.

## Metrics
- ESOL: MAE, RMSE, R2. Headline: RMSE.
- BBBP: accuracy, precision, recall, F1, ROC-AUC at threshold 0.5. Headline: ROC-AUC.
- BBBP probabilities are thresholded at 0.5 for GNNs and baselines alike.
- GNN runs log val_loss (as in results/runs.csv); baseline runs log validation RMSE (ESOL) or ROC-AUC (BBBP).

## Statistics
- Per model: mean and 95% bootstrap interval over seeds (10,000 resamples, seed 0, percentile).
- Paired difference (seed i of model a with seed i of model b), 95% bootstrap interval:
  GAT minus GCN; best GNN minus best fingerprint model.
  "Best GNN" = lower mean val_loss over the 10 seeds (GCN vs GAT, same loss).
  "Best fingerprint model" = better mean validation RMSE (ESOL) or ROC-AUC (BBBP) (RF vs XGBoost).
  The test set is never used to choose.
- Test-set bootstrap (10,000 resamples of test molecules, seed 0) on seed-0 predictions,
  reported separately from seed variance.
- Wording rule: "clear difference" only if the 95% interval excludes zero.
- Seed pairing note: pairing by seed index pairs equal seed numbers, not shared weights.

## Test-set ordering
All models predict the test molecules in the order returned by get_data. The test-set bootstrap pairs predictions by position.

## Out of scope
Full-data KIBA, edge-aware GNN, EGFR validation, any clinical claim.

## Reproducibility check (seed 0, recorded before the 10-seed runs)
Rerunning seed 0 with the course settings gave ESOL RMSE GCN 1.0348 (course 1.0593),
GAT 1.1254 (course 1.0744); BBBP ROC-AUC GCN 0.6402 (course 0.6493), GAT 0.6812 (course 0.6803).
The ESOL GAT difference (+0.051) exceeds the course seed std (0.031), so the course seeds
0 to 2 are not reused. Seeds 0 to 9 are all rerun for GCN and GAT. Course results are untouched.

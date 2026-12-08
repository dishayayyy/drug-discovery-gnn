# Drug Discovery Using Graph Neural Networks

Molecular property prediction and drug-target affinity estimation with GCN and GAT, plus a small candidate-ranking demo.

Deep Learning course project, B.Tech Computer Science and Engineering (Artificial Intelligence), Gautam Buddha University.
Authors: Disha Sharma, Kinjal Nigam.

> **Disclaimer:** the ranking in this repository is computational prioritisation for further investigation. It does not establish that any molecule is safe, effective or suitable for clinical use.

## Credits

- **Course project (tag `v1-course`, branch `main`):** designed and built by Disha Sharma and Kinjal Nigam as a Deep Learning course project, submitted before the course deadline of 4 December 2026. Everything outside the Extension section below belongs to this version.
- **Extension (branch `extension`):** carried out by Disha Sharma alone, after the course submission. It adds fingerprint baselines, ten-seed GNN runs, confidence intervals and paired comparisons, new figures and tests. All extension outputs are in `results/extension/`. The course results in `results/` were not changed.

## Report

The full two-column report (method, results, ranking demo and limitations) is here:
[Drug_Discovery_GNN_Report.pdf](report/Drug_Discovery_GNN_Report.pdf).
The LaTeX source is [report/main.tex](report/main.tex). It expects the four result figures in a `figures/` folder next to it, which are copies of the files in `results/figures/`.

[![Report preview](report/preview.png)](report/Drug_Discovery_GNN_Report.pdf)

## What this project does

Molecules are converted into graphs (atoms are nodes, bonds are edges) and fed to two graph neural networks:

- **GCN**: graph convolution with fixed, normalised neighbour aggregation.
- **GAT**: graph attention with learned weights over neighbours (4 heads).

## Architecture

```mermaid
flowchart TB
    SMI["1. SMILES input<br/>ESOL, BBBP, KIBA drugs"] --> RD["2. RDKit cleaning and graph build<br/>30 atom features per node"]
    RD --> G["Molecular graph<br/>atoms = nodes, bonds = edges"]

    subgraph A["Branch A: molecular property prediction"]
        EA["3. GCN or GAT encoder<br/>2 layers, hidden size 128"] --> PA["4. Graph pooling<br/>mean + max, 256-d"]
        PA --> HA["5. Property head<br/>Linear 256 - 128 - 1"]
    end

    subgraph B["Branch B: drug-target affinity"]
        EB["3. GCN or GAT encoder<br/>2 layers, hidden size 128"] --> PB["4. Graph pooling<br/>mean + max, 256-d"]
        PS["Protein sequence<br/>amino-acid tokens, length 1000"] --> CNN["Embedding + 3 Conv1D<br/>global max pool, 96-d"]
        PB --> CAT["Concatenate<br/>352-d"]
        CNN --> CAT
        CAT --> HB["5. Affinity head<br/>Linear 352 - 256 - 1"]
    end

    G --> EA
    G --> EB

    HA --> EV["6. Evaluation<br/>ESOL: MAE, RMSE, R2<br/>BBBP: accuracy, F1, ROC-AUC<br/>KIBA: MSE, RMSE, MAE, CI"]
    HB --> EV
    HA --> RK["Candidate ranking demo<br/>Lipinski, domain flags,<br/>weighted score"]
    HB --> RK

    classDef a fill:#e8f0fe,stroke:#2563eb,color:#111827
    classDef b fill:#e0f5f1,stroke:#0d9488,color:#111827
    classDef r fill:#fff1e0,stroke:#d97706,color:#111827
    classDef s fill:#f3f4f6,stroke:#6b7280,color:#111827
    class EA,PA,HA a
    class EB,PB,PS,CNN,CAT,HB b
    class EV,RK r
    class SMI,RD,G s
    style A fill:#f5f8ff,stroke:#2563eb,stroke-dasharray: 4 3
    style B fill:#f2fbf9,stroke:#0d9488,stroke-dasharray: 4 3
```

GCN and GAT are trained separately for each task (a separate model per branch). Blue is the property branch, teal is the affinity branch, and orange is evaluation and ranking.

Research question: can attention-based GNNs learn better molecular representations than GCNs, under equivalent conditions?

| Module | Dataset | Task | Status |
|---|---|---|---|
| Molecular property prediction | ESOL | Regression (water solubility) | Done, 3 seeds, scaffold split |
| Molecular property prediction | BBBP | Binary classification (blood-brain barrier) | Done, 3 seeds, scaffold split |
| Drug-target affinity | KIBA | Regression (affinity score) | Trained on a 10,000-pair subset, 1 seed |
| Candidate ranking | 12 hand-picked molecules, target EGFR | Weighted score | Demo only, not validated |

## Results

All numbers in this section come from `results/runs.csv`, `results/summary_property.csv` and the files listed under Repository layout. They are the course version. The ten-seed extension results follow in the Extension section.

### ESOL (test set, scaffold split, mean +/- std over 3 seeds)

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| GCN | 0.838 +/- 0.035 | 1.099 +/- 0.038 | 0.732 +/- 0.019 |
| GAT | 0.805 +/- 0.033 | 1.056 +/- 0.031 | 0.752 +/- 0.014 |

GAT is slightly ahead, but the RMSE gap (0.042) is barely larger than the seed-to-seed spread (0.038). Treat it as borderline.

![ESOL measured versus predicted log solubility, seed 0](results/figures/esol_scatter.png)

### BBBP (test set, scaffold split, mean +/- std over 3 seeds)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| GCN | 0.645 +/- 0.030 | 0.641 +/- 0.021 | 0.728 +/- 0.051 | 0.681 +/- 0.034 | 0.677 +/- 0.026 |
| GAT | 0.657 +/- 0.030 | 0.655 +/- 0.032 | 0.728 +/- 0.010 | 0.689 +/- 0.021 | 0.698 +/- 0.017 |

The ROC-AUC gap (0.021) is inside the seed noise (0.026): no clear difference.

![BBBP ROC curves and confusion matrices, seed 0](results/figures/bbbp_roc_confusion.png)

### Training and validation loss (seed 0)

Training loss ends far below validation loss on ESOL and BBBP, so the models overfit these small datasets. BBBP validation loss is noisy from epoch to epoch.

![Loss curves for ESOL, BBBP and KIBA, seed 0](results/figures/loss_curves.png)

### Effect of tuning

With the default dropout of 0.2, GAT on ESOL did not learn properly (untuned test RMSE 2.296 +/- 0.190, kept in `results/runs_untuned.csv`). Validation loss became unstable at dropout 0.1 and 0.2, and at dropout 0.0 it was stable. Both models then got the same small grid (dropout 0.0, 0.1, 0.2 and learning rate 0.001, 0.003), chosen on validation loss only (`results/tuning.csv`). After tuning, GAT on ESOL reached RMSE 1.056. We think dropout interacts badly with attention and max-pool readout in this setup, but we did not prove this.

### KIBA (test set of 19,709 pairs, seed 0)

| Model | MSE | RMSE | MAE | CI |
|---|---|---|---|---|
| GCN + CNN | 0.510 | 0.714 | 0.502 | 0.706 |
| GAT + CNN | 0.491 | 0.701 | 0.485 | 0.711 |

Both models were trained on a random 10,000-pair subset of the 78,836 training pairs (about 13 percent), for 15 epochs, on CPU, with dropout 0.0 and learning rate 0.001. A 20,000-pair, 8-epoch dropout check (`results/tuning_kiba.csv`) preferred dropout 0.0 for both models. Both runs were still improving at the last epoch, and one seed gives no noise estimate, so there is no winner. Published KIBA models reach a concordance index (CI) of roughly 0.86 to 0.89, so these numbers are a reduced-data baseline, not a replication.

![KIBA predicted versus measured score, seed 0](results/figures_white/kiba_scatter.png)

### Candidate ranking demo (target EGFR, UniProt P00533)

Twelve molecules (7 known kinase inhibitors, 5 other molecules) were scored with the GAT checkpoints (seed 0): score = 0.7 x normalised predicted affinity + 0.3 x normalised predicted solubility. Normalisation is min-max over these 12 molecules. The BBB term and a toxicity term are switched off.

![Candidate ranking for EGFR at 0.7 affinity and 0.3 solubility](results/figures/ranking_P00533.png)

| Rank | Molecule | Group | Score | Lipinski violations | Outside ESOL domain |
|---|---|---|---|---|---|
| 1 | dasatinib | kinase drug | 0.88 | 0 | yes |
| 2 | erlotinib | kinase drug | 0.78 | 0 | yes |
| 3 | sorafenib | kinase drug | 0.76 | 1 | no |
| 4 | aspirin | other | 0.76 | 0 | no |
| 5 | imatinib | kinase drug | 0.75 | 0 | yes |
| 6 | paracetamol | other | 0.73 | 0 | no |
| 7 | lapatinib | kinase drug | 0.65 | 2 | yes |
| 8 | sunitinib | kinase drug | 0.63 | 0 | yes |
| 9 | caffeine | other | 0.60 | 0 | no |
| 10 | gefitinib | kinase drug | 0.57 | 0 | yes |
| 11 | ibuprofen | other | 0.51 | 0 | no |
| 12 | palmitic acid | other | 0.06 | 1 | no |

Weight sensitivity (Spearman correlation against the 0.5/0.5 ranking):

| Affinity weight | Top 3 | Rank correlation |
|---|---|---|
| 0.3 | aspirin, caffeine, paracetamol | 0.94 |
| 0.5 (base) | aspirin, dasatinib, paracetamol | 1.00 |
| 0.7 (shown above) | dasatinib, erlotinib, sorafenib | 0.66 |
| 0.9 | dasatinib, erlotinib, sorafenib | 0.34 |

How to read this ranking:

- The order depends strongly on the weights. The 0.7/0.3 weights are illustrative and were chosen after the sanity check (known kinase inhibitors should not rank at the bottom), so they are not validated.
- Sorafenib and aspirin tie at 0.76, and gefitinib, a known EGFR inhibitor, ranks 10th of 12.
- Sunitinib is part of the KIBA data, and caffeine and paracetamol appear in the ESOL and BBBP data, so those molecules are not held-out checks.
- A molecule is flagged as outside a model's domain when its maximum Tanimoto similarity (Morgan fingerprint, radius 2, 2048 bits) to that model's dataset is below 0.3. Six of the seven kinase inhibitors are outside the ESOL domain, so their solubility predictions are unreliable.

## Extension: are the differences real, and do GNNs beat fingerprints?

This section was added after the course submission (see Credits). It asks the question the course version could not answer:

> Are the differences between GCN and GAT real, and do graph models beat simple fingerprint baselines under the same splits and the same evaluation protocol?

**What was done.** The protocol was written and committed before any new run ([results/extension/protocol.md](results/extension/protocol.md)).

- GCN and GAT were rerun for seeds 0 to 9 on ESOL and BBBP, using the tuned settings from `results/tuning.csv` without re-tuning.
- Two fingerprint baselines were added: random forest and XGBoost on Morgan fingerprints (radius 2, 2048 bits). Their small grids were chosen on validation only, at seed 100. For BBBP they use the same class weighting as the GNNs (`class_weight="balanced"` and `scale_pos_weight = n_neg / n_pos`).
- All models use the same scaffold split from `src/data.py` and predict the test molecules in the same order. Because the split is fixed, seeds change only each model's own randomness (initialisation, batching, tree sampling), not the data.
- The course seeds 0 to 2 were not reused. A rerun of seed 0 on the GPU did not reproduce the course numbers (ESOL GAT RMSE 1.125 against 1.074, a gap larger than the course seed std of 0.031), so all ten seeds were rerun. The check is recorded in `results/extension/repro_check.csv` and in the protocol.
- Statistics use 10,000 bootstrap resamples (seed 0). "Clear difference" is written only when the 95 percent interval excludes zero. The test-set bootstrap resamples test molecules for seed 0 and is reported separately from seed variance.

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

![ESOL RMSE per model with 95% intervals](results/extension/figures/esol_rmse_intervals.png)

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

![BBBP ROC-AUC per model with 95% intervals](results/extension/figures/bbbp_auc_intervals.png)

### Paired differences

![Paired differences across seeds with 95% intervals](results/extension/figures/paired_differences.png)

The best model within each family was chosen on validation only (GNN: lower mean validation loss, which was GAT on both datasets; fingerprint: better mean validation score, which was XGBoost on ESOL and random forest on BBBP). The test set was never used to choose.

### What the extension shows

- **GAT against GCN on ESOL:** GAT is better across seeds by a small margin (about 0.04 RMSE), and the seed interval excludes zero. With only 112 test molecules, however, the same gap is not distinguishable from test-set sampling noise (the seed 0 test-set interval includes zero, and seed 0 happened to favour GCN). The course "borderline" label is therefore replaced by a measured but modest difference, not a strong claim.
- **GAT against GCN on BBBP:** no clear difference on either measure.
- **GNNs against fingerprints on ESOL:** a clear difference. Both GNNs are about 0.5 RMSE better than either fingerprint model, and the interval excludes zero on both measures.
- **GNNs against fingerprints on BBBP:** the fingerprint models are slightly ahead. The random forest beats GAT by about 0.018 ROC-AUC across seeds (interval excludes zero), but with 197 test molecules this is not distinguishable from test-set sampling noise. The honest summary is that a simple fingerprint model matches or slightly beats the GNNs on BBBP.
- Validation ROC-AUC on BBBP is around 0.94 and test ROC-AUC around 0.70. This gap is what the scaffold split is designed to expose: the test scaffolds differ from the training scaffolds.

These results say nothing about drug efficacy, safety or clinical use.

## Method summary

- **Cleaning:** RDKit parse, keep the largest fragment, drop invalid SMILES, remove duplicates. ESOL: 1,128 raw, 1,117 after cleaning. BBBP: 2,050 raw (11 unparseable SMILES, 73 duplicates), 1,966 after cleaning, about 76 percent positive.
- **Graphs:** 30 node features (atom type, degree, formal charge, hybridisation, aromaticity, hydrogen count, ring membership) and 3 edge features (bond order, conjugation, ring membership). Edge features are stored but not used by the current GCN and GAT layers.
- **Splits:** deterministic Murcko scaffold split, 80/10/10 for ESOL (893/112/112) and BBBP (1,572/197/197). KIBA uses the DeepDTA setting-1 split (random pairs, warm start): 78,836 train, 19,709 validation, 19,709 test.
- **Encoders:** two GCN or GAT layers (hidden size 128), then mean and max pooling concatenated (256 dimensions). Protein sequences are tokenised by amino acid (length 1,000) and passed through an embedding and three 1D convolutions with global max pooling (96 dimensions).
- **Heads:** property head Linear(256,128), ReLU, Dropout, Linear(128,1). Drug-target head on the concatenation of the drug and protein vectors: Linear(352,256), ReLU, Dropout, Linear(256,1).
- **Parameters:** property models 53,505 (GCN) and 54,017 (GAT). Drug-target models 194,881 (GCN) and 195,393 (GAT).
- **Training:** Adam, weight decay 0.00001, batch size 64 (property) and 256 (KIBA), early stopping on validation loss. ESOL and KIBA targets are standardised with training-set statistics. BBBP uses a weighted binary cross-entropy loss. KIBA also uses ReduceLROnPlateau.
- **KIBA score direction:** a higher score means stronger binding in this dataset version (checked on staurosporine).

### Cold-drug KIBA split

To measure how much KIBA performance drops when the drug has never been seen, all 118,254 pairs were pooled and the 2,111 drugs were split 80/10/10 (1,688 / 211 / 212) with a fixed seed, so every pair of a held-out drug sits in that set (`results/extension/kiba_cold_split.npz`; a test checks that no drug appears in two sets). Pairs per set: 95,147 train, 11,488 validation, 11,619 test. All 228 test proteins also occur in training, so this is a cold-drug split only, not a cold-protein one.

GCN+CNN and GAT+CNN were trained with the course KIBA settings (random 10,000-pair training subset, up to 15 epochs, dropout 0.0, learning rate 0.001, batch 256, T4 GPU), for seeds 0, 1 and 2 (`results/extension/kiba_cold.csv`). Mean +/- std over 3 seeds, 11,619 test pairs:

| Model | MSE | RMSE | MAE | CI |
|---|---|---|---|---|
| GCN + CNN | 0.596 +/- 0.029 | 0.772 +/- 0.019 | 0.520 +/- 0.003 | 0.7005 +/- 0.005 |
| GAT + CNN | 0.571 +/- 0.025 | 0.755 +/- 0.016 | 0.508 +/- 0.010 | 0.7073 +/- 0.011 |

- **Drop from the warm-start run:** RMSE rises by about 0.06 (GCN, 0.714 to 0.772) and 0.05 (GAT, 0.701 to 0.755), while CI barely changes (GCN 0.706 to 0.7005, GAT 0.711 to 0.7073). The comparison is indicative only: the warm-start numbers are one seed on a different test set (19,709 pairs).
- **GAT against GCN:** GAT has the lower RMSE in all three seeds, but the gap (0.016) is about the size of the seed spread, so there is no clear difference. With three seeds no interval was computed. The seed also selects which 10,000 training pairs are used, so the spread includes subset choice.
- All six runs used the full 15 epochs and were still improving. These numbers come from a reduced-data baseline and are not a replication of published results (published CI is roughly 0.86 to 0.89).

## Repository layout

```
drug-discovery-gnn/
├── README.md
├── implementationPlan.md
├── requirements.txt
├── .gitignore
├── report/
│   ├── Drug_Discovery_GNN_Report.pdf
│   ├── main.tex                # LaTeX source (IEEEtran, two columns)
│   └── preview.png
│   ├── extension_onepager.pdf  # extension: one-page summary for applications
│   ├── extension_onepager.tex  # extension: LaTeX source of the one-pager
├── notebooks/
│   └── main.ipynb              # Colab notebook, run top to bottom
│   └── extension.ipynb         # extension: Colab notebook, skips finished runs
├── src/
│   ├── data.py                 # cleaning, graphs, scaffold split, KIBA loader, protein tokens
│   ├── models.py               # GNN encoder, property net, protein CNN, drug-target net
│   ├── train.py                # training loops, metrics, run logging
│   ├── ranking.py              # candidates, descriptors, Lipinski, applicability domain, scoring
│   ├── baselines.py            # extension: random forest and XGBoost on Morgan fingerprints
│   ├── stats.py                # extension: bootstrap interval, paired difference, test-set bootstrap
│   ├── run_stats.py            # extension: builds summary_ext.csv
│   ├── make_figures.py         # extension: the three comparison figures
│   └── make_readme_table.py    # extension: builds the tables above from summary_ext.csv
├── tests/
│   └── test_stats.py           # extension: checks on the statistics code
├── tests/
│   ├── test_stats.py           # extension: checks on the statistics code
│   ├── test_split.py           # extension: scaffold split has no overlap and the right sizes
│   └── test_kiba_cold.py       # extension: cold-drug split keeps every drug in one set
└── results/
    ├── runs.csv                # 12 tuned property runs and 2 KIBA runs
    ├── runs_untuned.csv        # 12 untuned property runs (before tuning)
    ├── tuning.csv              # ESOL and BBBP tuning grid
    ├── tuning_kiba.csv         # KIBA dropout check
    ├── summary_property.csv    # mean and std tables for ESOL and BBBP
    ├── candidates_chem.csv     # descriptors, Lipinski and similarity for the 12 candidates
    ├── ranking_P00533.csv      # ranking at 0.5 / 0.5 weights
    ├── ranking_P00533_w07.csv  # ranking at 0.7 / 0.3 weights
    ├── figures/                # PNG figures shown in this README
    ├── preds/                  # test predictions and loss curves per run (.npz)
    └── extension/
        ├── protocol.md         # fixed before any new run
        ├── runs_10seed.csv     # GCN and GAT, seeds 0 to 9, ESOL and BBBP
        ├── baselines.csv       # random forest and XGBoost, seeds 0 to 9
        ├── baseline_tuning.csv # baseline grid results at seed 100 (validation only)
        ├── repro_check.csv     # seed 0 reproducibility check
        ├── summary_ext.csv     # all intervals reported above
        ├── readme_tables.md    # the extension tables, generated from summary_ext.csv
        ├── summary.md          # one-page prose summary
        ├── kiba_cold.csv       # cold-drug KIBA runs, 3 seeds, 2 models
        ├── kiba_cold_split.npz # drug lists of the cold split
        ├── figures/            # the three extension figures
        └── preds/              # test predictions for all 80 extension runs (.npz)
        
```

The folders `data/` and `checkpoints/` are not uploaded (see `.gitignore`).

## How to reproduce

1. Open `notebooks/main.ipynb` in Google Colab. A GPU runtime (T4) is used for ESOL and BBBP. The KIBA runs reported here were done on CPU.
2. Run the first cell (session restart cell) at the start of every session. It mounts Google Drive, adds `src/` to the path, installs the packages and defines `PROJECT`, `DEVICE` and `set_seed`.
3. Put the datasets in `data/raw/`:
   - ESOL: `delaney-processed.csv` from the DeepChem repository
   - BBBP: `BBBP.csv` from DeepChem datasets
   - KIBA: `ligands_can.txt`, `proteins.txt`, `Y` and the fold files from the DeepDTA repository (`data/kiba/`)
4. Run the notebook cells in order: preprocessing, models, ESOL and BBBP runs, KIBA runs, ranking.
5. Seeds 0, 1 and 2 are used for the property runs. Every run appends one row to `results/runs.csv`, and finished runs are skipped after a Colab reset.

Extension:

6. The ten-seed GCN and GAT runs call `train.run_property` with the tuned dropout and learning rate from `results/tuning.csv`, seeds 0 to 9, and write to `results/extension/runs_10seed.csv`, with checkpoints and predictions in extension-only folders.
7. Fingerprint baselines: `python src/baselines.py --root . --out results/extension_rerun`. This reproduces `baselines.csv` exactly (maximum absolute difference 0.0 in a rerun).
8. Statistics and figures, which need only the committed files: `python src/run_stats.py`, then `python src/make_figures.py` and `python src/make_readme_table.py`. Tests: `python -m pytest tests -q`.
9. Run `notebooks/extension.ipynb` top to bottom. It clones the `extension` branch for the scripts and skips runs that are already saved.

Environment used: Python 3.13, PyTorch 2.14.1, PyTorch Geometric 2.8.1, RDKit 2026.09.3, scikit-learn 1.6.1, XGBoost 3.4.1, plus lifelines, pandas, NumPy and Matplotlib.

## Limitations

- The course results use only three seeds and small scaffold-split test sets (112 ESOL and 197 BBBP molecules). The extension adds ten seeds with intervals, but the test sets stay small, so differences of a few hundredths in RMSE or ROC-AUC are hard to separate from test-set sampling noise.
- The extension intervals reflect model randomness on one fixed scaffold split. They do not reflect a different choice of split.
- The test-set bootstrap uses the predictions of seed 0 only.
- GPU runs are not exactly repeatable: a rerun of seed 0 differed from the course result by up to 0.051 RMSE on ESOL.
- The fingerprint baselines use small hyperparameter grids chosen on validation only; larger grids might change the baseline numbers.
- KIBA used a 10,000-pair training subset, one seed and a warm-start split, where the same drugs and proteins appear in training and test.
- KIBA used a 10,000-pair training subset and a warm-start split in the course version. The extension adds a cold-drug split with three seeds, still on the 10,000-pair subset, and still cold-drug only (proteins are shared).
- Edge features are not used by the current GCN and GAT layers.
- The ranking has 12 molecules, one target, no ground truth and illustrative weights. Most kinase inhibitors are outside the ESOL training domain.
- The explanation for GAT's sensitivity to dropout is a hypothesis.

## Next steps

Full KIBA training on all 78,836 pairs, a cold-protein split, an edge-aware GNN variant, attention visualisation with an atom-masking check, and a ranking validated against known bioactivity data.

## References

- Velickovic et al., Graph Attention Networks, https://arxiv.org/abs/1710.10903
- Kipf and Welling, Semi-Supervised Classification with Graph Convolutional Networks, https://arxiv.org/abs/1609.02907
- Nguyen et al., GraphDTA, Bioinformatics 2021, https://academic.oup.com/bioinformatics/article/37/8/1140/5942970
- Ozturk et al., DeepDTA, https://arxiv.org/abs/1801.10193
- Wu et al., MoleculeNet, https://arxiv.org/abs/1703.00564
- PyTorch Geometric, https://pytorch-geometric.readthedocs.io/
- RDKit, https://www.rdkit.org/docs/

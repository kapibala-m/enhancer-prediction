# Reproduce the experiments

Run the commands from the repository root after [preparing the inputs](data.md) and [extracting the feature tables](feature-extraction.md). This layout uses `data/prepared/` for the insert and label tables and `outputs/features/` for the derived features. Use fresh output names on a filesystem that supports hard links.

## Feature matrices

```sh
python -m enhancer_prediction.assemble --inserts data/prepared/mpra_sequence_master.tsv.gz --features-dir outputs/features --output outputs/mpra_x_full.tsv.gz
python -m enhancer_prediction.assemble --inserts data/prepared/mpra_sequence_master.tsv.gz --features-dir outputs/features --without-motif --output outputs/mpra_x_nonmotif.tsv.gz
```

The full matrix has 1,104 columns. The 85-column matrix omits the 1,019 direct motif scores and keeps the RNA context correlation derived from those scores. This feature's calibration uses shuffled sequences pooled across the assay library, including chr4, before the chromosome split. Both matrices use `enhancer_id` as the row key and preserve missing values from the source tables.

## Four-fold tabular regression

Ridge and histogram gradient boosting (HGB) predict the measured RNA/DNA ratio. Each fold fits median imputation, missingness indicators and standard scaling on its training chromosomes. The standardized values are clipped at ±10. The baseline arms are the training mean, 21 sequence summaries and the full feature matrix.

```sh
python -m enhancer_prediction.models.regression --matrix outputs/mpra_x_full.tsv.gz --labels data/prepared/primary_y.tsv.gz --model ridge --output-dir outputs/models/ridge_baseline
python -m enhancer_prediction.models.regression --matrix outputs/mpra_x_full.tsv.gz --labels data/prepared/primary_y.tsv.gz --model hgb --output-dir outputs/models/hgb_baseline
```

| Model | Sequence MSE | Full MSE | Relative decrease |
| --- | ---: | ---: | ---: |
| Ridge | 0.105758 | 0.102576 | 3.01% |
| HGB | 0.101914 | 0.096790 | 5.03% |

These are pooled out-of-fold MSE values over 41,314 development inserts. The relative decrease is `1 - full_MSE / sequence_MSE`. Each run saves fold and pooled scores in `metrics.tsv` and per-insert predictions in `oof_predictions.tsv.gz`. Use scikit-learn 1.9.1 for the regression reference runs.

## Feature-group comparisons

```sh
python -m enhancer_prediction.models.regression --matrix outputs/mpra_x_full.tsv.gz --labels data/prepared/primary_y.tsv.gz --model ridge --ablation --fold-jobs 4 --output-dir outputs/models/ridge_ablation
python -m enhancer_prediction.models.regression --matrix outputs/mpra_x_full.tsv.gz --labels data/prepared/primary_y.tsv.gz --model hgb --ablation --fold-jobs 4 --output-dir outputs/models/hgb_ablation
```

The removal comparisons drop one of the 14 groups from the full matrix. The addition comparisons add one of the 13 non-sequence groups to the sequence summaries. Each comparison refits the model. `ablation_summary.tsv` stores the change in pooled MSE and the number of folds in which the group lowers MSE. In HGB, removing motif affinity from the full matrix increased MSE by 0.003222. Adding it to the sequence summaries decreased MSE by 0.004215.

## Binary activity classification

Logistic regression and HGB train directly on the `is_active` label. This analysis uses the same four development folds, with 21,421 active inserts among 41,314. The positive fraction, 0.5185, is the average precision (AP) of a constant ranking score.

```sh
python -m enhancer_prediction.models.classification --matrix outputs/mpra_x_full.tsv.gz --labels data/prepared/primary_y.tsv.gz --model logistic --fold-jobs 4 --output-dir outputs/models/logistic_classification
python -m enhancer_prediction.models.classification --matrix outputs/mpra_x_full.tsv.gz --labels data/prepared/primary_y.tsv.gz --model hgb --fold-jobs 4 --output-dir outputs/models/hgb_classification
```

| Input | Logistic AUROC | Logistic AP | HGB AUROC | HGB AP |
| --- | ---: | ---: | ---: | ---: |
| Sequence, 21 columns | 0.7311 | 0.7127 | 0.7353 | 0.7198 |
| Non-motif, 85 columns | 0.7351 | 0.7167 | 0.7394 | 0.7241 |
| Full, 1,104 columns | 0.7320 | 0.7145 | 0.7552 | 0.7415 |

The table gives pooled out-of-fold scores from scikit-learn 1.9.1, as pinned in `requirements.txt`. Each command writes fold and pooled scores to `metrics.tsv` and the probabilities of `is_active=1` to `oof_predictions.tsv.gz`.

## Fixed chr3 validation

Both models in this comparison fit on chromosomes outside chr3 and chr4. The HGB benchmark uses all 1,104 features, 400 boosting iterations and native handling of missing values. The CNN-GRU uses a 1D convolution, a two-layer bidirectional GRU, and a head with mean and max pooling. It uses chr3 to select the epoch by validation MSE.

Install a PyTorch build for the intended device. The original checkpoint used PyTorch 2.13.0 with CUDA 12.6. The code uses an unfused GRU for Windows training with cuDNN 9.10.2 to avoid a process-exit error. [PyTorch CUDA 12.6 builds](https://download.pytorch.org/whl/cu126/torch/)

```sh
python -m enhancer_prediction.models.chr3_hgb --matrix outputs/mpra_x_full.tsv.gz --labels data/prepared/primary_y.tsv.gz --output-dir outputs/models/chr3_hgb
python -m enhancer_prediction.models.cnn_gru train --inserts data/prepared/mpra_sequence_master.tsv.gz --labels data/prepared/primary_y.tsv.gz --device cuda --output-dir outputs/models/cnn_gru
python -m enhancer_prediction.models.cnn_gru evaluate --inserts data/prepared/mpra_sequence_master.tsv.gz --labels data/prepared/primary_y.tsv.gz --checkpoint outputs/models/cnn_gru/sequence_best.pt --output-dir outputs/models/cnn_gru_eval
```

| Model | chr3 MSE | chr3 Pearson r |
| --- | ---: | ---: |
| Full-feature HGB | 0.099651 | 0.534652 |
| CNN-GRU, original checkpoint at epoch 33 | 0.051818 | 0.794257 |

CNN-GRU training uses AdamW, a batch size of 256, and up to 50 epochs. It stops after eight epochs without a validation improvement and saves `sequence_best.pt` and `training_history.tsv`. Both chr3 benchmarks write `metrics.tsv` and `predictions.tsv.gz`. The CNN-GRU export includes separate training and validation rows.

The original sequence checkpoint was re-evaluated on 41,314 training and 3,100 chr3 validation inserts. On chr3, the re-evaluation gave Spearman rho 0.791743. A separate RTX 4060 retrain selected epoch 36 and yielded chr3 MSE 0.048934 and Pearson r 0.806650.

## PRE03B active enhancer groups

Use the full feature matrix and the published activity calls to fit the groups on training chromosomes. The diagnostics compare K=2, K=3 and K=4, test the sensitivity of the K=3 motif profile, and report the adjusted chr3 activity contrast for the frozen grouping. [Group fitting and diagnostics](active_groups.md)

## NB21 brain25 correction

Train four fresh CNN-GRU components or use an existing NB21 four-fold prediction directory. The evaluation uses ridge and histogram gradient boosting to fit residual corrections, with shuffled signals and synthetic outcomes as controls. [Sequence cross-fitting and correction evaluation](brain25.md)

# Reference results

## Feature-group addition and removal

Histogram gradient boosting (HGB) reached a pooled out-of-fold mean squared error (MSE) of 0.101914 with the 21 sequence summaries and 0.096790 with all features. The run used 41,314 inserts across four chromosome folds and scikit-learn 1.9.1. The table summarizes the HGB `ablation_summary.tsv`. [Regression and ablation commands](reproduction.md#feature-group-comparisons)

Each addition fits the sequence summaries plus one group. Each removal fits the full matrix with one group dropped. The addition gain is the decrease in MSE from the sequence baseline. The removal loss is the increase in MSE after a group is dropped. Positive values favor including the group in that comparison.

| Feature group | Columns | Addition gain | Folds improved | Removal loss | Folds worsened |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sequence summaries | 21 | — | — | +0.008225 | 4/4 |
| JASPAR motif affinity | 1,019 | +0.004215 | 4/4 | +0.003222 | 4/4 |
| Conservation | 5 | +0.001060 | 4/4 | +0.000601 | 4/4 |
| Trevino ATAC | 15 | +0.000347 | 4/4 | +0.000304 | 4/4 |
| Fetal brain DNase | 4 | +0.000176 | 3/4 | +0.000228 | 3/4 |
| RepeatMasker | 6 | +0.000386 | 4/4 | +0.000101 | 3/4 |
| PLAC-seq | 7 | −0.000070 | 1/4 | +0.000021 | 3/4 |
| Molecular QTL | 4 | +0.000005 | 1/4 | 0.000000 | 0/4 |
| Chromatin accessibility QTL | 2 | +0.000015 | 2/4 | 0.000000 | 0/4 |
| Histone marks | 6 | −0.000002 | 3/4 | −0.000047 | 2/4 |
| Gene and promoter context | 4 | −0.000037 | 1/4 | −0.000087 | 1/4 |
| FANTOM5 CAGE | 5 | −0.000094 | 0/4 | −0.000137 | 2/4 |
| RNA context | 1 | −0.000026 | 1/4 | −0.000149 | 1/4 |
| Cofactor and chromatin architecture | 5 | +0.000156 | 4/4 | −0.000161 | 2/4 |

Removing the direct motif scores leaves the RNA context correlation, which is derived from motif affinity.

## Active enhancer clustering (PRE03B)

K=2, K=3 and K=4 passed the stability and minimum group-size screen in `k_selection.tsv`. The fit used 21,421 active training inserts and froze the transformation and group centers before assigning 1,695 active chr3 inserts. [Clustering and diagnostics](active_groups.md)

| K | Smallest training group | Silhouette | Median adjusted Rand index | Worst group mean Jaccard |
| ---: | ---: | ---: | ---: | ---: |
| **2** | 34.19% | 0.2098 | 0.9933 | 0.9949 |
| 3 | 21.17% | 0.1894 | 0.9921 | 0.9888 |
| 4 | 12.90% | 0.1447 | 0.9742 | 0.9658 |

K=2 was selected. For the exploratory K=3 motif group C3, the best-match Jaccard overlap was 0.831 after consolidating motifs at Spearman ρ ≥ 0.90 and 0.184 at ρ ≥ 0.80. The adjusted chr3 activity difference for the K=2 groups, C2 minus C1, was −0.02845 RNA/DNA ratio units (95% CI −0.06502 to 0.00812).

## Brain signals after sequence prediction (NB21)

The four-model sequence ensemble had a chr3 MSE of 0.052226. The fixed-M0 analysis keeps that prediction fixed and tests a centered correction using all 25 brain signals. The table uses the Ridge/All25 rows from `paired_block_bootstrap.tsv` and `fixed_M0_paired_contrasts.tsv`. [Cross-fitting and control experiments](brain25.md)

| Comparison | MSE reduction | Relative reduction | 95% interval for the MSE reduction |
| --- | ---: | ---: | ---: |
| Real signals vs calibration alone | 0.00022301 | 0.4211% | −0.00006922 to 0.00048690 |
| Centered signals vs fixed sequence prediction (M0) | 0.00003652 | 0.0699% | −0.00003960 to 0.00010615 |

The paired bootstrap held the fitted models fixed and resampled 191 one-megabase blocks across 3,100 chr3 inserts. Three of the four fixed-M0 Ridge/All25 components selected zero correction.

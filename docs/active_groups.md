# PRE03B active enhancer groups

PRE03B groups inserts that the original MPRA calls active. The binary classification experiment predicts that call for all candidates. PRE03B uses the active call to select the cohort, then fits K-means using motif, accessibility and histone/cofactor features. The continuous RNA/DNA ratio enters only the final chr3 association analysis.

## Fit the groups

Assemble the full NB19 matrix and prepare the primary label table. Run from the repository root and pick fresh output directories.

```sh
python -m enhancer_prediction.analyses.active_groups fit \
  --matrix outputs/mpra_x_full.tsv.gz \
  --labels data/prepared/primary_y.tsv.gz \
  --output-dir outputs/analyses/pre03b_fit
```

The three views contain 1,019 motif scores, 19 accessibility features, and 11 histone/cofactor features. Each view uses log1p, training standardization and clipping at ±5, then up to eight principal components. The final embedding gives each view equal total training variance.

For K=2 through K=6, the fit evaluates silhouette and stability over 20 refits on 80% samples of 1-Mb training blocks. The screen requires a smallest group of at least 5%, median adjusted Rand index (ARI) of at least 0.75, and worst group mean Jaccard overlap of at least 0.60. Among passing candidates within 0.02 of the best silhouette, it selects the smallest K. If every candidate fails, it saves an exploratory fit ranked by median ARI and silhouette and records the failed screen.

The fit assigns the 1,695 active chr3 inserts using the frozen training transformation and cluster centers. It writes `k_selection.tsv`, `group_membership.tsv.gz`, the group profiles, and the fitted models. Use scikit-learn 1.9.1 for the reference run.

| K | Smallest training group | Silhouette | Median ARI | Worst mean Jaccard |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 34.19% | 0.2098 | 0.9933 | 0.9949 |
| 3 | 21.17% | 0.1894 | 0.9921 | 0.9888 |
| 4 | 12.90% | 0.1447 | 0.9742 | 0.9658 |

K=2 was selected in the reference run. Training C1 and C2 contained 14,098 and 7,323 inserts. The frozen assignment on chr3 gave 1,091 and 604.

## Run the diagnostics

Use the fit directory from your own run and the same matrix and labels.

```sh
python -m enhancer_prediction.analyses.active_groups diagnose \
  --fit-dir outputs/analyses/pre03b_fit \
  --matrix outputs/mpra_x_full.tsv.gz \
  --labels data/prepared/primary_y.tsv.gz \
  --output-dir outputs/analyses/pre03b_diagnostics
```

The training diagnostics give membership overlap for K=2, K=3 and K=4, the share of between-group separation from each view, and feature profiles before and after subtracting each group's mean within a view. The Gaussian reference compares silhouette at the selected K to that from a matched-covariance continuous distribution.

### The K=3 motif group

K=3 C3 contained 4,535 training inserts. The diagnostics describe its six-motif homeodomain-like composite and measure how well the 21 sequence summaries predict that score. Four chromosome-held-out fits gave pooled out-of-fold R² of 0.1064. The K=3 C3 group had a best-match Jaccard overlap of 0.831 after grouping correlated motifs at Spearman ρ ≥ 0.90 and 0.184 at ρ ≥ 0.80. These are representation sensitivity checks for the motif-defined group.

### Chr3 reporter activity

For the frozen grouping, the association analysis adjusts for GC fraction, CpG observed/expected ratio and 19 log-transformed accessibility features. It uses a training-fitted spline basis and 1-Mb block-robust intervals on active chr3 inserts. The C2 minus C1 estimate was −0.02845 RNA/DNA ratio units (95% CI −0.06502 to 0.00812). Candidate-source adjustment was unavailable. Group profiles and reporter associations are exploratory. Chr4 is reserved throughout.

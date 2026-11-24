# NB21 brain25 correction

NB21 measures whether 15 ATAC, four DNase and six histone features improve predictions from a sequence-only CNN-GRU. It uses 41,314 inserts across the training chromosomes and evaluates the resulting ensemble on 3,100 chr3 inserts. Chr3 is a development chromosome in this project. Chr4 remains reserved.

## Cross-fit the sequence model

Install PyTorch for the device you will use. CUDA is the default for the full training run. The reference used PyTorch 2.13.0 with CUDA 12.6.

```sh
python -m enhancer_prediction.analyses.brain25 crossfit \
  --inserts data/prepared/mpra_sequence_master.tsv.gz \
  --labels data/prepared/primary_y.tsv.gz \
  --device cuda --output-dir outputs/analyses/nb21_sequence
```

For each outer fold, the script reserves its chromosomes for residual calibration in partition B. It trains a fresh CNN-GRU on the A-fit chromosomes and selects the best checkpoint by A-stop MSE, including epoch zero. The four components each predict B and chr3. The script checks exact and reverse-complement duplicates across partitions and writes the assignments to `outer_fold_manifest.tsv.gz` and `fold_roles.tsv.gz`. Each completed fold has a checkpoint, training history, both prediction tables and a completion receipt.

## Assemble the brain25 matrix

The evaluation accepts any assembled matrix with `enhancer_id` and all 25 panel columns for the candidate library. To run NB21 on its own, extract [ATAC](feature-extraction.md#trevino-atac-features), [DNase](feature-extraction.md#fetal-brain-dnase-features), and [histone](feature-extraction.md#developing-brain-histone-features) into `outputs/features/`. The command below uses the project's feature manifest to assemble those three tables.

```sh
mkdir -p outputs
python - <<'PY'
from pathlib import Path

from enhancer_prediction.analyses.brain25.protocol import PANEL_FAMILIES
from enhancer_prediction.assemble import DEFAULT_MANIFEST, read_manifest

manifest = read_manifest(DEFAULT_MANIFEST)
panel = manifest.loc[manifest["family"].isin(PANEL_FAMILIES.values())]
with Path("outputs/brain25_manifest.tsv").open("x", encoding="utf-8", newline="") as stream:
    panel.assign(default_candidate=True).to_csv(stream, sep="\t", index=False)
PY
python -m enhancer_prediction.assemble \
  --inserts data/prepared/mpra_sequence_master.tsv.gz --features-dir outputs/features \
  --manifest outputs/brain25_manifest.tsv --output outputs/mpra_x_brain25.tsv.gz
```

## Evaluate the predictions

Run the correction stage with the brain25 matrix and a completed four-fold sequence directory. The full NB19 matrix and the original NB21 prediction archive also work. This command runs without PyTorch.

```sh
python -m enhancer_prediction.analyses.brain25 evaluate \
  --sequence-dir outputs/analyses/nb21_sequence \
  --matrix outputs/mpra_x_brain25.tsv.gz \
  --labels data/prepared/primary_y.tsv.gz \
  --output-dir outputs/analyses/nb21_evaluation
```

Each fold fits residual corrections in B, selects parameters by three-fold chromosome-held-out validation in B, and includes the zero-correction candidate. M0 is the raw sequence prediction. M1 adds calibration using the sequence score. M2 adds calibration and real signals. M3 substitutes a whole-row permutation of the signals within chromosome. Ridge and histogram gradient boosting test the combined All25 panel and the individual signal families. Synthetic targets inject known signal effects to check recoverability.

The closeout holds M0 fixed and adds a signal-only correction centered on its fitting rows. The four predictions are averaged before a paired bootstrap of 1-Mb chr3 blocks. A positive delta indicates a reduction in MSE. The 2,000 draws describe uncertainty conditional on the fitted models.

## Reference results

In the archived four-fold run, the Ridge All25 ensemble had an MSE of 0.052226 for raw sequence predictions (M0). Calibration alone (M1) increased it to 0.052965. Real brain25 signals (M2) brought it to 0.052742. The three shuffle controls (M3) ranged from 0.052889 to 0.052917. All three paired intervals for the real-versus-shuffled contrast included zero.

| Ridge All25 comparison | MSE reduction | Relative reduction | 95% block-bootstrap interval for the MSE reduction |
| --- | ---: | ---: | ---: |
| Real signals vs calibration only | 0.00022301 | 0.4211% | −0.00006922 to 0.00048690 |
| Centered signals vs fixed M0 | 0.00003652 | 0.0699% | −0.00003960 to 0.00010615 |

The two intervals include zero. In the fixed-M0 analysis, one of four Ridge All25 components used a fitted signal correction. The other three selected the zero correction, as did all shuffled Ridge All25 components. The interval uses 191 genomic blocks over the 3,100 chr3 inserts.

In the synthetic controls, both Ridge and HGB beat calibration alone and all three shuffled controls in every fold at injection strengths 0.05 and 0.15. At zero injection, no fold met the recorded detection criterion. These controls test recovery of a signal injected by the experiment.

| Output | Contents |
| --- | --- |
| `ensemble_metrics.tsv`, `ensemble_chr3_predictions.tsv.gz` | Chr3 ensemble scores and insert-level M0–M3 predictions. |
| `all_metrics.tsv`, `correction_cv_manifest.tsv.gz` | Per-component chr3 scores and chromosome assignments for the correction CV within B. |
| `shuffle_mappings.tsv.gz` | Donor and receiver insert IDs for each within-chromosome shuffle. |
| `paired_block_bootstrap.tsv` | Paired intervals for calibration, real-signal, and shuffled-signal comparisons. |
| `synthetic_control_summary.tsv` | Recovery of injected signals by family, fold, and injection strength. |
| `fixed_M0_chr3_predictions.tsv.gz` | Observed ratios, the shared M0 prediction, and the centered real or shuffled prediction for each chr3 insert. A shuffle seed of `-1` denotes real signals. |
| `fixed_M0_fold_selection.tsv`, `fixed_M0_paired_contrasts.tsv` | B-only parameter selection, the zero-correction decision, and the paired chr3 closeout contrasts. |

Use the pinned requirements to replay the reference evaluation.

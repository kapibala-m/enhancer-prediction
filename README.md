# Predicting enhancer reporter activity in the developing human cortex

I engineered 1,104 features across 14 groups and built the extraction pipeline for 46,370 inserts from the primary cortical lentiMPRA library. This repository uses those features to test which sequence properties and genomic annotations improve prediction of the measured RNA/DNA reporter ratio. [Deng et al., Science (2024)](https://doi.org/10.1126/science.adh0559)

## Results

| Experiment | Evaluation | Result |
| --- | --- | --- |
| Histogram gradient boosting (HGB) regression with 21 sequence summaries and with all 1,104 features | Four chromosome folds, 41,314 inserts | Pooled MSE decreased from 0.101914 to 0.096790, a relative reduction of 5.03%. |
| Binary HGB on the published activity calls | The same four chromosome folds | The full matrix gave AUROC 0.7552 and average precision 0.7415. |
| Sequence CNN-GRU and full-feature HGB | Fixed chr3 validation, 3,100 inserts | Pearson r was 0.7943 for CNN-GRU and 0.5347 for HGB. |
| K-means among active enhancers | 21,421 active training inserts and 1,695 active chr3 inserts | Stability and silhouette criteria selected K=2. The diagnostics compare membership and feature profiles for K=2, K=3 and K=4 and test the sensitivity of the K=3 motif signal. |
| Brain signals added to a fixed sequence baseline | Four cross-fitted sequence models, 3,100 chr3 inserts | The ridge correction with all 25 brain signals reduced MSE by 0.07%. The paired 95% block-bootstrap interval included zero. |

The 1,104 columns include 1,019 JASPAR motif scores. The 85-column matrix keeps the RNA context correlation derived from motif affinity. The [manifest](enhancer_prediction/feature_manifest.tsv) records the columns and source tables across 14 groups. Motif affinity and conservation improved HGB's MSE in all four folds when added individually and when retained in the full matrix.

The four-fold tabular analysis uses the chromosomes outside chr3 and chr4. The fixed sequence benchmark selects its checkpoint on chr3. The brain-signal analysis selects each checkpoint within its training pool and evaluates the ensemble on chr3. Model fitting and evaluation exclude chr4 outcomes. RNA-context calibration uses pooled sequences from the assay library, including chr4. [Run commands and metrics](docs/reproduction.md)

## Run a feature extractor

Run the commands from the repository root in a Python 3.12 environment.

```sh
python -m pip install -r requirements.txt
```

```python
from pandas import DataFrame
from enhancer_prediction.features.sequence import extract_sequence_features

example = DataFrame({"insert_name": ["example"], "sequence": ["ACGT" * 67 + "AC"]})
print(extract_sequence_features(example))
```

For the assay library, prepare the insert table and run the command below. [Data sources and preparation](docs/data.md)

```sh
python -m enhancer_prediction.features.sequence --inserts data/prepared/mpra_sequence_master.tsv.gz --output outputs/features/basic_sequence_features.tsv.gz
```

## Code

- [Data preparation](enhancer_prediction/prepare_inputs.py) reads the cortical labels and extracts the corresponding hg38 sequences.
- [Feature extraction](enhancer_prediction/features/) contains one module per feature group. [Input files and commands](docs/feature-extraction.md)
- [Matrix assembly](enhancer_prediction/assemble.py) joins feature tables by insert ID in manifest order.
- [Models](enhancer_prediction/models/) contains tabular regression, one-group-at-a-time addition and ablation, binary classification, and the fixed chr3 benchmarks.
- [Active enhancer clustering](enhancer_prediction/analyses/active_groups/) fits K-means among published active inserts and examines K=2, K=3 and K=4 (PRE03B). [Run instructions](docs/active_groups.md)
- [Brain signals after sequence prediction](enhancer_prediction/analyses/brain25/) cross-fits the sequence model and measures the added value of 25 brain signals (NB21). [Run instructions](docs/brain25.md)

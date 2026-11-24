# Data sources

## Primary cortical lentiMPRA

The analysis uses the 46,370 differentially accessible inserts that passed quality control in the primary cortical DA library. Data S1 of the paper reports activity for these inserts. The article's supplementary files include the Data S1-S3 archive. The study also has a PsychENCODE record with its own access and attribution terms. [Deng et al.](https://doi.org/10.1126/science.adh0559) · [NCBI manuscript and supplements](https://pmc.ncbi.nlm.nih.gov/articles/PMC12085231/) · [PsychENCODE study syn21392931](https://www.synapse.org/Synapse:syn21392931)

The preparation script reads the first worksheet, `Primary`, in the published `adh0559_data_s1.xlsx` workbook. It also accepts a single-sheet `Primary_y.xlsx` or the corresponding `primary_y.tsv.gz` export. The table supplies `insert_name`, hg38 coordinates (`insert_chrom`, `insert_start` and `insert_end`), and the published `rna_dna_ratio`, `is_active` and `is_silencer` fields. The script reads zero-based, half-open intervals on the reference strand. [UCSC hg38 reference files](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/)

The model and analysis commands use chromosome names `chr1` through `chr22`, `chrX` and `chrY`. Classification and active enhancer clustering accept `True`/`False` or `1`/`0` for `is_active`.

## Prepare the insert table

In Linux or WSL, install the base requirements and `py2bit`. Extract `adh0559_data_s1.xlsx` from the Data S1-S3 archive and put it next to the UCSC `hg38.2bit` file in `data/raw/`. Choose a fresh output directory.

```sh
python -m pip install -r requirements.txt
python -m pip install py2bit
python -m enhancer_prediction.prepare_inputs --primary data/raw/adh0559_data_s1.xlsx --reference data/raw/hg38.2bit --output-dir data/prepared
```

| Prepared file | Contents |
| --- | --- |
| `primary_y.tsv.gz` | Insert ID, coordinates, measured RNA/DNA ratio and original activity calls. |
| `mpra_sequence_master.tsv.gz` | Insert ID, coordinates, soft-masked sequence, uppercase sequence, length and N count. |

`prepare_inputs` preserves the order of the primary label table. The motif scorer uses the soft-masked sequence. The sequence feature extractor and the CNN-GRU use the uppercase sequence. The public reference file and all other inputs stay under `data/`. Feature tables, predictions and checkpoints are written under `outputs/`.

## Other annotations

The [feature recipes](feature-extraction.md) name each required track and its source. Some tracks use local filenames so that a command selects the same published sample each time. The recipes give the lift-over, masking and null calibration steps where the inputs are prepared from a public track or library. The [manifest](../enhancer_prediction/feature_manifest.tsv) lists the input table, ID field, source column and output name for each feature.

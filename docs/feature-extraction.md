# Extract the feature groups

Run the commands from the repository root. They read the [prepared inserts](data.md) and save one table per group under `outputs/features/`. The manifest records the ID field and the selected columns in each table.

Install `pybigtools>=0.3` for the BigWig track extractors and `pyBigWig` for direct conservation extraction. The motif and QTL recipes name their command-line tools separately. Choose fresh output paths on a filesystem that supports hard links.

## Basic sequence features

`enhancer_prediction.features.sequence` computes the 21 NB03 features selected in the [feature manifest](../enhancer_prediction/feature_manifest.tsv). It reads `insert_name` and `sequence` from an insert TSV with 270 bases per sequence. It uses 270 as the denominator for base fractions and counts overlapping pairs across the 269 adjacent positions for dinucleotide frequencies. CpG observed-to-expected is missing when the insert has no C or no G.

```text
python -m enhancer_prediction.features.sequence --inserts data/prepared/mpra_sequence_master.tsv.gz --output outputs/features/basic_sequence_features.tsv.gz
```

## JASPAR motif RMA features

NB04 runs AMA 5.5.9 with `--scoring max-odds --rma` on the original `sequence_raw` FASTA sequences and the 1,019 non-redundant JASPAR 2026 vertebrate CORE motifs. The fixed zero-order MPRA background is 0.2745 each for A and T and 0.2255 each for C and G. The output columns follow the motif library order. [MEME Suite AMA](https://meme-suite.org/meme/doc/ama.html) · [JASPAR 2026 vertebrate MEME file](https://jaspar.elixir.no/download/data/2026/CORE/JASPAR2026_CORE_vertebrates_non-redundant_pfms_meme.txt)

Run motif scoring in Linux or WSL with AMA on PATH. Set `--jobs` for parallel 25-motif batches. The batches write temporary GFF files to the system temporary directory, so use a Linux filesystem for that directory on WSL.

```text
python -m enhancer_prediction.features.motif_rma --inserts data/prepared/mpra_sequence_master.tsv.gz --motifs data/raw/rna_context_reference/JASPAR2026_CORE_vertebrates_non-redundant_pfms_meme.txt --jobs 6 --output outputs/features/motif_affinity_rma_features.tsv.gz
```

## RepeatMasker features

`enhancer_prediction.features.repeatmasker` reads hg38 insert coordinates and the headerless UCSC hg38 `rmsk` table from NB18. It clips repeat intervals to each insert, merges overlaps within each group, and divides the covered bases by 270. It computes total repeat, SINE, LINE, LTR, DNA, and Alu coverage. Alu uses `repClass=SINE` and `repFamily=Alu`. Inserts without overlaps receive zeros.

The reference run used the 155,633,856-byte `rmsk.txt.gz` snapshot with SHA-256 `db60e6aa7ac175f8f5465cd01b48b550e67e1fb0fd828608d8343481867bb276`. [UCSC hg38 RepeatMasker table](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/rmsk.txt.gz)

```text
python -m enhancer_prediction.features.repeatmasker --inserts data/prepared/mpra_sequence_master.tsv.gz --rmsk data/raw/rmsk.txt.gz --output outputs/features/mpra_rmsk_core_features.hg38.tsv.gz
```

## Conservation features

`enhancer_prediction.features.conservation` computes the five NB05 features from the UCSC hg38 100-way tracks. It uses finite base scores within each 270-bp insert and keeps missing values when a track has no finite scores there. The output contains `insert_name`, the phyloP mean, population standard deviation, 5th and 95th percentiles, and the phastCons mean. [UCSC phyloP files](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/phyloP100way/) · [UCSC phastCons files](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/phastCons100way/)

```text
python -m enhancer_prediction.features.conservation --inserts data/prepared/mpra_sequence_master.tsv.gz --tracks data/raw/hg38.phyloP100way.bw data/raw/hg38.phastCons100way.bw --output outputs/features/conservation_features_core.tsv.gz
```

If the BigWig files are on a server, run the extractor there with `--export-scores` to package only the original base scores within the assayed intervals. Set the path to the insert table and both track paths to their locations on the server.

```text
python -m enhancer_prediction.features.conservation --inserts data/prepared/mpra_sequence_master.tsv.gz --tracks data/raw/hg38.phyloP100way.bw data/raw/hg38.phastCons100way.bw --export-scores data/raw/conservation_base_scores.npz
```

Pass the exported base scores to the same extractor. This step uses NumPy and pandas.

```text
python -m enhancer_prediction.features.conservation --inserts data/prepared/mpra_sequence_master.tsv.gz --scores data/raw/conservation_base_scores.npz --output outputs/features/conservation_features_core.tsv.gz
```

## Trevino ATAC features

`enhancer_prediction.features.atac` computes the 15 Trevino fetal brain ATAC features retained from NB06. For each track, it sums the base scores within each hg38 insert, treating uncovered bases as zero. It divides by the original BigWig header's `sumData` and multiplies by 1,000,000.

The track release names each cluster `hft_c<ID>.bw`. Rename each track with its cell-type suffix as listed below. [Trevino et al. GEO GSE162170](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE162170) · [Released BigWig for cluster c0](https://atrev.s3.amazonaws.com/brainchromatin/hft_c0.bw)

```text
hft_c0_GluN6.bw    hft_c1_GluN4.bw    hft_c2_GluN7.bw
hft_c3_IN2.bw      hft_c4_IN4.bw      hft_c5_GluN9.bw
hft_c6_GluN2.bw    hft_c7_GluN3.bw    hft_c8_nIPC.bw
hft_c9_Late_RG.bw  hft_c10_oIPC.bw    hft_c11_Early_RG.bw
hft_c13_GluN5.bw   hft_c14_GluN8.bw   hft_c15_OPC_Oligo.bw
```

```text
python -m enhancer_prediction.features.atac --inserts data/prepared/mpra_sequence_master.tsv.gz --tracks-dir data/raw/trevino_atac_tracks --output outputs/features/trevino_atac_features_core.tsv.gz
```

## Fetal-brain DNase features

`enhancer_prediction.features.dnase` computes the four NB07 means from ENCODE fetal-brain DNase tracks. It averages finite base scores within each hg38 insert, counts observed zero scores, and leaves the mean missing when the track has no finite scores in the interval.

The four inputs are read-depth normalized ENCODE BigWigs.

| Input filename | ENCODE file |
| --- | --- |
| `ENCFF828DSX_112d_fetal_brain_DNase.bigWig` | [ENCFF828DSX](https://www.encodeproject.org/files/ENCFF828DSX/) |
| `ENCFF109KHT_117d_fetal_brain_DNase.bigWig` | [ENCFF109KHT](https://www.encodeproject.org/files/ENCFF109KHT/) |
| `ENCFF593ZPC_122d_fetal_brain_DNase.bigWig` | [ENCFF593ZPC](https://www.encodeproject.org/files/ENCFF593ZPC/) |
| `ENCFF062GSU_142d_fetal_brain_DNase.bigWig` | [ENCFF062GSU](https://www.encodeproject.org/files/ENCFF062GSU/) |

```text
python -m enhancer_prediction.features.dnase --inserts data/prepared/mpra_sequence_master.tsv.gz --tracks-dir data/raw/dnase_tracks --output outputs/features/encode_fetal_brain_dnase_features_core.tsv.gz
```

## Developing-brain histone features

`enhancer_prediction.features.histone` computes the six NB08 ChIP-seq signal means. It assigns zero to uncovered bases and averages across all 270 bases in each hg38 insert.

The six inputs come from GEO and ENCODE.

| Input filename | Source |
| --- | --- |
| `GSM4495230_H3K27ac_15gw_PFC_hg38.bigWig` | [GSM4495230](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4495230) |
| `GSM4495233_H3K27ac_17gw_PFC_hg38.bigWig` | [GSM4495233](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4495233) |
| `GSM4495236_H3K27ac_18gw_PFC_hg38.bigWig` | [GSM4495236](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4495236) |
| `GSM4495231_H3K4me1_15gw_PFC_hg38.bigWig` | [GSM4495231](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4495231) |
| `GSM4495235_H3K4me1_17gw_PFC_hg38.bigWig` | [GSM4495235](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4495235) |
| `ENCFF389LZZ_H3K4me3_17w_fetal_brain_GRCh38.bigWig` | [ENCFF389LZZ](https://www.encodeproject.org/files/ENCFF389LZZ/) |

```text
python -m enhancer_prediction.features.histone --inserts data/prepared/mpra_sequence_master.tsv.gz --tracks-dir data/raw/histone_tracks --output outputs/features/developing_brain_histone_features_core.tsv.gz
```

## Cofactor and chromatin architecture features

`enhancer_prediction.features.cofactor` computes the five NB09 features. It reports whether a 270-bp hg38 insert intersects a CBP/p300 or CTCF peak by at least one base, and averages finite EP300 BigWig signal across the insert.

| Input filename | Source |
| --- | --- |
| `GSM1052710_CBP_p300_20gw_hg38_peaks_merged.bed` | [GEO GSM1052710](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM1052710) after hg18-to-hg38 lift-over |
| `ENCFF379GZP_EP300_H1_neural_GRCh38.bigWig` | [ENCFF379GZP](https://www.encodeproject.org/files/ENCFF379GZP/) |
| `ENCFF116RHN_CTCF_brain_organoid_30d_IDR_peaks.bed.gz` | [ENCFF116RHN](https://www.encodeproject.org/files/ENCFF116RHN/) |
| `ENCFF799RCZ_CTCF_brain_organoid_90d_IDR_peaks.bed.gz` | [ENCFF799RCZ](https://www.encodeproject.org/files/ENCFF799RCZ/) |
| `ENCFF299IFD_CTCF_brain_organoid_180d_IDR_peaks.bed.gz` | [ENCFF299IFD](https://www.encodeproject.org/files/ENCFF299IFD/) |

NB09 prepared the CBP/p300 input with UCSC liftOver and BEDTools. Run these commands in the input directory with `GSM1052710_human_fetal_cortex_CBP_p300_hg18_peaks.txt.gz` and the UCSC chain file. [UCSC hg18-to-hg38 chain](https://hgdownload.soe.ucsc.edu/goldenPath/hg18/liftOver/hg18ToHg38.over.chain.gz)

```sh
gzip -dc GSM1052710_human_fetal_cortex_CBP_p300_hg18_peaks.txt.gz | tail -n +2 > cbp_p300.hg18.bed
liftOver cbp_p300.hg18.bed hg18ToHg38.over.chain.gz cbp_p300.hg38.bed cbp_p300.unmapped.bed
sort -k1,1 -k2,2n cbp_p300.hg38.bed | bedtools merge > GSM1052710_CBP_p300_20gw_hg38_peaks_merged.bed
```

```text
python -m enhancer_prediction.features.cofactor --inserts data/prepared/mpra_sequence_master.tsv.gz --tracks-dir data/raw/cofactor_tracks --output outputs/features/cofactor_architecture_features_core.tsv.gz
```

## FANTOM5 CAGE and enhancer features

`enhancer_prediction.features.cage` sums forward and reverse CAGE TPM signals over each hg38 insert and over its window extended by 250 bp on each side. It uses zero for an uncovered base or an absent strand. When both strands lack the chromosome, the two sample totals are missing. The enhancer overlap flag uses the outer span in the hg38 enhancer BED, matching NB10's `bedtools intersect -c`.

The four BigWigs are hg38 TPM tracks for CNhs11797 and CNhs11782. [FANTOM5 CAGE tracks](https://fantom.gsc.riken.jp/5/datahub/hg38/tpm/human.tissue.hCAGE/) · [FANTOM5 hg38 enhancer annotations](https://fantom.gsc.riken.jp/5/datafiles/reprocessed/hg38_v8/extra/enhancer/)

```text
FANTOM5_fetal_brain_pool1_CNhs11797_hg38_tpm_fwd.bw
FANTOM5_fetal_brain_pool1_CNhs11797_hg38_tpm_rev.bw
FANTOM5_fetal_parietal_CNhs11782_hg38_tpm_fwd.bw
FANTOM5_fetal_parietal_CNhs11782_hg38_tpm_rev.bw
FANTOM5_hg38_transcribed_enhancers.bed.gz
```

```text
python -m enhancer_prediction.features.cage --inserts data/prepared/mpra_sequence_master.tsv.gz --tracks-dir data/raw/cage_tracks --output outputs/features/cage_features_core.tsv.gz
```

## Gene and promoter context features

NB11 uses the Ensembl canonical transcript for each protein-coding gene. The four features measure the log1p distance to the closest canonical TSS, whether a canonical TSS falls inside the insert, and whether the insert overlaps a strand-aware 1 kb upstream promoter or a protein-coding gene body. GTF positions are converted from 1-based closed coordinates to 0-based half-open coordinates. [GENCODE v50 comprehensive primary assembly annotation](https://www.gencodegenes.org/human/release_50.html)

```text
python -m enhancer_prediction.features.gene_context --inserts data/prepared/mpra_sequence_master.tsv.gz --gtf data/raw/gene_context_reference/gencode.v50.primary_assembly.annotation.gtf.gz --output outputs/features/gene_promoter_context_features_core.tsv.gz
```

## RNA and TF context

NB13 computes one Pearson correlation per insert between its null-calibrated TF affinity profile and fetal cortical TF expression. It takes the median across cortical regions within each donor at 16 or 17 post-conception weeks, then takes the median across donors and collapses duplicate gene symbols by median. It uses single-TF motifs and the 15 Ensembl ID symbol matches recorded in NB13. For each TF it retains the strongest motif score. A smoothed, tie-aware empirical CDF of the dinucleotide-shuffled scores maps the observed affinities to normal scores before correlation. This extractor also requires SciPy. [BrainSpan gene-level RNA-seq](https://www.brainspan.org/static/download.html) · [JASPAR 2026 motif downloads](https://jaspar.elixir.no/download/)

Regenerate the shuffled-sequence AMA file in Linux with MEME Suite 5.5.9. The only input sequences are the `sequence` column of the MPRA master, in its original row order. [MEME Suite 5.5.9](https://meme-suite.org/meme/meme-software/)

```sh
mkdir -p outputs/null_ama_run
python - <<'PY'
from pathlib import Path

import pandas as pd

out = Path("outputs/null_ama_run")
inserts = pd.read_csv("data/prepared/mpra_sequence_master.tsv.gz", sep="\t", usecols=["insert_name", "sequence"])
with (out / "mpra_real_sequences.fa").open("x", encoding="ascii") as fasta:
    for name, sequence in inserts[["insert_name", "sequence"]].itertuples(index=False, name=None):
        fasta.write(f">{name}\n{sequence.upper()}\n")
with (out / "mpra_background_0order.txt").open("x", encoding="ascii") as background:
    background.write("A 2.745e-01\nC 2.255e-01\nG 2.255e-01\nT 2.745e-01\n")
PY

run=outputs/null_ama_run
fasta-shuffle-letters -dna -kmer 2 -copies 1 -seed 42 -tag _null \
  "$run/mpra_real_sequences.fa" "$run/mpra_dinuc_shuffled_sequences.fa"
ama --scoring max-odds --rma --o "$run/ama_null" \
  data/raw/rna_context_reference/JASPAR2026_CORE_vertebrates_non-redundant_pfms_meme.txt \
  "$run/mpra_dinuc_shuffled_sequences.fa" "$run/mpra_background_0order.txt"
```

Score the observed inserts with the motif recipe above before running this extractor.

```sh
python -m enhancer_prediction.features.rna_context --inserts data/prepared/mpra_sequence_master.tsv.gz --observed-rma outputs/features/motif_affinity_rma_features.tsv.gz --brainspan-zip data/raw/rna_context_reference/brainspan_rnaseq_genes.zip --jaspar-meme data/raw/rna_context_reference/JASPAR2026_CORE_vertebrates_non-redundant_pfms_meme.txt --null-affinity outputs/null_ama_run/ama_null/ama.txt --output outputs/features/rna_trans_context_features_core.tsv.gz
```

To reuse a null checkpoint, pass its directory to `--null-affinity`. The directory needs `null_tf_affinity_single_tf.npy`, `null_tf_affinity_rows.tsv` and `null_tf_affinity_columns.tsv`.

## Developing-brain molecular QTL features

NB14 uses the devBrain mixed-ancestry fine-mapping table for cis-eQTLs and the primary variants from the isoGene and sGene sheets of Table S1. The BIM file uses A2 as hg19 REF and A1 as ALT. The extractor lifts full REF spans from hg19 to hg38, orients alleles by the liftOver strand, and checks the sequence against UCSC hg38. It keeps direct REF matches and qualifying REF/ALT swaps. For eQTLs the swap must be an SNV. The four output columns include three overlap flags and the maximum posterior inclusion probability (PIP) across overlapping eQTL associations. Inserts without an eQTL overlap have zero maximum PIP.

Use the following files and install `openpyxl`, `py2bit`, and the UCSC `liftOver` command.

| Input filename | Source |
| --- | --- |
| `DataS1_mixed_ciseqtl_90hcp_perm_purity_filtered.txt.gz` | [devBrain Supplementary Data release](https://github.com/gandallab/devBrain_xQTL/releases/tag/Supplementary_Data) |
| `ST1.xlsx` | [devBrain Supplementary Tables release](https://github.com/gandallab/devBrain_xQTL/releases/tag/%23Supplementary_Tables) |
| `Variants_for_ALL_xQTLmapping_A1effect_A2other.hg19.sorted.removeRel.bim.gz` | [devBrain variant reference](https://zenodo.org/records/12729266) |
| `hg19ToHg38.over.chain.gz` | [UCSC liftOver chains](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/) |
| `hg38.2bit` | [UCSC hg38 reference](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/) |

Run the QTL extractor in Linux or WSL. Use `--lift-over` to supply an explicit executable path if needed. [UCSC executables](https://hgdownload.soe.ucsc.edu/admin/exe/)

```text
python -m enhancer_prediction.features.molecular_qtl --inserts data/prepared/mpra_sequence_master.tsv.gz --eqtl-table data/raw/molecular_qtl_reference/DataS1_mixed_ciseqtl_90hcp_perm_purity_filtered.txt.gz --primary-workbook data/raw/molecular_qtl_reference/ST1.xlsx --variant-bim data/raw/molecular_qtl_reference/Variants_for_ALL_xQTLmapping_A1effect_A2other.hg19.sorted.removeRel.bim.gz --chain data/raw/molecular_qtl_reference/hg19ToHg38.over.chain.gz --hg38-2bit data/raw/hg38.2bit --output outputs/features/devbrain_molecular_qtl_features_core.tsv.gz
```

## Vehicle hNPC caQTL features

NB15 uses the `A. Vehicle` sheet of Matoba et al. Supplementary Table 10. It converts the 1-based inclusive hg38 peak bounds in `Feature` to half-open spans. It uses the chromosome, position, and REF allele in `rs.ID` to build the variant spans. The two features flag an overlap of at least one base. [Matoba et al. Supplementary Table 10](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41593-024-01773-6/MediaObjects/41593_2024_1773_MOESM11_ESM.xlsx)

```text
python -m enhancer_prediction.features.caqtl --inserts data/prepared/mpra_sequence_master.tsv.gz --workbook data/raw/caqtl_reference/Matoba2024_SuppTable10_caQTL_caPeak.xlsx --output outputs/features/matoba2024_hnpc_caqtl_features_core.tsv.gz
```

## Jones PLAC-seq features

NB16 uses the public vRG, oRG, OPC and microglia arcplots. It combines reciprocal records into one contact. An anchor is a primary-promoter anchor when it contains a one-base protein-coding TSS from GENCODE v50. For each gene, NB16 selects MANE Select transcripts, then Ensembl canonical transcripts when MANE is absent, then the longest protein-coding transcript with transcript ID as the tie-breaker. A strict distal link requires the insert to overlap a contact anchor without a primary TSS and its partner to contain one. The seven features report broad anchor overlap, the number of cell types with anchor overlap, and the strict link flags. [Jones et al.](https://www.nature.com/articles/s41586-026-10987-6) · [GENCODE v50](https://www.gencodegenes.org/human/release_50.html)

Put the four files in `data/raw/placseq_tracks/`.

| Cell type | Public arcplot |
| --- | --- |
| vRG | [vRG_100bp.fastp.60mil.FRIP.2k.2.arcplot.gz](https://shen-ijones.s3.us-west-1.amazonaws.com/NH_Final_Brower/vRG_100bp.fastp.60mil.FRIP.2k.2.arcplot.gz) |
| oRG | [oRG_100bp.fastp.60mil.FRIP.2k.2.arcplot.gz](https://shen-ijones.s3.us-west-1.amazonaws.com/NH_Final_Brower/oRG_100bp.fastp.60mil.FRIP.2k.2.arcplot.gz) |
| OPC | [Oligo_100bp.fastp.60mil.FRIP.2k.2.arcplot.gz](https://shen-ijones.s3.us-west-1.amazonaws.com/NH_Final_Brower/Oligo_100bp.fastp.60mil.FRIP.2k.2.arcplot.gz) |
| Microglia | [Microglia_100bp.fastp.60mil.FRIP.2k.2.arcplot.gz](https://shen-ijones.s3.us-west-1.amazonaws.com/NH_Final_Brower/Microglia_100bp.fastp.60mil.FRIP.2k.2.arcplot.gz) |

```text
python -m enhancer_prediction.features.placseq --inserts data/prepared/mpra_sequence_master.tsv.gz --tracks-dir data/raw/placseq_tracks --gtf data/raw/gene_context_reference/gencode.v50.primary_assembly.annotation.gtf.gz --output outputs/features/jones2026_placseq_features_core.tsv.gz
```

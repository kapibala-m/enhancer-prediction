"""Extract NB13's matched-null TF-context concordance feature."""

import argparse
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
from scipy.stats import norm

from enhancer_prediction.io import read_tsv_columns, unique_insert_ids, validate_output_path, write_tsv


CORTICAL_STRUCTURES = {
    "A1C", "DFC", "IPC", "ITC", "M1C", "M1C-S1C", "MFC", "OFC",
    "Ocx", "PCx", "S1C", "STC", "TCx", "V1C", "VFC",
}

# The 15 HGNC Ensembl-ID matches recorded in NB13, using BrainSpan symbols.
BRAINSPAN_SYMBOLS = {
    "MSANTD1": "C4ORF44",
    "MSANTD3": "C9ORF30",
    "MSANTD4": "KIAA1826",
    "TBXT": "T",
    "USF3": "KIAA2018",
    "ZBTB14": "ZFP161",
    "ZBTB18": "ZNF238",
    "ZBTB21": "ZNF295",
    "ZFTA": "C11ORF95",
    "ZNF286B": "AC026271.6",
    "ZNF66": "ZNF66P",
    "ZNF724": "ZNF724P",
    "ZNF853": "AC073343.8",
    "ZSCAN25": "ZNF498",
    "ZSCAN31": "ZNF323",
}


def read_cortical_expression(path: Path) -> pd.Series:
    """Compute BrainSpan 16 to 17 pcw cortical median RPKM by gene symbol."""
    with ZipFile(path) as archive:
        with archive.open("columns_metadata.csv") as stream:
            samples = pd.read_csv(stream)
        with archive.open("rows_metadata.csv") as stream:
            genes = pd.read_csv(stream, usecols=["row_num", "gene_symbol"])
        cortical = samples.loc[
            samples["age"].isin(["16 pcw", "17 pcw"])
            & samples["structure_acronym"].isin(CORTICAL_STRUCTURES)
        ]
        donor_columns = {
            donor: group["column_num"].tolist()
            for donor, group in cortical.groupby("donor_id")
            if len(group) >= 5
        }
        if not donor_columns:
            raise ValueError(f"{path.name} has no eligible BrainSpan cortical donors")
        with archive.open("expression_matrix.csv") as stream:
            columns = [0, *(column for group in donor_columns.values() for column in group)]
            expression = pd.read_csv(stream, header=None, usecols=columns)

    if not np.array_equal(expression[0], genes["row_num"]):
        raise ValueError(f"{path.name} expression and gene metadata rows differ")
    donor_profiles = pd.DataFrame({
        donor: expression[columns].median(axis=1) for donor, columns in donor_columns.items()
    })
    across_donors = donor_profiles.median(axis=1)
    return across_donors.groupby(genes["gene_symbol"].str.upper()).median()


def read_single_tf_reference(path: Path, cortex_rpkm: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Map single-TF JASPAR motifs to TFs and their cortical log1p expression."""
    motif_to_tf = {}
    tf_expression = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.startswith("MOTIF "):
                continue
            _, motif_id, name = line.strip().split(maxsplit=2)
            if "::" in name or name in {"EWSR1-FLI1", "mix-a"}:
                continue
            symbol = name.upper()
            brainspan_symbol = BRAINSPAN_SYMBOLS.get(symbol, symbol)
            if brainspan_symbol in cortex_rpkm.index and pd.notna(cortex_rpkm[brainspan_symbol]):
                if motif_id in motif_to_tf:
                    raise ValueError(f"{path.name} has duplicate motif ID {motif_id}")
                motif_to_tf[motif_id] = symbol
                tf_expression[symbol] = np.log1p(cortex_rpkm[brainspan_symbol])
    if not motif_to_tf:
        raise ValueError("No JASPAR single-TF motifs match BrainSpan genes")
    return pd.Series(motif_to_tf, dtype=str), pd.Series(tf_expression).sort_index()


def read_observed_affinity(path: Path, inserts: pd.Index, motif_to_tf: pd.Series) -> pd.DataFrame:
    """Align observed insert scores and take the strongest motif score per TF."""
    columns = ["insert_name", *motif_to_tf.index]
    dtypes = {motif: "float64" for motif in motif_to_tf.index}
    dtypes["insert_name"] = "string"
    scores = read_tsv_columns(path, columns, dtypes).set_index("insert_name")
    scores.index = unique_insert_ids(scores.index, path.name, name="insert_name")
    if len(scores) != len(inserts) or not inserts.isin(scores.index).all():
        raise ValueError(f"{path.name} and insert table have different insert IDs")
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError(f"{path.name} contains missing or nonfinite motif scores")
    affinity = scores.T.groupby(motif_to_tf, sort=True).max().T
    return affinity.reindex(inserts)


def read_null_ama(
    path: Path, inserts: pd.Index, motifs: pd.Series, tf_symbols: pd.Index
) -> np.ndarray:
    """Read shuffled-sequence AMA scores and take the strongest motif score per TF."""
    affinity = np.zeros((len(inserts), len(tf_symbols)), dtype=np.float32)
    seen = np.zeros((len(inserts), len(motifs)), dtype=bool)
    motif_tf_positions = tf_symbols.get_indexer(motifs)
    retained = 0
    with pd.read_csv(
        path, sep="\t", header=None, usecols=[0, 5, 8],
        names=["sequence_id", "score", "motif_id"], chunksize=1_000_000,
    ) as chunks:
        for chunk in chunks:
            selected = chunk.loc[chunk["motif_id"].isin(motifs.index)]
            row = inserts.get_indexer(selected["sequence_id"].str.removesuffix("_null"))
            motif = motifs.index.get_indexer(selected["motif_id"])
            scores = selected["score"].to_numpy(dtype=np.float32)
            if (row < 0).any() or not np.isfinite(scores).all():
                raise ValueError(f"{path.name} contains an unknown insert or nonfinite motif score")
            seen[row, motif] = True
            retained += len(selected)
            np.maximum.at(affinity, (row, motif_tf_positions[motif]), scores)

    if retained != seen.size or not seen.all():
        raise ValueError(f"{path.name} must contain one score per insert and retained motif")
    return affinity


def read_null_checkpoint(path: Path, inserts: pd.Index, tf_symbols: pd.Index) -> np.ndarray:
    """Read NB13's compact null matrix and verify its insert and TF labels."""
    rows_file = path / "null_tf_affinity_rows.tsv"
    columns_file = path / "null_tf_affinity_columns.tsv"
    rows = read_tsv_columns(rows_file, ["insert_name"], "string")["insert_name"]
    rows = unique_insert_ids(rows, rows_file.name, name="insert_name")
    if len(rows) != len(inserts) or not inserts.isin(rows).all():
        raise ValueError(f"{rows_file.name} and insert table have different insert IDs")
    columns = read_tsv_columns(columns_file, ["tf_symbol"], "string")["tf_symbol"]
    if columns.isna().any() or not columns.is_unique or set(columns) != set(tf_symbols):
        raise ValueError(f"{columns_file.name} and BrainSpan/JASPAR have different TF symbols")
    scores = np.load(path / "null_tf_affinity_single_tf.npy", mmap_mode="r", allow_pickle=False)
    if scores.shape != (len(rows), len(columns)) or not np.isfinite(scores).all():
        raise ValueError("Null checkpoint has the wrong shape or nonfinite scores")
    # Calibration pools the null rows. Only the TF column order affects the result.
    if list(columns) == list(tf_symbols):
        return scores
    return scores[:, pd.Index(columns).get_indexer(tf_symbols)]


def matched_null_concordance(
    observed: pd.DataFrame, null: np.ndarray, tf_expression: pd.Series
) -> np.ndarray:
    """Correlate each insert's null-calibrated TF profile with cortical expression."""
    real = observed.to_numpy(dtype=np.float32)
    calibrated = np.empty(real.shape, dtype=np.float32)
    for j in range(real.shape[1]):
        distribution = np.sort(null[:, j].astype(np.float32, copy=False))
        left = np.searchsorted(distribution, real[:, j], side="left")
        right = np.searchsorted(distribution, real[:, j], side="right")
        # Average ranks of ties, with finite-sample smoothing to keep the CDF in (0, 1).
        percentile = (left + 0.5 * (right - left) + 0.5) / (len(distribution) + 1)
        calibrated[:, j] = norm.ppf(percentile.astype(np.float32))

    expression = tf_expression.reindex(observed.columns).to_numpy(dtype=np.float64)
    expression = expression - expression.mean()
    expression_ss = (expression ** 2).sum()
    concordance = np.empty(len(real))
    # Use row blocks to keep the float64 Pearson intermediates small.
    for start in range(0, len(real), 4096):
        profiles = calibrated[start:start + 4096].astype(np.float64)
        profiles -= profiles.mean(axis=1, keepdims=True)
        numerator = (profiles * expression).sum(axis=1)
        denominator = np.sqrt((profiles ** 2).sum(axis=1) * expression_ss)
        block = concordance[start:start + len(profiles)]
        block.fill(np.nan)
        np.divide(numerator, denominator, out=block, where=denominator > 0)
    return concordance


def extract_rna_context_features(
    inserts: pd.Index, observed_rma: Path, brainspan_zip: Path, jaspar_meme: Path, null_affinity: Path
) -> pd.DataFrame:
    """Return the retained NB13 feature, indexed by the supplied insert IDs."""
    cortex_rpkm = read_cortical_expression(brainspan_zip)
    motifs, expression = read_single_tf_reference(jaspar_meme, cortex_rpkm)
    observed = read_observed_affinity(observed_rma, inserts, motifs)
    if null_affinity.is_dir():
        null = read_null_checkpoint(null_affinity, inserts, observed.columns)
    else:
        null = read_null_ama(null_affinity, inserts, motifs, observed.columns)
    concordance = matched_null_concordance(observed, null, expression)
    return pd.DataFrame({"tf_context_concordance": concordance}, index=inserts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="TSV with insert IDs")
    parser.add_argument("--observed-rma", required=True, type=Path, help="NB04 motif-affinity table")
    parser.add_argument("--brainspan-zip", required=True, type=Path, help="BrainSpan gene RNA-seq archive")
    parser.add_argument("--jaspar-meme", required=True, type=Path, help="JASPAR 2026 vertebrate MEME file")
    parser.add_argument("--null-affinity", required=True, type=Path, help="Shuffled-sequence AMA file or NB13 checkpoint directory")
    parser.add_argument("--output", required=True, type=Path, help="New feature table ending in .tsv or .tsv.gz")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        table = read_tsv_columns(args.inserts, ["insert_name"], "string", keep_default_na=False)
        inserts = unique_insert_ids(table["insert_name"], args.inserts.name, name="insert_name")
        features = extract_rna_context_features(
            inserts, args.observed_rma, args.brainspan_zip, args.jaspar_meme, args.null_affinity
        )
        write_tsv(features, args.output)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.error(str(error))
    print(f"Wrote {len(features):,} inserts and one feature to {args.output}")


if __name__ == "__main__":
    main()

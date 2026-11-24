from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from enhancer_prediction.assemble import assemble_features, read_insert_order, read_manifest
from enhancer_prediction.io import ACTIVE_LABEL, write_tsv
from enhancer_prediction.models._tabular import load_training_data


class WorkflowTest(TestCase):
    def test_assembly_and_tabular_inputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            inserts_path = root / "inserts.tsv"
            manifest_path = root / "manifest.tsv"
            labels_path = root / "labels.tsv"
            matrix_path = root / "matrix.tsv.gz"

            inserts_path.write_text("insert_name\na\nb\nc\nd\n", encoding="utf-8")
            (root / "sequence.tsv").write_text(
                "insert_name\tGC_content\nd\t0.5\nc\t0.4\nb\t0.3\na\t0.2\n", encoding="utf-8",
            )
            (root / "conservation.tsv").write_text(
                "id\tmean\nb\t8\nd\t6\na\t5\nc\t7\n", encoding="utf-8",
            )
            manifest_path.write_text(
                "family\tsource_file\tsource_id_column\tsource_column\toutput_column\tdefault_candidate\n"
                "sequence\tsequence.tsv\tinsert_name\tGC_content\tGC_content\tTrue\n"
                "conservation\tconservation.tsv\tid\tmean\tconservation_mean\tTrue\n",
                encoding="utf-8",
            )
            labels_path.write_text(
                "insert_name\tinsert_chrom\tis_active\nc\t chr3 \treserved\nb\tchr2\t0\n"
                "d\t chr4 \treserved\na\tchr1\tTrue\n",
                encoding="utf-8",
            )

            order = read_insert_order(inserts_path)
            manifest = read_manifest(manifest_path)
            matrix = assemble_features(order, root, manifest)
            expected = [[0.2, 5], [0.3, 8], [0.4, 7], [0.5, 6]]
            self.assertEqual(matrix.index.tolist(), ["a", "b", "c", "d"])
            self.assertEqual(matrix.columns.tolist(), ["GC_content", "conservation_mean"])
            self.assertEqual(matrix.to_numpy().tolist(), expected)

            with self.assertRaisesRegex(ValueError, "duplicate insert IDs"):
                assemble_features(order.append(order[:1]), root, manifest)

            write_tsv(matrix, matrix_path)
            original = matrix_path.read_bytes()
            with self.assertRaises(FileExistsError):
                write_tsv(matrix.iloc[:1], matrix_path)
            self.assertEqual(matrix_path.read_bytes(), original)

            metadata, features, _ = load_training_data(
                matrix_path, labels_path, manifest_path, target=ACTIVE_LABEL,
            )
            self.assertEqual(metadata.index.tolist(), ["a", "b"])
            self.assertEqual(metadata[ACTIVE_LABEL].tolist(), [True, False])
            self.assertEqual(features.tolist(), expected[:2])

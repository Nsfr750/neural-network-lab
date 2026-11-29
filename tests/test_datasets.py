import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import auth  # noqa: E402
import datasets  # noqa: E402
import db  # noqa: E402
import training  # noqa: E402

CSV_BINARY = (
    "f1,f2,label\n"
    + "\n".join(f"{i}.{i},{i*2}.{i},{'yes' if i % 2 else 'no'}" for i in range(1, 41))
    + "\n"
)
CSV_REGRESSION = (
    "a,b,target\n"
    + "\n".join(f"{i},{i * 2},{i * 0.5}" for i in range(1, 41))
    + "\n"
)


def _model(**overrides):
    model = {
        "id": 1,
        "name": "CSV",
        "description": "",
        "task_type": "Classificazione",
        "input_size": 2,
        "output_size": 1,
        "framework": "PyTorch",
        "optimizer": "Adam",
        "learning_rate": 0.01,
        "epochs": 5,
        "layers": [
            {"name": "Input", "units": 2, "activation": "Linear", "dropout": 0.0},
            {"name": "Output", "units": 1, "activation": "Sigmoid", "dropout": 0.0},
        ],
        "dataset_id": 1,
        "dataset_path": "dataset_1.csv",
        "feature_columns": ["f1", "f2"],
        "target_column": "label",
    }
    model.update(overrides)
    return model


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "data" / "lab.db"
        db.init_db(self.path)
        self.user_id = auth.create_user(self.path, "csv-user", "segreta123")
        # I file finiscono in una cartella temporanea, non nel repo.
        self._datasets_dir = datasets.DATASETS_DIR
        self._checkpoints_dir = datasets.CHECKPOINTS_DIR
        datasets.DATASETS_DIR = Path(self._tmp.name) / "datasets"
        datasets.CHECKPOINTS_DIR = Path(self._tmp.name) / "checkpoints"
        self.addCleanup(self._restore_dirs)

    def _restore_dirs(self):
        datasets.DATASETS_DIR = self._datasets_dir
        datasets.CHECKPOINTS_DIR = self._checkpoints_dir

    def _upload(self, content: str = CSV_BINARY, name: str = "test.csv") -> int:
        return datasets.save_uploaded_csv(
            self.path, name, content.encode("utf-8"), self.user_id
        )

    def test_upload_saves_row_and_file(self):
        dataset_id = self._upload()
        row = db.get_dataset(self.path, dataset_id)
        self.assertEqual(row["name"], "test")
        self.assertEqual((row["rows_count"], row["cols_count"]), (40, 3))
        self.assertTrue(datasets.resolve_path(row["filename"]).exists())
        self.assertEqual(row["user_id"], self.user_id)

    def test_upload_rejects_unreadable_or_small_csv(self):
        with self.assertRaises(ValueError):
            datasets.save_uploaded_csv(self.path, "x.csv", b"not,csv\n\x00\xff", self.user_id)
        with self.assertRaises(ValueError):
            datasets.save_uploaded_csv(self.path, "x.csv", b"only_one_col\n1\n2\n3\n4\n5\n6\n", self.user_id)
        with self.assertRaises(ValueError):
            datasets.save_uploaded_csv(
                self.path, "x.csv", b"a,b\n1,2\n3,4\n", self.user_id
            )

    def test_read_columns_detects_numeric(self):
        self._upload()
        names, numeric = datasets.read_columns("dataset_1.csv")
        self.assertEqual(names, ["f1", "f2", "label"])
        self.assertEqual(numeric, ["f1", "f2"])

    def test_count_classes(self):
        self._upload()
        self.assertEqual(datasets.count_classes("dataset_1.csv", "label"), 2)

    def test_delete_removes_file_and_unlinks_models(self):
        dataset_id = self._upload()
        filename = db.get_dataset(self.path, dataset_id)["filename"]
        model_id = db.save_model(self.path, _model(id=None))
        self.assertEqual(
            db.get_model(self.path, model_id)["dataset_id"], dataset_id
        )
        datasets.delete_dataset(self.path, dataset_id)
        self.assertIsNone(db.get_dataset(self.path, dataset_id))
        self.assertFalse((datasets.DATASETS_DIR / filename).exists())
        # ON DELETE SET NULL: il modello torna ai dati sintetici.
        self.assertIsNone(db.get_model(self.path, model_id)["dataset_id"])

    def test_binary_target_encoding(self):
        self._upload()
        features, targets, _cats = datasets.load_csv_dataset(_model(), "binary")
        self.assertEqual(features.shape, (40, 2))
        self.assertEqual(targets.shape, (40, 1))
        self.assertEqual(set(np.unique(targets)), {0.0, 1.0})

    def test_multiclass_target_encoding(self):
        csv = (
            "f1,f2,label\n"
            + "\n".join(f"{i},{i},{'abc'[i % 3]}" for i in range(1, 31))
            + "\n"
        )
        self._upload(csv)
        model = _model(
            dataset_path="dataset_1.csv", output_size=3,
            task_type="Classificazione",
        )
        features, targets, _cats = datasets.load_csv_dataset(model, "multiclass")
        self.assertEqual(targets.dtype, np.int64)
        self.assertEqual(set(np.unique(targets)), {0, 1, 2})

    def test_class_count_mismatch_is_rejected(self):
        self._upload()
        with self.assertRaises(ValueError):
            datasets.load_csv_dataset(_model(output_size=3), "multiclass")

    def test_regression_requires_numeric_target(self):
        self._upload()  # target 'label' è testuale
        model = _model(task_type="Regressione", output_size=1)
        with self.assertRaises(ValueError):
            datasets.load_csv_dataset(model, "regression")
        self._upload(CSV_REGRESSION)
        model = _model(
            dataset_path="dataset_2.csv", task_type="Regressione",
            feature_columns=["a", "b"], target_column="target",
        )
        features, targets, _cats = datasets.load_csv_dataset(model, "regression")
        self.assertEqual(targets.shape, (40, 1))

    def test_csv_dataset_split_and_standardization(self):
        self._upload()
        data = training._dataset(_model())
        total = (
            data["x_train"].shape[0]
            + data["x_val"].shape[0]
            + data["x_test"].shape[0]
        )
        self.assertEqual(total, 40)
        # Z-score sul training set: media ~0 e deviazione ~1 per colonna.
        np.testing.assert_allclose(
            data["x_train"].mean(axis=0), np.zeros(2), atol=1e-6
        )
        np.testing.assert_allclose(
            data["x_train"].std(axis=0), np.ones(2), atol=1e-6
        )

    def test_one_hot_encoding_of_non_numeric_features(self):
        csv = (
            "f1,color,target\n"
            + "\n".join(
                f"{i},{'red' if i % 2 else 'blue'},{i * 0.5}"
                for i in range(1, 31)
            )
            + "\n"
        )
        self._upload(csv)
        model = _model(
            dataset_path="dataset_1.csv",
            task_type="Regressione",
            feature_columns=["f1", "color"],
            target_column="target",
            input_size=3,
            output_size=1,
        )
        features, targets, cats = datasets.load_csv_dataset(model, "regression")
        self.assertEqual(features.shape, (30, 3))
        self.assertEqual(cats, {"f1": None, "color": ["blue", "red"]})
        # Le due colonne one-hot si escludono a vicenda.
        np.testing.assert_array_equal(
            features[:, 1:].sum(axis=1), np.ones(30)
        )

    def test_feature_width_counts_expanded_columns(self):
        csv = "f1,color,target\n" + "1,red,0.5\n" * 30
        self._upload(csv)
        width = datasets.feature_width("dataset_1.csv", ["f1", "color"])
        self.assertEqual(width, 2)  # color ha una sola categoria
        cats = datasets.feature_categories("dataset_1.csv", ["f1", "color"])
        self.assertEqual(cats["color"], ["red"])

    def test_csv_dataset_missing_file_is_rejected(self):
        self._upload()
        model = _model(dataset_path="dataset_1.csv", dataset_id=1)
        datasets.resolve_path("dataset_1.csv").unlink()
        with self.assertRaises(ValueError):
            training._validate(model)

    def test_model_without_dataset_id_uses_synthetic(self):
        data = training._dataset(_model(dataset_id=None, dataset_path=None))
        total = data["x_train"].shape[0] + data["x_val"].shape[0] + data["x_test"].shape[0]
        self.assertEqual(total, 192)

    def test_checkpoint_filename_per_framework(self):
        self.assertEqual(
            datasets.checkpoint_file(7, "PyTorch").name, "job_7.pt"
        )
        self.assertEqual(
            datasets.checkpoint_file(7, "TensorFlow").name, "job_7.keras"
        )

    def test_csv_dataset_exposes_scaler_and_class_labels(self):
        self._upload()
        data = training._dataset(_model())
        self.assertEqual(len(data["scaler_mean"]), 2)
        self.assertEqual(len(data["scaler_std"]), 2)
        # Le etichette seguono l'ordine alfabetico delle categorie.
        self.assertEqual(data["class_labels"], ["no", "yes"])
        metadata = training._dataset_metadata(data)
        self.assertEqual(metadata["class_labels"], ["no", "yes"])
        self.assertEqual(len(metadata["scaler_mean"]), 2)

    def test_regression_dataset_has_no_class_labels(self):
        self._upload(CSV_REGRESSION)
        model = _model(
            dataset_path="dataset_1.csv", task_type="Regressione",
            feature_columns=["a", "b"], target_column="target", output_size=1,
        )
        data = training._dataset(model)
        self.assertIn("scaler_mean", data)
        self.assertNotIn("class_labels", data)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch non installato")
class TorchCsvHistoryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "data" / "lab.db"
        db.init_db(self.path)
        self.user_id = auth.create_user(self.path, "csv-user", "segreta123")
        self._datasets_dir = datasets.DATASETS_DIR
        datasets.DATASETS_DIR = Path(self._tmp.name) / "datasets"
        self.addCleanup(self._restore_dirs)

    def _restore_dirs(self):
        datasets.DATASETS_DIR = self._datasets_dir

    def test_csv_run_records_scaler_and_labels_in_history(self):
        datasets.save_uploaded_csv(
            self.path, "test.csv", CSV_BINARY.encode("utf-8"), self.user_id
        )
        history = training.train_model(_model(), "PyTorch")
        self.assertEqual(history["class_labels"], ["no", "yes"])
        self.assertEqual(len(history["scaler_mean"]), 2)
        self.assertEqual(len(history["scaler_std"]), 2)


if __name__ == "__main__":
    unittest.main()

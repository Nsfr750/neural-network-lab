import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import inference  # noqa: E402
import training  # noqa: E402


def _model(**overrides):
    model = {
        "id": 1,
        "task_type": "Classificazione",
        "input_size": 4,
        "output_size": 2,
        "optimizer": "Adam",
        "learning_rate": 0.01,
        "epochs": 2,
        "layers": [
            {"name": "Input", "units": 4, "activation": "Linear", "dropout": 0.0},
            {"name": "Hidden 01", "units": 8, "activation": "Tanh", "dropout": 0.1},
            {"name": "Output", "units": 2, "activation": "Softmax", "dropout": 0.0},
        ],
    }
    model.update(overrides)
    return model


class EncodingTests(unittest.TestCase):
    def test_encode_feature_row_expands_one_hot(self):
        row = inference.encode_feature_row(
            [1.5, "red"], {"f": None, "color": ["blue", "red"]}
        )
        np.testing.assert_allclose(row, [[1.5, 0.0, 1.0]])

    def test_encode_feature_row_rejects_unknown_category(self):
        with self.assertRaises(ValueError):
            inference.encode_feature_row(
                [0.0, "green"], {"f": None, "color": ["blue", "red"]}
            )

    def test_encode_feature_frame(self):
        import pandas as pd

        frame = pd.DataFrame({"f": [1.0, 2.0], "color": ["red", "blue"]})
        out = inference.encode_feature_frame(
            frame, {"f": None, "color": ["blue", "red"]}
        )
        np.testing.assert_allclose(
            out, [[1.0, 0.0, 1.0], [2.0, 1.0, 0.0]]
        )

    def test_encode_feature_frame_rejects_missing_column(self):
        import pandas as pd

        frame = pd.DataFrame({"f": [1.0]})
        with self.assertRaises(ValueError):
            inference.encode_feature_frame(
                frame, {"f": None, "color": ["red"]}
            )


class ScalerTests(unittest.TestCase):
    def test_apply_scaler_uses_run_statistics(self):
        features = np.array([[10.0, 20.0]], dtype="float32")
        metrics = {"scaler_mean": [10.0, 10.0], "scaler_std": [2.0, 5.0]}
        scaled = inference._apply_scaler(features, metrics)
        np.testing.assert_allclose(scaled, [[0.0, 2.0]])

    def test_apply_scaler_without_metrics_is_identity(self):
        features = np.array([[1.0, 2.0]], dtype="float32")
        np.testing.assert_allclose(
            inference._apply_scaler(features, {}), features
        )


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch non installato")
class TorchInferenceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.checkpoint = Path(self._tmp.name) / "job_1.pt"
        self.config = _model()
        training.train_model(
            self.config, "PyTorch", checkpoint_path=str(self.checkpoint)
        )

    def _predict(self, rows, config=None, metrics=None, checkpoint=None):
        return inference.predict(
            config or self.config,
            "PyTorch",
            checkpoint or self.checkpoint,
            np.asarray(rows, dtype="float32"),
            metrics or {},
        )

    def test_multiclass_probabilities_sum_to_one(self):
        result = self._predict(np.zeros((3, 4), dtype="float32"))
        self.assertEqual(result["kind"], "multiclass")
        self.assertEqual(result["predictions"].shape, (3,))
        np.testing.assert_allclose(
            result["probabilities"].sum(axis=1), np.ones(3), atol=1e-5
        )

    def test_single_row_input_is_accepted(self):
        result = self._predict(np.zeros(4, dtype="float32"))
        self.assertEqual(result["predictions"].shape, (1,))

    def test_binary_predictions_and_probabilities(self):
        config = _model(output_size=1)
        checkpoint = Path(self._tmp.name) / "binary.pt"
        training.train_model(config, "PyTorch", checkpoint_path=str(checkpoint))
        result = self._predict(
            np.zeros((5, 4), dtype="float32"), config, checkpoint=checkpoint
        )
        self.assertEqual(result["kind"], "binary")
        self.assertEqual(result["probabilities"].shape, (5,))
        self.assertTrue(
            ((result["probabilities"] >= 0) & (result["probabilities"] <= 1)).all()
        )
        self.assertTrue(set(result["predictions"].tolist()) <= {0, 1})

    def test_regression_returns_raw_outputs(self):
        config = _model(task_type="Regressione", output_size=2)
        checkpoint = Path(self._tmp.name) / "regression.pt"
        training.train_model(config, "PyTorch", checkpoint_path=str(checkpoint))
        result = self._predict(
            np.zeros((3, 4), dtype="float32"), config, checkpoint=checkpoint
        )
        self.assertEqual(result["kind"], "regression")
        self.assertEqual(result["predictions"].shape, (3, 2))
        self.assertIsNone(result["probabilities"])

    def test_class_labels_are_mapped(self):
        result = self._predict(
            np.zeros((2, 4), dtype="float32"),
            metrics={"class_labels": ["gatto", "cane"]},
        )
        self.assertTrue(set(result["labels"]) <= {"gatto", "cane"})

    def test_feature_count_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            self._predict(np.zeros((1, 3), dtype="float32"))

    def test_nan_features_are_rejected(self):
        rows = np.full((1, 4), np.nan, dtype="float32")
        with self.assertRaises(ValueError):
            self._predict(rows)

    def test_incompatible_checkpoint_is_rejected(self):
        config = _model(input_size=8)
        with self.assertRaises(ValueError):
            self._predict(np.zeros((1, 8), dtype="float32"), config)

    def test_export_onnx_bytes(self):
        blob = inference.export_onnx_bytes(self.config, self.checkpoint)
        self.assertGreater(len(blob), 100)

    def test_export_onnx_bytes_for_sequence_model(self):
        config = _model(sequence_length=2)
        config["layers"] = [
            {"name": "Input", "type": "Dense", "units": 4, "activation": "Linear", "dropout": 0.0},
            {"name": "Conv", "type": "Conv1D", "units": 8, "activation": "ReLU", "dropout": 0.0},
            {"name": "Output", "type": "Dense", "units": 2, "activation": "Softmax", "dropout": 0.0},
        ]
        checkpoint = Path(self._tmp.name) / "seq.pt"
        training.train_model(config, "PyTorch", checkpoint_path=str(checkpoint))
        result = self._predict(
            np.zeros((2, 4), dtype="float32"), config, checkpoint=checkpoint
        )
        self.assertEqual(result["predictions"].shape, (2,))
        blob = inference.export_onnx_bytes(config, checkpoint)
        self.assertGreater(len(blob), 100)


if __name__ == "__main__":
    unittest.main()

import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import training  # noqa: E402


def _model(**overrides):
    model = {
        "id": 1,
        "task_type": "Classificazione",
        "input_size": 4,
        "output_size": 2,
        "optimizer": "Adam",
        "learning_rate": 0.01,
        "epochs": 3,
        "layers": [
            {"name": "Input", "units": 4, "activation": "Linear", "dropout": 0.0},
            {"name": "Hidden 01", "units": 8, "activation": "Tanh", "dropout": 0.1},
            {"name": "Output", "units": 2, "activation": "Softmax", "dropout": 0.0},
        ],
    }
    model.update(overrides)
    return model


class TaskKindTests(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(training.task_kind(_model(task_type="Regressione")), "regression")
        self.assertEqual(training.task_kind(_model(task_type="Previsione")), "regression")
        self.assertEqual(training.task_kind(_model(task_type="Rilevamento anomalie", output_size=1)), "binary")
        self.assertEqual(training.task_kind(_model(task_type="Classificazione", output_size=3)), "multiclass")


class LayerSpecTests(unittest.TestCase):
    def test_input_and_output_are_not_hidden_layers(self):
        specs = training._layer_specs(_model())
        self.assertEqual(
            specs,
            [("Dense", 4, 8, "Tanh", 0.1), ("Dense", 8, 2, "Linear", 0.0)],
        )

    def test_renaming_first_layer_does_not_create_a_hidden_layer(self):
        model = _model()
        model["layers"][0]["name"] = "Ingresso"
        self.assertEqual(len(training._layer_specs(model)), 2)

    def test_output_units_follow_output_size(self):
        model = _model(output_size=5)
        model["layers"][-1]["units"] = 99
        self.assertEqual(training._layer_specs(model)[-1][1:3], (8, 5))

    def test_two_layers_only(self):
        model = _model()
        model["layers"] = [model["layers"][0], model["layers"][-1]]
        self.assertEqual(
            training._layer_specs(model), [("Dense", 4, 2, "Linear", 0.0)]
        )

    def test_sequence_length_divides_input_between_steps(self):
        specs = training._layer_specs(_model(sequence_length=2))
        self.assertEqual(specs[0][1], 2)  # 4 feature / 2 passi

    def test_layer_type_is_carried_in_specs(self):
        model = _model(sequence_length=2)
        model["layers"].insert(
            1,
            {
                "name": "Memoria",
                "type": "LSTM",
                "units": 6,
                "activation": "ReLU",
                "dropout": 0.0,
            },
        )
        kinds = [spec[0] for spec in training._layer_specs(model)]
        self.assertEqual(kinds, ["LSTM", "Dense", "Dense"])

    def test_sequence_layers_require_sequence_length(self):
        model = _model()
        model["layers"][1]["type"] = "Conv1D"
        with self.assertRaises(ValueError):
            training._validate(model)

    def test_input_must_divide_sequence_length(self):
        model = _model(sequence_length=3, input_size=4)
        with self.assertRaises(ValueError):
            training._validate(model)


class DatasetTests(unittest.TestCase):
    def test_default_split_sizes(self):
        data = training._dataset(_model())
        self.assertEqual(
            (len(data["x_train"]), len(data["x_val"]), len(data["x_test"])),
            (134, 28, 30),
        )
        self.assertEqual(
            (len(data["y_train"]), len(data["y_val"]), len(data["y_test"])),
            (134, 28, 30),
        )

    def test_configurable_split_sizes(self):
        model = _model(validation_ratio=0.25, test_ratio=0.25)
        data = training._dataset(model)
        self.assertEqual(
            (len(data["x_train"]), len(data["x_val"]), len(data["x_test"])),
            (96, 48, 48),
        )

    def test_zero_test_ratio_gives_empty_test_set(self):
        data = training._dataset(_model(test_ratio=0.0))
        self.assertEqual(data["x_test"].shape[0], 0)
        self.assertEqual(len(data["x_train"]) + len(data["x_val"]), 192)

    def test_splits_do_not_overlap(self):
        data = training._dataset(_model())
        merged = {tuple(row) for row in data["x_train"].tolist()}
        self.assertTrue(merged.isdisjoint({tuple(row) for row in data["x_val"].tolist()}))
        self.assertTrue(merged.isdisjoint({tuple(row) for row in data["x_test"].tolist()}))

    def test_invalid_split_is_rejected(self):
        for bad in (
            {"validation_ratio": 0.95},
            {"validation_ratio": 0.0},
            {"validation_ratio": 0.5, "test_ratio": 0.55},
        ):
            with self.subTest(**bad):
                with self.assertRaises(ValueError):
                    training._validate(_model(**bad))

    def test_seed_field_overrides_automatic_seed(self):
        self.assertEqual(training._seed(_model(seed=7)), 7)
        self.assertEqual(training._seed(_model(seed=-1)), 43)
        self.assertEqual(training._seed(_model()), 43)

    def test_regression_targets_match_output_size(self):
        for outputs in (1, 3):
            model = _model(task_type="Regressione", output_size=outputs)
            data = training._dataset(model)
            self.assertEqual(data["y_train"].shape, (134, outputs))
            self.assertEqual(data["y_val"].shape, (28, outputs))
            self.assertEqual(data["y_test"].shape, (30, outputs))

    def test_regression_with_single_input_feature(self):
        model = _model(task_type="Regressione", input_size=1, output_size=2)
        self.assertEqual(training._dataset(model)["y_train"].shape, (134, 2))

    def test_binary_targets(self):
        y_train = training._dataset(_model(output_size=1))["y_train"]
        self.assertEqual(y_train.shape, (134, 1))
        self.assertTrue(set(y_train.ravel().tolist()) <= {0.0, 1.0})

    def test_multiclass_targets(self):
        y_train = training._dataset(_model(output_size=3))["y_train"]
        self.assertEqual(y_train.shape, (134,))
        self.assertTrue(set(y_train.tolist()) <= {0, 1, 2})

    def test_dataset_is_deterministic(self):
        a = training._dataset(_model())
        b = training._dataset(_model())
        self.assertTrue((a["x_train"] == b["x_train"]).all())


class ClassificationReportTests(unittest.TestCase):
    def test_confusion_matrix_and_macro_metrics(self):
        import numpy as np

        report = training._classification_report(
            np.array([0, 1, 1, 0]), np.array([0, 1, 0, 0]), 2
        )
        self.assertEqual(report["confusion_matrix"], [[2, 0], [1, 1]])
        # precision: (2/3 + 1/1) / 2, recall: (2/2 + 1/2) / 2
        self.assertAlmostEqual(report["precision"][0], 0.83333, places=4)
        self.assertAlmostEqual(report["recall"][0], 0.75, places=4)
        # f1: media di 0.8 (classe 0) e 2/3 (classe 1)
        self.assertAlmostEqual(report["f1"][0], (0.8 + 2 / 3) / 2, places=4)

    def test_missing_class_contributes_zero(self):
        import numpy as np

        report = training._classification_report(
            np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]), 3
        )
        self.assertEqual(report["confusion_matrix"], [[2, 0, 0], [0, 2, 0], [0, 0, 0]])
        self.assertAlmostEqual(report["f1"][0], 2 / 3, places=4)


def _check_history(test, history, epochs):
    for key in ("loss", "accuracy", "val_loss", "val_accuracy"):
        test.assertEqual(len(history[key]), epochs)
        test.assertTrue(all(math.isfinite(v) for v in history[key]))


class DatasetMetadataTests(unittest.TestCase):
    def test_metadata_converts_to_serializable_lists(self):
        import numpy as np

        data = {
            "scaler_mean": np.array([1.0, 2.0]),
            "scaler_std": np.array([0.5, 0.25]),
            "class_labels": ["a", "b"],
        }
        metadata = training._dataset_metadata(data)
        self.assertEqual(metadata["scaler_mean"], [1.0, 2.0])
        self.assertEqual(metadata["scaler_std"], [0.5, 0.25])
        self.assertEqual(metadata["class_labels"], ["a", "b"])

    def test_metadata_is_empty_for_synthetic_datasets(self):
        self.assertEqual(training._dataset_metadata(training._dataset(_model())), {})


class ResumeValidationTests(unittest.TestCase):
    def test_missing_checkpoint_is_rejected(self):
        model = _model(resume_from="non_esiste.pt")
        with self.assertRaises(ValueError):
            training._validate_resume(model, "PyTorch")

    def test_wrong_extension_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pesi.keras"
            path.write_bytes(b"x")
            model = _model(resume_from=str(path))
            with self.assertRaises(ValueError):
                training._validate_resume(model, "PyTorch")

    def test_no_resume_returns_none(self):
        self.assertIsNone(training._validate_resume(_model(), "PyTorch"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch non installato")
class TorchTrainingTests(unittest.TestCase):
    def test_all_task_kinds_train(self):
        for overrides in (
            {},
            {"output_size": 1},
            {"output_size": 3},
            {"task_type": "Regressione", "output_size": 1},
            {"task_type": "Regressione", "output_size": 3},
        ):
            with self.subTest(**overrides):
                calls = []
                history = training.train_model(
                    _model(**overrides), "PyTorch", lambda e, t, v: calls.append(e)
                )
                _check_history(self, history, 3)
                self.assertEqual(calls, [1, 2, 3])

    def test_test_metrics_are_reported_once(self):
        history = training.train_model(_model(), "PyTorch")
        self.assertEqual(len(history["test_loss"]), 1)
        self.assertEqual(len(history["test_accuracy"]), 1)
        self.assertTrue(math.isfinite(history["test_loss"][0]))

    def test_classification_report_is_included(self):
        history = training.train_model(_model(output_size=3), "PyTorch")
        self.assertEqual(len(history["confusion_matrix"]), 3)
        for key in ("precision", "recall", "f1"):
            self.assertEqual(len(history[key]), 1)

    def test_regression_has_no_classification_report(self):
        history = training.train_model(
            _model(task_type="Regressione", output_size=1), "PyTorch"
        )
        self.assertNotIn("confusion_matrix", history)
        self.assertNotIn("f1", history)

    def test_no_test_metrics_without_test_set(self):
        history = training.train_model(_model(test_ratio=0.0), "PyTorch")
        self.assertNotIn("test_loss", history)

    def test_early_stopping_can_stop_before_total_epochs(self):
        model = _model(early_stopping_patience=1, epochs=200)
        history = training.train_model(model, "PyTorch")
        self.assertLessEqual(len(history["loss"]), 200)

    def test_cpu_device_is_accepted(self):
        history = training.train_model(_model(device="CPU", epochs=1), "PyTorch")
        _check_history(self, history, 1)

    def test_gpu_device_fails_without_cuda(self):
        import torch

        if torch.cuda.is_available():
            self.skipTest("CUDA disponibile in questo ambiente")
        with self.assertRaises(ValueError):
            training.train_model(_model(device="GPU", epochs=1), "PyTorch")

    def test_resume_from_checkpoint_continues_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.pt"
            training.train_model(
                _model(epochs=2), "PyTorch", checkpoint_path=str(first)
            )
            self.assertTrue(first.exists())
            history = training.train_model(
                _model(epochs=2, resume_from=str(first)), "PyTorch"
            )
            _check_history(self, history, 2)

    def test_resume_with_different_architecture_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.pt"
            training.train_model(
                _model(epochs=1), "PyTorch", checkpoint_path=str(first)
            )
            model = _model(input_size=8, resume_from=str(first))
            model["layers"][0]["units"] = 8
            with self.assertRaises(ValueError):
                training.train_model(model, "PyTorch")

    def test_sequence_network_trains_with_conv1d_and_lstm(self):
        model = _model(sequence_length=2, epochs=2)
        model["layers"] = [
            {"name": "Input", "type": "Dense", "units": 4, "activation": "Linear", "dropout": 0.0},
            {"name": "Conv", "type": "Conv1D", "units": 8, "activation": "ReLU", "dropout": 0.0},
            {"name": "Memoria", "type": "LSTM", "units": 6, "activation": "Tanh", "dropout": 0.0},
            {"name": "Output", "type": "Dense", "units": 2, "activation": "Softmax", "dropout": 0.0},
        ]
        history = training.train_model(model, "PyTorch")
        _check_history(self, history, 2)

    def test_augmentation_perturbs_only_train_features(self):
        import numpy as np

        model = _model(augmentation=0.3)
        data = training._dataset(model)
        original = data["x_train"].copy()
        val_before = data["x_val"].copy()
        training._augment_train(model, data, 42)
        self.assertFalse(np.allclose(data["x_train"], original))
        np.testing.assert_array_equal(data["x_val"], val_before)

    def test_augmentation_zero_is_noop(self):
        import numpy as np

        data = training._dataset(_model())
        original = data["x_train"].copy()
        training._augment_train(_model(), data, 42)
        np.testing.assert_array_equal(data["x_train"], original)


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow non installato")
class TensorFlowTrainingTests(unittest.TestCase):
    def test_all_task_kinds_train(self):
        for overrides in (
            {},
            {"output_size": 1},
            {"task_type": "Regressione", "output_size": 3},
        ):
            with self.subTest(**overrides):
                history = training.train_model(_model(**overrides), "TensorFlow")
                _check_history(self, history, 3)

    def test_test_metrics_are_reported_once(self):
        history = training.train_model(_model(), "TensorFlow")
        self.assertEqual(len(history["test_loss"]), 1)
        self.assertEqual(len(history["test_accuracy"]), 1)


if __name__ == "__main__":
    unittest.main()

import importlib.util
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import datasets  # noqa: E402
import db  # noqa: E402
import worker  # noqa: E402


def _model(**overrides):
    model = {
        "id": None,
        "name": "JobTest",
        "description": "",
        "task_type": "Classificazione",
        "input_size": 4,
        "output_size": 2,
        "framework": "PyTorch",
        "optimizer": "Adam",
        "learning_rate": 0.01,
        "epochs": 2,
        "layers": [
            {"name": "Input", "units": 4, "activation": "Linear", "dropout": 0.0},
            {"name": "Output", "units": 2, "activation": "Softmax", "dropout": 0.0},
        ],
    }
    model.update(overrides)
    return model


class WorkerJobTests(unittest.TestCase):
    """Ciclo di vita di un job eseguito da `worker._run_job`."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "data" / "lab.db"
        db.init_db(self.path)
        for model in db.list_models(self.path):
            db.delete_model(self.path, model["id"])
        # I checkpoint finiscono in una cartella temporanea, non nel repo.
        self._checkpoints_dir = datasets.CHECKPOINTS_DIR
        datasets.CHECKPOINTS_DIR = Path(self._tmp.name) / "checkpoints"
        self.addCleanup(self._restore_dirs)

    def _restore_dirs(self):
        datasets.CHECKPOINTS_DIR = self._checkpoints_dir

    def _enqueue(self, **overrides):
        model_id = db.save_model(self.path, _model(**overrides))
        model = db.get_model(self.path, model_id)
        job_id = db.enqueue_training_job(self.path, model, "PyTorch")
        return model_id, job_id

    def test_completed_job_records_run_and_checkpoint(self):
        model_id, job_id = self._enqueue()
        job = db.claim_next_queued_job(self.path)
        history = {
            "loss": [0.4],
            "val_loss": [0.5],
            "accuracy": [0.9],
            "val_accuracy": [0.8],
        }
        with mock.patch.object(
            worker, "train_model", return_value=history
        ) as trained:
            worker._run_job(self.path, job)
        args, kwargs = trained.call_args
        self.assertEqual(args[0]["name"], "JobTest")
        self.assertEqual(args[1], "PyTorch")
        self.assertTrue(
            kwargs["checkpoint_path"].endswith(f"job_{job_id}.pt")
        )
        stored = db.list_training_jobs(self.path, model_id)[0]
        self.assertEqual(stored["status"], "completed")
        self.assertIsNotNone(stored["finished_at"])
        runs = db.list_training_runs(self.path, model_id)
        self.assertEqual(runs[0]["metrics"], history)
        self.assertTrue(
            runs[0]["checkpoint_path"].endswith(f"job_{job_id}.pt")
        )
        self.assertEqual(db.get_model(self.path, model_id)["status"], "trained")

    def test_progress_callback_updates_job_row(self):
        model_id, job_id = self._enqueue()
        job = db.claim_next_queued_job(self.path)

        def fake_train(model, framework, callback, checkpoint_path=None):
            callback(4, 10, {})

        with mock.patch.object(worker, "train_model", side_effect=fake_train):
            worker._run_job(self.path, job)
        stored = db.list_training_jobs(self.path, model_id)[0]
        self.assertEqual(
            (stored["current_epoch"], stored["total_epochs"]), (4, 10)
        )
        self.assertEqual(stored["status"], "completed")

    def test_cancelled_job_stays_cancelled(self):
        model_id, job_id = self._enqueue()
        job = db.claim_next_queued_job(self.path)
        db.cancel_job(self.path, job_id)

        def fake_train(model, framework, callback, checkpoint_path=None):
            # A fine epoca il callback rileva l'annullamento e interrompe.
            callback(1, 5, {})

        with mock.patch.object(worker, "train_model", side_effect=fake_train):
            worker._run_job(self.path, job)
        stored = db.list_training_jobs(self.path, model_id)[0]
        self.assertEqual(stored["status"], "cancelled")
        self.assertEqual(db.list_training_runs(self.path, model_id), [])

    def test_failed_job_records_error_and_no_run(self):
        model_id, job_id = self._enqueue()
        job = db.claim_next_queued_job(self.path)
        with mock.patch.object(
            worker, "train_model", side_effect=RuntimeError("boom")
        ):
            worker._run_job(self.path, job)
        stored = db.list_training_jobs(self.path, model_id)[0]
        self.assertEqual(stored["status"], "failed")
        self.assertIn("boom", stored["error"])
        self.assertEqual(db.list_training_runs(self.path, model_id), [])

    def test_worker_thread_processes_queue(self):
        model_id, _ = self._enqueue()
        with mock.patch.object(
            worker, "train_model", return_value={"loss": [0.1]}
        ):
            thread = worker.ensure_worker(self.path)
            status = None
            deadline = time.time() + 10
            while time.time() < deadline:
                jobs = db.list_training_jobs(self.path, model_id)
                status = jobs[0]["status"] if jobs else None
                if status in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.2)
        self.assertTrue(thread.is_alive())
        self.assertEqual(status, "completed")


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch non installato")
class TorchWorkerTests(unittest.TestCase):
    """Esecuzione reale end-to-end di un job con PyTorch."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "data" / "lab.db"
        db.init_db(self.path)
        for model in db.list_models(self.path):
            db.delete_model(self.path, model["id"])
        self._checkpoints_dir = datasets.CHECKPOINTS_DIR
        datasets.CHECKPOINTS_DIR = Path(self._tmp.name) / "checkpoints"
        self.addCleanup(self._restore_dirs)

    def _restore_dirs(self):
        datasets.CHECKPOINTS_DIR = self._checkpoints_dir

    def test_end_to_end_job_writes_checkpoint(self):
        model_id = db.save_model(self.path, _model(epochs=2))
        model = db.get_model(self.path, model_id)
        db.enqueue_training_job(self.path, model, "PyTorch")
        job = db.claim_next_queued_job(self.path)
        worker._run_job(self.path, job)
        stored = db.list_training_jobs(self.path, model_id)[0]
        self.assertEqual(stored["status"], "completed")
        run = db.list_training_runs(self.path, model_id)[0]
        self.assertTrue(Path(run["checkpoint_path"]).exists())
        self.assertEqual(len(run["metrics"]["loss"]), 2)


if __name__ == "__main__":
    unittest.main()

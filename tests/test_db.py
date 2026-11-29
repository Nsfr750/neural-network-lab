import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import auth  # noqa: E402
import db  # noqa: E402


def _model(name="Test", **overrides):
    model = {
        "name": name,
        "description": "",
        "task_type": "Classificazione",
        "input_size": 4,
        "output_size": 2,
        "framework": "PyTorch",
        "optimizer": "Adam",
        "learning_rate": 0.01,
        "epochs": 10,
        "layers": [
            {"name": "Input", "units": 4, "activation": "Linear", "dropout": 0.0},
            {"name": "Output", "units": 2, "activation": "Softmax", "dropout": 0.0},
        ],
    }
    model.update(overrides)
    return model


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "data" / "lab.db"
        db.init_db(self.path)

    def test_fresh_database_is_seeded_with_demo_models(self):
        names = {m["name"] for m in db.list_models(self.path)}
        self.assertEqual(names, {"Baseline Classifier", "Signal Regressor"})

    def test_deleting_everything_does_not_reseed(self):
        for model in db.list_models(self.path):
            db.delete_model(self.path, model["id"])
        db.init_db(self.path)  # app.py lo chiamava a ogni rerun
        self.assertEqual(db.list_models(self.path), [])

    def test_init_is_idempotent(self):
        before = len(db.list_models(self.path))
        db.init_db(self.path)
        self.assertEqual(len(db.list_models(self.path)), before)

    def test_framework_migration_on_legacy_table(self):
        legacy = Path(self._tmp.name) / "legacy.db"
        con = sqlite3.connect(legacy)
        with con:
            con.execute(
                """CREATE TABLE models (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '', task_type TEXT NOT NULL, input_size INTEGER NOT NULL,
                output_size INTEGER NOT NULL, optimizer TEXT NOT NULL, learning_rate REAL NOT NULL,
                epochs INTEGER NOT NULL, layers_json TEXT NOT NULL, metrics_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'draft', created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"""
            )
            con.execute(
                "INSERT INTO models (name, task_type, input_size, output_size, optimizer, learning_rate,"
                " epochs, layers_json, created_at, updated_at) VALUES ('old','Classificazione',2,2,'Adam',0.1,5,'[]','t','t')"
            )
        con.close()  # su Windows il file resta bloccato finché la connessione è aperta
        db.init_db(legacy)
        models = db.list_models(legacy)
        self.assertEqual(len(models), 1)  # tabella esistente: nessun seed
        self.assertEqual(models[0]["framework"], "PyTorch")
        self.assertEqual(models[0]["batch_size"], 32)
        self.assertEqual(models[0]["seed"], -1)
        self.assertEqual(models[0]["device"], "Auto")
        self.assertEqual(models[0]["early_stopping_patience"], 0)
        self.assertEqual(models[0]["validation_ratio"], 0.15)
        self.assertEqual(models[0]["test_ratio"], 0.15)
        self.assertIsNone(models[0]["user_id"])
        self.assertIsNone(models[0]["dataset_id"])
        self.assertEqual(models[0]["feature_columns"], [])
        self.assertIsNone(models[0]["target_column"])

    def test_same_name_models_get_distinct_ids(self):
        a = db.save_model(self.path, _model("Uguale"))
        b = db.save_model(self.path, _model("Uguale"))
        self.assertNotEqual(a, b)

    def test_changing_hyperparameters_resets_metrics_and_status(self):
        model_id = db.save_model(self.path, _model())
        db.save_training_result(self.path, model_id, {"loss": [0.5]})
        self.assertEqual(db.get_model(self.path, model_id)["status"], "trained")
        db.save_model(self.path, _model(id=model_id, learning_rate=0.5))
        updated = db.get_model(self.path, model_id)
        self.assertEqual(updated["status"], "draft")
        self.assertEqual(updated["metrics"], {})

    def test_changing_layers_resets_metrics(self):
        model_id = db.save_model(self.path, _model())
        db.save_training_result(self.path, model_id, {"loss": [0.5]})
        layers = _model()["layers"]
        layers.insert(1, {"name": "H", "units": 8, "activation": "ReLU", "dropout": 0.0})
        db.save_model(self.path, _model(id=model_id, layers=layers))
        self.assertEqual(db.get_model(self.path, model_id)["metrics"], {})

    def test_changing_training_options_resets_metrics(self):
        model_id = db.save_model(self.path, _model())
        db.save_training_result(self.path, model_id, {"loss": [0.5]})
        for overrides in (
            {"batch_size": 64},
            {"seed": 7},
            {"device": "CPU"},
            {"early_stopping_patience": 5},
            {"validation_ratio": 0.25},
            {"test_ratio": 0.0},
            {"feature_columns": ["a", "b"]},
            {"target_column": "y"},
        ):
            with self.subTest(**overrides):
                db.save_model(self.path, _model(id=model_id, **overrides))
                updated = db.get_model(self.path, model_id)
                self.assertEqual(updated["status"], "draft")
                self.assertEqual(updated["metrics"], {})
                db.save_training_result(self.path, model_id, {"loss": [0.5]})

    def test_training_runs_are_recorded_and_listed(self):
        model_id = db.save_model(self.path, _model())
        model = db.get_model(self.path, model_id)
        first = db.record_training_run(
            self.path, model, "PyTorch", {"loss": [0.5], "f1": [0.9]}
        )
        second = db.record_training_run(
            self.path, model, "TensorFlow", {"loss": [0.4]}
        )
        runs = db.list_training_runs(self.path, model_id)
        self.assertEqual([run["id"] for run in runs], [second, first])
        self.assertEqual(runs[0]["framework"], "TensorFlow")
        self.assertEqual(runs[1]["metrics"], {"loss": [0.5], "f1": [0.9]})
        self.assertEqual(runs[1]["config"]["optimizer"], "Adam")
        self.assertEqual(
            db.get_model(self.path, model_id)["metrics"], {"loss": [0.4]}
        )

    def test_training_run_records_checkpoint_path(self):
        model_id = db.save_model(self.path, _model())
        model = db.get_model(self.path, model_id)
        db.record_training_run(
            self.path, model, "PyTorch", {"loss": [0.5]},
            checkpoint_path="data/checkpoints/job_1.pt",
        )
        run = db.list_training_runs(self.path, model_id)[0]
        self.assertEqual(run["checkpoint_path"], "data/checkpoints/job_1.pt")

    def test_deleting_model_cascades_training_runs(self):
        model_id = db.save_model(self.path, _model())
        model = db.get_model(self.path, model_id)
        db.record_training_run(self.path, model, "PyTorch", {"loss": [0.5]})
        db.delete_model(self.path, model_id)
        self.assertEqual(db.list_training_runs(self.path, model_id), [])

    def test_list_models_scoped_to_user(self):
        for model in db.list_models(self.path):
            db.delete_model(self.path, model["id"])  # niente demo da adottare
        user_a = auth.create_user(self.path, "alice", "segreta")
        user_b = auth.create_user(self.path, "bob", "segreta")
        db.save_model(self.path, _model("Di A", user_id=user_a))
        db.save_model(self.path, _model("Di B", user_id=user_b))
        names = {m["name"] for m in db.list_models(self.path, user_id=user_a)}
        self.assertEqual(names, {"Di A"})
        self.assertEqual(len(db.list_models(self.path)), 2)

    def test_save_model_only_updates_owned_models(self):
        model_id = db.save_model(self.path, _model())  # user_id None (orfano)
        db.save_model(self.path, _model(id=model_id, name="Intrusione", user_id=99))
        self.assertEqual(db.get_model(self.path, model_id)["name"], "Test")
        db.save_model(self.path, _model(id=model_id, name="Aggiornato"))
        self.assertEqual(db.get_model(self.path, model_id)["name"], "Aggiornato")

    def test_training_job_lifecycle(self):
        model_id = db.save_model(self.path, _model())
        model = db.get_model(self.path, model_id)
        job_id = db.enqueue_training_job(self.path, model, "PyTorch")
        self.assertEqual(db.list_training_jobs(self.path, model_id)[0]["status"], "queued")
        claimed = db.claim_next_queued_job(self.path)
        self.assertEqual(claimed["id"], job_id)
        self.assertEqual(claimed["model"]["name"], "Test")
        self.assertIsNone(db.claim_next_queued_job(self.path))  # coda vuota
        db.update_job_progress(self.path, job_id, 3, 10)
        db.finish_job(self.path, job_id, "completed")
        job = db.list_training_jobs(self.path, model_id)[0]
        self.assertEqual(job["status"], "completed")
        self.assertEqual((job["current_epoch"], job["total_epochs"]), (3, 10))
        self.assertIsNotNone(job["finished_at"])

    def test_cancelled_job_is_not_claimed(self):
        model_id = db.save_model(self.path, _model())
        job_id = db.enqueue_training_job(
            self.path, db.get_model(self.path, model_id), "PyTorch"
        )
        db.cancel_job(self.path, job_id)
        self.assertIsNone(db.claim_next_queued_job(self.path))
        self.assertTrue(db.job_is_cancelled(self.path, job_id))
        self.assertEqual(
            db.list_training_jobs(self.path, model_id)[0]["status"], "cancelled"
        )

    def test_running_jobs_fail_on_restart_but_queued_survive(self):
        model_id = db.save_model(self.path, _model())
        model = db.get_model(self.path, model_id)
        running_id = db.enqueue_training_job(self.path, model, "PyTorch")
        queued_id = db.enqueue_training_job(self.path, model, "PyTorch")
        db.claim_next_queued_job(self.path)  # prende il primo
        db.init_db(self.path)  # simula un riavvio dell'app
        jobs = {j["id"]: j for j in db.list_training_jobs(self.path, model_id)}
        self.assertEqual(jobs[running_id]["status"], "failed")
        self.assertIn("riavvio", jobs[running_id]["error"])
        self.assertEqual(jobs[queued_id]["status"], "queued")

    def test_list_finished_jobs_scoped_to_user(self):
        user = auth.create_user(self.path, "owner", "segreta")
        other = auth.create_user(self.path, "other", "segreta")
        model_id = db.save_model(self.path, _model(user_id=user))
        other_id = db.save_model(self.path, _model(user_id=other))
        model = db.get_model(self.path, model_id)
        job_id = db.enqueue_training_job(self.path, model, "PyTorch")
        db.enqueue_training_job(self.path, db.get_model(self.path, other_id), "PyTorch")
        self.assertEqual(db.list_finished_jobs(self.path, user), [])
        db.claim_next_queued_job(self.path)
        db.finish_job(self.path, job_id, "completed")
        jobs = db.list_finished_jobs(self.path, user)
        self.assertEqual([j["id"] for j in jobs], [job_id])
        self.assertEqual(jobs[0]["model_name"], "Test")
        # Il job ancora in coda dell'altro utente non compare.
        self.assertEqual(db.list_finished_jobs(self.path, other), [])

    def test_deleting_model_cascades_jobs(self):
        model_id = db.save_model(self.path, _model())
        db.enqueue_training_job(self.path, db.get_model(self.path, model_id), "PyTorch")
        db.delete_model(self.path, model_id)
        self.assertEqual(db.list_training_jobs(self.path, model_id), [])

    def test_renaming_keeps_metrics_and_status(self):
        model_id = db.save_model(self.path, _model())
        db.save_training_result(self.path, model_id, {"loss": [0.5]})
        db.save_model(self.path, _model("Nuovo nome", id=model_id, description="x"))
        updated = db.get_model(self.path, model_id)
        self.assertEqual(updated["status"], "trained")
        self.assertEqual(updated["metrics"], {"loss": [0.5]})
        self.assertEqual(updated["name"], "Nuovo nome")

    def test_connection_is_closed_after_context(self):
        with db._connect(self.path) as connection:
            connection.execute("SELECT 1")
        with self.assertRaises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")

    def test_rollback_on_error(self):
        with self.assertRaises(RuntimeError):
            with db._connect(self.path) as connection:
                connection.execute("DELETE FROM models")
                raise RuntimeError("boom")
        self.assertEqual(len(db.list_models(self.path)), 2)


if __name__ == "__main__":
    unittest.main()

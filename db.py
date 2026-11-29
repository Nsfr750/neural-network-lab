from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Apre una connessione, fa commit/rollback e la chiude sempre.

    `with sqlite3.connect(...)` da solo gestisce la transazione ma NON chiude
    la connessione: su Windows il file resterebbe bloccato fino al garbage collector.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    # Necessario perché ON DELETE CASCADE venga applicato.
    connection.execute("PRAGMA foreign_keys = ON")
    # WAL + busy timeout: il worker di training e la UI usano connessioni
    # separate; così le letture non bloccano le scritture (e viceversa).
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA busy_timeout = 5000")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


# Campi che, se cambiano, rendono obsolete le metriche salvate.
_TRAINING_FIELDS = (
    "task_type",
    "input_size",
    "output_size",
    "framework",
    "optimizer",
    "learning_rate",
    "epochs",
    "batch_size",
    "seed",
    "device",
    "early_stopping_patience",
    "validation_ratio",
    "test_ratio",
    "dataset_id",
    "dataset_path",
    "feature_columns",
    "target_column",
    "augmentation",
    "sequence_length",
)


def _field(model: dict[str, Any], key: str, default: Any) -> Any:
    """Valore del campo, oppure `default` se mancante o None."""

    value = model.get(key)
    return default if value is None else value


# Configurazione salvata come snapshot in ogni run: permette di confrontare
# sessioni eseguite con iperparametri diversi. Il framework di esecuzione è una
# colonna dedicata perché può differire da quello salvato nel modello.
_RUN_CONFIG_FIELDS = (
    "name",
    "task_type",
    "input_size",
    "output_size",
    "optimizer",
    "learning_rate",
    "epochs",
    "batch_size",
    "seed",
    "device",
    "early_stopping_patience",
    "validation_ratio",
    "test_ratio",
    "dataset_id",
    "dataset_path",
    "feature_columns",
    "target_column",
    "augmentation",
    "sequence_length",
    "layers",
    "resume_from",
)


def _migrate_column(
    connection: sqlite3.Connection, table: str, column: str, ddl: str
) -> None:
    """Aggiunge `column` a `table` solo se manca (migrazione compatibile)."""

    columns = {
        row["name"]
        for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in columns:
        connection.execute(ddl)


def init_db(db_path: Path) -> None:
    with _connect(db_path) as connection:
        table_exists = (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'models'"
            ).fetchone()
            is not None
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                filename TEXT NOT NULL,
                rows_count INTEGER NOT NULL DEFAULT 0,
                cols_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                task_type TEXT NOT NULL,
                input_size INTEGER NOT NULL,
                output_size INTEGER NOT NULL,
                framework TEXT NOT NULL DEFAULT 'PyTorch',
                optimizer TEXT NOT NULL,
                learning_rate REAL NOT NULL,
                epochs INTEGER NOT NULL,
                batch_size INTEGER NOT NULL DEFAULT 32,
                seed INTEGER NOT NULL DEFAULT -1,
                device TEXT NOT NULL DEFAULT 'Auto',
                early_stopping_patience INTEGER NOT NULL DEFAULT 0,
                augmentation REAL NOT NULL DEFAULT 0.0,
                sequence_length INTEGER NOT NULL DEFAULT 1,
                validation_ratio REAL NOT NULL DEFAULT 0.15,
                test_ratio REAL NOT NULL DEFAULT 0.15,
                user_id INTEGER REFERENCES users(id),
                dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
                dataset_path TEXT,
                feature_columns TEXT,
                target_column TEXT,
                layers_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'draft',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        migrations = (
            ("framework", "ALTER TABLE models ADD COLUMN framework TEXT NOT NULL DEFAULT 'PyTorch'"),
            ("batch_size", "ALTER TABLE models ADD COLUMN batch_size INTEGER NOT NULL DEFAULT 32"),
            ("seed", "ALTER TABLE models ADD COLUMN seed INTEGER NOT NULL DEFAULT -1"),
            ("device", "ALTER TABLE models ADD COLUMN device TEXT NOT NULL DEFAULT 'Auto'"),
            (
                "early_stopping_patience",
                "ALTER TABLE models ADD COLUMN early_stopping_patience INTEGER NOT NULL DEFAULT 0",
            ),
            ("validation_ratio", "ALTER TABLE models ADD COLUMN validation_ratio REAL NOT NULL DEFAULT 0.15"),
            ("test_ratio", "ALTER TABLE models ADD COLUMN test_ratio REAL NOT NULL DEFAULT 0.15"),
            ("augmentation", "ALTER TABLE models ADD COLUMN augmentation REAL NOT NULL DEFAULT 0.0"),
            ("sequence_length", "ALTER TABLE models ADD COLUMN sequence_length INTEGER NOT NULL DEFAULT 1"),
            ("user_id", "ALTER TABLE models ADD COLUMN user_id INTEGER REFERENCES users(id)"),
            (
                "dataset_id",
                "ALTER TABLE models ADD COLUMN dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL",
            ),
            ("dataset_path", "ALTER TABLE models ADD COLUMN dataset_path TEXT"),
            ("feature_columns", "ALTER TABLE models ADD COLUMN feature_columns TEXT"),
            ("target_column", "ALTER TABLE models ADD COLUMN target_column TEXT"),
        )
        for column, ddl in migrations:
            _migrate_column(connection, "models", column, ddl)
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS training_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id INTEGER NOT NULL,
                framework TEXT NOT NULL,
                config_json TEXT NOT NULL DEFAULT '{}',
                metrics_json TEXT NOT NULL DEFAULT '{}',
                checkpoint_path TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
            )
            """
        )
        _migrate_column(
            connection,
            "training_runs",
            "checkpoint_path",
            "ALTER TABLE training_runs ADD COLUMN checkpoint_path TEXT",
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS training_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id INTEGER NOT NULL,
                model_json TEXT NOT NULL,
                framework TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                current_epoch INTEGER NOT NULL DEFAULT 0,
                total_epochs INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
            )
            """
        )
        # Un job 'running' non può sopravvivere al riavvio del processo: viene
        # marcato come fallito. Quelli 'queued' restano in coda e il worker li riprende.
        connection.execute(
            """
            UPDATE training_jobs
            SET status = 'failed',
                error = 'Interrotto dal riavvio dell''applicazione',
                finished_at = ?
            WHERE status = 'running'
            """,
            (_now(),),
        )
        # I modelli dimostrativi vengono inseriti solo alla creazione della tabella:
        # se l'utente elimina tutti i modelli, la libreria resta vuota.
        if not table_exists:
            _insert_model(
                connection,
                {
                    "name": "Baseline Classifier",
                    "description": "Baseline compatta per validare un problema di classificazione binaria.",
                    "task_type": "Classificazione",
                    "input_size": 2,
                    "output_size": 2,
                    "framework": "PyTorch",
                    "optimizer": "Adam",
                    "learning_rate": 0.01,
                    "epochs": 30,
                    "layers": [
                        {"name": "Input", "units": 2, "activation": "Linear", "dropout": 0.0},
                        {"name": "Hidden 01", "units": 8, "activation": "Tanh", "dropout": 0.0},
                        {"name": "Output", "units": 2, "activation": "Softmax", "dropout": 0.0},
                    ],
                    "status": "draft",
                    "metrics": {},
                },
            )
            _insert_model(
                connection,
                {
                    "name": "Signal Regressor",
                    "description": "Esperimento per stimare un valore continuo da una serie di feature.",
                    "task_type": "Regressione",
                    "input_size": 8,
                    "output_size": 1,
                    "framework": "TensorFlow",
                    "optimizer": "RMSprop",
                    "learning_rate": 0.001,
                    "epochs": 20,
                    "layers": [
                        {"name": "Input", "units": 8, "activation": "Linear", "dropout": 0.0},
                        {"name": "Hidden 01", "units": 24, "activation": "ReLU", "dropout": 0.15},
                        {"name": "Output", "units": 1, "activation": "Linear", "dropout": 0.0},
                    ],
                    "status": "draft",
                    "metrics": {},
                },
            )


def _insert_model(connection: sqlite3.Connection, model: dict[str, Any]) -> int:
    timestamp = _now()
    cursor = connection.execute(
        """
        INSERT INTO models (
            name, description, task_type, input_size, output_size, framework, optimizer,
            learning_rate, epochs, batch_size, seed, device, early_stopping_patience,
            augmentation, sequence_length, validation_ratio, test_ratio, user_id,
            dataset_id, dataset_path, feature_columns, target_column,
            layers_json, metrics_json, status, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            model["name"],
            model.get("description", ""),
            model["task_type"],
            model["input_size"],
            model["output_size"],
            model.get("framework", "PyTorch"),
            model["optimizer"],
            model["learning_rate"],
            model["epochs"],
            _field(model, "batch_size", 32),
            _field(model, "seed", -1),
            _field(model, "device", "Auto"),
            _field(model, "early_stopping_patience", 0),
            _field(model, "augmentation", 0.0),
            _field(model, "sequence_length", 1),
            _field(model, "validation_ratio", 0.15),
            _field(model, "test_ratio", 0.15),
            model.get("user_id"),
            model.get("dataset_id"),
            model.get("dataset_path"),
            json.dumps(model.get("feature_columns") or []),
            model.get("target_column"),
            json.dumps(model["layers"]),
            json.dumps(model.get("metrics", {})),
            model.get("status", "draft"),
            timestamp,
            timestamp,
        ),
    )
    return int(cursor.lastrowid)


def _stored_value(
    model: dict[str, Any], existing: dict[str, Any], field: str
) -> Any:
    """Valore di `field` nel formato in cui verrebbe salvato sul DB.

    Serve per confrontare correttamente i campi di training: `feature_columns`
    è una lista nel dict del modello ma una stringa JSON nella tabella.
    """

    if field == "feature_columns":
        if "feature_columns" in model:
            return json.dumps(model["feature_columns"] or [])
        return existing["feature_columns"] or "[]"
    return model.get(field, existing[field])


def _decode(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result["layers"] = json.loads(result.pop("layers_json") or "[]")
    result["metrics"] = json.loads(result.pop("metrics_json") or "{}")
    result["feature_columns"] = json.loads(result["feature_columns"] or "[]")
    return result


def list_models(db_path: Path, user_id: int | None = None) -> list[dict[str, Any]]:
    """Modelli ordinati per ultimo aggiornamento; con `user_id` solo i propri."""

    with _connect(db_path) as connection:
        if user_id is None:
            rows = connection.execute(
                "SELECT * FROM models ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM models WHERE user_id = ? "
                "ORDER BY updated_at DESC, id DESC",
                (user_id,),
            ).fetchall()
    return [_decode(row) for row in rows]


def get_model(db_path: Path, model_id: int) -> dict[str, Any] | None:
    with _connect(db_path) as connection:
        row = connection.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    return _decode(row) if row else None


def save_model(db_path: Path, model: dict[str, Any]) -> int:
    with _connect(db_path) as connection:
        if model.get("id"):
            existing = connection.execute(
                "SELECT * FROM models WHERE id = ?", (model["id"],)
            ).fetchone()
            new_layers = json.dumps(model["layers"])
            stale = existing is None or new_layers != existing["layers_json"]
            if existing is not None and not stale:
                stale = any(
                    _stored_value(model, existing, field) != existing[field]
                    for field in _TRAINING_FIELDS
                )
            # Se architettura o iperparametri cambiano, le metriche precedenti non
            # descrivono più il modello: si torna a "bozza" e si azzerano.
            connection.execute(
                """
                UPDATE models SET
                    name = ?, description = ?, task_type = ?, input_size = ?, output_size = ?,
                    framework = ?, optimizer = ?, learning_rate = ?, epochs = ?,
                    batch_size = ?, seed = ?, device = ?, early_stopping_patience = ?,
                    augmentation = ?, sequence_length = ?,
                    validation_ratio = ?, test_ratio = ?,
                    dataset_id = ?, dataset_path = ?, feature_columns = ?, target_column = ?,
                    layers_json = ?,
                    metrics_json = CASE WHEN ? THEN '{}' ELSE metrics_json END,
                    status = CASE WHEN ? THEN 'draft' ELSE status END,
                    updated_at = ?
                WHERE id = ? AND user_id IS ?
                """,
                (
                    model["name"],
                    model.get("description", ""),
                    model["task_type"],
                    model["input_size"],
                    model["output_size"],
                    model.get("framework", "PyTorch"),
                    model["optimizer"],
                    model["learning_rate"],
                    model["epochs"],
                    _field(model, "batch_size", 32),
                    _field(model, "seed", -1),
                    _field(model, "device", "Auto"),
                    _field(model, "early_stopping_patience", 0),
                    _field(model, "augmentation", 0.0),
                    _field(model, "sequence_length", 1),
                    _field(model, "validation_ratio", 0.15),
                    _field(model, "test_ratio", 0.15),
                    model.get("dataset_id", existing["dataset_id"]),
                    model.get("dataset_path", existing["dataset_path"]),
                    _stored_value(model, existing, "feature_columns"),
                    model.get("target_column", existing["target_column"]),
                    new_layers,
                    int(stale),
                    int(stale),
                    _now(),
                    model["id"],
                    model.get("user_id"),
                ),
            )
            return int(model["id"])
        return _insert_model(connection, model)


def save_training_result(
    db_path: Path, model_id: int, metrics: dict[str, Any]
) -> None:
    with _connect(db_path) as connection:
        connection.execute(
            """
            UPDATE models
            SET metrics_json = ?, status = 'trained', updated_at = ?
            WHERE id = ?
            """,
            (json.dumps(metrics), _now(), model_id),
        )


def record_training_run(
    db_path: Path,
    model: dict[str, Any],
    framework: str,
    metrics: dict[str, Any],
    checkpoint_path: str | None = None,
) -> int:
    """Registra un run in `training_runs` e aggiorna le metriche del modello.

    Restituisce l'id del nuovo run. `metrics_json` del modello conserva sempre
    l'ultima esecuzione; la cronologia completa resta in `training_runs`.
    `checkpoint_path` è il percorso del file di pesi salvato, se presente.
    """

    config = {key: model.get(key) for key in _RUN_CONFIG_FIELDS}
    timestamp = _now()
    with _connect(db_path) as connection:
        connection.execute(
            """
            UPDATE models
            SET metrics_json = ?, status = 'trained', updated_at = ?
            WHERE id = ?
            """,
            (json.dumps(metrics), timestamp, model["id"]),
        )
        cursor = connection.execute(
            """
            INSERT INTO training_runs
                (model_id, framework, config_json, metrics_json, checkpoint_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                model["id"],
                framework,
                json.dumps(config),
                json.dumps(metrics),
                checkpoint_path,
                timestamp,
            ),
        )
        run_id = int(cursor.lastrowid)
    return run_id


def list_training_runs(db_path: Path, model_id: int) -> list[dict[str, Any]]:
    """Run di un modello, dal più recente; config e metrics decodificati."""

    with _connect(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM training_runs WHERE model_id = ? ORDER BY id DESC",
            (model_id,),
        ).fetchall()
    runs = []
    for row in rows:
        run = dict(row)
        run["config"] = json.loads(run.pop("config_json") or "{}")
        run["metrics"] = json.loads(run.pop("metrics_json") or "{}")
        runs.append(run)
    return runs


def delete_model(db_path: Path, model_id: int) -> None:
    with _connect(db_path) as connection:
        connection.execute("DELETE FROM models WHERE id = ?", (model_id,))


def insert_dataset(
    db_path: Path,
    user_id: int,
    name: str,
    filename: str,
    rows_count: int,
    cols_count: int,
) -> int:
    """Registra un dataset CSV caricato da `user_id`; restituisce l'id."""

    with _connect(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO datasets (user_id, name, filename, rows_count, cols_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, name, filename, rows_count, cols_count, _now()),
        )
        return int(cursor.lastrowid)


def rename_dataset_file(db_path: Path, dataset_id: int, filename: str) -> None:
    """Imposta il nome file definitivo dopo il salvataggio su disco."""

    with _connect(db_path) as connection:
        connection.execute(
            "UPDATE datasets SET filename = ? WHERE id = ?",
            (filename, dataset_id),
        )


def list_datasets(db_path: Path, user_id: int) -> list[dict[str, Any]]:
    """Dataset di `user_id`, dal più recente."""

    with _connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT * FROM datasets WHERE user_id = ? ORDER BY id DESC
            """,
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_dataset(db_path: Path, dataset_id: int) -> dict[str, Any] | None:
    """Singolo dataset per id, o None se non esiste."""

    with _connect(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM datasets WHERE id = ?", (dataset_id,)
        ).fetchone()
    return dict(row) if row else None


def delete_dataset(db_path: Path, dataset_id: int) -> None:
    """Elimina la riga del dataset (il file lo gestisce `datasets.py`).

    I modelli che lo usano perdono il riferimento grazie a ON DELETE SET NULL.
    """

    with _connect(db_path) as connection:
        connection.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))


def enqueue_training_job(
    db_path: Path, model: dict[str, Any], framework: str
) -> int:
    """Accoda un job di training con lo snapshot completo del modello."""

    with _connect(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO training_jobs (model_id, model_json, framework, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (model["id"], json.dumps(model), framework, _now()),
        )
        job_id = int(cursor.lastrowid)
    return job_id


def claim_next_queued_job(db_path: Path) -> dict[str, Any] | None:
    """Prende in carico il job più vecchio in coda, marcandolo 'running'.

    L'UPDATE con subquery è atomico: due worker non possono prendere lo stesso
    job. Restituisce il job con `model` decodificato, oppure None.
    """

    with _connect(db_path) as connection:
        row = connection.execute(
            """
            UPDATE training_jobs
            SET status = 'running', started_at = ?
            WHERE id = (
                SELECT id FROM training_jobs WHERE status = 'queued' ORDER BY id LIMIT 1
            )
            RETURNING *
            """,
            (_now(),),
        ).fetchone()
    if row is None:
        return None
    job = dict(row)
    job["model"] = json.loads(job.pop("model_json"))
    return job


def list_training_jobs(db_path: Path, model_id: int) -> list[dict[str, Any]]:
    """Job di un modello, dal più recente."""

    with _connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT id, model_id, framework, status, current_epoch, total_epochs,
                   error, created_at, started_at, finished_at
            FROM training_jobs WHERE model_id = ? ORDER BY id DESC
            """,
            (model_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def list_finished_jobs(
    db_path: Path, user_id: int, limit: int = 20
) -> list[dict[str, Any]]:
    """Ultimi `limit` job terminati dei modelli di `user_id`, dal più recente.

    Include il nome del modello per le notifiche in app.
    """

    with _connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT j.id, j.model_id, j.framework, j.status, j.error,
                   j.finished_at, m.name AS model_name
            FROM training_jobs j
            JOIN models m ON m.id = j.model_id
            WHERE m.user_id = ? AND j.status IN ('completed', 'failed', 'cancelled')
            ORDER BY j.finished_at DESC, j.id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def update_job_progress(db_path: Path, job_id: int, epoch: int, total: int) -> None:
    with _connect(db_path) as connection:
        connection.execute(
            "UPDATE training_jobs SET current_epoch = ?, total_epochs = ? WHERE id = ?",
            (epoch, total, job_id),
        )


def finish_job(
    db_path: Path, job_id: int, status: str, error: str | None = None
) -> None:
    """Chiude un job in esecuzione; la clausola preserva lo stato 'cancelled'."""

    with _connect(db_path) as connection:
        connection.execute(
            """
            UPDATE training_jobs
            SET status = ?, error = ?, finished_at = ?
            WHERE id = ? AND status = 'running'
            """,
            (status, error, _now(), job_id),
        )


def cancel_job(db_path: Path, job_id: int) -> None:
    """Annulla un job in coda o in esecuzione (cooperativa, a fine epoca)."""

    with _connect(db_path) as connection:
        connection.execute(
            """
            UPDATE training_jobs SET status = 'cancelled', finished_at = ?
            WHERE id = ? AND status IN ('queued', 'running')
            """,
            (_now(), job_id),
        )


def job_is_cancelled(db_path: Path, job_id: int) -> bool:
    with _connect(db_path) as connection:
        row = connection.execute(
            "SELECT status FROM training_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    return row is not None and row["status"] == "cancelled"
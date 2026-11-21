"""Worker in background per i job di training accodati in `training_jobs`.

Un unico thread daemon per processo scandisce la coda: ogni job porta lo
snapshot del modello, quindi modifiche successive all'architettura non
alterano l'esecuzione. Il progresso è persistito su database a ogni epoca e
l'annullamento è cooperativo (controllato a fine epoca). Alla conclusione il
run è registrato in `training_runs` e i pesi finali sono salvati come
checkpoint in `data/checkpoints/` (`.pt` per PyTorch, `.keras` per
TensorFlow).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from datasets import checkpoint_file
from db import (
    claim_next_queued_job,
    finish_job,
    job_is_cancelled,
    record_training_run,
    update_job_progress,
)
from training import train_model

_POLL_SECONDS = 1.0


class TrainingCancelled(Exception):
    """Sollevata nel callback di progresso quando il job è stato annullato."""


def _run_job(db_path: Path, job: dict[str, Any]) -> None:
    model = job["model"]

    def on_progress(epoch: int, total: int, values: dict[str, float]) -> None:
        if job_is_cancelled(db_path, job["id"]):
            raise TrainingCancelled()
        update_job_progress(db_path, job["id"], epoch, total)

    try:
        # Il checkpoint (`.pt` / `.keras`) è salvato in `data/checkpoints/` e
        # il suo percorso registrato nel run, scaricabile dall'interfaccia.
        checkpoint = checkpoint_file(job["id"], job["framework"])
        history = train_model(
            model, job["framework"], on_progress, checkpoint_path=str(checkpoint)
        )
        record_training_run(
            db_path, model, job["framework"], history,
            checkpoint_path=str(checkpoint),
        )
        finish_job(db_path, job["id"], "completed")
    except TrainingCancelled:
        # Lo stato 'cancelled' è già nel DB: finish_job non lo sovrascrive.
        finish_job(db_path, job["id"], "cancelled")
    except Exception as error:  # noqa: BLE001 - l'errore va persistito, non propagato
        finish_job(db_path, job["id"], "failed", str(error))


def _worker_loop(db_path: Path) -> None:
    while True:
        job = claim_next_queued_job(db_path)
        if job is None:
            time.sleep(_POLL_SECONDS)
            continue
        _run_job(db_path, job)


def ensure_worker(db_path: Path) -> threading.Thread:
    """Avvia il worker daemon se non è già attivo; restituisce il thread."""

    existing = getattr(ensure_worker, "_thread", None)
    if existing is not None and existing.is_alive():
        return existing
    thread = threading.Thread(
        target=_worker_loop,
        args=(db_path,),
        daemon=True,
        name="training-worker",
    )
    thread.start()
    ensure_worker._thread = thread
    return thread


__all__ = ["ensure_worker", "TrainingCancelled"]

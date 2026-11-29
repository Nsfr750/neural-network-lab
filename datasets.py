"""Dataset CSV caricati dagli utenti e checkpoint dei training.

I file CSV sono salvati in ``data/datasets/`` e i checkpoint in
``data/checkpoints/``; su database restano solo metadati e nome file, così il
modulo resta portabile se la cartella dell'app viene spostata.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np

import db

APP_DIR = Path(__file__).parent
DATASETS_DIR = APP_DIR / "data" / "datasets"
CHECKPOINTS_DIR = APP_DIR / "data" / "checkpoints"

# Righe minime per poter costruire train/validation/test non vuoti.
MIN_ROWS = 5


def resolve_path(filename: str) -> Path:
    """Percorso assoluto di un CSV a partire dal nome file salvato sul DB."""

    return DATASETS_DIR / filename


def checkpoint_file(job_id: int, framework: str) -> Path:
    """Nome standard del checkpoint di un job: ``.pt`` PyTorch, ``.keras`` TF."""

    extension = "keras" if framework == "TensorFlow" else "pt"
    return CHECKPOINTS_DIR / f"job_{job_id}.{extension}"


def save_uploaded_csv(
    db_path: Path, original_name: str, content: bytes, user_id: int
) -> int:
    """Valida e salva un CSV caricato, registrando i metadati su database.

    Solleva ValueError se il file non è un CSV leggibile, è vuoto o ha meno di
    due colonne / `MIN_ROWS` righe.
    """

    import pandas as pd  # lazy: training.py deve restare importabile senza

    try:
        frame = pd.read_csv(io.BytesIO(content))
    except Exception as error:
        raise ValueError(f"Il file non è un CSV leggibile: {error}") from error
    if frame.empty:
        raise ValueError("Il CSV è vuoto.")
    if len(frame.columns) < 2:
        raise ValueError("Servono almeno due colonne: feature e target.")
    if len(frame) < MIN_ROWS:
        raise ValueError(f"Il CSV deve contenere almeno {MIN_ROWS} righe.")

    name = Path(original_name).stem.strip() or "dataset"
    dataset_id = db.insert_dataset(
        db_path, user_id, name, "pending", len(frame), len(frame.columns)
    )
    filename = f"dataset_{dataset_id}.csv"
    try:
        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        resolve_path(filename).write_bytes(content)
        db.rename_dataset_file(db_path, dataset_id, filename)
    except Exception:
        # Se la scrittura fallisce non lasciare righe orfane sul DB.
        db.delete_dataset(db_path, dataset_id)
        raise
    return dataset_id


def read_columns(filename: str) -> tuple[list[str], list[str]]:
    """Restituisce (tutte le colonne, colonne numeriche) del CSV."""

    import pandas as pd

    frame = pd.read_csv(resolve_path(filename), nrows=200)
    names = [str(column) for column in frame.columns]
    numeric = [
        name for name in names if pd.api.types.is_numeric_dtype(frame[name])
    ]
    return names, numeric


def preview(filename: str, rows: int = 5) -> pd.DataFrame:
    """Prime righe del CSV per l'anteprima nell'interfaccia.

    Le colonne `object` (valori di tipo misto) sono convertite a stringa:
    pyarrow non le convertirebbe e la tabella fallirebbe il rendering.
    """

    import pandas as pd

    frame = pd.read_csv(resolve_path(filename), nrows=rows)
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].astype(str)
    return frame


def count_classes(filename: str, column: str) -> int:
    """Numero di valori distinti della colonna target."""

    import pandas as pd

    frame = pd.read_csv(resolve_path(filename), usecols=[column])
    return int(frame[column].nunique())


def class_labels(filename: str, column: str) -> list[str]:
    """Etichette delle classi del target, nell'ordine dei codici di encoding."""

    import pandas as pd

    frame = pd.read_csv(resolve_path(filename), usecols=[column])
    categories = pd.Categorical(frame[column]).categories
    return [str(value) for value in categories]


def feature_categories(filename: str, columns: list[str]) -> dict[str, list[str] | None]:
    """Categorie delle feature non numeriche (None per quelle numeriche).

    Serve a riprodurre in inferenza lo stesso encoding one-hot del training.
    """

    import pandas as pd

    frame = pd.read_csv(resolve_path(filename), usecols=list(columns))
    categories: dict[str, list[str] | None] = {}
    for column in columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            categories[str(column)] = None
        else:
            categories[str(column)] = [
                str(value)
                for value in pd.Categorical(frame[column]).categories
            ]
    return categories


def feature_width(filename: str, feature_cols: list[str]) -> int:
    """Ampiezza dell'input dopo l'encoding one-hot delle colonne non numeriche."""

    return sum(
        1 if cats is None else len(cats)
        for cats in feature_categories(filename, feature_cols).values()
    )


def delete_dataset(db_path: Path, dataset_id: int) -> None:
    """Elimina metadati e file del dataset; i modelli perdono il riferimento."""

    row = db.get_dataset(db_path, dataset_id)
    db.delete_dataset(db_path, dataset_id)
    if row:
        resolve_path(row["filename"]).unlink(missing_ok=True)


def load_csv_dataset(
    model: dict[str, Any], kind: str
) -> tuple[np.ndarray, np.ndarray, dict[str, list[str] | None]]:
    """Feature, target e categorie dal CSV associato al modello.

    `kind` ('regression', 'binary', 'multiclass') decide l'encoding del target:
    float (n,1) per regressione e binario, indici int64 per il multiclasse.
    Le colonne feature non numeriche sono codificate one-hot; il terzo valore
    restituito mappa ogni colonna alle sue categorie (None per le numeriche) ed
    è riusato in inferenza per applicare lo stesso encoding.
    Solleva ValueError su colonne mancanti, target non numerico dove richiesto,
    valori mancanti o numero di classi/feature incoerente con il modello.
    """

    import pandas as pd

    frame = pd.read_csv(resolve_path(model["dataset_path"]))
    feature_cols = [str(c) for c in (model.get("feature_columns") or [])]
    target_col = str(model["target_column"])
    missing = [c for c in feature_cols + [target_col] if c not in frame.columns]
    if missing:
        raise ValueError(f"Colonne mancanti nel CSV: {', '.join(missing)}")
    if target_col in feature_cols:
        raise ValueError("Il target non può essere anche una feature.")
    if not feature_cols:
        raise ValueError("Nessuna colonna feature selezionata.")

    encoded_parts: list[np.ndarray] = []
    feature_cats: dict[str, list[str] | None] = {}
    for column in feature_cols:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            encoded_parts.append(
                pd.to_numeric(series, errors="coerce")
                .to_numpy(dtype="float32")
                .reshape(-1, 1)
            )
            feature_cats[column] = None
        else:
            categories = pd.Categorical(series)
            if (categories.codes < 0).any():
                raise ValueError(
                    f"La feature '{column}' contiene valori mancanti."
                )
            one_hot = np.zeros((len(frame), len(categories.categories)), dtype="float32")
            one_hot[np.arange(len(frame)), categories.codes] = 1.0
            encoded_parts.append(one_hot)
            feature_cats[column] = [str(v) for v in categories.categories]
    features = np.concatenate(encoded_parts, axis=1)
    if np.isnan(features).any():
        raise ValueError("Le feature contengono valori mancanti o non numerici.")
    if features.shape[1] != int(model["input_size"]):
        raise ValueError(
            f"Le feature codificate sono {features.shape[1]} ma il modello "
            f"ne prevede {model['input_size']}."
        )

    target = frame[target_col]
    if kind == "regression":
        targets = pd.to_numeric(target, errors="coerce").to_numpy(
            dtype="float32"
        ).reshape(-1, 1)
        if np.isnan(targets).any():
            raise ValueError("Il target di regressione deve essere numerico.")
    else:
        categories = pd.Categorical(target)
        n_classes = len(categories.categories)
        if (categories.codes < 0).any():
            raise ValueError("Il target contiene valori mancanti.")
        if kind == "binary":
            if n_classes != 2:
                raise ValueError(
                    f"Il target ha {n_classes} classi: il modello binario ne attende 2."
                )
            targets = categories.codes.astype("float32").reshape(-1, 1)
        else:
            expected = int(model["output_size"])
            if n_classes != expected:
                raise ValueError(
                    f"Il target ha {n_classes} classi ma il modello ne prevede {expected}."
                )
            targets = categories.codes.astype("int64")
    return features, targets, feature_cats


def zscore_params(
    features: np.ndarray, train_index: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Media e deviazione standard del training set, usate dallo z-score."""

    mean = features[train_index].mean(axis=0)
    std = features[train_index].std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return mean, std


def standardize(
    features: np.ndarray, train_index: np.ndarray
) -> np.ndarray:
    """Z-score con media/std del solo training set (evita data leakage)."""

    mean, std = zscore_params(features, train_index)
    return ((features - mean) / std).astype("float32")

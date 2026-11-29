"""Inferenza dai checkpoint salvati dai run di training.

La rete viene ricostruita dallo snapshot di configurazione del run
(`layers`, `input_size`, `output_size`, `task_type`) e i pesi vengono caricati
dal checkpoint (`.pt` per PyTorch, `.keras` per TensorFlow). Se il run era su
un CSV standardizzato, le feature in ingresso subiscono lo z-score con la
media/deviazione salvate nelle metriche del run, così la distribuzione
coincide con quella vista in training.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from training import (
    TrainingDependencyError,
    _torch_network,
    task_kind,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _apply_scaler(
    features: np.ndarray, metrics: dict[str, Any]
) -> np.ndarray:
    """Z-score del run sulle feature; identità se il run non lo registrava."""

    mean = metrics.get("scaler_mean")
    std = metrics.get("scaler_std")
    if mean is None or std is None:
        return features
    return (
        (features - np.asarray(mean, dtype="float32"))
        / np.asarray(std, dtype="float32")
    ).astype("float32")


def _torch_logits(
    config: dict[str, Any], checkpoint_path: Path, features: np.ndarray
) -> np.ndarray:
    try:
        import torch
    except ImportError as error:
        raise TrainingDependencyError(
            "PyTorch non è installato. Esegui: pip install torch"
        ) from error

    network = _torch_network(torch, config)
    try:
        state = torch.load(str(checkpoint_path), map_location="cpu")
        network.load_state_dict(state)
    except Exception as error:
        raise ValueError(
            "Il checkpoint non è compatibile con l'architettura del run: "
            f"{error}"
        ) from error
    network.eval()
    with torch.no_grad():
        outputs = network(torch.tensor(features))
    return outputs.cpu().numpy()


def _tensorflow_logits(
    config: dict[str, Any], checkpoint_path: Path, features: np.ndarray
) -> np.ndarray:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf
    except ImportError as error:
        raise TrainingDependencyError(
            "TensorFlow non è installato. Esegui: pip install tensorflow"
        ) from error

    try:
        network = tf.keras.models.load_model(str(checkpoint_path))
    except Exception as error:
        raise ValueError(f"Il checkpoint non è leggibile: {error}") from error
    expected_in = int(config["input_size"])
    expected_out = int(config["output_size"])
    if (
        int(network.input_shape[-1]) != expected_in
        or int(network.output_shape[-1]) != expected_out
    ):
        raise ValueError(
            "Il checkpoint atteso ha dimensioni "
            f"{network.input_shape[-1]}/{network.output_shape[-1]} ma il run "
            f"ne prevede {expected_in}/{expected_out}."
        )
    return np.asarray(network.predict(features, verbose=0))


def export_onnx_bytes(
    config: dict[str, Any], checkpoint_path: str | Path
) -> bytes:
    """Esporta i pesi di un checkpoint PyTorch in formato ONNX.

    L'input del grafo è `features` (batch, input_size) e l'output `logits`,
    entrambi con batch dinamico. Disponibile solo per i run PyTorch.
    """

    try:
        import torch
    except ImportError as error:
        raise TrainingDependencyError(
            "PyTorch non è installato. Esegui: pip install torch"
        ) from error
    try:
        import onnx  # noqa: F401
    except ImportError as error:
        raise TrainingDependencyError(
            "L'export ONNX richiede il pacchetto 'onnx'. Esegui: pip install onnx"
        ) from error

    network = _torch_network(torch, config)
    try:
        state = torch.load(str(checkpoint_path), map_location="cpu")
        network.load_state_dict(state)
    except Exception as error:
        raise ValueError(
            "Il checkpoint non è compatibile con l'architettura del run: "
            f"{error}"
        ) from error
    network.eval()
    import io
    import warnings

    buffer = io.BytesIO()
    dummy = torch.zeros(1, int(config["input_size"]))
    with warnings.catch_warnings():
        # dynamo=False usa l'exporter TorchScript: non richiede onnxscript.
        warnings.simplefilter("ignore")
        torch.onnx.export(
            network,
            dummy,
            buffer,
            dynamo=False,
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        )
    buffer.seek(0)
    return buffer.read()


def encode_feature_frame(
    frame: Any,
    categories: dict[str, list[str] | None],
) -> np.ndarray:
    """Codifica un dataframe grezzo secondo le categorie salvate nel run.

    Le colonne numeriche passano inalterate; quelle categoriche diventano
    one-hot nello stesso ordine del training. Solleva ValueError su colonne
    mancanti o valori mai visti in training.
    """

    import pandas as pd

    parts: list[np.ndarray] = []
    for column, cats in categories.items():
        if column not in frame.columns:
            raise ValueError(f"Colonna mancante nel CSV: {column}")
        series = frame[column]
        if cats is None:
            values = pd.to_numeric(series, errors="coerce").to_numpy(
                dtype="float32"
            )
            parts.append(values.reshape(-1, 1))
        else:
            lookup = {value: index for index, value in enumerate(cats)}
            unknown = sorted({str(v) for v in series if str(v) not in lookup})
            if unknown:
                raise ValueError(
                    f"La colonna '{column}' contiene valori mai visti in "
                    f"training: {', '.join(unknown)}"
                )
            one_hot = np.zeros((len(series), len(cats)), dtype="float32")
            codes = series.map(lambda v: lookup[str(v)]).to_numpy()
            one_hot[np.arange(len(series)), codes] = 1.0
            parts.append(one_hot)
    return np.concatenate(parts, axis=1)


def encode_feature_row(
    values: list[Any],
    categories: dict[str, list[str] | None],
) -> np.ndarray:
    """Codifica una riga di valori grezzi (uno per feature) come float32.

    Per le feature categoriche il valore deve essere una delle categorie del
    run e viene espanso in one-hot.
    """

    row: list[float] = []
    for (column, cats), value in zip(categories.items(), values):
        if cats is None:
            row.append(float(value))
        else:
            if str(value) not in cats:
                raise ValueError(
                    f"'{value}' non è una categoria di '{column}'."
                )
            row.extend(1.0 if str(value) == cat else 0.0 for cat in cats)
    return np.asarray([row], dtype="float32")


def predict(
    config: dict[str, Any],
    framework: str,
    checkpoint_path: str | Path,
    features: np.ndarray,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Previsioni su `features` (una riga per campione) dal checkpoint di un run.

    `config` è lo snapshot del run; `metrics` fornisce scaler z-score e nomi
    delle classi, se il run li ha registrati. Ritorna `kind` ('regression',
    'binary', 'multiclass'), i logit grezzi (`raw`), le probabilità per la
    classificazione (`probabilities`), le classi predette (`predictions`) e le
    etichette originali (`labels`) quando disponibili.
    """

    metrics = metrics or {}
    rows = np.asarray(features, dtype="float32")
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    expected = int(config["input_size"])
    if rows.shape[1] != expected:
        raise ValueError(
            f"Le feature in ingresso sono {rows.shape[1]} ma il modello "
            f"ne attende {expected}."
        )
    if np.isnan(rows).any():
        raise ValueError(
            "Le feature contengono valori mancanti o non numerici."
        )
    rows = _apply_scaler(rows, metrics)

    path = Path(str(checkpoint_path))
    if framework == "TensorFlow":
        logits = _tensorflow_logits(config, path, rows)
    else:
        logits = _torch_logits(config, path, rows)

    kind = task_kind(config)
    class_labels = [str(v) for v in (metrics.get("class_labels") or [])]
    result: dict[str, Any] = {
        "kind": kind,
        "raw": logits,
        "probabilities": None,
        "labels": None,
    }
    if kind == "regression":
        result["predictions"] = logits
    elif kind == "binary":
        probabilities = _sigmoid(logits.reshape(-1)).astype("float32")
        result["probabilities"] = probabilities
        result["predictions"] = (probabilities > 0.5).astype("int64")
    else:
        probabilities = _softmax(logits).astype("float32")
        result["probabilities"] = probabilities
        result["predictions"] = probabilities.argmax(axis=1).astype("int64")
    if kind != "regression" and class_labels:
        result["labels"] = [
            class_labels[int(p)] if int(p) < len(class_labels) else str(p)
            for p in result["predictions"]
        ]
    return result

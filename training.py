from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

import datasets

# Dimensione predefinita dei mini-batch, usata quando il modello non imposta
# un campo `batch_size` (in ogni caso limitato da max(1, ...) in _batch_size).
DEFAULT_BATCH_SIZE = 32

# Quote predefinite della ripartizione del dataset sintetico: la parte di
# training è il complemento a 1 di validation + test.
DEFAULT_VALIDATION_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15
# Quota minima riservata al training set.
MIN_TRAIN_RATIO = 0.10

# "Previsione" è trattata come regressione su valori continui; "Rilevamento anomalie"
# come classificazione (normale / anomalo con output_size=1 o 2, oppure multiclasse).
REGRESSION_TASKS = {"Regressione", "Previsione"}

# Tipi di layer gestibili nell'editor oltre al Dense. Conv1D e LSTM lavorano su
# input riorganizzato come sequenza di `sequence_length` passi.
LAYER_TYPES = ("Dense", "Conv1D", "LSTM")
SEQUENCE_LAYER_TYPES = {"Conv1D", "LSTM"}


class TrainingDependencyError(RuntimeError):
    """Raised when the selected deep-learning framework is unavailable."""


TrainingCallback = Callable[[int, int, dict[str, float]], None]


def task_kind(model: dict[str, Any]) -> str:
    """Restituisce 'regression', 'binary' oppure 'multiclass'."""

    if model["task_type"] in REGRESSION_TASKS:
        return "regression"
    return "binary" if int(model["output_size"]) == 1 else "multiclass"


def _seed(model: dict[str, Any]) -> int:
    """Seed del modello: valori negativi (o mancanti) derivano uno seed dall'id."""

    seed = model.get("seed")
    if seed is None or int(seed) < 0:
        return 42 + int(model.get("id") or 0)
    return int(seed)


def _batch_size(model: dict[str, Any]) -> int:
    return max(1, int(model.get("batch_size") or DEFAULT_BATCH_SIZE))


def _early_stopping_patience(model: dict[str, Any]) -> int:
    """Epoche senza migliorare la validation loss prima di fermarsi (0 = mai)."""

    return max(0, int(model.get("early_stopping_patience") or 0))


def _ratio(model: dict[str, Any], key: str, default: float) -> float:
    """Legge una quota di split dal modello; i valori negativi sono portati a 0."""

    value = model.get(key)
    return default if value is None else max(0.0, float(value))


def _split_ratios(model: dict[str, Any]) -> tuple[float, float, float]:
    """Quote (train, validation, test); il training è il resto di validation+test."""

    val = _ratio(model, "validation_ratio", DEFAULT_VALIDATION_RATIO)
    test = _ratio(model, "test_ratio", DEFAULT_TEST_RATIO)
    return 1.0 - val - test, val, test


def _sequence_length(model: dict[str, Any]) -> int:
    """Lunghezza della sequenza di input (1 = input piatto)."""

    return max(1, int(model.get("sequence_length") or 1))


def _has_sequence_layers(model: dict[str, Any]) -> bool:
    """True se i layer nascosti includono tipi sequenziali (Conv1D/LSTM)."""

    return any(
        str(layer.get("type") or "Dense") in SEQUENCE_LAYER_TYPES
        for layer in (model.get("layers") or [])[1:-1]
    )


def _validate(model: dict[str, Any]) -> None:
    if int(model["input_size"]) < 1 or int(model["output_size"]) < 1:
        raise ValueError("Le dimensioni di input e output devono essere almeno 1.")
    if int(model["epochs"]) < 1:
        raise ValueError("Servono almeno 1 epoca di training.")
    seq_len = _sequence_length(model)
    if seq_len > 1 and int(model["input_size"]) % seq_len:
        raise ValueError(
            "Le feature in ingresso devono essere divisibili per la "
            "sequence length."
        )
    if _has_sequence_layers(model) and seq_len < 2:
        raise ValueError(
            "I layer Conv1D/LSTM richiedono una sequence length di almeno 2."
        )
    train_ratio, val_ratio, _ = _split_ratios(model)
    if train_ratio < MIN_TRAIN_RATIO or val_ratio <= 0:
        raise ValueError(
            "La ripartizione deve lasciare almeno il "
            f"{MIN_TRAIN_RATIO:.0%} al training set e una validation non vuota."
        )
    if model.get("dataset_id"):
        if not model.get("dataset_path"):
            raise ValueError(
                "Il modello usa un dataset CSV ma manca il nome del file."
            )
        if not model.get("feature_columns"):
            raise ValueError("Seleziona almeno una colonna feature del dataset.")
        if not model.get("target_column"):
            raise ValueError("Seleziona la colonna target del dataset.")
        if not datasets.resolve_path(model["dataset_path"]).exists():
            raise ValueError("Il file CSV del dataset non è più disponibile.")


def _dataset(model: dict[str, Any]) -> dict[str, np.ndarray]:
    """Dataset del modello ripartito in train/validation/test.

    Se il modello è legato a un dataset CSV i dati vengono caricati da file e
    standardizzati con media/deviazione del solo training set; altrimenti sono
    generati sinteticamente. Le righe vengono mescolate una volta con il seed
    del modello prima dello split, così la suddivisione è riproducibile.
    Le chiavi restituite sono `x_train`, `x_val`, `x_test` e le corrispondenti
    `y_*`; `x_test`/`y_test` possono essere vuoti se la quota di test è zero.
    """

    kind = task_kind(model)
    from_csv = bool(model.get("dataset_id"))
    feature_cats: dict[str, list[str] | None] = {}
    if from_csv:
        features, targets, feature_cats = datasets.load_csv_dataset(model, kind)
    else:
        rng = np.random.default_rng(_seed(model))
        rows = 192
        input_size = int(model["input_size"])
        output_size = int(model["output_size"])
        features = rng.normal(0.0, 1.0, size=(rows, input_size)).astype("float32")
        signal = features[:, : min(3, input_size)].sum(axis=1)

        if kind == "regression":
            # Un bersaglio per ogni output, così la forma coincide sempre con (righe, output_size).
            columns = [
                0.75 * features[:, column % input_size]
                - 0.35 * features[:, (column + 1) % input_size]
                + 0.1 * np.sin(signal)
                + rng.normal(0.0, 0.08, rows)
                for column in range(output_size)
            ]
            targets = np.stack(columns, axis=1).astype("float32")
        elif kind == "binary":
            targets = (signal > 0).astype("float32").reshape(-1, 1)
        else:
            thresholds = np.quantile(
                signal, np.linspace(0.0, 1.0, output_size + 1)[1:-1]
            )
            targets = np.digitize(signal, thresholds).astype("int64")

    rows = features.shape[0]
    order = np.random.default_rng(_seed(model)).permutation(rows)
    train_ratio, val_ratio, test_ratio = _split_ratios(model)
    train_end = int(rows * train_ratio)
    # Con quota di test zero le righe rimaste dal troncamento vanno alla
    # validation, non a un test set che dovrebbe essere vuoto.
    val_end = rows if test_ratio <= 0 else train_end + int(rows * val_ratio)
    train_idx, val_idx, test_idx = order[:train_end], order[train_end:val_end], order[val_end:]
    if not len(train_idx) or not len(val_idx):
        raise ValueError(
            "Il dataset è troppo piccolo per la ripartizione configurata."
        )
    # Z-score calcolato solo sul training set: niente leakage dal test.
    # Media/std sono conservate nel risultato per applicare la stessa
    # trasformazione in inferenza, insieme ai nomi delle classi del target.
    mean, std = (
        datasets.zscore_params(features, train_idx) if from_csv else (None, None)
    )
    if from_csv:
        features = ((features - mean) / std).astype("float32")
    result = {
        "x_train": features[train_idx],
        "x_val": features[val_idx],
        "x_test": features[test_idx],
        "y_train": targets[train_idx],
        "y_val": targets[val_idx],
        "y_test": targets[test_idx],
    }
    if from_csv:
        result["scaler_mean"] = mean
        result["scaler_std"] = std
        result["feature_categories"] = feature_cats
        if kind != "regression":
            result["class_labels"] = datasets.class_labels(
                model["dataset_path"], str(model["target_column"])
            )
    return result


def _dataset_metadata(data: dict[str, Any]) -> dict[str, Any]:
    """Metadati serializzabili del dataset (scaler z-score, nomi delle classi).

    Vengono allegati alle metriche del run: l'inferenza li usa per riprodurre
    la standardizzazione del training e per mostrare le etichette originali.
    """

    metadata: dict[str, Any] = {}
    for key in ("scaler_mean", "scaler_std", "class_labels", "feature_categories"):
        if key in data:
            value = data[key]
            if isinstance(value, dict):
                metadata[key] = value
            elif hasattr(value, "tolist"):
                metadata[key] = value.tolist()
            else:
                metadata[key] = list(value)
    return metadata


def _validate_resume(model: dict[str, Any], framework: str) -> Path | None:
    """Percorso del checkpoint da cui riprendere i pesi, o None.

    Solleva ValueError se il file non esiste più o l'estensione non corrisponde
    al framework richiesto (`.pt` PyTorch, `.keras` TensorFlow).
    """

    resume = model.get("resume_from")
    if not resume:
        return None
    path = Path(str(resume))
    expected = ".keras" if framework == "TensorFlow" else ".pt"
    if not path.exists():
        raise ValueError(
            f"Il checkpoint di partenza non esiste più: {path.name}"
        )
    if path.suffix != expected:
        raise ValueError(
            f"Il checkpoint {path.name} non è compatibile con {framework} "
            f"(estensione attesa {expected})."
        )
    return path


def _layer_specs(
    model: dict[str, Any],
) -> list[tuple[str, int, int, str, float]]:
    """Specifiche (tipo, ingresso, neuroni, attivazione, dropout) dei layer.

    Convenzione dell'editor: il primo layer descrive l'ingresso (la sua dimensione è
    `input_size`) e l'ultimo l'uscita (dimensione `output_size`). Solo i layer
    intermedi diventano layer nascosti. Il layer di uscita produce sempre logit: Softmax
    e Sigmoid vengono applicati dalla funzione di loss, quindi la sua attivazione
    salvata non modifica la rete. Con `sequence_length` > 1 i layer vedono
    `input_size / sequence_length` feature per passo.
    """

    layers = list(model.get("layers") or [])
    seq_len = _sequence_length(model)
    previous = int(model["input_size"]) // seq_len
    specs: list[tuple[str, int, int, str, float]] = []
    for layer in layers[1:-1]:
        units = max(1, int(layer.get("units", previous)))
        specs.append(
            (
                str(layer.get("type") or "Dense"),
                previous,
                units,
                str(layer.get("activation", "ReLU")),
                float(layer.get("dropout", 0.0)),
            )
        )
        previous = units
    specs.append(("Dense", previous, int(model["output_size"]), "Linear", 0.0))
    return specs


def _activation_torch(torch: Any, name: str) -> Any:
    return {
        "ReLU": torch.nn.ReLU(),
        "Sigmoid": torch.nn.Sigmoid(),
        "Tanh": torch.nn.Tanh(),
        "GELU": torch.nn.GELU(),
        "Softmax": torch.nn.Softmax(dim=1),
        "Linear": torch.nn.Identity(),
    }.get(name, torch.nn.ReLU())


def _activation_tensorflow(tf: Any, name: str) -> Any:
    return {
        "ReLU": tf.keras.layers.ReLU(),
        "Sigmoid": tf.keras.layers.Activation("sigmoid"),
        "Tanh": tf.keras.layers.Activation("tanh"),
        "GELU": tf.keras.layers.Activation("gelu"),
        "Softmax": tf.keras.layers.Softmax(),
        "Linear": tf.keras.layers.Activation("linear"),
    }.get(name, tf.keras.layers.ReLU())


def _classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> dict[str, Any]:
    """Matrice di confusione e precision/recall/F1 (media macro sulle classi).

    Le classi assenti dal test set contribuiscono con 0 alla media macro:
    è una scelta conservativa che non gonfia le metriche.
    """

    true = np.asarray(y_true).reshape(-1).astype("int64")
    pred = np.asarray(y_pred).reshape(-1).astype("int64")
    matrix = np.zeros((num_classes, num_classes), dtype="int64")
    for t, p in zip(true, pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            matrix[t, p] += 1
    precisions, recalls, f1s = [], [], []
    for cls in range(num_classes):
        tp = int(matrix[cls, cls])
        predicted = int(matrix[:, cls].sum())
        actual = int(matrix[cls, :].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return {
        "confusion_matrix": matrix.tolist(),
        "precision": [round(float(np.mean(precisions)), 5)],
        "recall": [round(float(np.mean(recalls)), 5)],
        "f1": [round(float(np.mean(f1s)), 5)],
    }


def _torch_evaluate(
    torch: Any, network: Any, x: Any, y: Any, loss_function: Any, kind: str
) -> tuple[float, float]:
    """Loss e accuracy su un intero set, in modalità eval (dropout disattivato)."""

    network.eval()
    with torch.no_grad():
        outputs = network(x)
        loss = float(loss_function(outputs, y).item())
        if kind == "regression":
            accuracy = 1.0 / (1.0 + torch.mean(torch.abs(outputs - y)).item())
        elif kind == "binary":
            accuracy = ((torch.sigmoid(outputs) > 0.5).float() == y).float().mean().item()
        else:
            accuracy = (outputs.argmax(dim=1) == y).float().mean().item()
    return loss, float(accuracy)


def _torch_classes(torch: Any, network: Any, x: Any, kind: str) -> np.ndarray:
    """Classi predette su un intero set (binario o multiclasse), come array NumPy."""

    network.eval()
    with torch.no_grad():
        outputs = network(x)
        if kind == "binary":
            preds = (torch.sigmoid(outputs) > 0.5).long()
        else:
            preds = outputs.argmax(dim=1)
    return preds.reshape(-1).cpu().numpy()


def _torch_network(torch: Any, model: dict[str, Any]) -> Any:
    """Rete PyTorch dalle specifiche del modello.

    Per architetture solo-Dense con input piatto restituisce una Sequential,
    identica a quella dei checkpoint già salvati. Con `sequence_length` > 1 o
    layer Conv1D/LSTM costruisce un modulo che riorganizza l'ingresso in
    (batch, passi, feature_per_passo), applica i layer per passo e riduce la
    sequenza con media temporale prima dell'uscita.
    """

    specs = _layer_specs(model)
    seq_len = _sequence_length(model)
    input_size = int(model["input_size"])
    if seq_len == 1 and all(kind == "Dense" for kind, *_ in specs):
        network_layers: list[Any] = []
        for index, (_, in_size, units, activation, dropout) in enumerate(specs):
            network_layers.append(torch.nn.Linear(in_size, units))
            if index < len(specs) - 1:
                network_layers.append(_activation_torch(torch, activation))
                if dropout > 0:
                    network_layers.append(torch.nn.Dropout(dropout))
        return torch.nn.Sequential(*network_layers)

    class _SequenceNet(torch.nn.Module):
        """MLP con layer sequenziali: Conv1D/LSTM tengono la forma (B, S, U).

        I layer Dense lavorano per passo (Linear sull'ultima dimensione). Prima
        dell'uscita, se il tensore è ancora 3D, la sequenza è ridotta con media
        temporale: stessa semantica del ramo Keras (GlobalAveragePooling1D).
        """

        def __init__(self) -> None:
            super().__init__()
            self.seq_len = seq_len
            self.input_size = input_size
            self.body = torch.nn.ModuleList()
            self.output_index = 0
            for index, (kind, in_size, units, activation, dropout) in enumerate(specs):
                if kind == "Conv1D":
                    self.body.append(torch.nn.Conv1d(in_size, units, 3, padding=1))
                elif kind == "LSTM":
                    self.body.append(
                        torch.nn.LSTM(in_size, units, batch_first=True)
                    )
                else:
                    self.body.append(torch.nn.Linear(in_size, units))
                    self.output_index = len(self.body) - 1
                if index < len(specs) - 1:
                    self.body.append(_activation_torch(torch, activation))
                    if dropout > 0:
                        self.body.append(torch.nn.Dropout(dropout))

        def forward(self, x: Any) -> Any:
            if self.seq_len > 1:
                x = x.view(
                    x.shape[0], self.seq_len, self.input_size // self.seq_len
                )
            for index, layer in enumerate(self.body):
                if isinstance(layer, torch.nn.Conv1d):
                    x = layer(x.transpose(1, 2)).transpose(1, 2)
                elif isinstance(layer, torch.nn.LSTM):
                    x, _ = layer(x)
                elif isinstance(layer, torch.nn.Linear):
                    if index == self.output_index and x.dim() == 3:
                        x = x.mean(dim=1)
                    x = layer(x)
                else:
                    x = layer(x)
            return x

    return _SequenceNet()


def _augment_train(model: dict[str, Any], data: dict[str, np.ndarray], seed: int) -> None:
    """Rumore gaussiano sul training set (data augmentation tabellare).

    Il livello `augmentation` del modello è la deviazione standard del rumore;
    0 = disattivato. Validation e test restano puliti.
    """

    level = float(model.get("augmentation") or 0.0)
    if level <= 0:
        return
    rng = np.random.default_rng(seed + 7919)
    data["x_train"] = (
        data["x_train"] + rng.normal(0.0, level, data["x_train"].shape)
    ).astype("float32")


def _torch_device(torch: Any, model: dict[str, Any]) -> Any:
    """Risolve il device richiesto: 'Auto' usa la GPU se disponibile."""

    requested = str(model.get("device") or "Auto").lower()
    if requested == "gpu":
        if not torch.cuda.is_available():
            raise ValueError(
                "Device GPU richiesto ma CUDA non è disponibile: usa 'Auto' o 'CPU'."
            )
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _torch_training(
    model: dict[str, Any],
    callback: TrainingCallback | None,
    checkpoint_path: str | None = None,
) -> dict[str, Any]:
    try:
        import torch
    except ImportError as error:
        raise TrainingDependencyError(
            "PyTorch non è installato. Esegui: pip install torch"
        ) from error

    _validate(model)
    seed = _seed(model)
    torch.manual_seed(seed)
    kind = task_kind(model)
    data = _dataset(model)
    _augment_train(model, data, seed)
    device = _torch_device(torch, model)

    network = _torch_network(torch, model).to(device)
    resume = _validate_resume(model, "PyTorch")
    if resume is not None:
        try:
            state = torch.load(str(resume), map_location=device)
            network.load_state_dict(state)
        except Exception as error:
            raise ValueError(
                "Il checkpoint di partenza non è compatibile con "
                f"l'architettura del modello: {error}"
            ) from error

    optimizer_type = {
        "Adam": torch.optim.Adam,
        "SGD": torch.optim.SGD,
        "RMSprop": torch.optim.RMSprop,
        "Adagrad": torch.optim.Adagrad,
    }.get(model["optimizer"], torch.optim.Adam)
    optimizer = optimizer_type(network.parameters(), lr=float(model["learning_rate"]))
    loss_function = (
        torch.nn.MSELoss()
        if kind == "regression"
        else torch.nn.BCEWithLogitsLoss()
        if kind == "binary"
        else torch.nn.CrossEntropyLoss()
    )

    target_dtype = torch.long if kind == "multiclass" else torch.float32
    train_x = torch.tensor(data["x_train"], device=device)
    val_x = torch.tensor(data["x_val"], device=device)
    train_y = torch.tensor(data["y_train"]).to(target_dtype).to(device)
    val_y = torch.tensor(data["y_val"]).to(target_dtype).to(device)

    batch_size = _batch_size(model)
    patience = _early_stopping_patience(model)
    generator = torch.Generator().manual_seed(seed)
    samples = train_x.shape[0]
    history: dict[str, Any] = {
        "loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []
    }
    total_epochs = int(model["epochs"])
    best_val_loss = float("inf")
    best_state: dict[str, Any] | None = None
    stale_epochs = 0
    for epoch in range(total_epochs):
        network.train()
        order = torch.randperm(samples, generator=generator)
        for start in range(0, samples, batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad()
            loss = loss_function(network(train_x[batch]), train_y[batch])
            loss.backward()
            optimizer.step()

        train_loss, train_accuracy = _torch_evaluate(
            torch, network, train_x, train_y, loss_function, kind
        )
        val_loss, val_accuracy = _torch_evaluate(
            torch, network, val_x, val_y, loss_function, kind
        )
        values = {
            "loss": train_loss,
            "accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }
        for key, value in values.items():
            history[key].append(round(value, 5))
        if callback:
            callback(epoch + 1, total_epochs, values)
        if patience:
            # Early stopping sulla validation loss: salva i pesi migliori e
            # interrompe dopo `patience` epoche consecutive senza miglioramenti.
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {
                    name: value.clone() for name, value in network.state_dict().items()
                }
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break
    if best_state is not None:
        # Il test set valuta i pesi migliori, non quelli dell'ultima epoca.
        network.load_state_dict(best_state)

    if data["x_test"].shape[0]:
        test_x = torch.tensor(data["x_test"], device=device)
        test_y = torch.tensor(data["y_test"]).to(target_dtype).to(device)
        test_loss, test_accuracy = _torch_evaluate(
            torch, network, test_x, test_y, loss_function, kind
        )
        history["test_loss"] = [round(test_loss, 5)]
        history["test_accuracy"] = [round(test_accuracy, 5)]
        if kind != "regression":
            # Matrice di confusione e precision/recall/F1 solo per classificazione.
            num_classes = int(model["output_size"]) if kind == "multiclass" else 2
            y_pred = _torch_classes(torch, network, test_x, kind)
            history.update(_classification_report(data["y_test"], y_pred, num_classes))
    if checkpoint_path:
        # Salva lo state_dict dopo il ripristino dei pesi migliori.
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(network.state_dict(), str(checkpoint_path))
    history.update(_dataset_metadata(data))
    return history


def _tensorflow_evaluate(
    tf: Any, network: Any, x: np.ndarray, y: np.ndarray, loss_function: Any, kind: str
) -> tuple[float, float]:
    outputs = network(tf.convert_to_tensor(x), training=False)
    targets = tf.convert_to_tensor(y)
    loss = float(loss_function(targets, outputs))
    if kind == "regression":
        accuracy = float(1.0 / (1.0 + tf.reduce_mean(tf.abs(outputs - targets))))
    elif kind == "binary":
        predicted = tf.cast(tf.sigmoid(outputs) > 0.5, tf.float32)
        accuracy = float(tf.reduce_mean(tf.cast(tf.equal(predicted, targets), tf.float32)))
    else:
        accuracy = float(
            tf.reduce_mean(
                tf.cast(
                    tf.equal(tf.argmax(outputs, axis=1), tf.cast(targets, tf.int64)),
                    tf.float32,
                )
            )
        )
    return loss, accuracy


def _tensorflow_classes(tf: Any, network: Any, x: np.ndarray, kind: str) -> np.ndarray:
    """Classi predette su un intero set (binario o multiclasse), come array NumPy."""

    outputs = network(tf.convert_to_tensor(x), training=False)
    if kind == "binary":
        preds = tf.cast(tf.sigmoid(outputs) > 0.5, tf.int64)
    else:
        preds = tf.argmax(outputs, axis=1, output_type=tf.int64)
    return preds.numpy().reshape(-1)


def _tensorflow_device(tf: Any, model: dict[str, Any]) -> str:
    """Device logico ('/CPU:0' o '/GPU:0'); 'Auto' usa la GPU se disponibile."""

    requested = str(model.get("device") or "Auto").lower()
    has_gpu = bool(tf.config.list_physical_devices("GPU"))
    if requested == "gpu":
        if not has_gpu:
            raise ValueError(
                "Device GPU richiesto ma nessuna GPU è disponibile: usa 'Auto' o 'CPU'."
            )
        return "/GPU:0"
    if requested == "cpu":
        return "/CPU:0"
    return "/GPU:0" if has_gpu else "/CPU:0"


def _tensorflow_network(tf: Any, model: dict[str, Any]) -> Any:
    """Rete Keras (Sequential) dalle specifiche del modello.

    Con `sequence_length` > 1 o layer Conv1D/LSTM l'ingresso piatto viene
    riorganizzato in (passi, feature_per_passo) da un layer Reshape, i layer
    lavorano per passo e GlobalAveragePooling1D riduce la sequenza prima
    dell'uscita (stessa semantica del ramo PyTorch).
    """

    specs = _layer_specs(model)
    seq_len = _sequence_length(model)
    input_size = int(model["input_size"])
    if seq_len == 1 and all(kind == "Dense" for kind, *_ in specs):
        network_layers: list[Any] = [tf.keras.layers.Input(shape=(specs[0][1],))]
        for index, (_, _, units, activation, dropout) in enumerate(specs):
            network_layers.append(tf.keras.layers.Dense(units))
            if index < len(specs) - 1:
                network_layers.append(_activation_tensorflow(tf, activation))
                if dropout > 0:
                    network_layers.append(tf.keras.layers.Dropout(dropout))
        return tf.keras.Sequential(network_layers)

    network_layers = [
        tf.keras.layers.Input(shape=(input_size,)),
        tf.keras.layers.Reshape((seq_len, input_size // seq_len)),
    ]
    for kind, _, units, activation, dropout in specs[:-1]:
        if kind == "Conv1D":
            network_layers.append(tf.keras.layers.Conv1D(units, 3, padding="same"))
        elif kind == "LSTM":
            network_layers.append(
                tf.keras.layers.LSTM(units, return_sequences=True)
            )
        else:
            network_layers.append(tf.keras.layers.Dense(units))
        network_layers.append(_activation_tensorflow(tf, activation))
        if dropout > 0:
            network_layers.append(tf.keras.layers.Dropout(dropout))
    network_layers.append(tf.keras.layers.GlobalAveragePooling1D())
    network_layers.append(tf.keras.layers.Dense(specs[-1][2]))
    return tf.keras.Sequential(network_layers)


def _tensorflow_training(
    model: dict[str, Any],
    callback: TrainingCallback | None,
    checkpoint_path: str | None = None,
) -> dict[str, Any]:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf
    except ImportError as error:
        raise TrainingDependencyError(
            "TensorFlow non è installato. Esegui: pip install tensorflow"
        ) from error

    _validate(model)
    seed = _seed(model)
    tf.keras.utils.set_random_seed(seed)
    kind = task_kind(model)
    data = _dataset(model)
    _augment_train(model, data, seed)
    tf_device = _tensorflow_device(tf, model)

    network = _tensorflow_network(tf, model)
    resume = _validate_resume(model, "TensorFlow")
    if resume is not None:
        # Il .keras contiene il modello completo: i pesi vengono copiati nella
        # rete appena costruita, che mantiene ottimizzatore e config attuali.
        try:
            loaded = tf.keras.models.load_model(str(resume))
            network.set_weights(loaded.get_weights())
        except Exception as error:
            raise ValueError(
                "Il checkpoint di partenza non è compatibile con "
                f"l'architettura del modello: {error}"
            ) from error

    optimizer_type = {
        "Adam": tf.keras.optimizers.Adam,
        "SGD": tf.keras.optimizers.SGD,
        "RMSprop": tf.keras.optimizers.RMSprop,
        "Adagrad": tf.keras.optimizers.Adagrad,
    }.get(model["optimizer"], tf.keras.optimizers.Adam)
    optimizer = optimizer_type(learning_rate=float(model["learning_rate"]))
    loss_function = (
        tf.keras.losses.MeanSquaredError()
        if kind == "regression"
        else tf.keras.losses.BinaryCrossentropy(from_logits=True)
        if kind == "binary"
        else tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    )

    batch_size = _batch_size(model)
    patience = _early_stopping_patience(model)
    shuffler = np.random.default_rng(seed)
    samples = data["x_train"].shape[0]
    history: dict[str, Any] = {
        "loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []
    }
    total_epochs = int(model["epochs"])
    best_val_loss = float("inf")
    best_weights: list[Any] | None = None
    stale_epochs = 0
    with tf.device(tf_device):
        for epoch in range(total_epochs):
            order = shuffler.permutation(samples)
            for start in range(0, samples, batch_size):
                batch = order[start : start + batch_size]
                with tf.GradientTape() as tape:
                    predictions = network(
                        tf.convert_to_tensor(data["x_train"][batch]), training=True
                    )
                    loss = loss_function(
                        tf.convert_to_tensor(data["y_train"][batch]), predictions
                    )
                gradients = tape.gradient(loss, network.trainable_variables)
                optimizer.apply_gradients(zip(gradients, network.trainable_variables))

            train_loss, train_accuracy = _tensorflow_evaluate(
                tf, network, data["x_train"], data["y_train"], loss_function, kind
            )
            val_loss, val_accuracy = _tensorflow_evaluate(
                tf, network, data["x_val"], data["y_val"], loss_function, kind
            )
            values = {
                "loss": train_loss,
                "accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
            for key, value in values.items():
                history[key].append(round(value, 5))
            if callback:
                callback(epoch + 1, total_epochs, values)
            if patience:
                # Early stopping sulla validation loss: salva i pesi migliori e
                # interrompe dopo `patience` epoche senza miglioramenti.
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_weights = network.get_weights()
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= patience:
                        break
    if best_weights is not None:
        # Il test set valuta i pesi migliori, non quelli dell'ultima epoca.
        network.set_weights(best_weights)

    if data["x_test"].shape[0]:
        test_loss, test_accuracy = _tensorflow_evaluate(
            tf, network, data["x_test"], data["y_test"], loss_function, kind
        )
        history["test_loss"] = [round(test_loss, 5)]
        history["test_accuracy"] = [round(test_accuracy, 5)]
        if kind != "regression":
            # Matrice di confusione e precision/recall/F1 solo per classificazione.
            num_classes = int(model["output_size"]) if kind == "multiclass" else 2
            y_pred = _tensorflow_classes(tf, network, data["x_test"], kind)
            history.update(_classification_report(data["y_test"], y_pred, num_classes))
    if checkpoint_path:
        # Salva il modello completo (.keras) dopo il ripristino dei pesi migliori.
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        network.save(str(checkpoint_path))
    history.update(_dataset_metadata(data))
    return history


def train_model(
    model: dict[str, Any],
    framework: str,
    callback: TrainingCallback | None = None,
    checkpoint_path: str | None = None,
) -> dict[str, Any]:
    if framework == "TensorFlow":
        return _tensorflow_training(model, callback, checkpoint_path)
    return _torch_training(model, callback, checkpoint_path)

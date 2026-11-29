from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

import datasets
import inference
from auth import MIN_PASSWORD_LENGTH, authenticate, create_user
from db import (
    cancel_job,
    delete_model,
    enqueue_training_job,
    get_dataset,
    get_model,
    init_db,
    list_datasets,
    list_finished_jobs,
    list_models,
    list_training_jobs,
    list_training_runs,
    save_model,
)
from training import DEFAULT_BATCH_SIZE, REGRESSION_TASKS, TrainingDependencyError
from version import APP_VERSION, get_version_string
from worker import ensure_worker


APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "data" / "neural_lab.db"

st.set_page_config(
    page_title=get_version_string(),
    page_icon=str(APP_DIR / "assets" / "icon.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def _bootstrap_db(path: str) -> bool:
    """Inizializza il database una sola volta per processo, non a ogni rerun."""

    init_db(Path(path))
    return True

@st.cache_resource
def _bootstrap_worker(path: str) -> bool:
    """Avvia il worker dei job di training una sola volta per processo."""

    ensure_worker(Path(path))
    return True

_bootstrap_db(str(DB_PATH))
_bootstrap_worker(str(DB_PATH))

def set_page(page: str) -> None:
    st.session_state["page"] = page
    st.rerun()

def flash(kind: str, message: str) -> None:
    """Memorizza un messaggio da mostrare dopo il prossimo st.rerun()."""

    st.session_state["flash"] = (kind, message)

def show_flash() -> None:
    pending = st.session_state.pop("flash", None)
    if pending:
        kind, message = pending
        getattr(st, kind)(message)

def _notify_finished_jobs() -> None:
    """Toast per i job terminati e non ancora notificati in questa sessione.

    Al primo accesso lo storico esistente viene solo marcato come visto: le
    notifiche riguardano i job che terminano mentre l'app è aperta.
    """

    user = st.session_state.get("user")
    if user is None:
        return
    jobs = list_finished_jobs(DB_PATH, user["id"])
    seen = st.session_state.get("seen_finished_jobs")
    if seen is None:
        st.session_state["seen_finished_jobs"] = {job["id"] for job in jobs}
        return
    for job in reversed(jobs):  # ordine cronologico
        if job["id"] in seen:
            continue
        seen.add(job["id"])
        name = job.get("model_name") or f"modello #{job['model_id']}"
        if job["status"] == "completed":
            st.toast(
                f"Training completato: {name} (job #{job['id']}).",
                icon=":material/check_circle:",
            )
        elif job["status"] == "failed":
            st.toast(
                f"Training fallito: {name} (job #{job['id']}).",
                icon=":material/error:",
            )
        else:
            st.toast(
                f"Training annullato: {name} (job #{job['id']}).",
                icon=":material/cancel:",
            )

def current_user() -> dict[str, Any]:
    """Utente autenticato (chiamare solo dopo il gate di autenticazione)."""

    return st.session_state["user"]

def _owned(model: dict[str, Any] | None) -> bool:
    """True se il modello appartiene all'utente autenticato."""

    user = st.session_state.get("user")
    return bool(model) and user is not None and model.get("user_id") == user["id"]


def model_label(model: dict[str, Any]) -> str:
    """Etichetta univoca (include l'id) per i selectbox: nomi uguali non collidono."""

    return f"#{model['id']} · {model['name']} · {status_label(model['status'])}"

def split_label(model: dict[str, Any]) -> str:
    """Ripartizione train/validation/test in percentuale, es. '70 / 15 / 15'."""

    val = model.get("validation_ratio")
    test = model.get("test_ratio")
    val_pct = round((0.15 if val is None else float(val)) * 100)
    test_pct = round((0.15 if test is None else float(test)) * 100)
    return f"{100 - val_pct - test_pct} / {val_pct} / {test_pct}"

def default_layers() -> list[dict[str, Any]]:
    return [
        {"name": "Input", "units": 8, "activation": "ReLU", "dropout": 0.0},
        {"name": "Hidden 01", "units": 16, "activation": "ReLU", "dropout": 0.1},
        {"name": "Output", "units": 2, "activation": "Softmax", "dropout": 0.0},
    ]

def normalize_layers(raw_layers: Any) -> list[dict[str, Any]]:
    if hasattr(raw_layers, "to_dict"):
        raw_layers = raw_layers.to_dict("records")
    normalized = []
    for index, layer in enumerate(raw_layers or []):
        name = str(layer.get("name") or f"Layer {index + 1}").strip()
        try:
            units = max(1, int(layer.get("units", 1)))
        except (TypeError, ValueError):
            units = 1
        activation = str(layer.get("activation") or "ReLU")
        try:
            dropout = min(0.9, max(0.0, float(layer.get("dropout", 0.0))))
        except (TypeError, ValueError):
            dropout = 0.0
        normalized.append(
            {
                "name": name,
                "units": units,
                "activation": activation,
                "dropout": round(dropout, 2),
            }
        )
    return normalized

def prepare_editor(model: dict[str, Any] | None = None) -> None:
    model_id = model["id"] if model else None
    st.session_state["editor_model_id"] = model_id
    st.session_state["editor_name"] = model["name"] if model else "Nuovo modello"
    st.session_state["editor_description"] = (
        model["description"] if model else "Modello sperimentale per il laboratorio."
    )
    st.session_state["editor_task"] = (
        model["task_type"] if model else "Classificazione"
    )
    st.session_state["editor_input_size"] = model["input_size"] if model else 8
    st.session_state["editor_output_size"] = model["output_size"] if model else 2
    st.session_state["editor_framework"] = model.get("framework", "PyTorch") if model else "PyTorch"
    st.session_state["editor_optimizer"] = (
        model["optimizer"] if model else "Adam"
    )
    st.session_state["editor_learning_rate"] = (
        model["learning_rate"] if model else 0.001
    )
    st.session_state["editor_epochs"] = model["epochs"] if model else 25
    st.session_state["editor_batch_size"] = (
        int(model.get("batch_size") or DEFAULT_BATCH_SIZE) if model else DEFAULT_BATCH_SIZE
    )
    st.session_state["editor_seed"] = model["seed"] if model else -1
    st.session_state["editor_device"] = model.get("device", "Auto") if model else "Auto"
    st.session_state["editor_patience"] = (
        model["early_stopping_patience"] if model else 0
    )
    st.session_state["editor_val_pct"] = (
        round(float(model["validation_ratio"]) * 100) if model else 15
    )
    st.session_state["editor_test_pct"] = (
        round(float(model["test_ratio"]) * 100) if model else 15
    )
    st.session_state["editor_layers"] = (
        model["layers"] if model and model["layers"] else default_layers()
    )
    ds_row = (
        get_dataset(DB_PATH, model["dataset_id"])
        if model and model.get("dataset_id")
        else None
    )
    st.session_state["editor_dataset_choice"] = (
        f"#{ds_row['id']} · {ds_row['name']}" if ds_row else "Sintetico (generato)"
    )
    st.session_state["editor_features"] = (
        list(model.get("feature_columns") or []) if model else []
    )
    st.session_state["editor_target"] = (
        (model.get("target_column") or "") if model else ""
    )
    st.session_state["editor_key"] = f"layers-{model_id or 'new'}"


def status_label(status: str) -> str:
    return {
        "trained": "Addestrato",
        "draft": "Bozza",
        "training": "In corso",
    }.get(status, status.title())


def status_badge(status: str) -> str:
    return {
        "trained": "● Addestrato",
        "draft": "○ Bozza",
        "training": "◌ In corso",
    }.get(status, status)


def render_sidebar() -> None:
    st.sidebar.markdown(
        f"""
        <div style="padding: 0.3rem 0 1.4rem;">
          <div style="font-size: 1.4rem; font-weight: 700; letter-spacing: -0.04em;">NEURAL LAB</div>
          <div style="color: #94a3b8; font-size: 0.82rem; margin-top: 0.25rem;">Progetta. Allena. Analizza.</div>
          <div style="color: #64748b; font-size: 0.75rem; margin-top: 0.5rem; font-weight: 500;">v{APP_VERSION}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    user = st.session_state.get("user")
    if user is None:
        st.sidebar.caption("Accedi per aprire il tuo workspace.")
    else:
        st.sidebar.caption(f"UTENTE · {user['username'].upper()}")
        pages = [
            "Dashboard", "Nuovo modello", "Modelli salvati", "Dataset",
            "Allenamento", "Confronto run", "Inferenza", "Documentazione",
        ]
        current = st.session_state.get("page", "Dashboard")
        if current not in pages:
            current = "Dashboard"
        page = st.sidebar.radio("Workspace", pages, index=pages.index(current))
        if page != current:
            st.session_state["page"] = page
            if page == "Nuovo modello":
                # Aprire l'editor dalla sidebar deve partire da un modello vuoto,
                # non dall'ultimo modello modificato.
                prepare_editor()
        if st.sidebar.button("Esci"):
            st.session_state.pop("user", None)
            st.session_state.pop("page", None)
            st.rerun()

    st.sidebar.divider()
    st.sidebar.caption("ARCHIVIO LOCALE")
    st.sidebar.caption(f"Versione {APP_VERSION}")
    st.sidebar.caption(f"SQLite · {DB_PATH.name}")
    st.sidebar.caption("Sessione di lavoro pronta")
    st.sidebar.divider()
    st.sidebar.caption("© Copyright 2024-2026 Nsfr750")
    st.sidebar.caption("Licenza GNU GPL v3.")
    st.sidebar.caption("Powered by Tuxxle")

def render_header(eyebrow: str, title: str, description: str) -> None:
    st.caption(eyebrow.upper())
    st.title(title)
    st.write(description)


def render_auth() -> None:
    render_header(
        "Accesso",
        "Neural Network Lab",
        "Accedi o registrati: ogni utente ha il proprio workspace con modelli, run e job separati.",
    )
    login_tab, register_tab = st.tabs(["Accedi", "Registrati"])
    with login_tab:
        with st.form("login-form"):
            username = st.text_input("Nome utente")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Accedi", type="primary"):
                user = authenticate(DB_PATH, username, password)
                if user:
                    st.session_state["user"] = user
                    st.session_state["page"] = "Dashboard"
                    st.rerun()
                st.error("Credenziali non valide.")
    with register_tab:
        with st.form("register-form"):
            new_username = st.text_input("Nome utente", key="register-username")
            new_password = st.text_input(
                "Password",
                type="password",
                key="register-password",
                help=f"Almeno {MIN_PASSWORD_LENGTH} caratteri.",
            )
            if st.form_submit_button("Crea account", type="primary"):
                try:
                    user_id = create_user(DB_PATH, new_username, new_password)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.session_state["user"] = {
                        "id": user_id,
                        "username": new_username.strip(),
                    }
                    st.session_state["page"] = "Dashboard"
                    flash("success", "Account creato: benvenuto nel laboratorio.")
                    st.rerun()


def render_dashboard() -> None:
    models = list_models(DB_PATH, current_user()["id"])
    trained = [model for model in models if model["status"] == "trained"]
    total_layers = sum(len(model["layers"]) for model in models)
    last_update = models[0]["updated_at"][:16].replace("T", " ") if models else "—"

    render_header(
        "Workspace / Overview",
        "Buongiorno, esploratore.",
        "Un punto di controllo per le tue architetture neurali, dalle prime bozze alle metriche di training.",
    )

    if st.button("＋  Crea nuovo modello", type="primary"):
        prepare_editor()
        set_page("Nuovo modello")

    st.write("")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Modelli", len(models), "salvati in locale")
    metric_cols[1].metric("Addestrati", len(trained), "con metriche disponibili")
    metric_cols[2].metric("Layer progettati", total_layers, "su tutte le architetture")
    metric_cols[3].metric("Ultimo aggiornamento", last_update, "ora locale")

    st.write("")
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        st.subheader("Attività recente")
        if not models:
            st.info("Non hai ancora modelli. Crea la prima architettura per iniziare.")
        else:
            for model in models[:4]:
                row = st.container(border=True)
                with row:
                    c1, c2, c3 = st.columns([2.4, 1, 0.9])
                    c1.markdown(f"**{model['name']}**")
                    c1.caption(
                        f"{model['task_type']} · {len(model['layers'])} layer · {model['optimizer']}"
                    )
                    c2.caption(status_badge(model["status"]))
                    if c3.button("Apri", key=f"dashboard-open-{model['id']}"):
                        st.session_state["selected_model_id"] = model["id"]
                        set_page("Modelli salvati")

    with right:
        st.subheader("Stack in evidenza")
        if models:
            featured = models[0]
            st.markdown(f"### {featured['name']}")
            st.caption(featured["description"])
            st.progress(
                1.0 if featured["status"] == "trained" else 0.35,
                text="Pronto per l'analisi" if featured["status"] == "trained" else "Configurazione salvata",
            )
            st.write("")
            for index, layer in enumerate(featured["layers"]):
                st.caption(
                    f"{index + 1:02d}  {layer['name']}  ·  {layer['units']} neuroni  ·  {layer['activation']}"
                )
        else:
            st.info("Il tuo stack apparirà qui dopo il primo salvataggio.")


def render_editor() -> None:
    editor_id = st.session_state.get("editor_model_id")
    title = "Modifica modello" if editor_id else "Crea un modello"
    render_header(
        "Workspace / Architecture",
        title,
        "Definisci il contratto dei dati e componi lo stack layer per layer.",
    )

    if "editor_layers" not in st.session_state:
        prepare_editor()

    st.subheader("Dataset")
    user_datasets = list_datasets(DB_PATH, current_user()["id"])
    ds_choices: dict[str, dict[str, Any] | None] = {"Sintetico (generato)": None}
    ds_choices.update(
        {f"#{row['id']} · {row['name']}": row for row in user_datasets}
    )
    if st.session_state.get("editor_dataset_choice") not in ds_choices:
        st.session_state["editor_dataset_choice"] = "Sintetico (generato)"
    choice_label = st.selectbox(
        "Sorgente dati",
        list(ds_choices),
        key="editor_dataset_choice",
        help=(
            "'Sintetico' genera dati casuali a ogni training; un CSV usa le "
            "colonne feature/target selezionate qui sotto."
        ),
    )
    chosen_ds = ds_choices[choice_label]
    feature_columns: list[str] = []
    target_column = ""
    numeric_cols: list[str] = []
    if chosen_ds is not None:
        try:
            all_cols, numeric_cols = datasets.read_columns(chosen_ds["filename"])
        except Exception as error:  # noqa: BLE001 - file corrotto/spostato
            st.error(f"CSV non leggibile ({chosen_ds['filename']}): {error}")
            all_cols = []
        if all_cols:
            feature_columns = st.multiselect(
                "Colonne feature",
                numeric_cols,
                key="editor_features",
                help="Solo le colonne numeriche possono diventare input della rete.",
            )
            target_options = [c for c in all_cols if c not in feature_columns]
            if st.session_state.get("editor_target") not in target_options:
                st.session_state["editor_target"] = (
                    target_options[0] if target_options else ""
                )
            target_column = st.selectbox(
                "Colonna target",
                target_options,
                key="editor_target",
                help=(
                    "Per la regressione deve essere numerica; per la "
                    "classificazione i suoi valori distinti diventano le "
                    "classi di output."
                ),
            )
            st.caption(
                f"**{len(feature_columns)}** feature selezionate · "
                f"**{chosen_ds['rows_count']}** righe nel CSV. Feature e target "
                "derivano input e output della rete al salvataggio."
            )
    else:
        st.caption(
            "Dati casuali generati a ogni training; per usare dati reali "
            "carica un CSV dalla pagina Dataset."
        )

    st.subheader("Identità del modello")
    with st.form("model-details", clear_on_submit=False):
        col1, col2 = st.columns([1.4, 1])
        name = col1.text_input("Nome", key="editor_name")
        task = col2.selectbox(
            "Tipo di problema",
            ["Classificazione", "Regressione", "Rilevamento anomalie", "Previsione"],
            key="editor_task",
            help=(
                "Regressione e Previsione vengono addestrate come regressione (MSE); "
                "Classificazione e Rilevamento anomalie come classificazione."
            ),
        )
        description = st.text_area(
            "Descrizione",
            key="editor_description",
            help="Annota obiettivo, dataset o ipotesi che vuoi verificare.",
        )
        col3, col4, col5, col6, col7 = st.columns(5)
        input_size = col3.number_input(
            "Feature in ingresso", min_value=1, max_value=10000, step=1, key="editor_input_size"
        )
        output_size = col4.number_input(
            "Output", min_value=1, max_value=10000, step=1, key="editor_output_size"
        )
        framework = col5.selectbox(
            "Framework",
            ["PyTorch", "TensorFlow"],
            key="editor_framework",
            help="Il framework scelto verrà usato per eseguire il training reale.",
        )
        optimizer = col6.selectbox(
            "Ottimizzatore", ["Adam", "SGD", "RMSprop", "Adagrad"], key="editor_optimizer"
        )
        learning_rate = col7.number_input(
            "Learning rate",
            min_value=0.00001,
            max_value=1.0,
            step=0.0001,
            format="%.5f",
            key="editor_learning_rate",
        )
        epochs = st.slider("Epoche di training", 5, 200, key="editor_epochs")

        st.subheader("Dati e training")
        batch_col, seed_col, device_col, patience_col = st.columns(4)
        batch_size = batch_col.number_input(
            "Batch size",
            min_value=1,
            max_value=4096,
            step=1,
            key="editor_batch_size",
            help="Campioni per mini-batch.",
        )
        seed = seed_col.number_input(
            "Seed",
            min_value=-1,
            max_value=2147483647,
            step=1,
            key="editor_seed",
            help="-1 = automatico (derivato dall'id del modello).",
        )
        device = device_col.selectbox(
            "Device",
            ["Auto", "CPU", "GPU"],
            key="editor_device",
            help="'Auto' usa la GPU se disponibile, altrimenti la CPU.",
        )
        patience = patience_col.number_input(
            "Early stopping",
            min_value=0,
            max_value=200,
            step=1,
            key="editor_patience",
            help="Epoche senza miglioramento della validation loss prima di fermarsi. 0 = disattivato.",
        )
        val_col, test_col = st.columns(2)
        val_pct = val_col.slider(
            "Validation %",
            1,
            60,
            key="editor_val_pct",
            help="Quota del dataset riservata alla validation.",
        )
        test_pct = test_col.slider(
            "Test %",
            0,
            60,
            key="editor_test_pct",
            help="Quota riservata al test finale (0 = nessun test set).",
        )
        train_pct = 100 - int(val_pct) - int(test_pct)
        st.caption(
            f"Suddivisione del dataset: **{train_pct}%** training · "
            f"**{int(val_pct)}%** validation · **{int(test_pct)}%** test."
        )

        st.subheader("Architettura")
        st.caption(
            "Il primo layer è l'ingresso (neuroni = feature in ingresso) e l'ultimo l'uscita "
            "(neuroni = output): le loro dimensioni vengono allineate al salvataggio. "
            "L'attivazione dell'uscita è gestita dalla loss (softmax/sigmoid)."
        )
        edited_layers = st.data_editor(
            pd.DataFrame(st.session_state["editor_layers"]),
            key=st.session_state.get("editor_key", "layers-new"),
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "name": st.column_config.TextColumn("Nome layer", required=True),
                "units": st.column_config.NumberColumn("Neuroni", min_value=1, step=1, required=True),
                "activation": st.column_config.SelectboxColumn(
                    "Attivazione",
                    options=["ReLU", "Sigmoid", "Tanh", "Softmax", "Linear", "GELU"],
                    required=True,
                ),
                "dropout": st.column_config.NumberColumn(
                    "Dropout", min_value=0.0, max_value=0.9, step=0.05, format="%.2f"
                ),
            },
        )

        st.write("")
        submitted = st.form_submit_button(
            "Salva architettura" if editor_id else "Crea modello",
            type="primary",
        )

    if submitted:
        clean_layers = normalize_layers(edited_layers)
        error: str | None = None
        derived_input = int(input_size)
        derived_output = int(output_size)
        if not name.strip():
            error = "Inserisci un nome per il modello."
        elif len(clean_layers) < 2:
            error = "Servono almeno due layer per descrivere una rete."
        elif train_pct < 10:
            error = "Il training set deve contenere almeno il 10% dei dati."
        elif chosen_ds is not None:
            if not feature_columns:
                error = "Seleziona almeno una colonna feature del CSV."
            elif not target_column:
                error = "Seleziona la colonna target del CSV."
            elif task in REGRESSION_TASKS and target_column not in numeric_cols:
                error = "Per la regressione il target deve essere una colonna numerica."
            else:
                derived_input = len(feature_columns)
                if task in REGRESSION_TASKS:
                    derived_output = 1
                else:
                    num_classes = datasets.count_classes(
                        chosen_ds["filename"], target_column
                    )
                    if num_classes < 2:
                        error = (
                            "Il target deve avere almeno 2 classi per la "
                            "classificazione."
                        )
                    else:
                        derived_output = 1 if num_classes == 2 else num_classes
        if error:
            st.error(error)
        else:
            clean_layers[0]["units"] = derived_input
            clean_layers[-1]["units"] = derived_output
            model_id = save_model(
                DB_PATH,
                {
                    "id": editor_id,
                    "name": name.strip(),
                    "description": description.strip(),
                    "task_type": task,
                    "input_size": derived_input,
                    "output_size": derived_output,
                    "framework": framework,
                    "optimizer": optimizer,
                    "learning_rate": float(learning_rate),
                    "epochs": int(epochs),
                    "batch_size": int(batch_size),
                    "seed": int(seed),
                    "device": device,
                    "early_stopping_patience": int(patience),
                    "validation_ratio": int(val_pct) / 100.0,
                    "test_ratio": int(test_pct) / 100.0,
                    "dataset_id": chosen_ds["id"] if chosen_ds else None,
                    "dataset_path": chosen_ds["filename"] if chosen_ds else None,
                    "feature_columns": feature_columns if chosen_ds else [],
                    "target_column": target_column if chosen_ds else None,
                    "user_id": current_user()["id"],
                    "layers": clean_layers,
                },
            )
            st.session_state["editor_model_id"] = model_id
            st.session_state["editor_layers"] = clean_layers
            st.session_state["editor_key"] = f"layers-{model_id}"
            st.success("Architettura salvata nel database SQLite.")
            st.session_state["selected_model_id"] = model_id

    st.divider()
    c1, c2 = st.columns([1, 5])
    if c1.button("Annulla"):
        set_page("Dashboard")
    c2.caption("I dati restano nel file locale data/neural_lab.db.")


def _dataset_label(model: dict[str, Any]) -> str:
    """Etichetta della sorgente dati del modello per le tabelle di dettaglio."""

    if not model.get("dataset_id"):
        return "Sintetico"
    row = get_dataset(DB_PATH, model["dataset_id"])
    name = row["name"] if row else model.get("dataset_path") or "?"
    target = model.get("target_column") or "?"
    features = len(model.get("feature_columns") or [])
    return f"CSV · {name} ({features} feature → {target})"


def render_models() -> None:
    models = list_models(DB_PATH, current_user()["id"])
    render_header(
        "Workspace / Library",
        "Modelli salvati",
        "Consulta le architetture disponibili, riapri una bozza o avviane l'allenamento.",
    )

    if st.button("＋  Nuovo modello", type="primary"):
        prepare_editor()
        set_page("Nuovo modello")

    if not models:
        st.info("La libreria è vuota. Crea un modello per iniziare.")
        return

    st.write("")
    labels = {model_label(model): model["id"] for model in models}
    default_id = st.session_state.get("selected_model_id", models[0]["id"])
    default_index = max(0, next((i for i, m in enumerate(models) if m["id"] == default_id), 0))
    chosen_label = st.selectbox("Seleziona un modello", list(labels.keys()), index=default_index)
    selected = get_model(DB_PATH, labels[chosen_label])
    if not _owned(selected):
        st.error("Modello non disponibile per questo utente.")
        return
    st.session_state["selected_model_id"] = selected["id"]

    action_col1, action_col2, action_col3, action_col4 = st.columns([1, 1, 1, 1.7])
    if action_col1.button("Modifica", width="stretch"):
        prepare_editor(selected)
        set_page("Nuovo modello")
    if action_col2.button("Allena", type="primary", width="stretch"):
        set_page("Allenamento")
    if action_col3.button("Duplica", width="stretch"):
        duplicated = dict(selected)
        duplicated["id"] = None
        duplicated["name"] = f"{selected['name']} — copia"
        duplicated["status"] = "draft"
        duplicated["metrics"] = {}
        duplicated["user_id"] = current_user()["id"]
        save_model(DB_PATH, duplicated)
        flash("success", "Modello duplicato.")
        st.rerun()
    with action_col4:
        confirm_delete = st.checkbox("Conferma eliminazione", key=f"confirm-delete-{selected['id']}")
        if st.button("Elimina modello", disabled=not confirm_delete, width="stretch"):
            delete_model(DB_PATH, selected["id"])
            st.session_state.pop(f"confirm-delete-{selected['id']}", None)
            flash("success", "Modello eliminato.")
            st.rerun()

    st.write("")
    overview_col, architecture_col = st.columns([1, 1.2], gap="large")
    with overview_col:
        st.subheader(selected["name"])
        st.caption(status_badge(selected["status"]))
        st.write(selected["description"])
        info = pd.DataFrame(
            [
                ["Problema", selected["task_type"]],
                ["Framework", selected.get("framework", "PyTorch")],
                ["Ottimizzatore", selected["optimizer"]],
                ["Learning rate", f"{selected['learning_rate']:.5f}"],
                ["Epoche", selected["epochs"]],
                ["Batch size", selected.get("batch_size") or DEFAULT_BATCH_SIZE],
                ["Seed", "automatico" if int(selected.get("seed", -1)) < 0 else selected["seed"]],
                ["Device", selected.get("device", "Auto")],
                [
                    "Early stopping",
                    f"{selected['early_stopping_patience']} epoche"
                    if selected.get("early_stopping_patience")
                    else "disattivato",
                ],
                ["Split train/val/test", split_label(selected)],
                ["Dataset", _dataset_label(selected)],
                ["Input / output", f"{selected['input_size']} / {selected['output_size']}"],
            ],
            columns=["Parametro", "Valore"],
        )
        # La colonna mischia int e str: pyarrow rifiuta colonne object
        # eterogenee, quindi va normalizzata a stringhe prima del rendering.
        info["Valore"] = info["Valore"].astype(str)
        st.dataframe(info, hide_index=True, width="stretch")
        export = {
            "app_version": APP_VERSION,
            "exported_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
            "model": {
                "id": selected["id"],
                "name": selected["name"],
                "description": selected["description"],
                "task_type": selected["task_type"],
                "framework": selected.get("framework", "PyTorch"),
                "optimizer": selected["optimizer"],
                "learning_rate": selected["learning_rate"],
                "epochs": selected["epochs"],
                "batch_size": selected.get("batch_size") or DEFAULT_BATCH_SIZE,
                "seed": selected.get("seed", -1),
                "device": selected.get("device", "Auto"),
                "early_stopping_patience": selected.get(
                    "early_stopping_patience", 0
                ),
                "validation_ratio": selected.get("validation_ratio", 0.15),
                "test_ratio": selected.get("test_ratio", 0.15),
                "input_size": selected["input_size"],
                "output_size": selected["output_size"],
                "layers": selected["layers"],
                "status": selected["status"],
                "dataset": (
                    {
                        "id": selected["dataset_id"],
                        "file": selected["dataset_path"],
                        "feature_columns": selected["feature_columns"],
                        "target_column": selected["target_column"],
                    }
                    if selected.get("dataset_id")
                    else None
                ),
                "metrics": selected["metrics"],
            },
        }
        st.download_button(
            "Esporta architettura e metriche (JSON)",
            data=json.dumps(export, indent=2, ensure_ascii=False),
            file_name=f"model_{selected['id']}.json",
            mime="application/json",
        )
    with architecture_col:
        st.subheader("Stack architetturale")
        stack_df = pd.DataFrame(selected["layers"])
        st.dataframe(
            stack_df,
            hide_index=True,
            width="stretch",
            column_config={
                "name": "Layer",
                "units": "Neuroni",
                "activation": "Attivazione",
                "dropout": st.column_config.NumberColumn("Dropout", format="%.2f"),
            },
        )


def render_datasets() -> None:
    render_header(
        "Workspace / Datasets",
        "Dataset CSV",
        "Carica un CSV, controlla l'anteprima e usalo come sorgente dati dei modelli.",
    )

    rows = list_datasets(DB_PATH, current_user()["id"])
    with st.expander("Carica un nuovo dataset", expanded=not rows):
        uploaded = st.file_uploader(
            "File CSV",
            type=["csv"],
            help="La prima riga deve contenere i nomi delle colonne.",
        )
        if st.button("Importa dataset", type="primary", disabled=uploaded is None):
            try:
                dataset_id = datasets.save_uploaded_csv(
                    DB_PATH,
                    uploaded.name,
                    uploaded.getvalue(),
                    current_user()["id"],
                )
            except ValueError as error:
                st.error(str(error))
            else:
                flash("success", f"Dataset #{dataset_id} importato.")
                st.rerun()

    if not rows:
        st.info(
            "Nessun dataset caricato: i modelli useranno i dati sintetici "
            "generati a ogni training."
        )
        return

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "ID": row["id"],
                    "Nome": row["name"],
                    "Righe": row["rows_count"],
                    "Colonne": row["cols_count"],
                    "Caricato": row["created_at"],
                }
                for row in rows
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    labels = {f"#{row['id']} · {row['name']}": row for row in rows}
    chosen_label = st.selectbox("Dataset", list(labels), key="dataset_selected")
    selected = labels[chosen_label]
    with st.expander("Anteprima (prime 5 righe)"):
        try:
            st.dataframe(
                datasets.preview(selected["filename"]), width="stretch"
            )
        except Exception as error:  # noqa: BLE001 - file spostato/corrotto
            st.error(f"Anteprima non disponibile: {error}")

    confirm = st.checkbox(
        "Conferma eliminazione", key=f"confirm-dataset-{selected['id']}"
    )
    if st.button("Elimina dataset", disabled=not confirm):
        datasets.delete_dataset(DB_PATH, selected["id"])
        st.session_state.pop(f"confirm-dataset-{selected['id']}", None)
        flash(
            "success",
            "Dataset eliminato: i modelli collegati tornano ai dati sintetici.",
        )
        st.rerun()


@st.fragment(run_every=2)
def _job_status_panel(db_path: str, model_id: int) -> None:
    """Pannello auto-aggiornante dei job in coda/esecuzione per il modello.

    Il fragment si riesegue ogni 2 secondi e legge lo stato dal DB, quindi il
    progresso del worker è visibile senza bloccare la pagina. Quando l'ultimo
    job attivo termina, forza un solo rerun completo per aggiornare metriche e
    cronologia dei run.
    """

    path = Path(db_path)
    jobs = list_training_jobs(path, model_id)
    active = [job for job in jobs if job["status"] in ("queued", "running")]
    for job in active:
        if job["status"] == "queued":
            st.info(f"Job #{job['id']} · {job['framework']} · in coda")
        else:
            total = job["total_epochs"] or 1
            st.progress(
                min(1.0, job["current_epoch"] / total),
                text=(
                    f"Job #{job['id']} · {job['framework']} · "
                    f"epoca {job['current_epoch']} di {total}"
                ),
            )
        if st.button("Annulla", key=f"cancel-job-{job['id']}"):
            cancel_job(path, job["id"])

    finished = next(
        (job for job in jobs if job["status"] not in ("queued", "running")), None
    )
    flag = f"_had_active_jobs_{model_id}"
    if active:
        st.session_state[flag] = True
    elif st.session_state.pop(flag, False):
        # Transizione attivo -> terminato: un solo rerun completo.
        if finished and finished["status"] == "completed":
            flash("success", f"Job #{finished['id']} completato: metriche salvate.")
        elif finished and finished["status"] == "failed":
            flash(
                "error",
                f"Job #{finished['id']} fallito: {finished['error'] or 'errore sconosciuto'}.",
            )
        st.rerun(scope="app")
    if finished and finished["status"] == "failed":
        st.error(
            f"Job #{finished['id']} · {finished['framework']} · "
            f"fallito: {finished['error'] or 'errore sconosciuto'}"
        )
    elif finished and finished["status"] == "cancelled":
        st.caption(f"Job #{finished['id']} · {finished['framework']} · annullato")


def render_training() -> None:
    models = list_models(DB_PATH, current_user()["id"])
    render_header(
        "Workspace / Training",
        "Allenamento e metriche",
        "Scegli il framework ed esegui un training reale su dati sintetici o su un CSV importato.",
    )
    if not models:
        st.info("Crea prima almeno un modello.")
        if st.button("Crea modello", type="primary"):
            prepare_editor()
            set_page("Nuovo modello")
        return

    labels = {model_label(m): m["id"] for m in models}
    selected_id = st.session_state.get("selected_model_id", models[0]["id"])
    default_index = max(0, next((i for i, m in enumerate(models) if m["id"] == selected_id), 0))
    chosen_label = st.selectbox("Modello da allenare", list(labels.keys()), index=default_index)
    model = get_model(DB_PATH, labels[chosen_label])
    if not _owned(model):
        st.error("Modello non disponibile per questo utente.")
        return
    st.session_state["selected_model_id"] = model["id"]

    summary_cols = st.columns(4)
    summary_cols[0].metric("Layer", len(model["layers"]))
    summary_cols[1].metric("Epoche", model["epochs"])
    summary_cols[2].metric("Framework", model.get("framework", "PyTorch"))
    summary_cols[3].metric("Ottimizzatore", model["optimizer"])

    framework = st.radio(
        "Framework di esecuzione",
        ["PyTorch", "TensorFlow"],
        index=0 if model.get("framework", "PyTorch") == "PyTorch" else 1,
        horizontal=True,
        help="Puoi provare lo stesso modello con entrambi i framework senza modificarne la configurazione salvata.",
    )
    seed_label = "automatico" if int(model.get("seed", -1)) < 0 else model["seed"]
    st.caption(
        f"Learning rate: `{model['learning_rate']:.5f}` · {_dataset_label(model)} · "
        f"{model['input_size']} feature in ingresso · split train/val/test {split_label(model)}%"
    )
    st.caption(
        f"mini-batch da {int(model.get('batch_size') or DEFAULT_BATCH_SIZE)} · "
        f"seed {seed_label} · device {model.get('device', 'Auto')}"
        + (
            f" · early stopping dopo {model['early_stopping_patience']} epoche"
            if model.get("early_stopping_patience")
            else ""
        )
    )

    runs = list_training_runs(DB_PATH, model["id"])
    suffix = ".keras" if framework == "TensorFlow" else ".pt"
    resumable = [
        run
        for run in runs
        if run.get("checkpoint_path")
        and Path(run["checkpoint_path"]).exists()
        and Path(run["checkpoint_path"]).suffix == suffix
    ]
    resume_from: str | None = None
    if resumable:
        resume_options = {"Da zero (pesi casuali)": None}
        resume_options.update(
            {
                f"Run #{run['id']} · {run['created_at'][:16].replace('T', ' ')}": run[
                    "checkpoint_path"
                ]
                for run in resumable
            }
        )
        resume_choice = st.selectbox(
            "Pesi di partenza",
            list(resume_options),
            help=(
                "Riprende i pesi di un checkpoint precedente invece di "
                "inizializzarli casualmente; l'ottimizzatore riparte comunque "
                "da zero. Sono elencati solo i run del framework selezionato."
            ),
        )
        resume_from = resume_options[resume_choice]

    run_count = len(runs)
    start_col, compare_col = st.columns([1.6, 1])
    if start_col.button(f"Accoda training con {framework}", type="primary"):
        job_model = dict(model)
        job_model["resume_from"] = resume_from
        enqueue_training_job(DB_PATH, job_model, framework)
        # Il worker esegue in background: il pannello sotto mostra il progresso.
        message = f"Training accodato con {framework}."
        if resume_from:
            message += f" Ripresa dai pesi di {Path(resume_from).name}."
        flash("success", message)
        st.rerun()
    if compare_col.button(
        f"Confronta i run ({run_count})", disabled=run_count < 2, width="stretch"
    ):
        set_page("Confronto run")

    _job_status_panel(str(DB_PATH), model["id"])

    metrics = model.get("metrics") or {}
    if metrics.get("loss"):
        st.divider()
        st.subheader("Ultimo run")
        final_cols = st.columns(4)
        final_cols[0].metric("Loss finale", f"{metrics['loss'][-1]:.4f}")
        final_cols[1].metric("Validation loss", f"{metrics['val_loss'][-1]:.4f}")
        final_cols[2].metric("Accuracy finale", f"{metrics['accuracy'][-1]:.2%}")
        final_cols[3].metric("Validation accuracy", f"{metrics['val_accuracy'][-1]:.2%}")
        if metrics.get("test_loss"):
            test_cols = st.columns(2)
            test_cols[0].metric("Test loss", f"{metrics['test_loss'][-1]:.4f}")
            test_cols[1].metric("Test accuracy", f"{metrics['test_accuracy'][-1]:.2%}")
        if metrics.get("f1"):
            report_cols = st.columns(3)
            report_cols[0].metric("Precision (macro)", f"{metrics['precision'][-1]:.2%}")
            report_cols[1].metric("Recall (macro)", f"{metrics['recall'][-1]:.2%}")
            report_cols[2].metric("F1 (macro)", f"{metrics['f1'][-1]:.2%}")
        chart = pd.DataFrame(
            {
                "Epoca": range(1, len(metrics["loss"]) + 1),
                "Loss": metrics["loss"],
                "Validation loss": metrics["val_loss"],
                "Accuracy": metrics["accuracy"],
                "Validation accuracy": metrics["val_accuracy"],
            }
        ).set_index("Epoca")
        st.line_chart(chart, height=360)
        matrix = metrics.get("confusion_matrix")
        if matrix:
            st.subheader("Matrice di confusione")
            st.caption(
                "Righe = classe reale, colonne = classe predetta (test set). "
                "Sfumatura proporzionale al conteggio."
            )
            st.markdown(_confusion_matrix_html(matrix), unsafe_allow_html=True)
        checkpoint_run = next(
            (
                run
                for run in list_training_runs(DB_PATH, model["id"])
                if run.get("checkpoint_path")
            ),
            None,
        )
        if checkpoint_run:
            checkpoint = Path(checkpoint_run["checkpoint_path"])
            if checkpoint.exists():
                st.download_button(
                    f"Scarica checkpoint ({checkpoint.name})",
                    data=checkpoint.read_bytes(),
                    file_name=checkpoint.name,
                    mime="application/octet-stream",
                    help=(
                        "Pesi del run più recente con checkpoint: .pt per "
                        "PyTorch (state_dict), .keras per TensorFlow."
                    ),
                )
    else:
        st.info("Questo modello non ha ancora metriche. Avvia un training per visualizzare l'andamento.")


def _confusion_matrix_html(matrix: list[list[int]]) -> str:
    """Tabella HTML della matrice di confusione, con celle sfumate in blu.

    L'intensità è proporzionale al conteggio della cella; realizzata in HTML
    per non richiedere matplotlib (pandas Styler ne dipenderebbe).
    """

    size = len(matrix)
    maximum = max((max(row) for row in matrix), default=0) or 1
    header = "".join(
        f"<th style='padding:6px 10px;text-align:center;'>Predetto {j}</th>"
        for j in range(size)
    )
    body = ""
    for i, row in enumerate(matrix):
        cells = ""
        for value in row:
            intensity = int(value) / maximum
            text_color = "#ffffff" if intensity > 0.55 else "inherit"
            cells += (
                f"<td style='padding:6px 10px;text-align:center;"
                f"background:rgba(59,130,246,{intensity:.2f});color:{text_color};'>"
                f"{int(value)}</td>"
            )
        body += (
            f"<tr><th style='padding:6px 10px;text-align:left;'>Vero {i}</th>{cells}</tr>"
        )
    return (
        "<table style='border-collapse:collapse;'>"
        f"<tr><th></th>{header}</tr>{body}</table>"
    )


def render_compare() -> None:
    models = list_models(DB_PATH, current_user()["id"])
    render_header(
        "Workspace / Confronto",
        "Confronta i run",
        "Sovrapponi le metriche di più sessioni di training dello stesso modello.",
    )
    if not models:
        st.info("Crea prima almeno un modello.")
        return

    labels = {model_label(m): m["id"] for m in models}
    selected_id = st.session_state.get("selected_model_id", models[0]["id"])
    default_index = max(0, next((i for i, m in enumerate(models) if m["id"] == selected_id), 0))
    chosen_label = st.selectbox("Modello", list(labels.keys()), index=default_index)
    model_id = labels[chosen_label]
    st.session_state["selected_model_id"] = model_id

    runs = list_training_runs(DB_PATH, model_id)
    if not runs:
        st.info("Nessun run registrato per questo modello.")
        if st.button("Vai ad Allenamento", type="primary"):
            set_page("Allenamento")
        return

    run_labels = {
        f"#{run['id']} · {run['created_at'][:16].replace('T', ' ')} · {run['framework']}": run["id"]
        for run in runs
    }
    chosen_runs = st.multiselect(
        "Run da confrontare",
        list(run_labels.keys()),
        default=list(run_labels.keys())[:5],
        help="Sono elencati dal più recente.",
    )
    selected_ids = {run_labels[label] for label in chosen_runs}
    selected_runs = [run for run in runs if run["id"] in selected_ids]
    if not selected_runs:
        st.info("Seleziona almeno un run.")
        return

    table_rows = []
    for run in selected_runs:
        m = run["metrics"]
        table_rows.append(
            {
                "Run": f"#{run['id']}",
                "Data": run["created_at"][:16].replace("T", " "),
                "Framework": run["framework"],
                "Epoche": len(m.get("loss", [])),
                "Loss": m["loss"][-1] if m.get("loss") else None,
                "Val loss": m["val_loss"][-1] if m.get("val_loss") else None,
                "Accuracy": m["accuracy"][-1] if m.get("accuracy") else None,
                "Val accuracy": m["val_accuracy"][-1] if m.get("val_accuracy") else None,
                "Test loss": (
                    f"{m['test_loss'][-1]:.4f}" if m.get("test_loss") else "—"
                ),
                "Test accuracy": (
                    f"{m['test_accuracy'][-1]:.2%}"
                    if m.get("test_accuracy")
                    else "—"
                ),
                "F1 (macro)": (
                    f"{m['f1'][-1]:.2%}" if m.get("f1") else "—"
                ),
            }
        )
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    metric_key = st.radio(
        "Metrica da sovrapporre",
        ["loss", "val_loss", "accuracy", "val_accuracy"],
        horizontal=True,
    )
    chart = pd.DataFrame(
        {
            f"#{run['id']} ({run['framework']})": pd.Series(
                run["metrics"].get(metric_key, []),
                index=range(1, len(run["metrics"].get(metric_key, [])) + 1),
            )
            for run in selected_runs
        }
    )
    chart.index.name = "Epoca"
    st.line_chart(chart, height=320)

    with st.expander("Configurazione dei run selezionati"):
        config_rows = []
        for run in selected_runs:
            config = run["config"]
            config_rows.append(
                {
                    "Run": f"#{run['id']}",
                    "Ottimizzatore": config.get("optimizer"),
                    "Learning rate": config.get("learning_rate"),
                    "Epoche": config.get("epochs"),
                    "Batch size": config.get("batch_size"),
                    "Seed": config.get("seed"),
                    "Device": config.get("device"),
                    "Early stopping": config.get("early_stopping_patience"),
                    "Val %": round(float(config.get("validation_ratio") or 0) * 100),
                    "Test %": round(float(config.get("test_ratio") or 0) * 100),
                    "Da checkpoint": "sì" if config.get("resume_from") else "no",
                }
            )
        st.dataframe(pd.DataFrame(config_rows), hide_index=True, width="stretch")


def _show_single_prediction(result: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Riepilogo della previsione per un singolo campione inserito a mano."""

    kind = result["kind"]
    labels = result.get("labels")
    if kind == "regression":
        values = np.asarray(result["raw"]).reshape(-1)
        cols = st.columns(min(4, len(values)))
        for index, value in enumerate(values):
            cols[index % len(cols)].metric(f"Output {index + 1}", f"{value:.4f}")
    elif kind == "binary":
        probability = float(result["probabilities"][0])
        label = labels[0] if labels else (
            "Positiva" if int(result["predictions"][0]) else "Negativa"
        )
        cols = st.columns(2)
        cols[0].metric("Probabilità classe positiva", f"{probability:.2%}")
        cols[1].metric("Classe predetta", label)
    else:
        probabilities = result["probabilities"][0]
        predicted = int(result["predictions"][0])
        label = labels[0] if labels else str(predicted)
        st.success(f"Classe predetta: **{label}** ({probabilities[predicted]:.2%})")
        index = metrics.get("class_labels") or [
            str(i) for i in range(len(probabilities))
        ]
        st.bar_chart(
            pd.DataFrame({"Probabilità": probabilities}, index=index),
            height=260,
        )


def _run_inference(
    run: dict[str, Any],
    config: dict[str, Any],
    metrics: dict[str, Any],
    rows: np.ndarray,
    frame: pd.DataFrame | None = None,
) -> None:
    """Esegue la previsione e ne mostra il risultato (singolo o tabellare)."""

    try:
        result = inference.predict(
            config,
            run["framework"],
            run["checkpoint_path"],
            rows,
            metrics,
        )
    except (ValueError, TrainingDependencyError) as error:
        st.error(str(error))
        return

    if frame is None:
        _show_single_prediction(result, metrics)
        return

    output = frame.copy()
    if result["kind"] == "regression":
        predictions = np.asarray(result["predictions"])
        for index in range(predictions.shape[1]):
            output[f"pred_{index + 1}"] = predictions[:, index]
    else:
        labels = result.get("labels")
        output["prediction"] = (
            labels if labels else result["predictions"]
        )
        probabilities = result["probabilities"]
        output["probability"] = np.round(
            probabilities
            if result["kind"] == "binary"
            else probabilities.max(axis=1),
            4,
        )
    st.dataframe(output, width="stretch")
    st.download_button(
        "Scarica previsioni (CSV)",
        data=output.to_csv(index=False),
        file_name=f"predictions_run_{run['id']}.csv",
        mime="text/csv",
    )


def render_inference() -> None:
    models = list_models(DB_PATH, current_user()["id"])
    render_header(
        "Workspace / Inferenza",
        "Previsioni da checkpoint",
        "Carica i pesi di un run completato e calcola previsioni su nuovi dati.",
    )
    if not models:
        st.info("Crea prima almeno un modello.")
        return

    labels = {model_label(m): m["id"] for m in models}
    selected_id = st.session_state.get("selected_model_id", models[0]["id"])
    default_index = max(0, next((i for i, m in enumerate(models) if m["id"] == selected_id), 0))
    chosen_label = st.selectbox("Modello", list(labels.keys()), index=default_index)
    model = get_model(DB_PATH, labels[chosen_label])
    if not _owned(model):
        st.error("Modello non disponibile per questo utente.")
        return
    st.session_state["selected_model_id"] = model["id"]

    runs = [
        run
        for run in list_training_runs(DB_PATH, model["id"])
        if run.get("checkpoint_path") and Path(run["checkpoint_path"]).exists()
    ]
    if not runs:
        st.info("Nessun checkpoint disponibile: completa prima un training.")
        if st.button("Vai ad Allenamento", type="primary"):
            set_page("Allenamento")
        return

    run_labels = {
        f"#{run['id']} · {run['created_at'][:16].replace('T', ' ')} · {run['framework']}": run
        for run in runs
    }
    run = run_labels[st.selectbox("Checkpoint del run", list(run_labels))]
    config = run["config"] or {}
    metrics = run["metrics"] or {}
    input_size = int(config.get("input_size") or model["input_size"])
    feature_names = [str(c) for c in (config.get("feature_columns") or [])]
    if len(feature_names) != input_size:
        feature_names = [f"feature_{i + 1}" for i in range(input_size)]
    st.caption(
        f"{run['framework']} · {Path(run['checkpoint_path']).name} · "
        f"{input_size} feature in ingresso"
        + (" · z-score del training applicato" if metrics.get("scaler_mean") is not None else "")
    )

    mode = st.segmented_control(
        "Sorgente dati", ["Valori manuali", "File CSV"], default="Valori manuali"
    )
    if mode == "Valori manuali":
        with st.form("inference-manual"):
            cols = st.columns(min(4, input_size))
            values = [
                cols[index % len(cols)].number_input(
                    feature_names[index],
                    value=0.0,
                    format="%.6f",
                    key=f"inference-feature-{index}",
                )
                for index in range(input_size)
            ]
            submitted = st.form_submit_button(
                "Calcola previsione", type="primary"
            )
        if submitted:
            _run_inference(
                run, config, metrics, np.array([values], dtype="float32")
            )
    else:
        uploaded = st.file_uploader(
            "CSV con una riga per campione",
            type=["csv"],
            help=(
                "Per i run su CSV devono essere presenti le colonne feature "
                "originali; altrimenti vengono usate le prime colonne numeriche."
            ),
        )
        if uploaded is None:
            return
        try:
            frame = pd.read_csv(uploaded)
        except Exception as error:  # noqa: BLE001 - CSV non leggibile
            st.error(f"CSV non leggibile: {error}")
            return
        wanted = [str(c) for c in (config.get("feature_columns") or [])]
        if wanted:
            missing = [c for c in wanted if c not in frame.columns]
            if missing:
                st.error(f"Colonne mancanti nel CSV: {', '.join(missing)}")
                return
            features = frame[wanted]
        else:
            numeric = [
                c
                for c in frame.columns
                if pd.api.types.is_numeric_dtype(frame[c])
            ]
            if len(numeric) < input_size:
                st.error(
                    f"Il CSV ha {len(numeric)} colonne numeriche ma il modello "
                    f"ne attende {input_size}."
                )
                return
            features = frame[numeric[:input_size]]
        st.caption(f"Anteprima delle {len(features)} righe lette:")
        st.dataframe(features.head(), width="stretch")
        if st.button("Calcola previsioni", type="primary"):
            _run_inference(
                run,
                config,
                metrics,
                features.to_numpy(dtype="float32"),
                frame=frame,
            )


def render_documentation() -> None:
    render_header(
        "Workspace / Documentation",
        "Documentazione",
        "Una guida rapida per capire il laboratorio, il formato dei dati e il percorso dalla bozza alle metriche.",
    )
    tab_overview, tab_workflow, tab_data, tab_extend = st.tabs(
        ["Panoramica", "Guida operativa", "Dati e database", "Estensioni"]
    )
    with tab_overview:
        st.markdown(
            """
            ### Cos'è Neural Network Lab

            Neural Network Lab è un ambiente locale per progettare e catalogare architetture di reti neurali senza perdere le decisioni sperimentali. Ogni modello raccoglie la configurazione del problema, il framework scelto, gli iperparametri, la sequenza dei layer e, quando disponibile, la cronologia delle metriche.

            L'app usa **Python + Streamlit** per l'interfaccia, **SQLite** come archivio persistente e supporta sia **PyTorch** sia **TensorFlow** per il training su dati sintetici o su CSV importati. Ogni utente accede con il proprio account e vede solo il proprio workspace; i training sono eseguiti come job in background con coda persistente.

            ### Le quattro aree

            - **Dashboard**: stato generale della libreria e accesso rapido agli ultimi modelli.
            - **Nuovo modello**: editor dell'identità, degli iperparametri e dello stack.
            - **Modelli salvati**: ricerca visuale, modifica, duplicazione ed eliminazione.
            - **Allenamento**: training reale a mini-batch e grafici loss/accuracy, anche riprendendo i pesi di un checkpoint.
            - **Confronto run**: tabella e grafici sovrapposti delle sessioni di training di un modello.
            - **Inferenza**: previsioni dai checkpoint dei run su valori manuali o CSV.
            """
        )
    with tab_workflow:
        st.markdown(
            """
            ### Percorso consigliato

            1. Crea un modello e dagli un nome che descriva l'ipotesi, ad esempio `XOR baseline`.
            2. Inserisci il numero di feature in ingresso e di output attesi.
            3. Scegli **PyTorch** o **TensorFlow**.
            4. Costruisci lo stack con almeno un layer di input (il primo) e uno di output (l'ultimo).
            5. Imposta ottimizzatore, learning rate ed epoche.
            6. Salva l'architettura nella libreria.
            7. Apri **Allenamento**, scegli il framework e lancia il training reale.
            8. Duplica il modello per creare un confronto mantenendo una baseline.

            ### Interpretare le metriche

            - **Loss**: errore del modello sul set di training. In generale dovrebbe diminuire.
            - **Validation loss**: errore su dati non usati direttamente per aggiornare i pesi.
            - **Accuracy**: percentuale di predizioni corrette sul training set sintetico. Per la regressione è definita come 1 / (1 + errore assoluto medio).
            - **Validation accuracy**: accuratezza stimata su dati di validazione.
            - **Test loss / Test accuracy**: metriche finali sul test set, calcolate una sola volta al termine.
            - **Precision, Recall, F1 (macro)** e **matrice di confusione**: solo per classificazione binaria e multiclasse, sul test set.

            Se la loss di training continua a scendere mentre la validation loss cresce, è un segnale di overfitting: prova a ridurre la complessità, aumentare il dropout o raccogliere più dati.
            """
        )
    with tab_data:
        st.markdown(
            """
            ### Schema SQLite

            La tabella `models` contiene:

            | Campo | Scopo |
            |---|---|
            | `id` | Identificativo numerico |
            | `name`, `description` | Identità e note del modello |
            | `task_type` | Classificazione, regressione o altro problema |
            | `input_size`, `output_size` | Dimensione del contratto dati |
            | `framework`, `optimizer`, `learning_rate`, `epochs` | Framework e iperparametri |
            | `batch_size`, `seed`, `device`, `early_stopping_patience` | Parametri di esecuzione del training |
            | `validation_ratio`, `test_ratio` | Ripartizione del dataset (il training è il resto) |
            | `layers_json` | Stack serializzato in JSON |
            | `metrics_json` | Cronologia dell'ultimo training |
            | `status` | `draft`, `training` oppure `trained` |
            | `created_at`, `updated_at` | Tracciamento temporale |

            La tabella `training_runs` conserva ogni sessione di training (`model_id`, `framework`, `config_json` con lo snapshot degli iperparametri, `metrics_json`, `checkpoint_path`, `created_at`) ed è la base del confronto tra run.

            La tabella `datasets` registra i CSV caricati (`user_id`, `name`, `filename`, dimensioni, `created_at`); i file restano in `data/datasets/`. Ogni modello può puntare a un dataset (`dataset_id`, `dataset_path`, `feature_columns`, `target_column`) e i campi fanno parte dei parametri di training: cambiarli invalida le metriche.

            La tabella `users` contiene gli account locali (password con PBKDF2 + salt, mai in chiaro) e `training_jobs` la coda dei training in background: snapshot del modello, stato (`queued`, `running`, `completed`, `failed`, `cancelled`), progresso per epoca ed eventuale errore.

            Il file si trova in `data/neural_lab.db`. Per fare un backup è sufficiente copiare quel file mentre l'app non sta scrivendo.
            """
        )
    with tab_extend:
        st.markdown(
            """
            ### Training reale e dataset

            Il laboratorio usa il dataset sintetico generato in memoria oppure il CSV associato al modello (feature numeriche + target; i dati CSV sono standardizzati con le statistiche del training set). Le righe sono ripartite in train/validation/test secondo le quote del modello e il training addestra una rete MLP con il framework selezionato. Batch size, seed, device (CPU/GPU) ed early stopping sono configurabili per modello. Le metriche di fine epoca sono calcolate sull'intero set in modalità di valutazione; alla fine, se la quota di test è positiva, il test set valuta i pesi migliori. Per classificazione e rilevamento anomalie usa Cross Entropy/Binary Cross Entropy; per regressione e previsione usa Mean Squared Error. Ogni run salva un checkpoint in `data/checkpoints/` (`.pt` o `.keras`), scaricabile dalla sezione "Ultimo run".

            ### Collegare un dataset reale

            L'architettura è pronta per collegare un motore come PyTorch o TensorFlow:

            1. sostituisci la funzione `_dataset` con il caricamento del tuo dataset;
            2. mantieni le chiavi `x_train`, `x_val`, `x_test`, `y_train`, `y_val`, `y_test`;
            3. aggiungi un campo per il checkpoint del modello e uno per il dataset;
            4. sposta il training in un job separato per dataset di grandi dimensioni;

            La separazione tra UI, accesso SQLite e motore di simulazione mantiene il passaggio isolato e semplice da testare.
            """
        )
    st.download_button(
        "Scarica la documentazione Markdown",
        data=DOCUMENTATION_MARKDOWN,
        file_name="neural-network-lab-documentazione.md",
        mime="text/markdown",
    )


DOCUMENTATION_MARKDOWN = f"""# Neural Network Lab

Applicazione Python + Streamlit con tema scuro e database SQLite per progettare, salvare e allenare reti neurali.

## Versione

Versione corrente: **{APP_VERSION}**

La versione è gestita centralmente nel file `version.py`. Per preparare una nuova release modifica la costante `VERSION` e aggiorna il changelog del progetto.

## Avvio

```bash
python -m streamlit run app.py --server.port 5000
```

## Funzionalità

- autenticazione locale e workspace per utente;
- dashboard della libreria;
- editor di iperparametri e layer;
- persistenza SQLite;
- training in job asincroni con coda persistente;
- duplicazione e gestione dei modelli;
- training reale con PyTorch o TensorFlow;
- split train/validation/test, batch size, seed, device e early stopping configurabili;
- grafici loss e accuracy con metriche di test, matrice di confusione e precision/recall/F1;
- cronologia dei run per modello con pagina di confronto;
- ripresa del training dai checkpoint dei run precedenti;
- inferenza dai checkpoint su valori manuali o CSV;
- notifiche in app per i job di training terminati;
- documentazione integrata nell'interfaccia.

## Struttura

- `app.py`: interfaccia Streamlit e flusso dell'applicazione;
- `auth.py`: registrazione e login degli utenti;
- `worker.py`: worker in background per i job di training;
- `db.py`: schema e accesso SQLite;
- `datasets.py`: import CSV, feature/target e checkpoint dei run;
- `inference.py`: previsioni dai checkpoint dei run;
- `training.py`: dataset sintetico o CSV e training PyTorch/TensorFlow;
- `version.py`: nome e versione dell'app;
- `data/neural_lab.db`: archivio creato al primo avvio;
- `data/datasets/` e `data/checkpoints/`: CSV caricati e pesi dei run;
- `.streamlit/config.toml`: tema scuro;
- `docs/ARCHITETTURA.md`: note tecniche ed estensioni.

Ogni modello può usare un dataset sintetico generato a ogni training oppure un CSV caricato dalla pagina Dataset, con colonne feature e target selezionate nell'editor. I dati CSV sono standardizzati (z-score sul training set) prima dello split train/validation/test. Ogni run completato salva un checkpoint scaricabile: `.pt` per PyTorch, `.keras` per TensorFlow.
"""

render_sidebar()
show_flash()
if st.session_state.get("user") is None:
    render_auth()
else:
    _notify_finished_jobs()
    page = st.session_state.get("page", "Dashboard")
    if page == "Dashboard":
        render_dashboard()
    elif page == "Nuovo modello":
        render_editor()
    elif page == "Modelli salvati":
        render_models()
    elif page == "Dataset":
        render_datasets()
    elif page == "Allenamento":
        render_training()
    elif page == "Confronto run":
        render_compare()
    elif page == "Inferenza":
        render_inference()
    else:
        render_documentation()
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
from lang.language_manager import doc_section, language_selector, t, tf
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
from training import (
    DEFAULT_BATCH_SIZE,
    LAYER_TYPES,
    REGRESSION_TASKS,
    SEQUENCE_LAYER_TYPES,
    TrainingDependencyError,
)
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
                tf(
                    "Training completato: {name} (job #{job_id}).",
                    name=name,
                    job_id=job["id"],
                ),
                icon=":material/check_circle:",
            )
        elif job["status"] == "failed":
            st.toast(
                tf(
                    "Training fallito: {name} (job #{job_id}).",
                    name=name,
                    job_id=job["id"],
                ),
                icon=":material/error:",
            )
        else:
            st.toast(
                tf(
                    "Training annullato: {name} (job #{job_id}).",
                    name=name,
                    job_id=job["id"],
                ),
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
        {"name": "Input", "type": "Dense", "units": 8, "activation": "ReLU", "dropout": 0.0},
        {"name": "Hidden 01", "type": "Dense", "units": 16, "activation": "ReLU", "dropout": 0.1},
        {"name": "Output", "type": "Dense", "units": 2, "activation": "Softmax", "dropout": 0.0},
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
        layer_type = str(layer.get("type") or "Dense")
        if layer_type not in LAYER_TYPES:
            layer_type = "Dense"
        try:
            dropout = min(0.9, max(0.0, float(layer.get("dropout", 0.0))))
        except (TypeError, ValueError):
            dropout = 0.0
        normalized.append(
            {
                "name": name,
                "type": layer_type,
                "units": units,
                "activation": activation,
                "dropout": round(dropout, 2),
            }
        )
    return normalized

def prepare_editor(model: dict[str, Any] | None = None) -> None:
    model_id = model["id"] if model else None
    st.session_state["editor_model_id"] = model_id
    st.session_state["editor_name"] = model["name"] if model else t("Nuovo modello")
    st.session_state["editor_description"] = (
        model["description"] if model else t("Modello sperimentale per il laboratorio.")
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
    st.session_state["editor_augmentation"] = (
        float(model.get("augmentation") or 0.0) if model else 0.0
    )
    st.session_state["editor_sequence_length"] = (
        int(model.get("sequence_length") or 1) if model else 1
    )
    st.session_state["editor_val_pct"] = (
        round(float(model["validation_ratio"]) * 100) if model else 15
    )
    st.session_state["editor_test_pct"] = (
        round(float(model["test_ratio"]) * 100) if model else 15
    )
    chosen_layers = (
        model["layers"] if model and model["layers"] else default_layers()
    )
    # I layer dei modelli vecchi non hanno il tipo: si assume Dense.
    st.session_state["editor_layers"] = [
        {**layer, "type": str(layer.get("type") or "Dense")}
        for layer in chosen_layers
    ]
    ds_row = (
        get_dataset(DB_PATH, model["dataset_id"])
        if model and model.get("dataset_id")
        else None
    )
    st.session_state["editor_dataset_choice"] = (
        f"#{ds_row['id']} · {ds_row['name']}" if ds_row else "Sintetico (generato)"
    )
    # Il valore resta la chiave italiana: la traduzione avviene solo a display.
    st.session_state["editor_features"] = (
        list(model.get("feature_columns") or []) if model else []
    )
    st.session_state["editor_target"] = (
        (model.get("target_column") or "") if model else ""
    )
    st.session_state["editor_key"] = f"layers-{model_id or 'new'}"


def status_label(status: str) -> str:
    return {
        "trained": t("Addestrato"),
        "draft": t("Bozza"),
        "training": t("In corso"),
    }.get(status, status.title())


def status_badge(status: str) -> str:
    return {
        "trained": t("● Addestrato"),
        "draft": t("○ Bozza"),
        "training": t("◌ In corso"),
    }.get(status, status)


def render_sidebar() -> None:
    st.sidebar.markdown(
        f"""
        <div style="padding: 0.3rem 0 1.4rem;">
          <div style="font-size: 1.4rem; font-weight: 700; letter-spacing: -0.04em;">NEURAL LAB</div>
          <div style="color: #94a3b8; font-size: 0.82rem; margin-top: 0.25rem;">{t("Progetta. Allena. Analizza.")}</div>
          <div style="color: #64748b; font-size: 0.75rem; margin-top: 0.5rem; font-weight: 500;">v{APP_VERSION}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    user = st.session_state.get("user")
    language_selector()
    if user is None:
        st.sidebar.caption(t("Accedi per aprire il tuo workspace."))
    else:
        st.sidebar.caption(tf("UTENTE · {user}", user=user["username"].upper()))
        pages = [
            "Dashboard", "Nuovo modello", "Modelli salvati", "Dataset",
            "Allenamento", "Confronto run", "Inferenza", "Documentazione",
        ]
        current = st.session_state.get("page", "Dashboard")
        if current not in pages:
            current = "Dashboard"
        page = st.sidebar.radio(
            t("Workspace"), pages, index=pages.index(current), format_func=t
        )
        if page != current:
            st.session_state["page"] = page
            if page == "Nuovo modello":
                # Aprire l'editor dalla sidebar deve partire da un modello vuoto,
                # non dall'ultimo modello modificato.
                prepare_editor()
        if st.sidebar.button(t("Esci")):
            st.session_state.pop("user", None)
            st.session_state.pop("page", None)
            st.rerun()

    st.sidebar.divider()
    st.sidebar.caption(t("ARCHIVIO LOCALE"))
    st.sidebar.caption(tf("Versione {version}", version=APP_VERSION))
    st.sidebar.caption(f"SQLite · {DB_PATH.name}")
    st.sidebar.caption(t("Sessione di lavoro pronta"))
    st.sidebar.divider()
    st.sidebar.caption("© Copyright 2024-2026 Nsfr750")
    st.sidebar.caption(t("Licenza GNU GPL v3."))
    st.sidebar.caption("Powered by Tuxxle")

def render_header(eyebrow: str, title: str, description: str) -> None:
    st.caption(eyebrow.upper())
    st.title(title)
    st.write(description)


def render_auth() -> None:
    render_header(
        t("Accesso"),
        "Neural Network Lab",
        t("Accedi o registrati: ogni utente ha il proprio workspace con modelli, run e job separati."),
    )
    login_tab, register_tab = st.tabs([t("Accedi"), t("Registrati")])
    with login_tab:
        with st.form("login-form"):
            username = st.text_input(t("Nome utente"))
            password = st.text_input(t("Password"), type="password")
            if st.form_submit_button(t("Accedi"), type="primary"):
                user = authenticate(DB_PATH, username, password)
                if user:
                    st.session_state["user"] = user
                    st.session_state["page"] = "Dashboard"
                    st.rerun()
                st.error(t("Credenziali non valide."))
    with register_tab:
        with st.form("register-form"):
            new_username = st.text_input(t("Nome utente"), key="register-username")
            new_password = st.text_input(
                t("Password"),
                type="password",
                key="register-password",
                help=tf("Almeno {n} caratteri.", n=MIN_PASSWORD_LENGTH),
            )
            if st.form_submit_button(t("Crea account"), type="primary"):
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
                    flash("success", t("Account creato: benvenuto nel laboratorio."))
                    st.rerun()


def render_dashboard() -> None:
    models = list_models(DB_PATH, current_user()["id"])
    trained = [model for model in models if model["status"] == "trained"]
    total_layers = sum(len(model["layers"]) for model in models)
    last_update = models[0]["updated_at"][:16].replace("T", " ") if models else "—"

    render_header(
        "Workspace / Overview",
        t("Buongiorno, esploratore."),
        t("Un punto di controllo per le tue architetture neurali, dalle prime bozze alle metriche di training."),
    )

    if st.button(t("＋  Crea nuovo modello"), type="primary"):
        prepare_editor()
        set_page("Nuovo modello")

    st.write("")
    metric_cols = st.columns(4)
    metric_cols[0].metric(t("Modelli"), len(models), t("salvati in locale"))
    metric_cols[1].metric(t("Addestrati"), len(trained), t("con metriche disponibili"))
    metric_cols[2].metric(t("Layer progettati"), total_layers, t("su tutte le architetture"))
    metric_cols[3].metric(t("Ultimo aggiornamento"), last_update, t("ora locale"))

    st.write("")
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        st.subheader(t("Attività recente"))
        if not models:
            st.info(t("Non hai ancora modelli. Crea la prima architettura per iniziare."))
        else:
            for model in models[:4]:
                row = st.container(border=True)
                with row:
                    c1, c2, c3 = st.columns([2.4, 1, 0.9])
                    c1.markdown(f"**{model['name']}**")
                    c1.caption(
                        f"{model['task_type']} · {len(model['layers'])} {t('layer')} · {model['optimizer']}"
                    )
                    c2.caption(status_badge(model["status"]))
                    if c3.button(t("Apri"), key=f"dashboard-open-{model['id']}"):
                        st.session_state["selected_model_id"] = model["id"]
                        set_page("Modelli salvati")

    with right:
        st.subheader(t("Stack in evidenza"))
        if models:
            featured = models[0]
            st.markdown(f"### {featured['name']}")
            st.caption(featured["description"])
            st.progress(
                1.0 if featured["status"] == "trained" else 0.35,
                text=t("Pronto per l'analisi") if featured["status"] == "trained" else t("Configurazione salvata"),
            )
            st.write("")
            for index, layer in enumerate(featured["layers"]):
                st.caption(
                    f"{index + 1:02d}  {layer['name']}  ·  {layer['units']} {t('neuroni')}  ·  {layer['activation']}"
                )
        else:
            st.info(t("Il tuo stack apparirà qui dopo il primo salvataggio."))


def render_editor() -> None:
    editor_id = st.session_state.get("editor_model_id")
    title = t("Modifica modello") if editor_id else t("Crea un modello")
    render_header(
        "Workspace / Architecture",
        title,
        t("Definisci il contratto dei dati e componi lo stack layer per layer."),
    )

    if "editor_layers" not in st.session_state:
        prepare_editor()

    st.subheader(t("Dataset"))
    user_datasets = list_datasets(DB_PATH, current_user()["id"])
    ds_choices: dict[str, dict[str, Any] | None] = {"Sintetico (generato)": None}
    ds_choices.update(
        {f"#{row['id']} · {row['name']}": row for row in user_datasets}
    )
    if st.session_state.get("editor_dataset_choice") not in ds_choices:
        st.session_state["editor_dataset_choice"] = "Sintetico (generato)"
    choice_label = st.selectbox(
        t("Sorgente dati"),
        list(ds_choices),
        key="editor_dataset_choice",
        format_func=t,
        help=t(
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
            st.error(
                tf(
                    "CSV non leggibile ({filename}): {error}",
                    filename=chosen_ds["filename"],
                    error=error,
                )
            )
            all_cols = []
        if all_cols:
            feature_columns = st.multiselect(
                t("Colonne feature"),
                all_cols,
                key="editor_features",
                help=t(
                    "Le colonne numeriche entrano dirette; quelle non "
                    "numeriche sono codificate one-hot (una colonna di input "
                    "per categoria)."
                ),
            )
            target_options = [c for c in all_cols if c not in feature_columns]
            if st.session_state.get("editor_target") not in target_options:
                st.session_state["editor_target"] = (
                    target_options[0] if target_options else ""
                )
            target_column = st.selectbox(
                t("Colonna target"),
                target_options,
                key="editor_target",
                help=t(
                    "Per la regressione deve essere numerica; per la "
                    "classificazione i suoi valori distinti diventano le "
                    "classi di output."
                ),
            )
            width_hint = ""
            if feature_columns:
                try:
                    width_hint = (
                        f" · **{datasets.feature_width(chosen_ds['filename'], feature_columns)}** "
                        + t("input dopo l'encoding")
                    )
                except Exception:  # noqa: BLE001 - hint non critico
                    width_hint = ""
            st.caption(
                tf(
                    "**{n_features}** feature selezionate{width_hint} · **{rows}** righe nel CSV. Feature e target derivano input e output della rete al salvataggio.",
                    n_features=len(feature_columns),
                    width_hint=width_hint,
                    rows=chosen_ds["rows_count"],
                )
            )
    else:
        st.caption(
            t(
                "Dati casuali generati a ogni training; per usare dati reali "
                "carica un CSV dalla pagina Dataset."
            )
        )

    st.subheader(t("Identità del modello"))
    with st.form("model-details", clear_on_submit=False):
        col1, col2 = st.columns([1.4, 1])
        name = col1.text_input(t("Nome"), key="editor_name")
        task = col2.selectbox(
            t("Tipo di problema"),
            ["Classificazione", "Regressione", "Rilevamento anomalie", "Previsione"],
            key="editor_task",
            format_func=t,
            help=t(
                "Regressione e Previsione vengono addestrate come regressione (MSE); "
                "Classificazione e Rilevamento anomalie come classificazione."
            ),
        )
        description = st.text_area(
            t("Descrizione"),
            key="editor_description",
            help=t("Annota obiettivo, dataset o ipotesi che vuoi verificare."),
        )
        col3, col4, col5, col6, col7 = st.columns(5)
        input_size = col3.number_input(
            t("Feature in ingresso"), min_value=1, max_value=10000, step=1, key="editor_input_size"
        )
        output_size = col4.number_input(
            t("Output"), min_value=1, max_value=10000, step=1, key="editor_output_size"
        )
        framework = col5.selectbox(
            t("Framework"),
            ["PyTorch", "TensorFlow"],
            key="editor_framework",
            help=t("Il framework scelto verrà usato per eseguire il training reale."),
        )
        optimizer = col6.selectbox(
            t("Ottimizzatore"), ["Adam", "SGD", "RMSprop", "Adagrad"], key="editor_optimizer"
        )
        learning_rate = col7.number_input(
            t("Learning rate"),
            min_value=0.00001,
            max_value=1.0,
            step=0.0001,
            format="%.5f",
            key="editor_learning_rate",
        )
        epochs = st.slider(t("Epoche di training"), 5, 200, key="editor_epochs")

        st.subheader(t("Dati e training"))
        batch_col, seed_col, device_col, patience_col = st.columns(4)
        batch_size = batch_col.number_input(
            t("Batch size"),
            min_value=1,
            max_value=4096,
            step=1,
            key="editor_batch_size",
            help=t("Campioni per mini-batch."),
        )
        seed = seed_col.number_input(
            t("Seed"),
            min_value=-1,
            max_value=2147483647,
            step=1,
            key="editor_seed",
            help=t("-1 = automatico (derivato dall'id del modello)."),
        )
        device = device_col.selectbox(
            t("Device"),
            ["Auto", "CPU", "GPU"],
            key="editor_device",
            help=t("'Auto' usa la GPU se disponibile, altrimenti la CPU."),
        )
        patience = patience_col.number_input(
            t("Early stopping"),
            min_value=0,
            max_value=200,
            step=1,
            key="editor_patience",
            help=t("Epoche senza miglioramento della validation loss prima di fermarsi. 0 = disattivato."),
        )
        aug_col, seq_col = st.columns(2)
        augmentation = aug_col.number_input(
            t("Augmentation (rumore)"),
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            format="%.2f",
            key="editor_augmentation",
            help=t(
                "Deviazione standard del rumore gaussiano aggiunto alle "
                "feature di training (augmentation tabellare). 0 = disattivato."
            ),
        )
        sequence_length = seq_col.number_input(
            t("Sequence length"),
            min_value=1,
            max_value=512,
            step=1,
            key="editor_sequence_length",
            help=t(
                "1 = input piatto. >1 riorganizza le feature in passi per i "
                "layer Conv1D/LSTM (le feature devono essere divisibili)."
            ),
        )
        val_col, test_col = st.columns(2)
        val_pct = val_col.slider(
            t("Validation %"),
            1,
            60,
            key="editor_val_pct",
            help=t("Quota del dataset riservata alla validation."),
        )
        test_pct = test_col.slider(
            t("Test %"),
            0,
            60,
            key="editor_test_pct",
            help=t("Quota riservata al test finale (0 = nessun test set)."),
        )
        train_pct = 100 - int(val_pct) - int(test_pct)
        st.caption(
            tf(
                "Suddivisione del dataset: **{train}%** training · "
                "**{val}%** validation · **{test}%** test.",
                train=train_pct,
                val=int(val_pct),
                test=int(test_pct),
            )
        )

        st.subheader(t("Architettura"))
        st.caption(
            t(
                "Il primo layer è l'ingresso (neuroni = feature in ingresso) e l'ultimo l'uscita "
                "(neuroni = output): le loro dimensioni vengono allineate al salvataggio. "
                "L'attivazione dell'uscita è gestita dalla loss (softmax/sigmoid)."
            )
        )
        edited_layers = st.data_editor(
            pd.DataFrame(st.session_state["editor_layers"]),
            key=st.session_state.get("editor_key", "layers-new"),
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "name": st.column_config.TextColumn(t("Nome layer"), required=True),
                "type": st.column_config.SelectboxColumn(
                    t("Tipo"),
                    options=list(LAYER_TYPES),
                    required=True,
                    help=t("Conv1D e LSTM lavorano sulla sequenza (vedi Sequence length)."),
                ),
                "units": st.column_config.NumberColumn(t("Neuroni"), min_value=1, step=1, required=True),
                "activation": st.column_config.SelectboxColumn(
                    t("Attivazione"),
                    options=["ReLU", "Sigmoid", "Tanh", "Softmax", "Linear", "GELU"],
                    required=True,
                ),
                "dropout": st.column_config.NumberColumn(
                    t("Dropout"), min_value=0.0, max_value=0.9, step=0.05, format="%.2f"
                ),
            },
        )

        st.write("")
        submitted = st.form_submit_button(
            t("Salva architettura") if editor_id else t("Crea modello"),
            type="primary",
        )

    if submitted:
        clean_layers = normalize_layers(edited_layers)
        error: str | None = None
        derived_input = int(input_size)
        derived_output = int(output_size)
        if not name.strip():
            error = t("Inserisci un nome per il modello.")
        elif len(clean_layers) < 2:
            error = t("Servono almeno due layer per descrivere una rete.")
        elif train_pct < 10:
            error = t("Il training set deve contenere almeno il 10% dei dati.")
        elif chosen_ds is not None:
            if not feature_columns:
                error = t("Seleziona almeno una colonna feature del CSV.")
            elif not target_column:
                error = t("Seleziona la colonna target del CSV.")
            elif task in REGRESSION_TASKS and target_column not in numeric_cols:
                error = t("Per la regressione il target deve essere una colonna numerica.")
            else:
                try:
                    derived_input = datasets.feature_width(
                        chosen_ds["filename"], feature_columns
                    )
                except Exception as exc:  # noqa: BLE001 - CSV illeggibile
                    error = tf("Impossibile derivare l'input dal CSV: {error}", error=exc)
                if not error and task in REGRESSION_TASKS:
                    derived_output = 1
                elif not error:
                    num_classes = datasets.count_classes(
                        chosen_ds["filename"], target_column
                    )
                    if num_classes < 2:
                        error = t(
                            "Il target deve avere almeno 2 classi per la "
                            "classificazione."
                        )
                    else:
                        derived_output = 1 if num_classes == 2 else num_classes
        if error is None:
            hidden_types = {layer["type"] for layer in clean_layers[1:-1]}
            if hidden_types & SEQUENCE_LAYER_TYPES and int(sequence_length) < 2:
                error = t(
                    "I layer Conv1D/LSTM richiedono una sequence length "
                    "di almeno 2."
                )
            elif int(sequence_length) > 1 and derived_input % int(sequence_length):
                error = t(
                    "Le feature in ingresso devono essere divisibili per la "
                    "sequence length."
                )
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
                    "augmentation": float(augmentation),
                    "sequence_length": int(sequence_length),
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
            st.success(t("Architettura salvata nel database SQLite."))
            st.session_state["selected_model_id"] = model_id

    st.divider()
    c1, c2 = st.columns([1, 5])
    if c1.button(t("Annulla")):
        set_page("Dashboard")
    c2.caption(t("I dati restano nel file locale data/neural_lab.db."))


def _dataset_label(model: dict[str, Any]) -> str:
    """Etichetta della sorgente dati del modello per le tabelle di dettaglio."""

    if not model.get("dataset_id"):
        return t("Sintetico")
    row = get_dataset(DB_PATH, model["dataset_id"])
    name = row["name"] if row else model.get("dataset_path") or "?"
    target = model.get("target_column") or "?"
    features = len(model.get("feature_columns") or [])
    return tf(
        "CSV · {name} ({features} feature → {target})",
        name=name,
        features=features,
        target=target,
    )


def render_models() -> None:
    models = list_models(DB_PATH, current_user()["id"])
    render_header(
        "Workspace / Library",
        t("Modelli salvati"),
        t("Consulta le architetture disponibili, riapri una bozza o avviane l'allenamento."),
    )

    if st.button(t("＋  Nuovo modello"), type="primary"):
        prepare_editor()
        set_page("Nuovo modello")

    if not models:
        st.info(t("La libreria è vuota. Crea un modello per iniziare."))
        return

    st.write("")
    labels = {model_label(model): model["id"] for model in models}
    default_id = st.session_state.get("selected_model_id", models[0]["id"])
    default_index = max(0, next((i for i, m in enumerate(models) if m["id"] == default_id), 0))
    chosen_label = st.selectbox(t("Seleziona un modello"), list(labels.keys()), index=default_index)
    selected = get_model(DB_PATH, labels[chosen_label])
    if not _owned(selected):
        st.error(t("Modello non disponibile per questo utente."))
        return
    st.session_state["selected_model_id"] = selected["id"]

    action_col1, action_col2, action_col3, action_col4 = st.columns([1, 1, 1, 1.7])
    if action_col1.button(t("Modifica"), width="stretch"):
        prepare_editor(selected)
        set_page("Nuovo modello")
    if action_col2.button(t("Allena"), type="primary", width="stretch"):
        set_page("Allenamento")
    if action_col3.button(t("Duplica"), width="stretch"):
        duplicated = dict(selected)
        duplicated["id"] = None
        duplicated["name"] = f"{selected['name']} — copia"
        duplicated["status"] = "draft"
        duplicated["metrics"] = {}
        duplicated["user_id"] = current_user()["id"]
        save_model(DB_PATH, duplicated)
        flash("success", t("Modello duplicato."))
        st.rerun()
    with action_col4:
        confirm_delete = st.checkbox(t("Conferma eliminazione"), key=f"confirm-delete-{selected['id']}")
        if st.button(t("Elimina modello"), disabled=not confirm_delete, width="stretch"):
            delete_model(DB_PATH, selected["id"])
            st.session_state.pop(f"confirm-delete-{selected['id']}", None)
            flash("success", t("Modello eliminato."))
            st.rerun()

    st.write("")
    overview_col, architecture_col = st.columns([1, 1.2], gap="large")
    with overview_col:
        st.subheader(selected["name"])
        st.caption(status_badge(selected["status"]))
        st.write(selected["description"])
        info = pd.DataFrame(
            [
                [t("Problema"), selected["task_type"]],
                [t("Framework"), selected.get("framework", "PyTorch")],
                [t("Ottimizzatore"), selected["optimizer"]],
                [t("Learning rate"), f"{selected['learning_rate']:.5f}"],
                [t("Epoche"), selected["epochs"]],
                [t("Batch size"), selected.get("batch_size") or DEFAULT_BATCH_SIZE],
                [t("Seed"), t("automatico") if int(selected.get("seed", -1)) < 0 else selected["seed"]],
                [t("Device"), selected.get("device", "Auto")],
                [
                    t("Early stopping"),
                    tf("{n} epoche", n=selected["early_stopping_patience"])
                    if selected.get("early_stopping_patience")
                    else t("disattivato"),
                ],
                [
                    t("Augmentation"),
                    f"±{selected['augmentation']:.2f}"
                    if selected.get("augmentation")
                    else t("disattivata"),
                ],
                [t("Sequence length"), selected.get("sequence_length") or 1],
                [t("Split train/val/test"), split_label(selected)],
                [t("Dataset"), _dataset_label(selected)],
                [t("Input / output"), f"{selected['input_size']} / {selected['output_size']}"],
            ],
            columns=[t("Parametro"), t("Valore")],
        )
        # La colonna mischia int e str: pyarrow rifiuta colonne object
        # eterogenee, quindi va normalizzata a stringhe prima del rendering.
        info[t("Valore")] = info[t("Valore")].astype(str)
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
                "augmentation": selected.get("augmentation", 0.0),
                "sequence_length": selected.get("sequence_length", 1),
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
            t("Esporta architettura e metriche (JSON)"),
            data=json.dumps(export, indent=2, ensure_ascii=False),
            file_name=f"model_{selected['id']}.json",
            mime="application/json",
        )
    with architecture_col:
        st.subheader(t("Stack architetturale"))
        stack_df = pd.DataFrame(selected["layers"])
        st.dataframe(
            stack_df,
            hide_index=True,
            width="stretch",
            column_config={
                "name": t("Layer"),
                "type": t("Tipo"),
                "units": t("Neuroni"),
                "activation": t("Attivazione"),
                "dropout": st.column_config.NumberColumn(t("Dropout"), format="%.2f"),
            },
        )


def render_datasets() -> None:
    render_header(
        "Workspace / Datasets",
        t("Dataset CSV"),
        t("Carica un CSV, controlla l'anteprima e usalo come sorgente dati dei modelli."),
    )

    rows = list_datasets(DB_PATH, current_user()["id"])
    with st.expander(t("Carica un nuovo dataset"), expanded=not rows):
        uploaded = st.file_uploader(
            t("File CSV"),
            type=["csv"],
            help=t("La prima riga deve contenere i nomi delle colonne."),
        )
        if st.button(t("Importa dataset"), type="primary", disabled=uploaded is None):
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
                flash("success", tf("Dataset #{dataset_id} importato.", dataset_id=dataset_id))
                st.rerun()

    if not rows:
        st.info(
            t(
                "Nessun dataset caricato: i modelli useranno i dati sintetici "
                "generati a ogni training."
            )
        )
        return

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "ID": row["id"],
                    t("Nome"): row["name"],
                    t("Righe"): row["rows_count"],
                    t("Colonne"): row["cols_count"],
                    t("Caricato"): row["created_at"],
                }
                for row in rows
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    labels = {f"#{row['id']} · {row['name']}": row for row in rows}
    chosen_label = st.selectbox(t("Dataset"), list(labels), key="dataset_selected")
    selected = labels[chosen_label]
    with st.expander(t("Anteprima (prime 5 righe)")):
        try:
            st.dataframe(
                datasets.preview(selected["filename"]), width="stretch"
            )
        except Exception as error:  # noqa: BLE001 - file spostato/corrotto
            st.error(tf("Anteprima non disponibile: {error}", error=error))

    confirm = st.checkbox(
        t("Conferma eliminazione"), key=f"confirm-dataset-{selected['id']}"
    )
    if st.button(t("Elimina dataset"), disabled=not confirm):
        datasets.delete_dataset(DB_PATH, selected["id"])
        st.session_state.pop(f"confirm-dataset-{selected['id']}", None)
        flash(
            "success",
            t("Dataset eliminato: i modelli collegati tornano ai dati sintetici."),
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
            st.info(
                tf(
                    "Job #{job_id} · {framework} · in coda",
                    job_id=job["id"],
                    framework=job["framework"],
                )
            )
        else:
            total = job["total_epochs"] or 1
            st.progress(
                min(1.0, job["current_epoch"] / total),
                text=(
                    f"Job #{job['id']} · {job['framework']} · "
                    + tf(
                        "epoca {epoch} di {total}",
                        epoch=job["current_epoch"],
                        total=total,
                    )
                ),
            )
        if st.button(t("Annulla"), key=f"cancel-job-{job['id']}"):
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
            flash(
                "success",
                tf(
                    "Job #{job_id} completato: metriche salvate.",
                    job_id=finished["id"],
                ),
            )
        elif finished and finished["status"] == "failed":
            flash(
                "error",
                tf(
                    "Job #{job_id} fallito: {error}.",
                    job_id=finished["id"],
                    error=finished["error"] or t("errore sconosciuto"),
                ),
            )
        st.rerun(scope="app")
    if finished and finished["status"] == "failed":
        st.error(
            tf(
                "Job #{job_id} · {framework} · fallito: {error}",
                job_id=finished["id"],
                framework=finished["framework"],
                error=finished["error"] or t("errore sconosciuto"),
            )
        )
    elif finished and finished["status"] == "cancelled":
        st.caption(
            tf(
                "Job #{job_id} · {framework} · annullato",
                job_id=finished["id"],
                framework=finished["framework"],
            )
        )


def _parse_grid(text: str, cast: Any, fallback: Any) -> list[Any]:
    """Valori da una stringa separata da virgole; campo vuoto = fallback."""

    if not text.strip():
        return [fallback]
    return [cast(part.strip()) for part in text.split(",") if part.strip()]


def render_training() -> None:
    models = list_models(DB_PATH, current_user()["id"])
    render_header(
        "Workspace / Training",
        t("Allenamento e metriche"),
        t("Scegli il framework ed esegui un training reale su dati sintetici o su un CSV importato."),
    )
    if not models:
        st.info(t("Crea prima almeno un modello."))
        if st.button(t("Crea modello"), type="primary"):
            prepare_editor()
            set_page("Nuovo modello")
        return

    labels = {model_label(m): m["id"] for m in models}
    selected_id = st.session_state.get("selected_model_id", models[0]["id"])
    default_index = max(0, next((i for i, m in enumerate(models) if m["id"] == selected_id), 0))
    chosen_label = st.selectbox(t("Modello da allenare"), list(labels.keys()), index=default_index)
    model = get_model(DB_PATH, labels[chosen_label])
    if not _owned(model):
        st.error(t("Modello non disponibile per questo utente."))
        return
    st.session_state["selected_model_id"] = model["id"]

    summary_cols = st.columns(4)
    summary_cols[0].metric(t("Layer"), len(model["layers"]))
    summary_cols[1].metric(t("Epoche"), model["epochs"])
    summary_cols[2].metric(t("Framework"), model.get("framework", "PyTorch"))
    summary_cols[3].metric(t("Ottimizzatore"), model["optimizer"])

    framework = st.radio(
        t("Framework di esecuzione"),
        ["PyTorch", "TensorFlow"],
        index=0 if model.get("framework", "PyTorch") == "PyTorch" else 1,
        horizontal=True,
        help=t("Puoi provare lo stesso modello con entrambi i framework senza modificarne la configurazione salvata."),
    )
    seed_label = t("automatico") if int(model.get("seed", -1)) < 0 else model["seed"]
    st.caption(
        tf(
            "Learning rate: `{lr}` · {dataset} · {input_size} feature in ingresso · split train/val/test {split}%",
            lr=f"{model['learning_rate']:.5f}",
            dataset=_dataset_label(model),
            input_size=model["input_size"],
            split=split_label(model),
        )
    )
    st.caption(
        tf(
            "mini-batch da {batch} · seed {seed} · device {device}",
            batch=int(model.get("batch_size") or DEFAULT_BATCH_SIZE),
            seed=seed_label,
            device=model.get("device", "Auto"),
        )
        + (
            tf(
                " · early stopping dopo {n} epoche",
                n=model["early_stopping_patience"],
            )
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
        resume_options = {t("Da zero (pesi casuali)"): None}
        resume_options.update(
            {
                f"Run #{run['id']} · {run['created_at'][:16].replace('T', ' ')}": run[
                    "checkpoint_path"
                ]
                for run in resumable
            }
        )
        resume_choice = st.selectbox(
            t("Pesi di partenza"),
            list(resume_options),
            help=t(
                "Riprende i pesi di un checkpoint precedente invece di "
                "inizializzarli casualmente; l'ottimizzatore riparte comunque "
                "da zero. Sono elencati solo i run del framework selezionato."
            ),
        )
        resume_from = resume_options[resume_choice]

    run_count = len(runs)
    start_col, compare_col = st.columns([1.6, 1])
    if start_col.button(
        tf("Accoda training con {framework}", framework=framework), type="primary"
    ):
        job_model = dict(model)
        job_model["resume_from"] = resume_from
        enqueue_training_job(DB_PATH, job_model, framework)
        # Il worker esegue in background: il pannello sotto mostra il progresso.
        message = tf("Training accodato con {framework}.", framework=framework)
        if resume_from:
            message += tf(
                " Ripresa dai pesi di {name}.", name=Path(resume_from).name
            )
        flash("success", message)
        st.rerun()
    if compare_col.button(
        tf("Confronta i run ({count})", count=run_count),
        disabled=run_count < 2,
        width="stretch",
    ):
        set_page("Confronto run")

    with st.expander(t("Ricerca iperparametri (grid search)")):
        st.caption(
            t(
                "Valori separati da virgola; il campo vuoto usa il valore del "
                "modello. Ogni combinazione diventa un job in coda e i run "
                "risultanti sono confrontabili in 'Confronto run'."
            )
        )
        grid_lr = st.text_input(
            t("Learning rate"),
            key=f"grid-lr-{model['id']}",
            placeholder=str(model["learning_rate"]),
        )
        grid_batch = st.text_input(
            t("Batch size"),
            key=f"grid-batch-{model['id']}",
            placeholder=str(model.get("batch_size") or DEFAULT_BATCH_SIZE),
        )
        grid_epochs = st.text_input(
            t("Epoche"),
            key=f"grid-epochs-{model['id']}",
            placeholder=str(model["epochs"]),
        )
        grid_optimizers = st.multiselect(
            t("Ottimizzatori"),
            ["Adam", "SGD", "RMSprop", "Adagrad"],
            key=f"grid-opt-{model['id']}",
            placeholder=t("Vuoto = ottimizzatore del modello"),
        )
        if st.button(
            t("Accoda grid search"),
            type="primary",
            key=f"grid-go-{model['id']}",
        ):
            try:
                lr_list = _parse_grid(grid_lr, float, float(model["learning_rate"]))
                batch_list = _parse_grid(
                    grid_batch, int, int(model.get("batch_size") or DEFAULT_BATCH_SIZE)
                )
                epoch_list = _parse_grid(grid_epochs, int, int(model["epochs"]))
            except (TypeError, ValueError) as error:
                st.error(tf("Valori non validi: {error}", error=error))
            else:
                optimizers = grid_optimizers or [model["optimizer"]]
                combos = [
                    (lr, bs, ep, opt)
                    for lr in lr_list
                    for bs in batch_list
                    for ep in epoch_list
                    for opt in optimizers
                ]
                if len(combos) > 24:
                    st.error(
                        tf("{n} combinazioni: riduci sotto 24.", n=len(combos))
                    )
                else:
                    for lr, bs, ep, opt in combos:
                        job_model = dict(model)
                        job_model.update(
                            {
                                "learning_rate": float(lr),
                                "batch_size": int(bs),
                                "epochs": int(ep),
                                "optimizer": opt,
                                "resume_from": None,
                            }
                        )
                        enqueue_training_job(DB_PATH, job_model, framework)
                    flash(
                        "success",
                        tf(
                            "{n} job di training accodati con {framework}.",
                            n=len(combos),
                            framework=framework,
                        ),
                    )
                    st.rerun()

    _job_status_panel(str(DB_PATH), model["id"])

    metrics = model.get("metrics") or {}
    if metrics.get("loss"):
        st.divider()
        st.subheader(t("Ultimo run"))
        final_cols = st.columns(4)
        final_cols[0].metric(t("Loss finale"), f"{metrics['loss'][-1]:.4f}")
        final_cols[1].metric(t("Validation loss"), f"{metrics['val_loss'][-1]:.4f}")
        final_cols[2].metric(t("Accuracy finale"), f"{metrics['accuracy'][-1]:.2%}")
        final_cols[3].metric(t("Validation accuracy"), f"{metrics['val_accuracy'][-1]:.2%}")
        if metrics.get("test_loss"):
            test_cols = st.columns(2)
            test_cols[0].metric(t("Test loss"), f"{metrics['test_loss'][-1]:.4f}")
            test_cols[1].metric(t("Test accuracy"), f"{metrics['test_accuracy'][-1]:.2%}")
        if metrics.get("f1"):
            report_cols = st.columns(3)
            report_cols[0].metric(t("Precision (macro)"), f"{metrics['precision'][-1]:.2%}")
            report_cols[1].metric(t("Recall (macro)"), f"{metrics['recall'][-1]:.2%}")
            report_cols[2].metric(t("F1 (macro)"), f"{metrics['f1'][-1]:.2%}")
        chart = pd.DataFrame(
            {
                t("Epoca"): range(1, len(metrics["loss"]) + 1),
                "Loss": metrics["loss"],
                t("Validation loss"): metrics["val_loss"],
                "Accuracy": metrics["accuracy"],
                t("Validation accuracy"): metrics["val_accuracy"],
            }
        ).set_index(t("Epoca"))
        st.line_chart(chart, height=360)
        matrix = metrics.get("confusion_matrix")
        if matrix:
            st.subheader(t("Matrice di confusione"))
            st.caption(
                t(
                    "Righe = classe reale, colonne = classe predetta (test set). "
                    "Sfumatura proporzionale al conteggio."
                )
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
                    tf("Scarica checkpoint ({name})", name=checkpoint.name),
                    data=checkpoint.read_bytes(),
                    file_name=checkpoint.name,
                    mime="application/octet-stream",
                    help=t(
                        "Pesi del run più recente con checkpoint: .pt per "
                        "PyTorch (state_dict), .keras per TensorFlow."
                    ),
                )
                if checkpoint_run["framework"] == "PyTorch":
                    onnx_key = f"onnx-{checkpoint_run['id']}"
                    if st.button(t("Prepara export ONNX")):
                        try:
                            st.session_state[onnx_key] = (
                                inference.export_onnx_bytes(
                                    checkpoint_run["config"], checkpoint
                                )
                            )
                        except (ValueError, TrainingDependencyError) as error:
                            st.error(str(error))
                    if onnx_key in st.session_state:
                        st.download_button(
                            tf(
                                "Scarica ONNX (run #{run_id})",
                                run_id=checkpoint_run["id"],
                            ),
                            data=st.session_state[onnx_key],
                            file_name=f"run_{checkpoint_run['id']}.onnx",
                            mime="application/octet-stream",
                            help=t("Grafo ONNX con batch dinamico, pronto per onnxruntime."),
                        )
                else:
                    st.caption(
                        t("Export ONNX disponibile solo per i run PyTorch.")
                    )
    else:
        st.info(t("Questo modello non ha ancora metriche. Avvia un training per visualizzare l'andamento."))


def _confusion_matrix_html(matrix: list[list[int]]) -> str:
    """Tabella HTML della matrice di confusione, con celle sfumate in blu.

    L'intensità è proporzionale al conteggio della cella; realizzata in HTML
    per non richiedere matplotlib (pandas Styler ne dipenderebbe).
    """

    size = len(matrix)
    maximum = max((max(row) for row in matrix), default=0) or 1
    header = "".join(
        f"<th style='padding:6px 10px;text-align:center;'>"
        f"{tf('Predetto {j}', j=j)}</th>"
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
            f"<tr><th style='padding:6px 10px;text-align:left;'>"
            f"{tf('Vero {i}', i=i)}</th>{cells}</tr>"
        )
    return (
        "<table style='border-collapse:collapse;'>"
        f"<tr><th></th>{header}</tr>{body}</table>"
    )


def _model_from_run(
    model: dict[str, Any], run: dict[str, Any]
) -> dict[str, Any]:
    """Snapshot del modello per un job che replica la configurazione del run.

    I campi assenti nello snapshot dei run più vecchi mantengono il valore
    corrente del modello; il dataset è riallineato allo snapshot (un run su
    CSV resta su CSV, uno sintetico torna sintetico).
    """

    config = run.get("config") or {}
    job_model = dict(model)
    for key in (
        "task_type", "input_size", "output_size", "optimizer", "learning_rate",
        "epochs", "batch_size", "seed", "device", "early_stopping_patience",
        "augmentation", "sequence_length", "validation_ratio", "test_ratio",
        "layers",
    ):
        if config.get(key) is not None:
            job_model[key] = config[key]
    job_model["dataset_id"] = config.get("dataset_id")
    job_model["dataset_path"] = config.get("dataset_path")
    job_model["feature_columns"] = config.get("feature_columns") or []
    job_model["target_column"] = config.get("target_column")
    job_model["resume_from"] = config.get("resume_from")
    if job_model["dataset_id"] and not job_model["dataset_path"]:
        # I run precedenti non salvavano dataset_path nello snapshot.
        row = get_dataset(DB_PATH, job_model["dataset_id"])
        job_model["dataset_path"] = row["filename"] if row else None
    return job_model


def render_compare() -> None:
    models = list_models(DB_PATH, current_user()["id"])
    render_header(
        "Workspace / Confronto",
        t("Confronta i run"),
        t("Sovrapponi le metriche dei run di uno o più modelli."),
    )
    if not models:
        st.info(t("Crea prima almeno un modello."))
        return

    labels = {model_label(m): m for m in models}
    selected_id = st.session_state.get("selected_model_id", models[0]["id"])
    default_label = next(
        (label for label, m in labels.items() if m["id"] == selected_id),
        list(labels)[0],
    )
    chosen_labels = st.multiselect(
        t("Modelli"),
        list(labels.keys()),
        default=[default_label],
        help=t("Seleziona uno o più modelli: i loro run vengono confrontati insieme."),
    )
    if not chosen_labels:
        st.info(t("Seleziona almeno un modello."))
        return
    chosen_models = [labels[label] for label in chosen_labels]
    st.session_state["selected_model_id"] = chosen_models[0]["id"]

    runs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for item in chosen_models:
        runs.extend(
            (item, run) for run in list_training_runs(DB_PATH, item["id"])
        )
    if not runs:
        st.info(t("Nessun run registrato per i modelli selezionati."))
        if st.button(t("Vai ad Allenamento"), type="primary"):
            set_page("Allenamento")
        return

    run_labels = {
        f"{item['name']} · #{run['id']} · {run['created_at'][:16].replace('T', ' ')} · {run['framework']}": (
            item,
            run,
        )
        for item, run in runs
    }
    chosen_runs = st.multiselect(
        t("Run da confrontare"),
        list(run_labels.keys()),
        default=list(run_labels.keys())[:5],
        help=t("Sono elencati dal più recente."),
    )
    selected_runs = [run_labels[label] for label in chosen_runs]
    if not selected_runs:
        st.info(t("Seleziona almeno un run."))
        return

    table_rows = []
    for item, run in selected_runs:
        m = run["metrics"]
        table_rows.append(
            {
                t("Modello"): item["name"],
                t("Run"): f"#{run['id']}",
                t("Data"): run["created_at"][:16].replace("T", " "),
                t("Framework"): run["framework"],
                t("Epoche"): len(m.get("loss", [])),
                "Loss": m["loss"][-1] if m.get("loss") else None,
                "Val loss": m["val_loss"][-1] if m.get("val_loss") else None,
                "Accuracy": m["accuracy"][-1] if m.get("accuracy") else None,
                "Val accuracy": m["val_accuracy"][-1] if m.get("val_accuracy") else None,
                t("Test loss"): (
                    f"{m['test_loss'][-1]:.4f}" if m.get("test_loss") else "—"
                ),
                t("Test accuracy"): (
                    f"{m['test_accuracy'][-1]:.2%}"
                    if m.get("test_accuracy")
                    else "—"
                ),
                t("F1 (macro)"): (
                    f"{m['f1'][-1]:.2%}" if m.get("f1") else "—"
                ),
            }
        )
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    metric_key = st.segmented_control(
        t("Metrica da sovrapporre"),
        ["loss", "val_loss", "accuracy", "val_accuracy"],
        default="loss",
    )
    chart = pd.DataFrame(
        {
            f"{item['name']} #{run['id']} ({run['framework']})": pd.Series(
                run["metrics"].get(metric_key, []),
                index=range(1, len(run["metrics"].get(metric_key, [])) + 1),
            )
            for item, run in selected_runs
        }
    )
    chart.index.name = t("Epoca")
    st.line_chart(chart, height=320)

    with st.expander(t("Configurazione dei run selezionati")):
        config_rows = []
        for item, run in selected_runs:
            config = run["config"]
            config_rows.append(
                {
                    t("Modello"): item["name"],
                    t("Run"): f"#{run['id']}",
                    t("Ottimizzatore"): config.get("optimizer"),
                    t("Learning rate"): config.get("learning_rate"),
                    t("Epoche"): config.get("epochs"),
                    t("Batch size"): config.get("batch_size"),
                    t("Seed"): config.get("seed"),
                    t("Device"): config.get("device"),
                    t("Early stopping"): config.get("early_stopping_patience"),
                    t("Augmentation"): config.get("augmentation"),
                    t("Seq len"): config.get("sequence_length"),
                    t("Val %"): round(float(config.get("validation_ratio") or 0) * 100),
                    t("Test %"): round(float(config.get("test_ratio") or 0) * 100),
                    t("Da checkpoint"): t("sì") if config.get("resume_from") else t("no"),
                }
            )
        st.dataframe(pd.DataFrame(config_rows), hide_index=True, width="stretch")

    st.subheader(t("Riavvia un run come nuovo job"))
    clone_labels = {
        f"{item['name']} · #{run['id']} · {run['framework']}": (item, run)
        for item, run in selected_runs
    }
    clone_choice = st.selectbox(t("Run da clonare"), list(clone_labels))
    if st.button(t("Accoda clone del job"), type="primary"):
        src_model, src_run = clone_labels[clone_choice]
        job_model = _model_from_run(src_model, src_run)
        enqueue_training_job(DB_PATH, job_model, src_run["framework"])
        flash(
            "success",
            tf(
                "Job accodato con la configurazione del run #{run_id} ({framework}).",
                run_id=src_run["id"],
                framework=src_run["framework"],
            ),
        )
        set_page("Allenamento")


def _show_single_prediction(result: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Riepilogo della previsione per un singolo campione inserito a mano."""

    kind = result["kind"]
    labels = result.get("labels")
    if kind == "regression":
        values = np.asarray(result["raw"]).reshape(-1)
        cols = st.columns(min(4, len(values)))
        for index, value in enumerate(values):
            cols[index % len(cols)].metric(
                tf("Output {index}", index=index + 1), f"{value:.4f}"
            )
    elif kind == "binary":
        probability = float(result["probabilities"][0])
        label = labels[0] if labels else (
            t("Positiva") if int(result["predictions"][0]) else t("Negativa")
        )
        cols = st.columns(2)
        cols[0].metric(t("Probabilità classe positiva"), f"{probability:.2%}")
        cols[1].metric(t("Classe predetta"), label)
    else:
        probabilities = result["probabilities"][0]
        predicted = int(result["predictions"][0])
        label = labels[0] if labels else str(predicted)
        st.success(
            tf(
                "Classe predetta: **{label}** ({prob})",
                label=label,
                prob=f"{probabilities[predicted]:.2%}",
            )
        )
        index = metrics.get("class_labels") or [
            str(i) for i in range(len(probabilities))
        ]
        st.bar_chart(
            pd.DataFrame({t("Probabilità"): probabilities}, index=index),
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
        t("Scarica previsioni (CSV)"),
        data=output.to_csv(index=False),
        file_name=f"predictions_run_{run['id']}.csv",
        mime="text/csv",
    )


def render_inference() -> None:
    models = list_models(DB_PATH, current_user()["id"])
    render_header(
        "Workspace / Inferenza",
        t("Previsioni da checkpoint"),
        t("Carica i pesi di un run completato e calcola previsioni su nuovi dati."),
    )
    if not models:
        st.info(t("Crea prima almeno un modello."))
        return

    labels = {model_label(m): m["id"] for m in models}
    selected_id = st.session_state.get("selected_model_id", models[0]["id"])
    default_index = max(0, next((i for i, m in enumerate(models) if m["id"] == selected_id), 0))
    chosen_label = st.selectbox(t("Modello"), list(labels.keys()), index=default_index)
    model = get_model(DB_PATH, labels[chosen_label])
    if not _owned(model):
        st.error(t("Modello non disponibile per questo utente."))
        return
    st.session_state["selected_model_id"] = model["id"]

    runs = [
        run
        for run in list_training_runs(DB_PATH, model["id"])
        if run.get("checkpoint_path") and Path(run["checkpoint_path"]).exists()
    ]
    if not runs:
        st.info(t("Nessun checkpoint disponibile: completa prima un training."))
        if st.button(t("Vai ad Allenamento"), type="primary"):
            set_page("Allenamento")
        return

    run_labels = {
        f"#{run['id']} · {run['created_at'][:16].replace('T', ' ')} · {run['framework']}": run
        for run in runs
    }
    run = run_labels[st.selectbox(t("Checkpoint del run"), list(run_labels))]
    config = run["config"] or {}
    metrics = run["metrics"] or {}
    input_size = int(config.get("input_size") or model["input_size"])
    raw_features = [str(c) for c in (config.get("feature_columns") or [])]
    categories = metrics.get("feature_categories") or {}
    feature_names = raw_features or [
        f"feature_{i + 1}" for i in range(input_size)
    ]
    st.caption(
        tf(
            "{framework} · {checkpoint} · {input_size} feature in ingresso",
            framework=run["framework"],
            checkpoint=Path(run["checkpoint_path"]).name,
            input_size=input_size,
        )
        + (t(" · z-score del training applicato") if metrics.get("scaler_mean") is not None else "")
        + (t(" · encoding one-hot") if categories else "")
    )

    mode = st.segmented_control(
        t("Sorgente dati"),
        ["Valori manuali", "File CSV"],
        default="Valori manuali",
        format_func=t,
    )
    if mode == "Valori manuali":
        with st.form("inference-manual"):
            cols = st.columns(min(4, len(feature_names)))
            raw_values: list[Any] = []
            for index, name in enumerate(feature_names):
                column = cols[index % len(cols)]
                cats = categories.get(name)
                if cats:
                    raw_values.append(
                        column.selectbox(
                            name, cats, key=f"inference-feature-{index}"
                        )
                    )
                else:
                    raw_values.append(
                        column.number_input(
                            name,
                            value=0.0,
                            format="%.6f",
                            key=f"inference-feature-{index}",
                        )
                    )
            submitted = st.form_submit_button(
                t("Calcola previsione"), type="primary"
            )
        if submitted:
            try:
                rows = (
                    inference.encode_feature_row(raw_values, categories)
                    if categories
                    else np.array([raw_values], dtype="float32")
                )
            except (TypeError, ValueError) as error:
                st.error(str(error))
            else:
                _run_inference(run, config, metrics, rows)
    else:
        uploaded = st.file_uploader(
            t("CSV con una riga per campione"),
            type=["csv"],
            help=t(
                "Per i run su CSV devono essere presenti le colonne feature "
                "originali (quelle categoriche tornano grezze: l'encoding è "
                "applicato automaticamente); altrimenti vengono usate le "
                "prime colonne numeriche."
            ),
        )
        if uploaded is None:
            return
        try:
            frame = pd.read_csv(uploaded)
        except Exception as error:  # noqa: BLE001 - CSV non leggibile
            st.error(tf("CSV non leggibile: {error}", error=error))
            return
        if categories:
            try:
                features = inference.encode_feature_frame(frame, categories)
            except ValueError as error:
                st.error(str(error))
                return
            st.caption(tf("Anteprima delle {n} righe lette:", n=len(frame)))
            st.dataframe(frame.head(), width="stretch")
        else:
            wanted = [str(c) for c in (config.get("feature_columns") or [])]
            if wanted:
                missing = [c for c in wanted if c not in frame.columns]
                if missing:
                    st.error(
                        tf(
                            "Colonne mancanti nel CSV: {missing}",
                            missing=", ".join(missing),
                        )
                    )
                    return
                features = frame[wanted].to_numpy(dtype="float32")
            else:
                numeric = [
                    c
                    for c in frame.columns
                    if pd.api.types.is_numeric_dtype(frame[c])
                ]
                if len(numeric) < input_size:
                    st.error(
                        tf(
                            "Il CSV ha {n} colonne numeriche ma il modello "
                            "ne attende {input_size}.",
                            n=len(numeric),
                            input_size=input_size,
                        )
                    )
                    return
                features = frame[numeric[:input_size]].to_numpy(dtype="float32")
            st.caption(tf("Anteprima delle {n} righe lette:", n=len(features)))
            st.dataframe(frame.head(), width="stretch")
        if st.button(t("Calcola previsioni"), type="primary"):
            _run_inference(
                run,
                config,
                metrics,
                features,
                frame=frame,
            )


def render_documentation() -> None:
    render_header(
        "Workspace / Documentation",
        t("Documentazione"),
        t("Una guida rapida per capire il laboratorio, il formato dei dati e il percorso dalla bozza alle metriche."),
    )
    tab_overview, tab_workflow, tab_data, tab_extend = st.tabs(
        [t("Panoramica"), t("Guida operativa"), t("Dati e database"), t("Estensioni")]
    )
    with tab_overview:
        st.markdown(doc_section("overview"))
    with tab_workflow:
        st.markdown(doc_section("workflow"))
    with tab_data:
        st.markdown(doc_section("data"))
    with tab_extend:
        st.markdown(doc_section("extend"))
    st.download_button(
        t("Scarica la documentazione Markdown"),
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
- layer Dense, Conv1D e LSTM con `sequence_length` per dati sequenziali;
- data augmentation e one-hot encoding delle feature non numeriche nei CSV;
- grid search degli iperparametri via coda dei job;
- export ONNX dei run PyTorch;
- inferenza dai checkpoint su valori manuali o CSV;
- confronto dei run anche tra modelli diversi e clonazione di un run come nuovo job;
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
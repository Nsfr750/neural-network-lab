# Struttura del progetto

Mappa dei file di Neural Network Lab: cosa contiene ogni modulo e come scorrono i dati. Per le decisioni architetturali vedi [ARCHITETTURA.md](ARCHITETTURA.md), per compilare/testare vedi [DEVELOPMENT.md](DEVELOPMENT.md).

## Albero

```text
neural-network-lab/
├── app.py                      # UI Streamlit: pagine, form, grafici e flusso dell'app
├── auth.py                     # Registrazione e login (PBKDF2-HMAC-SHA256 + salt)
├── worker.py                   # Thread daemon che esegue i job di training accodati
├── db.py                       # Schema, migrazioni compatibili e CRUD su SQLite
├── datasets.py                 # Import CSV, one-hot, z-score, anteprime e nomi checkpoint
├── training.py                 # Dataset sintetico/CSV e training PyTorch/TensorFlow
├── inference.py                # Reti dai checkpoint, previsioni ed export ONNX
├── version.py                  # Nome e versione centralizzati (SemVer)
├── lang/
│   ├── __init__.py
│   ├── language_manager.py     # t(), tf(), doc_section(), selettore di lingua in sidebar
│   └── translations.py         # Catalogo EN delle stringhe + documentazione bilingue
├── assets/
│   └── icon.png                # Icona dell'app (page_icon)
├── data/                       # Generato al primo avvio (non versionato)
│   ├── neural_lab.db           # Archivio SQLite: utenti, modelli, run, job, dataset
│   ├── datasets/               # CSV caricati dalla pagina Dataset
│   └── checkpoints/            # Pesi dei run (.pt PyTorch, .keras TensorFlow)
├── tests/                      # Suite unittest (vedi tests/README.md)
├── docs/
│   ├── ARCHITETTURA.md         # Decisioni tecniche, schema dati, estensioni
│   ├── DEVELOPMENT.md          # Setup ambiente, comandi, convenzioni
│   └── STRUCT.md               # Questo file
├── .streamlit/
│   └── config.toml             # Tema scuro, telemetria disattivata
├── requirements.txt            # Dipendenze (tensorflow e onnx opzionali, commentate)
├── run_local.bat / run_local.sh # Avvio rapido in locale
├── CHANGELOG.md                # Storico delle versioni
├── README.md                   # Panoramica e avvio rapido
├── SECURITY.md                 # Policy di sicurezza e segnalazioni
├── TO_DO.md                    # Attività pianificate
└── LICENSE                     # GNU GPL v3
```

## Moduli applicativi

| File | Responsabilità |
| --- | --- |
| `app.py` | Tutte le pagine Streamlit (Dashboard, editor, libreria, Dataset, Allenamento, Confronto, Inferenza, Documentazione), autenticazione, stato di sessione, notifiche toast |
| `auth.py` | `create_user` / `authenticate`: hash PBKDF2 con salt casuale, minimo di lunghezza password |
| `worker.py` | `ensure_worker` avvia un thread daemon che preleva job `queued`, aggiorna progresso/stato e scrive i run completati |
| `db.py` | Connessione SQLite (WAL), `init_db` con migrazioni additive, CRUD di utenti/modelli/run/job/dataset, `enqueue_training_job`, `list_finished_jobs` |
| `datasets.py` | `save_uploaded_csv`, `read_columns`, `load_csv_dataset` (target encode + one-hot + z-score), `feature_width`, `zscore_params`, `count_classes`, `preview` |
| `training.py` | `_dataset` (sintetico o CSV, augmentation, sequence), builder `_torch_network`/`_tensorflow_network` (Dense/Conv1D/LSTM), loop di training, checkpoint, `resume_from` |
| `inference.py` | Ricostruzione della rete dal config del run, `predict`, `encode_feature_row`/`encode_feature_frame` (one-hot), `export_onnx_bytes` |
| `version.py` | `VERSION`, `APP_NAME`, `get_version_string()` |
| `lang/language_manager.py` | Lingua attiva in `st.session_state["language"]`, `t`/`tf` per i testi, `doc_section` per la documentazione, `language_selector` |
| `lang/translations.py` | `SUPPORTED_LANGUAGES`, dizionario `EN` (chiave = stringa italiana) e `DOC_SECTIONS` bilingui |

## Flusso dei dati

1. **Login** (`auth.py` + tabella `users`) sblocca il workspace per `user_id`.
2. **Editor** (`app.py` → `db.save_model`) salva configurazione, layer JSON e sorgente dati in `models`.
3. **Dataset** (`datasets.py` + tabella `datasets` + `data/datasets/`) fornisce CSV reali; altrimenti `training._dataset` genera dati sintetici.
4. **Training** (`db.enqueue_training_job` → tabella `training_jobs` → `worker.py` → `training.train`) produce metriche (`training_runs.metrics_json`) e checkpoint (`data/checkpoints/`).
5. **Confronto/Inferenza** (`app.py` → `db.list_training_runs` / `inference.predict`) legge run e checkpoint; le previsioni riapplicano z-score e one-hot salvati nelle metriche.

## Convenzioni

- Documentazione, commenti e testi UI in **italiano**; l'inglese vive solo in `lang/translations.py`.
- Chiavi di traduzione = stringhe italiane del codice; i valori persistiti (task, pagine, stati) restano italiani e si traducono solo a display.
- Migrazioni DB solo additive (`ALTER TABLE ... ADD COLUMN` con default): database vecchi si aggiornano da soli.
- Nuovi campi di training vanno dichiarati in `training._TRAINING_FIELDS`/`_RUN_CONFIG_FIELDS` per entrare nello snapshot dei job/run.

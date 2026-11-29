# Architettura tecnica

## Responsabilità

L'applicazione è divisa in moduli volutamente piccoli:

- `app.py` gestisce navigazione, autenticazione, form, visualizzazione delle metriche e stato della sessione Streamlit;
- `auth.py` registra e autentica gli utenti (PBKDF2-HMAC-SHA256 con salt);
- `db.py` incapsula connessione, schema, seed iniziale e operazioni CRUD su SQLite;
- `worker.py` esegue in un thread daemon i job di training accodati;
- `datasets.py` gestisce i CSV caricati (file in `data/datasets/`, metadati su `datasets`), l'encoding del target e delle feature non numeriche (one-hot), la standardizzazione delle feature e i nomi dei checkpoint;
- `inference.py` ricostruisce le reti dai checkpoint per le previsioni e l'export ONNX;
- `lang/` gestisce la lingua dell'interfaccia (IT/EN): `language_manager.py` espone `t`/`tf`/`doc_section` e il selettore in sidebar, `translations.py` contiene i termini tradotti e la documentazione bilingue;
- `training.py` prepara il dataset (sintetico o CSV) e costruisce/esegue la rete (Dense, Conv1D, LSTM) con PyTorch oppure TensorFlow, salvando opzionalmente un checkpoint;
- `version.py` espone nome e versione dell'applicazione in un unico punto.

Questa separazione permette di sostituire il dataset o il motore di training senza riscrivere la persistenza o la UI.

## Modello dati

La tabella `models` usa colonne scalari per identità e iperparametri, mentre `layers_json` e `metrics_json` contengono strutture variabili serializzate in JSON. Ogni modello appartiene a un utente (`user_id`) e può puntare a un dataset CSV (`dataset_id`, `dataset_path`, `feature_columns`, `target_column`): il file resta in `data/datasets/` e i metadati nella tabella `datasets`, con `ON DELETE SET NULL` sul riferimento (un modello orfano torna ai dati sintetici). Le tabelle `users`, `training_runs` e `training_jobs` completano lo schema. `training_jobs` conserva uno snapshot completo del modello (`model_json`), lo stato del ciclo di vita (`queued`, `running`, `completed`, `failed`, `cancelled`) e il progresso per epoca: i job in coda sopravvivono al riavvio dell'app. `training_runs.checkpoint_path` registra il file di pesi salvato dal run in `data/checkpoints/`.

Questa scelta è adatta a un laboratorio locale perché:

1. mantiene semplice il file SQLite;
2. consente di aggiungere proprietà ai layer senza migrazioni frequenti;
3. rende esportabile l'intera architettura con una singola query.

Per installazioni esposte o per analisi complesse è consigliabile passare a PostgreSQL e a un gestore di autenticazione dedicato.

## Flusso dell'app

1. Al primo avvio `init_db` crea la tabella e inserisce due esempi (solo alla creazione: eliminare tutti i modelli lascia la libreria vuota).
2. L'editor restituisce una lista di layer normalizzata prima del salvataggio.
3. La libreria legge i record ordinati per ultimo aggiornamento.
4. Il training è accodato come job in `training_jobs` e un thread worker lo esegue in background aggiornando il progresso sul DB; l'annullamento è cooperativo. Ogni esecuzione produce quattro serie temporali (a mini-batch, valutate in modalità eval a fine epoca) più le metriche di test finali e, per la classificazione, matrice di confusione e precision/recall/F1 macro, registrate in `training_runs` con snapshot della configurazione; `metrics_json` del modello conserva l'ultimo run. A fine training il worker salva anche un checkpoint dei pesi (`.pt` / `.keras`) e ne registra il percorso nel run.
5. Il grafico viene ricostruito dai dati persistiti dopo ogni ricaricamento.

## Dataset CSV e checkpoint

Il punto di diramazione del dataset è `_dataset` in `training.py`: se il modello ha `dataset_id` i dati arrivano dal CSV (via `datasets.load_csv_dataset`), altrimenti sono sintetici. Convenzioni del ramo CSV:

- le feature numeriche entrano dirette mentre quelle non numeriche sono codificate one-hot; l'ampiezza risultante deve coincidere con `input_size` e le categorie sono registrate nelle metriche del run per l'inferenza;
- il target di regressione deve essere numerico; in classificazione i valori distinti sono codificati in classi (2 → binario con un'uscita, N → multiclasse con N uscite);
- le feature sono standardizzate con z-score calcolato sul solo training set, per evitare data leakage;
- il dizionario restituito mantiene sempre le chiavi `x_train`, `x_val`, `x_test`, `y_train`, `y_val`, `y_test`.

I checkpoint usano nomi deterministici `job_<id>.pt|.keras` in `data/checkpoints/`: PyTorch salva lo `state_dict`, TensorFlow il modello completo; in entrambi i casi dopo il ripristino dei pesi migliori dell'early stopping.

## Compatibilità

Le colonne aggiunte dopo la prima release (`framework`, poi `batch_size`, `seed`, `device`, `early_stopping_patience`, `validation_ratio`, `test_ratio`, `user_id`, `dataset_id`, `dataset_path`, `feature_columns`, `target_column`, `augmentation`, `sequence_length` su `models` e `checkpoint_path` su `training_runs`) sono introdotte con migrazioni compatibili: i database creati con versioni precedenti vengono aggiornati automaticamente e ricevono i valori predefiniti. I layer dei modelli più vecchi non hanno il campo `type`: viene trattato come `Dense`.

## Versionamento

La versione segue il formato `MAJOR.MINOR.PATCH` ed è definita dalla costante `VERSION` in `version.py`. `app.py` importa la versione da quel modulo per mostrarla nella sidebar e nel titolo della pagina, evitando duplicazioni tra i file.

<!-- markdownlint-disable MD024 --><!-- ### Aggiunto/Modificato si ripetono per versione per il formato Keep a Changelog. -->
# Changelog

Tutte le modifiche rilevanti a Neural Network Lab sono documentate in questo file.

Il formato segue una convenzione simile a [Keep a Changelog](https://keepachangelog.com/it-IT/1.0.0/) e il progetto usa il versionamento semantico.

## [0.6.0] - 2026-11-29

### Aggiunto

- Layer `Conv1D` e `LSTM` oltre al Dense, selezionabili nella colonna "Tipo" dell'editor: con `sequence_length` > 1 l'input piatto è riorganizzato in sequenze di passi e ridotto con media temporale prima dell'uscita (stessa semantica in PyTorch e Keras).
- `sequence_length` e `augmentation` (rumore gaussiano sul training set) come parametri per modello, con migrazione automatica sui database esistenti.
- One-hot encoding delle colonne feature non numeriche nei CSV: `input_size` è derivato dall'ampiezza espansa, le categorie sono salvate nelle metriche del run (`feature_categories`) e riusate in inferenza.
- Grid search degli iperparametri in "Allenamento": liste di learning rate, batch size, epoche e ottimizzatori diventano un job per combinazione (max 24).
- Export ONNX dei run PyTorch dalla sezione "Ultimo run" (richiede il pacchetto opzionale `onnx`).
- In "Confronto run": selezione multipla dei modelli (confronto cross-modello), e "Riavvia un run come nuovo job" per clonare la configurazione di un run in un job accodato.
- Internazionalizzazione dell'interfaccia (IT/EN): selettore di lingua in sidebar, `lang/language_manager.py` (`t`, `tf`, `doc_section`) e `lang/translations.py` con il catalogo inglese e la documentazione in-app bilingue.
- `datasets.feature_categories`, `datasets.feature_width`, `datasets.zscore_params`; `inference.encode_feature_row`/`encode_feature_frame`/`export_onnx_bytes`.

### Modificato

- `datasets.load_csv_dataset` restituisce anche le categorie delle feature; `training._layer_specs` include il tipo di layer in ogni specifica.

## [0.5.0] - 2026-11-29

### Aggiunto

- Ripresa del training da un checkpoint precedente: in "Allenamento" si può scegliere come pesi di partenza un run dello stesso framework (`resume_from` nello snapshot del job); l'ottimizzatore riparte comunque da zero.
- Pagina "Inferenza": previsioni dai checkpoint dei run su valori inseriti a mano o su CSV, con probabilità e nomi delle classi originali per la classificazione.
- I run su CSV registrano nelle metriche lo z-score del training (`scaler_mean`, `scaler_std`) e le etichette delle classi (`class_labels`), riusati in inferenza.
- Notifiche toast in app per i job di training terminati (completati, falliti o annullati) mentre l'app è aperta.
- Icona dell'app da `assets/icon.png`.
- `inference.py` per caricare i checkpoint e produrre previsioni; `db.list_finished_jobs` per le notifiche.
- Test per `worker.py` e il ciclo di vita dei job (`tests/test_worker.py`), per l'inferenza (`tests/test_inference.py`), per la ripresa da checkpoint e per i metadati del dataset.

## [0.4.0] - 2026-11-21

### Aggiunto

- Split train/validation/test configurabile per modello (`validation_ratio`, `test_ratio`; il training è il complemento). Il dataset viene mescolato con il seed del modello prima dello split.
- Batch size, seed (-1 = automatico, derivato dall'id), device Auto/CPU/GPU ed early stopping esposti nell'editor e riepilogati in libreria e nella schermata di allenamento.
- Early stopping sulla validation loss con ripristino dei pesi migliori (PyTorch e TensorFlow).
- Metriche di test finali (`test_loss`, `test_accuracy`) calcolate una sola volta sul test set, se la quota di test è positiva.
- Matrice di confusione e precision/recall/F1 (macro) sul test set per classificazione binaria e multiclasse.
- Tabella `training_runs`: ogni sessione di training è registrata con framework, snapshot della configurazione e metriche; eliminare un modello rimuove i suoi run.
- Autenticazione locale con tabella `users` (PBKDF2-HMAC-SHA256 + salt): ogni utente vede solo i propri modelli, run e job. I modelli preesistenti o dimostrativi sono adottati dal primo utente registrato.
- Training in job asincroni (`training_jobs` + worker in background su `worker.py`): coda persistente, progresso per epoca sul DB, annullamento cooperativo; i job "queued" sopravvivono al riavvio, quelli "running" sono marcati come falliti.
- Connessioni SQLite in modalità WAL con busy timeout per letture e scritture concorrenti (UI + worker).
- Pagina "Confronto run" per sovrapporre metriche e configurazioni di più run dello stesso modello.
- Pagina "Dataset": import di CSV in `data/datasets/` con anteprima ed eliminazione; i dataset sono per-utente.
- Ogni modello può usare un CSV al posto dei dati sintetici: selezione di colonne feature (numeriche) e target nell'editor, con input/output derivati automaticamente (target con 2 classi → uscita binaria; N classi → N uscite; regressione → target numerico). I dati CSV sono standardizzati con z-score calcolato sul solo training set.
- Checkpoint dei run: ogni training completato salva i pesi migliori in `data/checkpoints/` (`.pt` state_dict per PyTorch, `.keras` per TensorFlow) con percorso registrato in `training_runs.checkpoint_path`; scaricabile dalla sezione "Ultimo run".
- Pulsante "Esporta architettura e metriche (JSON)" nella libreria modelli.
- Migrazione automatica delle nuove colonne (`batch_size`, `seed`, `device`, `early_stopping_patience`, `validation_ratio`, `test_ratio`, `user_id`, `dataset_id`, `dataset_path`, `feature_columns`, `target_column` su `models`; `checkpoint_path` su `training_runs`) sui database esistenti.

### Modificato

- La ripartizione predefinita del dataset sintetico è 70/15/15 (prima 80/20 senza test set).
- Modificando i nuovi parametri di training le metriche salvate vengono azzerate e lo stato torna a "bozza".
- Il training non blocca più l'interfaccia: il pulsante accoda un job e un pannello auto-aggiornato ne mostra il progresso.

## [0.3.1] - 2026-10-07

### Corretto

- Eliminando tutti i modelli i due esempi non vengono più reinseriti a ogni rerun: il seed avviene solo alla creazione del database.
- Aprire "Nuovo modello" dalla sidebar parte da un editor vuoto invece di riaprire l'ultimo modello modificato (rischio di sovrascrittura).
- I selectbox di libreria e allenamento usano etichette con id: due modelli con stesso nome e stato non collidono più.
- Il download della documentazione mostra la versione corrente al posto di `{APP_VERSION}` e elenca tutti i moduli.
- La regressione con più di un output genera bersagli con la forma corretta (niente broadcast silenzioso nella loss).
- "Previsione" è addestrata come regressione; "Rilevamento anomalie" come classificazione, in modo esplicito.
- Il primo layer è sempre l'ingresso e l'ultimo l'uscita (non dipende più dal nome); le loro dimensioni sono allineate a `input_size`/`output_size` al salvataggio.
- Modificando architettura o iperparametri le metriche obsolete vengono azzerate e lo stato torna a "bozza"; il duplicato non copia le metriche.
- I messaggi di successo (training, duplica, elimina) non spariscono più con il rerun.
- Le connessioni SQLite vengono chiuse sempre (nessun file bloccato su Windows); il database è inizializzato una volta per processo.
- `.gitignore` rinominato (mancava il punto) ed esteso a `data/*.db`.

### Modificato

- Il training usa mini-batch da 32 campioni (prima un solo passo di gradiente per epoca) e calcola le metriche su tutto il set in modalità eval.
- Modelli demo: "XOR Classifier" rinominato "Baseline Classifier" (il dataset non è XOR), senza metriche inventate, stato "bozza".
- `config.toml`: protezioni XSRF/CORS di nuovo attive, server su `localhost`, telemetria Streamlit disattivata.
- Footer: "All rights reserved" sostituito da "Licenza GNU GPL v3" (coerente con la licenza del progetto).
- Sostituito `use_container_width` con `width="stretch"`.
- `requirements.txt`: dichiarato `numpy`, TensorFlow documentato come opzionale; requisito Python portato a 3.11+.

### Aggiunto

- Test automatici in `tests/` (`python -m unittest discover -s tests -v`).

## [0.3.0] - 2026-08-12

### Aggiunto

- Supporto al training reale con PyTorch e TensorFlow.
- Scelta del framework per modello e per singolo training.
- Dataset sintetico per classificazione e regressione.
- Modulo centralizzato `version.py`.
- Visualizzazione della versione nella sidebar e nel titolo della pagina.
- Pacchetto ZIP per installazione locale.

### Modificato

- Il database esegue una migrazione automatica per la colonna `framework`.
- La documentazione descrive l'estensione verso dataset e checkpoint reali.

## [0.2.0]

### Aggiunto

- Dashboard, libreria modelli ed editor dei layer.
- Persistenza SQLite.
- Simulazione iniziale delle metriche di training.
- Tema scuro Streamlit.
- Documentazione integrata nell'app.

## [0.1.0]

### Aggiunto

- Prima versione funzionante di Neural Network Lab.
- Creazione e gestione delle configurazioni di rete neurale.

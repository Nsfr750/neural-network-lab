"""Termini tradotti dell'interfaccia, indicizzati per lingua e chiave italiana.

Le chiavi sono le stringhe italiane così come appaiono nel codice sorgente:
chi non è presente nel dizionario viene mostrato in italiano (lingua di
default). Per aggiungere una nuova lingua basta creare un altro dizionario con
la stessa chiave e registrarlo in ``TRANSLATIONS``.
"""

from __future__ import annotations

SUPPORTED_LANGUAGES: dict[str, str] = {
    "it": "Italiano",
    "en": "English",
}

# Traduzioni inglesi: chiave = stringa italiana usata nel codice.
EN: dict[str, str] = {
    # Sidebar
    "Progetta. Allena. Analizza.": "Design. Train. Analyze.",
    "Accedi per aprire il tuo workspace.": "Log in to open your workspace.",
    "UTENTE · {user}": "USER · {user}",
    "Workspace": "Workspace",
    "Dashboard": "Dashboard",
    "Nuovo modello": "New model",
    "Modelli salvati": "Saved models",
    "Dataset": "Dataset",
    "Allenamento": "Training",
    "Confronto run": "Run comparison",
    "Inferenza": "Inference",
    "Documentazione": "Documentation",
    "Esci": "Log out",
    "Lingua": "Language",
    "ARCHIVIO LOCALE": "LOCAL ARCHIVE",
    "Versione {version}": "Version {version}",
    "Sessione di lavoro pronta": "Session ready",
    "Licenza GNU GPL v3.": "GNU GPL v3 license.",
    # Autenticazione
    "Accesso": "Access",
    "Accedi o registrati: ogni utente ha il proprio workspace con modelli, run e job separati.": (
        "Log in or sign up: each user has their own workspace with separate models, runs and jobs."
    ),
    "Accedi": "Log in",
    "Registrati": "Sign up",
    "Nome utente": "Username",
    "Password": "Password",
    "Credenziali non valide.": "Invalid credentials.",
    "Crea account": "Create account",
    "Almeno {n} caratteri.": "At least {n} characters.",
    "Account creato: benvenuto nel laboratorio.": "Account created: welcome to the lab.",
    # Notifiche job
    "Training completato: {name} (job #{job_id}).": "Training completed: {name} (job #{job_id}).",
    "Training fallito: {name} (job #{job_id}).": "Training failed: {name} (job #{job_id}).",
    "Training annullato: {name} (job #{job_id}).": "Training cancelled: {name} (job #{job_id}).",
    # Stati dei modelli
    "Addestrato": "Trained",
    "Bozza": "Draft",
    "In corso": "In progress",
    "● Addestrato": "● Trained",
    "○ Bozza": "○ Draft",
    "◌ In corso": "◌ In progress",
    # Dashboard
    "Buongiorno, esploratore.": "Welcome, explorer.",
    "Un punto di controllo per le tue architetture neurali, dalle prime bozze alle metriche di training.": (
        "A checkpoint for your neural architectures, from early drafts to training metrics."
    ),
    "＋  Crea nuovo modello": "＋  Create new model",
    "Modelli": "Models",
    "salvati in locale": "saved locally",
    "Addestrati": "Trained",
    "con metriche disponibili": "with metrics",
    "Layer progettati": "Designed layers",
    "su tutte le architetture": "across all architectures",
    "Ultimo aggiornamento": "Last update",
    "ora locale": "local time",
    "Attività recente": "Recent activity",
    "Non hai ancora modelli. Crea la prima architettura per iniziare.": (
        "You have no models yet. Create your first architecture to get started."
    ),
    "layer": "layers",
    "Apri": "Open",
    "Stack in evidenza": "Featured stack",
    "Pronto per l'analisi": "Ready for analysis",
    "Configurazione salvata": "Configuration saved",
    "neuroni": "units",
    "Il tuo stack apparirà qui dopo il primo salvataggio.": (
        "Your stack will appear here after the first save."
    ),
    # Editor del modello
    "Modifica modello": "Edit model",
    "Crea un modello": "Create a model",
    "Definisci il contratto dei dati e componi lo stack layer per layer.": (
        "Define the data contract and compose the stack layer by layer."
    ),
    "Sintetico (generato)": "Synthetic (generated)",
    "Sorgente dati": "Data source",
    "'Sintetico' genera dati casuali a ogni training; un CSV usa le colonne feature/target selezionate qui sotto.": (
        "'Synthetic' generates random data on each training; a CSV uses the feature/target columns selected below."
    ),
    "Colonne feature": "Feature columns",
    "Le colonne numeriche entrano dirette; quelle non numeriche sono codificate one-hot (una colonna di input per categoria).": (
        "Numeric columns are used directly; non-numeric ones are one-hot encoded (one input column per category)."
    ),
    "Colonna target": "Target column",
    "Per la regressione deve essere numerica; per la classificazione i suoi valori distinti diventano le classi di output.": (
        "It must be numeric for regression; for classification its distinct values become the output classes."
    ),
    "input dopo l'encoding": "inputs after encoding",
    "**{n_features}** feature selezionate{width_hint} · **{rows}** righe nel CSV. Feature e target derivano input e output della rete al salvataggio.": (
        "**{n_features}** features selected{width_hint} · **{rows}** rows in the CSV. Features and target derive the network input and output on save."
    ),
    "Dati casuali generati a ogni training; per usare dati reali carica un CSV dalla pagina Dataset.": (
        "Random data generated on each training; to use real data upload a CSV from the Dataset page."
    ),
    "Identità del modello": "Model identity",
    "Nome": "Name",
    "Tipo di problema": "Problem type",
    "Regressione e Previsione vengono addestrate come regressione (MSE); Classificazione e Rilevamento anomalie come classificazione.": (
        "Regression and Forecasting are trained as regression (MSE); Classification and Anomaly detection as classification."
    ),
    "Classificazione": "Classification",
    "Regressione": "Regression",
    "Rilevamento anomalie": "Anomaly detection",
    "Previsione": "Forecasting",
    "Descrizione": "Description",
    "Annota obiettivo, dataset o ipotesi che vuoi verificare.": (
        "Note the goal, dataset or hypothesis you want to verify."
    ),
    "Feature in ingresso": "Input features",
    "Output": "Output",
    "Framework": "Framework",
    "Il framework scelto verrà usato per eseguire il training reale.": (
        "The selected framework will be used for real training."
    ),
    "Ottimizzatore": "Optimizer",
    "Learning rate": "Learning rate",
    "Epoche di training": "Training epochs",
    "Dati e training": "Data and training",
    "Batch size": "Batch size",
    "Campioni per mini-batch.": "Samples per mini-batch.",
    "Seed": "Seed",
    "-1 = automatico (derivato dall'id del modello).": "-1 = automatic (derived from the model id).",
    "Device": "Device",
    "'Auto' usa la GPU se disponibile, altrimenti la CPU.": "'Auto' uses the GPU if available, otherwise the CPU.",
    "Early stopping": "Early stopping",
    "Epoche senza miglioramento della validation loss prima di fermarsi. 0 = disattivato.": (
        "Epochs without validation loss improvement before stopping. 0 = disabled."
    ),
    "Augmentation (rumore)": "Augmentation (noise)",
    "Deviazione standard del rumore gaussiano aggiunto alle feature di training (augmentation tabellare). 0 = disattivato.": (
        "Standard deviation of the Gaussian noise added to training features (tabular augmentation). 0 = disabled."
    ),
    "Sequence length": "Sequence length",
    "1 = input piatto. >1 riorganizza le feature in passi per i layer Conv1D/LSTM (le feature devono essere divisibili).": (
        "1 = flat input. >1 reshapes the features into steps for Conv1D/LSTM layers (features must be divisible)."
    ),
    "Validation %": "Validation %",
    "Quota del dataset riservata alla validation.": "Share of the dataset reserved for validation.",
    "Test %": "Test %",
    "Quota riservata al test finale (0 = nessun test set).": "Share reserved for the final test (0 = no test set).",
    "Suddivisione del dataset: **{train}%** training · **{val}%** validation · **{test}%** test.": (
        "Dataset split: **{train}%** training · **{val}%** validation · **{test}%** test."
    ),
    "Architettura": "Architecture",
    "Il primo layer è l'ingresso (neuroni = feature in ingresso) e l'ultimo l'uscita (neuroni = output): le loro dimensioni vengono allineate al salvataggio. L'attivazione dell'uscita è gestita dalla loss (softmax/sigmoid).": (
        "The first layer is the input (units = input features) and the last is the output (units = outputs): their sizes are aligned on save. The output activation is handled by the loss (softmax/sigmoid)."
    ),
    "Nome layer": "Layer name",
    "Tipo": "Type",
    "Conv1D e LSTM lavorano sulla sequenza (vedi Sequence length).": (
        "Conv1D and LSTM operate on the sequence (see Sequence length)."
    ),
    "Neuroni": "Units",
    "Attivazione": "Activation",
    "Dropout": "Dropout",
    "Salva architettura": "Save architecture",
    "Crea modello": "Create model",
    "Inserisci un nome per il modello.": "Enter a name for the model.",
    "Servono almeno due layer per descrivere una rete.": "At least two layers are needed to describe a network.",
    "Il training set deve contenere almeno il 10% dei dati.": "The training set must contain at least 10% of the data.",
    "Seleziona almeno una colonna feature del CSV.": "Select at least one CSV feature column.",
    "Seleziona la colonna target del CSV.": "Select the CSV target column.",
    "Per la regressione il target deve essere una colonna numerica.": "For regression the target must be a numeric column.",
    "Impossibile derivare l'input dal CSV: {error}": "Unable to derive the input from the CSV: {error}",
    "Il target deve avere almeno 2 classi per la classificazione.": "The target must have at least 2 classes for classification.",
    "I layer Conv1D/LSTM richiedono una sequence length di almeno 2.": "Conv1D/LSTM layers require a sequence length of at least 2.",
    "Le feature in ingresso devono essere divisibili per la sequence length.": "Input features must be divisible by the sequence length.",
    "Architettura salvata nel database SQLite.": "Architecture saved to the SQLite database.",
    "Annulla": "Cancel",
    "I dati restano nel file locale data/neural_lab.db.": "Data stays in the local file data/neural_lab.db.",
    "Nuovo modello": "New model",
    "Modello sperimentale per il laboratorio.": "Experimental model for the lab.",
    "Sintetico": "Synthetic",
    "CSV · {name} ({features} feature → {target})": "CSV · {name} ({features} features → {target})",
    # Libreria dei modelli
    "Consulta le architetture disponibili, riapri una bozza o avviane l'allenamento.": (
        "Browse the available architectures, reopen a draft or start its training."
    ),
    "＋  Nuovo modello": "＋  New model",
    "La libreria è vuota. Crea un modello per iniziare.": "The library is empty. Create a model to get started.",
    "Seleziona un modello": "Select a model",
    "Modello non disponibile per questo utente.": "Model not available for this user.",
    "Modifica": "Edit",
    "Allena": "Train",
    "Duplica": "Duplicate",
    "Conferma eliminazione": "Confirm deletion",
    "Elimina modello": "Delete model",
    "Modello duplicato.": "Model duplicated.",
    "Modello eliminato.": "Model deleted.",
    "Problema": "Problem",
    "Epoche": "Epochs",
    "automatico": "automatic",
    "{n} epoche": "{n} epochs",
    "disattivato": "disabled",
    "disattivata": "disabled",
    "Augmentation": "Augmentation",
    "Split train/val/test": "Train/val/test split",
    "Input / output": "Input / output",
    "Parametro": "Parameter",
    "Valore": "Value",
    "Esporta architettura e metriche (JSON)": "Export architecture and metrics (JSON)",
    "Stack architetturale": "Architecture stack",
    "Layer": "Layer",
    # Pagina dataset
    "Dataset CSV": "CSV datasets",
    "Carica un CSV, controlla l'anteprima e usalo come sorgente dati dei modelli.": (
        "Upload a CSV, check the preview and use it as a data source for your models."
    ),
    "Carica un nuovo dataset": "Upload a new dataset",
    "File CSV": "CSV file",
    "La prima riga deve contenere i nomi delle colonne.": "The first row must contain the column names.",
    "Importa dataset": "Import dataset",
    "Dataset #{dataset_id} importato.": "Dataset #{dataset_id} imported.",
    "Nessun dataset caricato: i modelli useranno i dati sintetici generati a ogni training.": (
        "No dataset uploaded: models will use the synthetic data generated on each training."
    ),
    "Righe": "Rows",
    "Colonne": "Columns",
    "Caricato": "Uploaded",
    "Anteprima (prime 5 righe)": "Preview (first 5 rows)",
    "Anteprima non disponibile: {error}": "Preview unavailable: {error}",
    "Elimina dataset": "Delete dataset",
    "Dataset eliminato: i modelli collegati tornano ai dati sintetici.": (
        "Dataset deleted: linked models revert to synthetic data."
    ),
    "CSV non leggibile ({filename}): {error}": "Unreadable CSV ({filename}): {error}",
    # Pannello dei job
    "Job #{job_id} · {framework} · in coda": "Job #{job_id} · {framework} · queued",
    "epoca {epoch} di {total}": "epoch {epoch} of {total}",
    "Job #{job_id} completato: metriche salvate.": "Job #{job_id} completed: metrics saved.",
    "Job #{job_id} fallito: {error}.": "Job #{job_id} failed: {error}.",
    "errore sconosciuto": "unknown error",
    "Job #{job_id} · {framework} · fallito: {error}": "Job #{job_id} · {framework} · failed: {error}",
    "Job #{job_id} · {framework} · annullato": "Job #{job_id} · {framework} · cancelled",
    # Allenamento
    "Allenamento e metriche": "Training and metrics",
    "Scegli il framework ed esegui un training reale su dati sintetici o su un CSV importato.": (
        "Choose the framework and run a real training on synthetic data or an imported CSV."
    ),
    "Crea prima almeno un modello.": "Create at least one model first.",
    "Modello da allenare": "Model to train",
    "Framework di esecuzione": "Execution framework",
    "Puoi provare lo stesso modello con entrambi i framework senza modificarne la configurazione salvata.": (
        "You can try the same model with both frameworks without changing its saved configuration."
    ),
    "Learning rate: `{lr}` · {dataset} · {input_size} feature in ingresso · split train/val/test {split}%": (
        "Learning rate: `{lr}` · {dataset} · {input_size} input features · train/val/test split {split}%"
    ),
    "mini-batch da {batch} · seed {seed} · device {device}": "mini-batches of {batch} · seed {seed} · device {device}",
    " · early stopping dopo {n} epoche": " · early stopping after {n} epochs",
    "Da zero (pesi casuali)": "From scratch (random weights)",
    "Pesi di partenza": "Starting weights",
    "Riprende i pesi di un checkpoint precedente invece di inizializzarli casualmente; l'ottimizzatore riparte comunque da zero. Sono elencati solo i run del framework selezionato.": (
        "Resumes the weights of a previous checkpoint instead of initializing them randomly; the optimizer still starts fresh. Only runs of the selected framework are listed."
    ),
    "Accoda training con {framework}": "Queue training with {framework}",
    "Confronta i run ({count})": "Compare runs ({count})",
    "Training accodato con {framework}.": "Training queued with {framework}.",
    " Ripresa dai pesi di {name}.": " Resuming from the weights of {name}.",
    "Ricerca iperparametri (grid search)": "Hyperparameter search (grid search)",
    "Valori separati da virgola; il campo vuoto usa il valore del modello. Ogni combinazione diventa un job in coda e i run risultanti sono confrontabili in 'Confronto run'.": (
        "Comma-separated values; an empty field uses the model's value. Each combination becomes a queued job and the resulting runs can be compared in 'Run comparison'."
    ),
    "Ottimizzatori": "Optimizers",
    "Vuoto = ottimizzatore del modello": "Empty = model optimizer",
    "Accoda grid search": "Queue grid search",
    "Valori non validi: {error}": "Invalid values: {error}",
    "{n} combinazioni: riduci sotto 24.": "{n} combinations: reduce below 24.",
    "{n} job di training accodati con {framework}.": "{n} training jobs queued with {framework}.",
    "Ultimo run": "Latest run",
    "Loss finale": "Final loss",
    "Validation loss": "Validation loss",
    "Accuracy finale": "Final accuracy",
    "Validation accuracy": "Validation accuracy",
    "Test loss": "Test loss",
    "Test accuracy": "Test accuracy",
    "Precision (macro)": "Precision (macro)",
    "Recall (macro)": "Recall (macro)",
    "F1 (macro)": "F1 (macro)",
    "Epoca": "Epoch",
    "Matrice di confusione": "Confusion matrix",
    "Righe = classe reale, colonne = classe predetta (test set). Sfumatura proporzionale al conteggio.": (
        "Rows = actual class, columns = predicted class (test set). Shading is proportional to the count."
    ),
    "Scarica checkpoint ({name})": "Download checkpoint ({name})",
    "Pesi del run più recente con checkpoint: .pt per PyTorch (state_dict), .keras per TensorFlow.": (
        "Weights of the most recent run with a checkpoint: .pt for PyTorch (state_dict), .keras for TensorFlow."
    ),
    "Prepara export ONNX": "Prepare ONNX export",
    "Scarica ONNX (run #{run_id})": "Download ONNX (run #{run_id})",
    "Grafo ONNX con batch dinamico, pronto per onnxruntime.": "ONNX graph with dynamic batch, ready for onnxruntime.",
    "Export ONNX disponibile solo per i run PyTorch.": "ONNX export is only available for PyTorch runs.",
    "Questo modello non ha ancora metriche. Avvia un training per visualizzare l'andamento.": (
        "This model has no metrics yet. Start a training run to see its progress."
    ),
    "Predetto {j}": "Predicted {j}",
    "Vero {i}": "Actual {i}",
    # Confronto run
    "Confronta i run": "Compare runs",
    "Sovrapponi le metriche dei run di uno o più modelli.": "Overlay the metrics of runs from one or more models.",
    "Seleziona uno o più modelli: i loro run vengono confrontati insieme.": (
        "Select one or more models: their runs are compared together."
    ),
    "Seleziona almeno un modello.": "Select at least one model.",
    "Nessun run registrato per i modelli selezionati.": "No runs recorded for the selected models.",
    "Vai ad Allenamento": "Go to Training",
    "Run da confrontare": "Runs to compare",
    "Sono elencati dal più recente.": "Listed from most recent.",
    "Seleziona almeno un run.": "Select at least one run.",
    "Modello": "Model",
    "Run": "Run",
    "Data": "Date",
    "Metrica da sovrapporre": "Metric to overlay",
    "Configurazione dei run selezionati": "Configuration of selected runs",
    "Seq len": "Seq len",
    "Val %": "Val %",
    "Da checkpoint": "From checkpoint",
    "sì": "yes",
    "no": "no",
    "Riavvia un run come nuovo job": "Restart a run as a new job",
    "Run da clonare": "Run to clone",
    "Accoda clone del job": "Queue job clone",
    "Job accodato con la configurazione del run #{run_id} ({framework}).": (
        "Job queued with the configuration of run #{run_id} ({framework})."
    ),
    # Inferenza
    "Previsioni da checkpoint": "Predictions from checkpoint",
    "Carica i pesi di un run completato e calcola previsioni su nuovi dati.": (
        "Load the weights of a completed run and compute predictions on new data."
    ),
    "Modello non disponibile per questo utente.": "Model not available for this user.",
    "Nessun checkpoint disponibile: completa prima un training.": "No checkpoint available: complete a training first.",
    "Checkpoint del run": "Run checkpoint",
    "{framework} · {checkpoint} · {input_size} feature in ingresso": (
        "{framework} · {checkpoint} · {input_size} input features"
    ),
    " · z-score del training applicato": " · training z-score applied",
    " · encoding one-hot": " · one-hot encoding",
    "Valori manuali": "Manual values",
    "File CSV": "CSV file",
    "Calcola previsione": "Compute prediction",
    "CSV con una riga per campione": "CSV with one row per sample",
    "Per i run su CSV devono essere presenti le colonne feature originali (quelle categoriche tornano grezze: l'encoding è applicato automaticamente); altrimenti vengono usate le prime colonne numeriche.": (
        "For CSV-trained runs the original feature columns must be present (categorical ones go back to raw: encoding is applied automatically); otherwise the first numeric columns are used."
    ),
    "CSV non leggibile: {error}": "Unreadable CSV: {error}",
    "Anteprima delle {n} righe lette:": "Preview of the {n} rows read:",
    "Colonne mancanti nel CSV: {missing}": "Missing columns in the CSV: {missing}",
    "Il CSV ha {n} colonne numeriche ma il modello ne attende {input_size}.": (
        "The CSV has {n} numeric columns but the model expects {input_size}."
    ),
    "Calcola previsioni": "Compute predictions",
    "Scarica previsioni (CSV)": "Download predictions (CSV)",
    "Output {index}": "Output {index}",
    "Positiva": "Positive",
    "Negativa": "Negative",
    "Probabilità classe positiva": "Positive class probability",
    "Classe predetta": "Predicted class",
    "Classe predetta: **{label}** ({prob})": "Predicted class: **{label}** ({prob})",
    "Probabilità": "Probability",
    # Documentazione
    "Una guida rapida per capire il laboratorio, il formato dei dati e il percorso dalla bozza alle metriche.": (
        "A quick guide to understand the lab, the data format and the path from draft to metrics."
    ),
    "Panoramica": "Overview",
    "Guida operativa": "How-to guide",
    "Dati e database": "Data and database",
    "Estensioni": "Extensions",
    "Scarica la documentazione Markdown": "Download the Markdown documentation",
}

TRANSLATIONS: dict[str, dict[str, str]] = {
    "it": {},  # l'italiano è la sorgente: nessuna traduzione necessaria
    "en": EN,
}


# Testi lunghi della pagina Documentazione, per sezione e lingua.
DOC_SECTIONS: dict[str, dict[str, str]] = {
    "overview": {
        "it": """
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
            """,
        "en": """
            ### What is Neural Network Lab

            Neural Network Lab is a local environment for designing and cataloging neural network architectures without losing experimental decisions. Each model collects the problem configuration, the chosen framework, the hyperparameters, the layer sequence and, when available, the metrics history.

            The app uses **Python + Streamlit** for the interface, **SQLite** as persistent storage and supports both **PyTorch** and **TensorFlow** for training on synthetic data or imported CSVs. Each user logs in with their own account and only sees their own workspace; trainings run as background jobs with a persistent queue.

            ### The four areas

            - **Dashboard**: library overview and quick access to the latest models.
            - **New model**: editor for identity, hyperparameters and stack.
            - **Saved models**: visual browsing, editing, duplication and deletion.
            - **Training**: real mini-batch training with loss/accuracy charts, also resuming weights from a checkpoint.
            - **Run comparison**: table and overlaid charts of a model's training sessions.
            - **Inference**: predictions from run checkpoints on manual values or CSV.
            """,
    },
    "workflow": {
        "it": """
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
            """,
        "en": """
            ### Suggested workflow

            1. Create a model and give it a name that describes the hypothesis, e.g. `XOR baseline`.
            2. Enter the number of input features and expected outputs.
            3. Choose **PyTorch** or **TensorFlow**.
            4. Build the stack with at least one input layer (the first) and one output layer (the last).
            5. Set optimizer, learning rate and epochs.
            6. Save the architecture to the library.
            7. Open **Training**, choose the framework and launch the real training.
            8. Duplicate the model to create a comparison while keeping a baseline.

            ### Reading the metrics

            - **Loss**: model error on the training set. It should generally decrease.
            - **Validation loss**: error on data not directly used to update the weights.
            - **Accuracy**: percentage of correct predictions on the synthetic training set. For regression it is defined as 1 / (1 + mean absolute error).
            - **Validation accuracy**: accuracy estimated on validation data.
            - **Test loss / Test accuracy**: final metrics on the test set, computed once at the end.
            - **Precision, Recall, F1 (macro)** and **confusion matrix**: binary and multiclass classification only, on the test set.

            If training loss keeps dropping while validation loss grows, it is a sign of overfitting: try reducing complexity, increasing dropout or collecting more data.
            """,
    },
    "data": {
        "it": """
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
            | `augmentation` | Deviazione standard del rumore di augmentation sul training set |
            | `sequence_length` | Passi in cui riorganizzare l'input (1 = input piatto) per layer Conv1D/LSTM |
            | `validation_ratio`, `test_ratio` | Ripartizione del dataset (il training è il resto) |
            | `layers_json` | Stack serializzato in JSON (nome, tipo, neuroni, attivazione, dropout) |
            | `metrics_json` | Cronologia dell'ultimo training |
            | `status` | `draft`, `training` oppure `trained` |
            | `created_at`, `updated_at` | Tracciamento temporale |

            La tabella `training_runs` conserva ogni sessione di training (`model_id`, `framework`, `config_json` con lo snapshot degli iperparametri, `metrics_json`, `checkpoint_path`, `created_at`) ed è la base del confronto tra run.

            La tabella `datasets` registra i CSV caricati (`user_id`, `name`, `filename`, dimensioni, `created_at`); i file restano in `data/datasets/`. Ogni modello può puntare a un dataset (`dataset_id`, `dataset_path`, `feature_columns`, `target_column`) e i campi fanno parte dei parametri di training: cambiarli invalida le metriche.

            La tabella `users` contiene gli account locali (password con PBKDF2 + salt, mai in chiaro) e `training_jobs` la coda dei training in background: snapshot del modello, stato (`queued`, `running`, `completed`, `failed`, `cancelled`), progresso per epoca ed eventuale errore.

            Il file si trova in `data/neural_lab.db`. Per fare un backup è sufficiente copiare quel file mentre l'app non sta scrivendo.
            """,
        "en": """
            ### SQLite schema

            The `models` table contains:

            | Field | Purpose |
            |---|---|
            | `id` | Numeric identifier |
            | `name`, `description` | Model identity and notes |
            | `task_type` | Classification, regression or other problem |
            | `input_size`, `output_size` | Size of the data contract |
            | `framework`, `optimizer`, `learning_rate`, `epochs` | Framework and hyperparameters |
            | `batch_size`, `seed`, `device`, `early_stopping_patience` | Training execution parameters |
            | `augmentation` | Standard deviation of the augmentation noise on the training set |
            | `sequence_length` | Steps to reshape the input into (1 = flat input) for Conv1D/LSTM layers |
            | `validation_ratio`, `test_ratio` | Dataset split (training gets the remainder) |
            | `layers_json` | Stack serialized as JSON (name, type, units, activation, dropout) |
            | `metrics_json` | History of the latest training |
            | `status` | `draft`, `training` or `trained` |
            | `created_at`, `updated_at` | Time tracking |

            The `training_runs` table stores every training session (`model_id`, `framework`, `config_json` with the hyperparameter snapshot, `metrics_json`, `checkpoint_path`, `created_at`) and is the basis of run comparison.

            The `datasets` table records uploaded CSVs (`user_id`, `name`, `filename`, sizes, `created_at`); files stay in `data/datasets/`. Each model can point to a dataset (`dataset_id`, `dataset_path`, `feature_columns`, `target_column`) and those fields are part of the training parameters: changing them invalidates the metrics.

            The `users` table holds local accounts (passwords with PBKDF2 + salt, never in clear text) and `training_jobs` the queue of background trainings: model snapshot, status (`queued`, `running`, `completed`, `failed`, `cancelled`), per-epoch progress and any error.

            The file lives in `data/neural_lab.db`. A backup is just a copy of that file while the app is not writing.
            """,
    },
    "extend": {
        "it": """
            ### Training reale e dataset

            Il laboratorio usa il dataset sintetico generato in memoria oppure il CSV associato al modello (feature numeriche o categoriche: le non numeriche sono codificate one-hot e le categorie sono salvate nelle metriche del run per l'inferenza). I dati CSV sono standardizzati con le statistiche del training set. Le righe sono ripartite in train/validation/test secondo le quote del modello e il training addestra una rete con il framework selezionato. Batch size, seed, device (CPU/GPU), early stopping, augmentation (rumore sul training set) e `sequence_length` sono configurabili per modello; con sequence > 1 o layer Conv1D/LSTM l'input è trattato come sequenza ridotta con media temporale prima dell'uscita. Le metriche di fine epoca sono calcolate sull'intero set in modalità di valutazione; alla fine, se la quota di test è positiva, il test set valuta i pesi migliori. Per classificazione e rilevamento anomalie usa Cross Entropy/Binary Cross Entropy; per regressione e previsione usa Mean Squared Error. Ogni run salva un checkpoint in `data/checkpoints/` (`.pt` o `.keras`), scaricabile dalla sezione "Ultimo run"; i checkpoint PyTorch sono anche esportabili in ONNX (pacchetto `onnx` opzionale).

            ### Allenamento avanzato

            - **Ripresa**: il training può partire dai pesi di un checkpoint precedente dello stesso framework.
            - **Grid search**: liste di learning rate, batch size, epoche e ottimizzatori diventano un job per combinazione.
            - **Clone**: da "Confronto run" un run si riavvia come nuovo job con la stessa configurazione.
            - **Inferenza**: la pagina dedicata produce previsioni dai checkpoint su valori manuali o CSV, riapplicando z-score e one-hot del run.

            ### Collegare un dataset reale

            L'architettura è pronta per collegare un motore come PyTorch o TensorFlow:

            1. sostituisci la funzione `_dataset` con il caricamento del tuo dataset;
            2. mantieni le chiavi `x_train`, `x_val`, `x_test`, `y_train`, `y_val`, `y_test`;
            3. aggiungi un campo per il checkpoint del modello e uno per il dataset;
            4. sposta il training in un job separato per dataset di grandi dimensioni;

            La separazione tra UI, accesso SQLite e motore di simulazione mantiene il passaggio isolato e semplice da testare.
            """,
        "en": """
            ### Real training and datasets

            The lab uses the synthetic dataset generated in memory or the CSV associated with the model (numeric or categorical features: non-numeric ones are one-hot encoded and the categories are saved in the run metrics for inference). CSV data is standardized with the training set statistics. Rows are split into train/validation/test according to the model's quotas and training fits a network with the selected framework. Batch size, seed, device (CPU/GPU), early stopping, augmentation (noise on the training set) and `sequence_length` are configurable per model; with sequence > 1 or Conv1D/LSTM layers the input is treated as a sequence reduced with temporal averaging before the output. End-of-epoch metrics are computed on the whole set in evaluation mode; at the end, if the test quota is positive, the test set evaluates the best weights. Classification and anomaly detection use Cross Entropy/Binary Cross Entropy; regression and forecasting use Mean Squared Error. Each run saves a checkpoint in `data/checkpoints/` (`.pt` or `.keras`), downloadable from the "Latest run" section; PyTorch checkpoints can also be exported to ONNX (optional `onnx` package).

            ### Advanced training

            - **Resume**: training can start from the weights of a previous checkpoint of the same framework.
            - **Grid search**: lists of learning rates, batch sizes, epochs and optimizers become one job per combination.
            - **Clone**: from "Run comparison" a run can be restarted as a new job with the same configuration.
            - **Inference**: the dedicated page produces predictions from checkpoints on manual values or CSV, reapplying the run's z-score and one-hot encoding.

            ### Connecting a real dataset

            The architecture is ready to plug in an engine such as PyTorch or TensorFlow:

            1. replace the `_dataset` function with your dataset loading;
            2. keep the `x_train`, `x_val`, `x_test`, `y_train`, `y_val`, `y_test` keys;
            3. add a field for the model checkpoint and one for the dataset;
            4. move training to a separate job for large datasets;

            The separation between UI, SQLite access and simulation engine keeps the switch isolated and easy to test.
            """,
    },
}

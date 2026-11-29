# Neural Network Lab

Applicazione Python + Streamlit con tema scuro e database SQLite per progettare, salvare e allenare reti neurali.

## Cosa include

- autenticazione locale e workspace separati per utente;
- dashboard con riepilogo della libreria;
- editor visuale degli iperparametri e dei layer;
- persistenza locale in SQLite;
- creazione, modifica, duplicazione ed eliminazione dei modelli;
- training reale con PyTorch o TensorFlow, selezionabile per ogni modello;
- dataset sintetico oppure CSV importato con selezione di feature e target;
- split train/validation/test, batch size, seed, device CPU/GPU ed early stopping configurabili;
- metriche loss, validation loss, accuracy, validation accuracy e metriche di test;
- matrice di confusione e precision/recall/F1 per i problemi di classificazione;
- cronologia dei run di training e pagina di confronto tra run;
- checkpoint `.pt` (PyTorch) e `.keras` (TensorFlow) scaricabili per ogni run;
- export di architettura e metriche in JSON;
- training in job asincroni con coda persistente, progresso live e annullamento;
- ripresa del training dai checkpoint dei run precedenti;
- layer Dense, Conv1D e LSTM con `sequence_length` per dati sequenziali;
- data augmentation (rumore sul training set) e one-hot encoding delle feature non numeriche nei CSV;
- grid search degli iperparametri via coda dei job;
- export ONNX dei run PyTorch;
- inferenza dai checkpoint su valori manuali o CSV;
- confronto dei run anche tra modelli diversi e clonazione di un run come nuovo job;
- notifiche in app per i job di training terminati;
- interfaccia bilingue italiano/inglese con selettore in sidebar;
- documentazione integrata e download in Markdown.

## Avvio locale

Dalla cartella dell'app:

```bash
python -m streamlit run app.py --server.port 5000
```

Il database viene creato automaticamente in `data/neural_lab.db`. Non sono richieste migrazioni manuali. Al primo avvio registra un account dalla scheda **Registrati**: i modelli dimostrativi diventano tuoi.

## Struttura del progetto

```text
neural-network-lab/
├── app.py                      # UI Streamlit e flusso dell'app
├── auth.py                     # Registrazione e login (PBKDF2)
├── worker.py                   # Worker in background per i job di training
├── db.py                       # Schema e operazioni SQLite
├── datasets.py                 # Import CSV, feature/target e checkpoint
├── inference.py                # Previsioni dai checkpoint dei run
├── lang/                       # Lingua interfaccia (IT/EN): manager e traduzioni
├── training.py                 # Training PyTorch/TensorFlow
├── version.py                  # Versione centralizzata dell'app
├── tests/                      # Test automatici (python -m unittest)
├── data/                       # Contiene neural_lab.db, creato al primo avvio
├── .streamlit/config.toml      # Tema scuro e configurazione server
├── requirements.txt            # Dipendenze Python
├── docs/ARCHITETTURA.md        # Note tecniche ed estensioni
├── docs/DEVELOPMENT.md         # Guida per sviluppatori
├── docs/STRUCT.md              # Mappa della struttura del progetto
├── LICENSE                     # GNU GPL v3
├── CHANGELOG.md                # Storico delle versioni
├── TO_DO.md                    # Attività pianificate
└── SECURITY.md                 # Policy di sicurezza
```

## Training

Ogni modello contiene il framework selezionato, PyTorch oppure TensorFlow. Dalla schermata **Allenamento** si accoda un job eseguito in background da un worker: il pannello mostra il progresso per epoca e permette l'annullamento; la coda sopravvive al riavvio dell'app. È possibile provare l'altro framework senza modificare la configurazione salvata.

Il training procede a mini-batch su dati sintetici generati in memoria oppure su un CSV caricato dalla pagina **Dataset**: nell'editor si scelgono le colonne feature (numeriche) e il target, e input/output della rete vengono derivati automaticamente. Le feature CSV sono standardizzate con z-score calcolato sul solo training set; lo split train/validation/test segue le quote del modello.

Ogni run completato salva un checkpoint in `data/checkpoints/` (`.pt` per PyTorch, `.keras` per TensorFlow) scaricabile dalla sezione "Ultimo run", e dalla libreria si può esportare architettura e metriche in JSON.

La documentazione nell'app e in `docs/ARCHITETTURA.md` descrive schema, job di training ed estensioni.

## Versionamento

La versione corrente è definita in `version.py`:

```python
VERSION = "0.6.0"
```

Per una nuova release modifica solo questa costante. L'app mostra automaticamente la versione nella barra laterale e nel titolo della pagina.

## Licenza e sicurezza

Il progetto è distribuito con licenza **GNU General Public License v3**. Consulta `LICENSE` per il testo completo, `SECURITY.md` per la policy di segnalazione e `docs/DEVELOPMENT.md` per il flusso di sviluppo.

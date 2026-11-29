# Development Guide

## Prerequisiti

- Python 3.11 o superiore (richiesto da pandas 3);
- Streamlit;
- Pandas;
- PyTorch e/o TensorFlow per eseguire il training;
- Git, se lavori con più contributori.

Installa tutte le dipendenze con:

```bash
python -m pip install -r requirements.txt
```

## Avvio in sviluppo

Dalla cartella del progetto:

```bash
python -m streamlit run app.py
```

Per usare una porta diversa:

```bash
python -m streamlit run app.py --server.port 5000
```

## Struttura del codice

| File | Responsabilità |
| --- | --- |
| `app.py` | UI Streamlit, autenticazione, navigazione, form e stato della sessione |
| `auth.py` | Registrazione e verifica utenti (PBKDF2) |
| `worker.py` | Thread daemon che esegue i job di training accodati |
| `db.py` | Schema, migrazione e operazioni CRUD su SQLite |
| `datasets.py` | Import CSV, encoding one-hot, z-score e checkpoint |
| `inference.py` | Previsioni dai checkpoint ed export ONNX |
| `lang/` | Lingua dell'interfaccia (IT/EN): manager e traduzioni |
| `training.py` | Dataset sintetico o CSV e training PyTorch/TensorFlow |
| `version.py` | Nome e versione centralizzati |
| `data/neural_lab.db` | Database locale persistente |
| `.streamlit/config.toml` | Tema scuro e configurazione del server |

## Regole di sviluppo

1. Mantieni la logica SQLite in `db.py`; non aprire connessioni direttamente dai componenti UI.
2. Mantieni il training in `training.py`; la UI deve occuparsi solo di avvio, progress e visualizzazione.
3. Quando aggiungi un campo ai modelli, aggiorna la creazione della tabella e aggiungi una migrazione compatibile in `init_db`.
4. Usa `version.py` come unica sorgente per la versione dell'app.
5. Aggiorna `CHANGELOG.md` per ogni modifica rilevante.
6. Non committare `.venv`, cache Python, log o database temporanei.

## Verifiche prima di una release

```bash
python -m py_compile app.py auth.py db.py datasets.py training.py worker.py version.py
python -m unittest discover -s tests -v
python -m streamlit run app.py --server.port 5000
```

Verifica manualmente:

- creazione e modifica di un modello;
- scelta di PyTorch e TensorFlow;
- training breve con entrambi i framework;
- salvataggio e visualizzazione delle metriche;
- apertura della documentazione;
- aggiornamento della versione mostrata nella sidebar.

## Versionamento e release

1. Modifica `VERSION` in `version.py`.
2. Aggiungi una sezione in `CHANGELOG.md`.
3. Esegui le verifiche sopra.
4. Ricrea il pacchetto ZIP locale includendo `LICENSE` e la documentazione.

Il progetto è distribuito con licenza GNU GPL v3. Consulta `LICENSE` per i termini completi.

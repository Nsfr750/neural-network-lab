# Installazione locale

## Requisiti

- Python 3.11 o superiore (richiesto da pandas 3)
- connessione internet al primo avvio per installare Streamlit, Pandas e PyTorch
- alcuni GB di spazio libero (PyTorch è la dipendenza più pesante; TensorFlow è opzionale)

## Linux e macOS

Apri un terminale nella cartella del progetto ed esegui:

```bash
chmod +x run_local.sh
./run_local.sh
```

Lo script crea automaticamente l'ambiente virtuale `.venv`, installa le dipendenze e apre l'app su:

```text
http://localhost:8501
```

## Windows

Apri PowerShell nella cartella del progetto ed esegui:

```powershell
.\run_local.bat
```

In alternativa, i comandi manuali sono:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Avvio manuale

Se hai già installato le dipendenze:

```bash
python -m streamlit run app.py
```

Per usare una porta diversa:

```bash
python -m streamlit run app.py --server.port 5000
```

## Dati locali

Il database viene salvato in `data/neural_lab.db`. Per iniziare da zero, chiudi l'app e rimuovi quel file: al successivo avvio verrà ricreato con i modelli dimostrativi. Eliminare tutti i modelli dall'interfaccia, invece, lascia la libreria vuota.

Per fare un backup è sufficiente copiare il file SQLite. Non sono necessarie migrazioni o servizi esterni.
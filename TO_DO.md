# TO_DO

Attività pianificate per Neural Network Lab.
Legenda: `[ ]` da fare · `[x]` completato.

## Priorità alta

- [x] Ripresa del training da un checkpoint esistente (`.pt` / `.keras`) invece di ripartire sempre da zero.
- [x] Pagina di inferenza: caricare un checkpoint e fare previsioni su nuovi dati (CSV o input manuale).
- [x] Notifica in app al completamento/fallimento di un job di training in coda.
- [x] Copertura dei test per `worker.py` e per il ciclo di vita dei job (queued → running → completed/cancelled).

## Funzionalità

- [ ] Internazionalizzazione dell'interfaccia (IT/EN).
- [ ] Architetture oltre l'MLP: convoluzionali (CNN) per dati immagine e ricorrenti (RNN/LSTM) per serie temporali.
- [ ] Ricerca degli iperparametri (grid/random search) sfruttando la coda dei job.
- [ ] Data augmentation e gestione delle colonne non numeriche (one-hot encoding) nei dataset CSV.
- [ ] Esportazione dei modelli in formato ONNX.
- [ ] Clonazione di un run di training come nuovo job con gli stessi parametri.
- [ ] Grafici delle metriche di più modelli sovrapposti (confronto cross-modello).

## Miglioramenti tecnici

- [ ] Passaggio opzionale a PostgreSQL per installazioni esposte o multi-utente (vedi `docs/ARCHITETTURA.md`).
- [ ] Gestore di autenticazione dedicato (es. OAuth2) come alternativa al login locale PBKDF2.
- [ ] Pulizia automatica dei checkpoint orfani in `data/checkpoints/`.
- [ ] Retry automatico dei job falliti per errori transitori, con contatore dei tentativi.
- [ ] Rotazione e limite di dimensione per i file in `data/datasets/` e `data/checkpoints/`.

## Documentazione

- [ ] Aggiornare `docs/ARCHITETTURA.md` quando vengono introdotte nuove architetture o il backend PostgreSQL.
- [ ] Esempi di CSV di prova in `data/` o `docs/` per testare l'import dataset.
- [ ] Screenshot dell'interfaccia nel `README.md`.

## Idee future

- [ ] Supporto a dataset da URL o da formato Parquet.
- [ ] Scheduler per il riallenamento periodico dei modelli.
- [ ] Compilazione con Nuitka per la distribuzione standalone.


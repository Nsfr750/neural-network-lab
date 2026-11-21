# TODO

## Completate

Le attività già rilasciate sono documentate in `CHANGELOG.md`:

- tabella `training_runs` per conservare più sessioni di training per modello;
- train/validation/test split configurabile;
- batch size, seed, device CPU/GPU ed early stopping nell'interfaccia;
- matrice di confusione e metriche precision/recall/F1;
- pagina per confrontare più run dello stesso modello;
- autenticazione e spazi di lavoro multiutente;
- training in job asincroni con stato persistente;
- import di dataset CSV con selezione di feature e target;
- checkpoint `.pt` (PyTorch) e `.keras` (TensorFlow) per ogni run;
- export di architettura e metriche in JSON.

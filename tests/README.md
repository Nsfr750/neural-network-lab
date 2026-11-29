# Test suite

Suite di test automatica di Neural Network Lab, basata sul modulo standard `unittest` (niente pytest, niente rete, niente file esterni: ogni test lavora su directory temporanee).

## Esecuzione

```bash
# dalla radice del progetto, con l'ambiente attivo
python -m unittest discover -s tests

# verboso
python -m unittest discover -s tests -v

# un solo modulo o un solo test
python -m unittest tests.test_training -v
python -m unittest tests.test_db.DatabaseTests.test_enqueue_training_job -v
```

Con l'ambiente virtuale del progetto su Windows:

```bash
.venv/Scripts/python -m unittest discover -s tests -v
```

Stato attuale: **120 test**, ~13 secondi. I test che richiedono TensorFlow sono **saltati automaticamente** se il pacchetto non è installato; lo stesso vale per l'export ONNX se manca `onnx`.

## Copertura per modulo

| File | Cosa verifica |
| --- | --- |
| `test_auth.py` | `AuthTests`: registrazione, login, password errate, minimo di lunghezza, salt distinti |
| `test_datasets.py` | `DatasetTests`: import CSV, colonne, anteprima, eliminazione, encoding del target, one-hot delle feature non numeriche, `feature_width`, `count_classes`; `EncodingTests`/`ScalerTests`: `zscore_params` e `class_labels` |
| `test_db.py` | `DatabaseTests`: schema e migrazioni, CRUD utenti/modelli/dataset, coda dei job (`enqueue`, `claim`, `cancel`, `list_finished_jobs`), run e config snapshot |
| `test_inference.py` | `TorchInferenceTests`: `predict` da checkpoint (classificazione, binaria, regressione), `encode_feature_row`/`encode_feature_frame`, `export_onnx_bytes`; `TorchCsvHistoryTests`: metadati riusati dal run |
| `test_lang.py` | `LanguageManagerTest`: `t`/`tf`, lingua di default, fallback, `doc_section`; `TranslationsConsistencyTest`: coerenza del catalogo EN |
| `test_training.py` | `TaskKindTests`, `LayerSpecTests`, `DatasetTests`, `ClassificationReportTests`, `DatasetMetadataTests`, `ResumeValidationTests`, `TorchTrainingTests`: split dataset, spec dei layer (Dense/Conv1D/LSTM), training PyTorch sintetico e CSV, augmentation, metriche di test, ripresa da checkpoint; `TensorFlowTrainingTests` (skipped senza TF) |
| `test_worker.py` | `WorkerJobTests`: ciclo di vita dei job (claim, progress, completato, fallito, annullato) e thread reale; `TorchWorkerTests`: job end-to-end con checkpoint |

## Convenzioni

- **`unittest`** puro: classi `*Tests`/`unittest.TestCase`, nessuna fixture esterna.
- **Isolamento**: ogni test crea DB, CSV e checkpoint in `tempfile.TemporaryDirectory()` — `data/` reale non viene mai toccato.
- **Dipendenze opzionali**: i test TensorFlow/ONNX usano `unittest.skipUnless`/guardie di import, così la suite resta verde senza quei pacchetti.
- Per aggiungere un test: nuovo metodo `test_*` nella classe più vicina al comportamento, oppure nuovo file `test_<modulo>.py`.

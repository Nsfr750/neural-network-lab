# Security Policy

## Versioni supportate

| Versione | Supporto sicurezza |
| --- | --- |
| `0.6.x` | Supportata |
| `0.5.x` | Solo correzioni critiche |
| `< 0.5.0` | Non supportata |

## Segnalazione responsabile

Non pubblicare vulnerabilità, credenziali o dati sensibili nelle issue pubbliche.
Invia una segnalazione privata a [info@tuxxle.org](mailto:info@tuxxle.org) descrivendo:

- versione dell'app;
- sistema operativo e versione Python;
- passaggi per riprodurre il problema;
- impatto osservato;
- eventuale proof of concept non distruttiva.

Se non è disponibile un canale privato configurato, apri una issue pubblica senza includere dettagli sfruttabili e chiedi un contatto privato.

## Confini di sicurezza

Neural Network Lab è pensato per l'uso locale o per un piccolo gruppo fidato. Il database SQLite contiene configurazioni, metriche e hash delle password degli utenti: trattalo come un file sensibile.

- L'autenticazione usa PBKDF2-HMAC-SHA256 (200.000 iterazioni) con salt casuale per utente (`auth.py`). Serve a separare i workspace locali, non a esporre l'app su reti non fidate: mancano rate limiting, lockout e sessioni server-side.
- L'isolamento tra utenti è applicativo (`user_id` sui modelli e filtri nelle query): non protegge da chi può modificare il codice o accedere direttamente al file del database.
- Le password non sono mai salvate in chiaro, ma `data/neural_lab.db` contiene gli hash: non pubblicarlo né includerlo in condivisioni o backup non protetti.
- I job di training girano in un thread del processo dell'app: con utenti non fidati o dataset grandi è necessario un isolamento a processo separato.
- I checkpoint in `data/checkpoints/` sono artefatti deserializzati (`torch.load` per `.pt`, `tf.keras.models.load_model` per `.keras`, grafi `.onnx`): inferenza e ripresa devono caricare solo file prodotti dall'app — non caricare checkpoint di provenienza ignota perché la deserializzazione può eseguire codice arbitrario.
- I CSV caricati finiscono in `data/datasets/` e sono letti con pandas prima del training o dell'inferenza: valida dimensioni, tipo e formato prima di importarli; i nomi di colonna e i valori categorici finiscono nelle metriche dei run (`feature_categories`, `class_labels`), quindi non inserire dati sensibili nelle intestazioni.
- Non inserire API key, password o token nei campi descrittivi del modello.
- Non eseguire file o codice Python ricevuto da dataset senza validazione.
- Mantieni le dipendenze aggiornate, soprattutto PyTorch, TensorFlow, Streamlit e Pandas.

## Dipendenze

Le dipendenze Python obbligatorie sono dichiarate in `requirements.txt`; TensorFlow e `onnx` sono opzionali e commentati (necessari rispettivamente per il training TensorFlow e l'export ONNX).

## Privacy e dati

L'app non invia dati a servizi esterni nel flusso corrente (la telemetria di Streamlit è disattivata in `.streamlit/config.toml` e il server ascolta solo su `localhost`). I dati — incluse le credenziali degli utenti in forma di hash — restano nel file SQLite locale e il dataset sintetico viene generato in memoria. Qualsiasi integrazione futura con storage, logging remoto o servizi di training deve essere documentata e sottoposta a revisione.

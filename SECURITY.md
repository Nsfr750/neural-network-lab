# Security Policy

## Versioni supportate

| Versione | Supporto sicurezza |
| --- | --- |
| `0.4.x` | Supportata |
| `< 0.4.0` | Non supportata |

## Segnalazione responsabile

Non pubblicare vulnerabilità, credenziali o dati sensibili nelle issue pubbliche. Invia una segnalazione privata a [info@tuxxle.org](mailto:info@tuxxle.org) descrivendo:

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
- Non inserire API key, password o token nei campi descrittivi del modello.
- Non eseguire file o codice Python ricevuto da dataset senza validazione.
- Valida dimensioni, tipo e formato dei dataset prima di collegarli al training.
- Mantieni le dipendenze aggiornate, soprattutto PyTorch, TensorFlow, Streamlit e Pandas.

## Dipendenze

Le dipendenze Python sono dichiarate in `requirements.txt`. Prima di una release controlla gli avvisi di sicurezza del resolver usato dall'ambiente e aggiorna le versioni compatibili.

## Privacy e dati

L'app non invia dati a servizi esterni nel flusso corrente (la telemetria di Streamlit è disattivata in `.streamlit/config.toml` e il server ascolta solo su `localhost`). I dati — incluse le credenziali degli utenti in forma di hash — restano nel file SQLite locale e il dataset sintetico viene generato in memoria. Qualsiasi integrazione futura con storage, logging remoto o servizi di training deve essere documentata e sottoposta a revisione.

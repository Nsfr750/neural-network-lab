# INST — Compilazione e distribuzione standalone

Script per compilare **Neural Network Lab** in un binario standalone con
[Nuitka](https://nuitka.net/). Il risultato è una cartella distribuibile che
non richiede Python installato sulla macchina di destinazione.

## Come funziona

Un'app Streamlit non può essere compilata direttamente: `app.py` viene
eseguita a runtime dal runtime di Streamlit. Per questo si compila
`launcher.py`, un piccolo entry point che invoca
`streamlit run app.py` con le opzioni di produzione, e si distribuiscono i
moduli dell'app (`app.py`, `auth.py`, `db.py`, …) e le risorse (`lang/`,
`assets/`, `.streamlit/`) come data file accanto al binario.

La build produce:

```text
INST/dist/<os>/launcher.dist/
├── neural-lab(.exe)    # binario compilato (il launcher)
├── app.py, *.py        # moduli dell'app (data file)
├── lang/  assets/  .streamlit/
└── <librerie Python: streamlit, torch, pandas, …>
```

## Prerequisiti

- La `.venv` del progetto deve esistere (gli script la usano
  automaticamente: `.venv\Scripts\python.exe` su Windows,
  `.venv/bin/python` su Linux/macOS). Se manca, eseguire prima
  `run_local.bat` che la crea e installa le dipendenze
- `nuitka`, `ordered-set` e `zstandard` vengono installati
  automaticamente nella `.venv` al primo avvio degli script
- **Windows**: Nuitka scarica automaticamente un compilatore C (gcc/minGW)
  o usa MSVC se installato (`--assume-yes-for-downloads` è già impostato)
- **Linux**: `gcc` o `clang` installati; `patchelf` per `--onefile`
- **macOS**: Xcode Command Line Tools (`xcode-select --install`)

> **Attenzione**: la compilazione deve avvenire con lo stesso Python che
> contiene le dipendenze dell'app (la `.venv`). Invocare `python -m
> nuitka` con il Python di sistema fallisce con "failed to locate
> package 'streamlit'" perché i pacchetti non sono visibili.

## Compilazione

Eseguire lo script **dalla piattaforma di destinazione** — Nuitka non fa
cross-compile:

| Piattaforma | Comando |
| --- | --- |
| Windows | `INST\compile_windows.bat` |
| Linux | `bash INST/compile_linux.sh` |
| macOS | `bash INST/compile_macos.sh` |

Output rispettivamente in `INST/dist/windows/`, `INST/dist/linux/`,
`INST/dist/macos/`. La cartella `launcher.dist/` è il pacchetto da
distribuire (zip/tar): si avvia `neural-lab` (o `neural-lab.exe`) e il
browser si apre su `http://127.0.0.1:8501`.

## Note e avvertenze

- **Dimensione**: l'app dipende da PyTorch (~2+ GB). La distribuzione
  standalone sarà molto pesante; il flag `--include-package=torch` è
  necessario perché `training.py`/`inference.py` lo importano dinamicamente
  all'interno di funzioni. Se PyTorch non serve nella distribuzione si può
  togliere e distribuire senza training (solo con checkpoint Keras), ma non è
  lo scenario previsto.
- **Prima compilazione lenta**: Nuitka compila C++ per ogni modulo; una
  build completa con torch+streamlit può richiedere 30–90 minuti. Le build
  successive sono più rapide grazie alla cache (`ccache`).
- **Icona Windows**: `--windows-icon-from-ico` accetta solo `.ico`; nel
  `.bat` è presente come commento — convertire `assets/icon.png` in
  `assets/icon.ico` e decommentare. Su macOS analogo con `.icns` e
  `--macos-create-app-bundle`.
- **macOS Gatekeeper**: un binario non firmato viene bloccato. Per la
  distribuzione servono `codesign` + notarizzazione Apple, oppure
  `xattr -dr com.apple.quarantine launcher.dist` sul Mac di destinazione.
- **Version info**: gli script leggono `VERSION` da `version.py` e lo
  passano a `--windows-file-version` / `--windows-product-version`;
  aggiornando `version.py` i metadati del binario seguono
  automaticamente.
- **Dati utente**: `data/` (DB SQLite, dataset, checkpoint) NON è inclusa
  nel pacchetto — viene creata al primo avvio nella cartella del binario.
- **Variante onefile**: aggiungere `--onefile` per un singolo eseguibile.
  Sconsigliato con torch (decompressione lenta ad ogni avvio e cartella
  temporanea multi-GB).
- `INST/clean_pycache.py` è una utility preesistente per ripulire
  `__pycache__`/`*.pyc` prima del packaging.
- **Fine riga degli `.sh`**: i file `compile_linux.sh` e
  `compile_macos.sh` devono avere terminazioni LF — con CRLF bash
  fallisce (`bad interpreter` / `\r: command not found`). La regola
  `*.sh text eol=lf` in `.gitattributes` li preserva al checkout; se si
  edita su Windows con un editor che salva CRLF, riconvertire con
  `sed -i 's/\r$//' INST/*.sh` oppure `dos2unix`.

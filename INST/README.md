# INST — Compilazione e distribuzione standalone

Script per compilare **Neural Network Lab** in un binario standalone con
[Nuitka](https://nuitka.net/). Il risultato non richiede Python installato
sulla macchina di destinazione:

- **Windows**: `neural-lab.exe` **singolo file** (`--onefile`, ~160 MB);
- **Linux/macOS**: cartella `launcher.dist/` distribuibile (`--standalone`).

## Come funziona

Architettura **"launcher compilato + dipendenze interpretate"**:

- `launcher.py` è l'unico modulo compilato in nativo. Avvia
  `streamlit run app.py` con le opzioni di produzione e, sotto Nuitka,
  neutralizza il loader dei moduli compilati così che **tutto** il resto si
  risolva da filesystem (vedi i commenti nel file per i dettagli su
  `sys.meta_path`, `sys.path_hooks`, `sys.path_importer_cache` ed eviction
  dei pacchetti embedded).
- Le dipendenze (`streamlit`, `torch`, `pandas`, `numpy`, …), la stdlib
  (`Lib/`) e le estensioni native (`DLLs/*.pyd`) vengono **copiate
  interpretate** da `collect_deps.py` — sono gli stessi file `.py` della
  `.venv`, eseguiti dall'interprete embedded nel binario.
- I moduli dell'app (`app.py`, `auth.py`, `db.py`, …) e le risorse
  (`lang/`, `assets/`, `.streamlit/`) sono data file accanto al binario.

> Perché non compilare anche streamlit/torch? Con il backend C di ripiego
> (zig, usato quando né MSVC né il gcc scaricato da Nuitka sono
> disponibili) il codice Streamlit compilato abortiva a runtime:
> `FAST_FAIL 0xc0000409` in `ucrtbase.dll` dentro `st.cache_resource`.
> Inoltre compilare torch+streamlit richiedeva ~90 minuti; con il solo
> launcher la build Nuitka dura ~2 minuti.

### Layout Windows (`--onefile`)

```text
INST/dist/windows/neural-lab.exe   # singolo eseguibile (~160 MB)
```

Le dipendenze vengono raccolte in `INST/build_deps/` **prima** della build
ed entrano nel payload dell'exe sotto `pylib/` (il launcher la mette in
`sys.path`). Attenzione: `--include-data-dir` copia solo file "non-code"
(esclude `.py`, `.pyd`, `.dll`) — i file di codice vanno inclusi con la
forma ricorsiva `--include-data-files=SRC="pylib/"="**/*.py"` (e `*.pyd`,
`*.dll`).

All'avvio l'exe si auto-estrae in
`%LOCALAPPDATA%\Tuxxle\Neural Network Lab\<VERSION>\`
(`--onefile-tempdir-spec={CACHE_DIR}/{COMPANY}/{PRODUCT}/{VERSION}`):
il primo avvio estrae ~890 MB (qualche decina di secondi), i successivi
riusano la cache e partono subito. Ad ogni nuova versione la cartella
cambia e viene ri-estratta.

### Layout Linux/macOS (`--standalone`)

```text
INST/dist/<os>/launcher.dist/
├── neural-lab          # binario compilato (il launcher)
├── app.py, *.py        # moduli dell'app (data file)
├── lang/  assets/  .streamlit/
└── streamlit/  torch/  … + Lib/  *.so   # pacchetti+stdlib interpretati
```

## Prerequisiti

- La `.venv` del progetto deve esistere (gli script la usano
  automaticamente: `.venv\Scripts\python.exe` su Windows,
  `.venv/bin/python` su Linux/macOS). Se manca, eseguire prima
  `run_local.bat` che la crea e installa le dipendenze
- `nuitka`, `ordered-set` e `zstandard` vengono installati
  automaticamente nella `.venv` al primo avvio degli script
- **Windows**: Nuitka scarica automaticamente un compilatore C
  (`--assume-yes-for-downloads` è già impostato) o usa zig/MSVC se
  disponibili
- **Linux**: `gcc` o `clang` installati; `patchelf` per `--onefile`
- **macOS**: Xcode Command Line Tools (`xcode-select --install`)

> **Attenzione**: la compilazione deve avvenire con lo stesso Python che
> contiene le dipendenze dell'app (la `.venv`): i pacchetti copiati nella
> dist vengono da lì, quindi devono essere installati (`pip install -r
> requirements.txt`).

## Compilazione

Eseguire lo script **dalla piattaforma di destinazione** — Nuitka non fa
cross-compile e `collect_deps.py` copia i binari nativi della piattaforma
corrente:

| Piattaforma | Comando |
| --- | --- |
| Windows | `INST\compile_windows.bat` |
| Linux | `bash INST/compile_linux.sh` |
| macOS | `bash INST/compile_macos.sh` |

Output rispettivamente in `INST/dist/windows/` (singolo `neural-lab.exe`),
`INST/dist/linux/launcher.dist/`, `INST/dist/macos/launcher.dist/`.
Su Windows si distribuisce l'exe così com'è; su Linux/macOS si archivia la
cartella `launcher.dist/` (tar/zip). Si avvia `neural-lab` e il browser si
apre su `http://127.0.0.1:8501`.

### `collect_deps.py`

```text
python INST/collect_deps.py <dist_dir> <pacchetto> [<pacchetto> ...]
```

Copia nella dist la **chiusura delle dipendenze** (via
`importlib.metadata`, con valutazione dei marker di ambiente e top-level
derivati dai record del wheel — serve per casi come `protobuf`→`google`),
i `.dist-info` (necessari a `importlib.metadata.version()` usato da
Streamlit), l'intera stdlib `Lib/` e `DLLs/*.pyd` (gli embedded di Nuitka
coprono solo i moduli rilevati staticamente — es. `secrets`, `http.cookies`,
`encodings.*` non ci sarebbero). I pacchetti non installati sono segnalati
senza bloccare la build (`onnx` è opzionale).

## Note e avvertenze

- **Dimensione**: il payload include PyTorch interpretato (~890 MB non
  compresso); l'exe onefile risulta ~160 MB e si auto-estrae al primo
  avvio. Includere `onnx` nella lista solo se serve l'export ONNX.
- **Build veloce**: solo `launcher.py` è compilato C++; il grosso del
  tempo è la raccolta dei file e la compressione del payload onefile.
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
- **Streamlit "agent skills"**: al primo avvio con browser, Streamlit 1.67
  può creare `.agents/skills/` e `.claude/skills/` (symlink) nella
  cartella di estrazione — sono le skill ufficiali per assistenti AI, si
  possono cancellare senza conseguenze.
- **Dati utente**: `data/` (DB SQLite, dataset, checkpoint) NON è inclusa
  nel pacchetto — viene creata al primo avvio nella cartella di
  estrazione (`%LOCALAPPDATA%\Tuxxle\Neural Network Lab\<VERSION>\`),
  persiste tra i riavvii della stessa versione.
- `INST/clean_pycache.py` è una utility preesistente per ripulire
  `__pycache__`/`*.pyc` prima del packaging.
- **Fine riga degli `.sh`**: i file `compile_linux.sh` e
  `compile_macos.sh` devono avere terminazioni LF — con CRLF bash
  fallisce (`bad interpreter` / `\r: command not found`). La regola
  `*.sh text eol=lf` in `.gitattributes` li preserva al checkout; se si
  edita su Windows con un editor che salva CRLF, riconvertire con
  `sed -i 's/\r$//' INST/*.sh` oppure `dos2unix`.

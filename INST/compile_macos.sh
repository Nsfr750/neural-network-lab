#!/usr/bin/env bash
# ============================================================
# Compilazione standalone di Neural Network Lab con Nuitka (macOS)
# Produce INST/dist/macos/launcher.dist/ con il binario neural-lab
# e opzionalmente Neural Network Lab.app (bundle, senza console).
# Usa la .venv del progetto; Nuitka viene installato se mancante.
# Prerequisiti: Xcode Command Line Tools (clang)
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

# Python dell'ambiente virtuale del progetto (fallback: python3 di sistema)
if [ -x ".venv/bin/python" ]; then
  PYTHON=".venv/bin/python"
else
  PYTHON="${PYTHON:-python3}"
fi

# Nuitka e dipendenze, se mancanti
"$PYTHON" -m nuitka --version >/dev/null 2>&1 || \
  "$PYTHON" -m pip install nuitka ordered-set zstandard

# Versione e metadati da version.py / convenzioni progetto
VERSION="$("$PYTHON" -c "from version import VERSION; print(VERSION)")"
PRODUCT="Neural Network Lab"
COMPANY="Tuxxle"
COPYRIGHT="© Copyright 2024-2026 Tuxxle - All rights reserved."
OUTDIR="INST/dist/macos"

# MODULI dell'app distribuiti come data: Streamlit esegue app.py a runtime.
APP_DATA=(
  --include-data-files=app.py=app.py
  --include-data-files=auth.py=auth.py
  --include-data-files=db.py=db.py
  --include-data-files=datasets.py=datasets.py
  --include-data-files=training.py=training.py
  --include-data-files=inference.py=inference.py
  --include-data-files=worker.py=worker.py
  --include-data-files=version.py=version.py
  --include-data-files=lang/__init__.py=lang/__init__.py
  --include-data-files=lang/language_manager.py=lang/language_manager.py
  --include-data-files=lang/translations.py=lang/translations.py
  --include-data-dir=assets=assets
  --include-data-dir=.streamlit=.streamlit
)

# Per un bundle .app con icona serve un .icns:
# converti assets/icon.png in assets/icon.icns e aggiungi:
#   --macos-create-app-bundle --macos-app-icon=assets/icon.icns
# Dipendenze distribuite INTERPRETATE (copiate da collect_deps.py nella
# dist): solo il launcher è compilato. --nofollow-import-to evita che
# Nuitka segua l'import di streamlit in launcher.py e lo compili.
"$PYTHON" -m nuitka \
  --standalone \
  --assume-yes-for-downloads \
  --show-progress \
  --output-dir="$OUTDIR" \
  --output-filename=neural-lab \
  --remove-output \
  --nofollow-import-to=streamlit \
  --nofollow-import-to=torch \
  --copyright="$COPYRIGHT" \
  "${APP_DATA[@]}" \
  INST/launcher.py

# Copia nella dist i pacchetti interpretati (streamlit, torch, ...),
# la stdlib e le estensioni: sono gli stessi file della venv, eseguiti a
# runtime dal launcher compilato (vedi INST/launcher.py).
"$PYTHON" INST/collect_deps.py "$OUTDIR/launcher.dist" \
  streamlit pandas numpy torch onnx

echo
echo "Build completata: $OUTDIR/launcher.dist/"
echo "Avvia ./neural-lab — l'app si apre su http://127.0.0.1:8501"
echo
echo "Nota Gatekeeper: per distribuire ad altri utenti macOS servono"
echo "firma (codesign) e notarizzazione Apple, oppure chiedi agli utenti di"
echo "eseguire: xattr -dr com.apple.quarantine launcher.dist"

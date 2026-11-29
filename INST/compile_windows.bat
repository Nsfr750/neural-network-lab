@echo off
REM ============================================================
REM Compilazione standalone di Neural Network Lab con Nuitka (Windows)
REM Produce INST\dist\windows\launcher.dist\ con neural-lab.exe
REM Usa la .venv del progetto (stessa di run_local.bat).
REM Nuitka e le sue dipendenze vengono installate automaticamente.
REM ============================================================
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0.."

REM Python dell'ambiente virtuale del progetto
set PY=.venv\Scripts\python.exe
if not exist "%PY%" (
  echo ERRORE: .venv non trovata. Esegui prima run_local.bat per crearla.
  exit /b 1
)

REM Nuitka e dipendenze, se mancanti
%PY% -m nuitka --version >nul 2>&1 || %PY% -m pip install nuitka ordered-set zstandard

REM Versione e metadati da version.py / convenzioni progetto
for /f %%v in ('%PY% -c "from version import VERSION; print(VERSION)"') do set VERSION=%%v
set PRODUCT=Neural Network Lab
set COMPANY=Tuxxle
set COPYRIGHT=© Copyright 2024-2026 Tuxxle - All rights reserved.
set OUTDIR=INST\dist\windows

REM MODULI dell'app distribuiti come data: Streamlit esegue app.py a runtime.
set APP_DATA=--include-data-files=app.py=app.py^
 --include-data-files=auth.py=auth.py^
 --include-data-files=db.py=db.py^
 --include-data-files=datasets.py=datasets.py^
 --include-data-files=training.py=training.py^
 --include-data-files=inference.py=inference.py^
 --include-data-files=worker.py=worker.py^
 --include-data-files=version.py=version.py^
 --include-data-files=lang/__init__.py=lang/__init__.py^
 --include-data-files=lang/language_manager.py=lang/language_manager.py^
 --include-data-files=lang/translations.py=lang/translations.py^
 --include-data-dir=assets=assets^
 --include-data-dir=.streamlit=.streamlit

REM Icona Windows: serve un .ico (Nuitka non accetta .png).
REM Per abilitarla: converti assets\icon.png in assets\icon.ico e togli REM.
REM set ICON=--windows-icon-from-ico=assets\icon.ico

REM Dipendenze distribuite INTERPRETATE (copiate da collect_deps.py nella
REM dist): solo il launcher è compilato. --nofollow-import-to evita che
REM Nuitka segua l'import di streamlit in launcher.py e lo compili (il codice
REM streamlit compilato dal backend zig abortiva a runtime: FAST_FAIL
REM 0xc0000409 in ucrtbase dentro st.cache_resource).
%PY% -m nuitka ^
 --standalone ^
 --assume-yes-for-downloads ^
 --show-progress ^
 --output-dir=%OUTDIR% ^
 --output-filename=neural-lab.exe ^
 --remove-output ^
 --nofollow-import-to=streamlit ^
 --nofollow-import-to=torch ^
 --windows-company-name="%COMPANY%" ^
 --windows-product-name="%PRODUCT%" ^
 --windows-file-version=%VERSION% ^
 --windows-product-version=%VERSION% ^
 --copyright="%COPYRIGHT%" ^
 %ICON% ^
 %APP_DATA% ^
 INST\launcher.py

if errorlevel 1 (
  echo.
  echo COMPILAZIONE FALLITA. Vedi i messaggi sopra.
  exit /b 1
)

REM Copia nella dist i pacchetti interpretati (streamlit, torch, ...),
REM la stdlib e i .pyd: sono gli stessi file della venv, eseguiti a runtime
REM dal launcher compilato (vedi INST\launcher.py).
%PY% INST\collect_deps.py "%OUTDIR%\launcher.dist" streamlit pandas numpy torch onnx

if errorlevel 1 (
  echo.
  echo COPIA DIPENDENZE FALLITA. Vedi i messaggi sopra.
  exit /b 1
)

echo.
echo Build completata: %OUTDIR%\launcher.dist\
echo Avvia neural-lab.exe — l'app si apre su http://127.0.0.1:8501
endlocal

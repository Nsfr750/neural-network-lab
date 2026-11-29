@echo off
REM ============================================================
REM Compilazione standalone di Neural Network Lab con Nuitka (Windows)
REM Produce INST\dist\windows\neural-lab.exe (singolo eseguibile onefile)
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
set DEPSDIR=INST\build_deps

REM Pulizia output/staging precedenti
if exist "%OUTDIR%\launcher.dist" rmdir /s /q "%OUTDIR%\launcher.dist"
if exist "%DEPSDIR%" rmdir /s /q "%DEPSDIR%"

REM Dipendenze raccolte INTERPRETATE in staging: entrano nell'exe onefile
REM sotto pylib/ (il launcher la aggiunge a sys.path). Solo il launcher e'
REM compilato: streamlit/torch compilati dal backend zig abortivano a
REM runtime (FAST_FAIL 0xc0000409 in ucrtbase dentro st.cache_resource).
%PY% INST\collect_deps.py "%DEPSDIR%" streamlit pandas numpy torch onnx
if errorlevel 1 (
  echo.
  echo COPIA DIPENDENZE FALLITA. Vedi i messaggi sopra.
  exit /b 1
)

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

REM --onefile: singolo neural-lab.exe. Le dipendenze di staging entrano nel
REM payload sotto pylib/. Nota: --include-data-dir copia solo i file
REM "non-code" (esclude .py, .pyd e .dll), quindi il codice va aggiunto a
REM parte con la forma ricorsiva --include-data-files=SRC="pylib/"="**/*.py".
REM Il tempdir spec in CACHE_DIR rende l'estrazione persistente per
REM versione (altrimenti ~900 MB estratti ad OGNI avvio).
%PY% -m nuitka ^
 --onefile ^
 --assume-yes-for-downloads ^
 --show-progress ^
 --output-dir=%OUTDIR% ^
 --output-filename=neural-lab.exe ^
 --remove-output ^
 --onefile-tempdir-spec="{CACHE_DIR}/{COMPANY}/{PRODUCT}/{VERSION}" ^
 --nofollow-import-to=streamlit ^
 --nofollow-import-to=torch ^
 --include-data-dir="%DEPSDIR%"=pylib ^
 --include-data-files="%DEPSDIR%"="pylib/"="**/*.py" ^
 --include-data-files="%DEPSDIR%"="pylib/"="**/*.pyd" ^
 --include-data-files="%DEPSDIR%"="pylib/"="**/*.dll" ^
 --windows-company-name="%COMPANY%" ^
 --windows-product-name="%PRODUCT%" ^
 --windows-icon-from-ico="assets\icon.ico" ^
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

rmdir /s /q "%DEPSDIR%"

echo.
echo Build completata: %OUTDIR%\neural-lab.exe (singolo eseguibile)
echo Al primo avvio estrae il payload in %%LOCALAPPDATA%%\%COMPANY%\%PRODUCT%\%VERSION%\
echo Avvia neural-lab.exe — l'app si apre su http://127.0.0.1:8501
endlocal

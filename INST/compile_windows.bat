@echo off
REM ============================================================
REM Compilazione standalone di Neural Network Lab con Nuitka (Windows)
REM Produce INST\dist\windows\launcher.dist\ con neural-lab.exe
REM Prerequisiti: pip install nuitka ordered-set zstandard
REM               (Nuitka scarica MSVC/gcc dipendenze al primo uso)
REM ============================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0.."

REM Versione e metadati da version.py / convenzioni progetto
for /f %%v in ('python -c "from version import VERSION; print(VERSION)"') do set VERSION=%%v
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
 --include-data-dir=lang=lang^
 --include-data-dir=assets=assets^
 --include-data-dir=.streamlit=.streamlit

REM Icona Windows: serve un .ico (Nuitka non accetta .png).
REM Per abilitarla: converti assets\icon.png in assets\icon.ico e togli REM.
REM set ICON=--windows-icon-from-ico=assets\icon.ico

python -m nuitka ^
 --standalone ^
 --assume-yes-for-downloads ^
 --show-progress ^
 --output-dir=%OUTDIR% ^
 --output-filename=neural-lab.exe ^
 --remove-output ^
 --include-package=streamlit ^
 --include-package-data=streamlit ^
 --include-package=torch ^
 --include-package-data=torch ^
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

echo.
echo Build completata: %OUTDIR%\launcher.dist\
echo Avvia neural-lab.exe — l'app si apre su http://127.0.0.1:8501
endlocal

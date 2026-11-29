"""Launcher compilato con Nuitka per la distribuzione standalone.

Streamlit esegue ``app.py`` nel suo runtime: il binario compilato non può
essere l'app stessa, quindi questo launcher punta all'``app.py`` distribuita
accanto all'eseguibile (copiata come data file dagli script di compilazione)
e invoca la CLI di Streamlit con le opzioni di produzione.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    """Avvia `streamlit run app.py` con i flag di produzione."""

    # Sotto Nuitka standalone i moduli compilati fanno shadowing di quelli su
    # filesystem: un pacchetto embedded (es. la stdlib ``http``/``logging``)
    # impedirebbe l'import dei suoi submodule copiati come dati. Rimuoviamo
    # il loader dei moduli compilati da meta_path così tutto si risolve da
    # filesystem in modo uniforme — solo il launcher è compilato, le
    # dipendenze sono le stesse .py della venv.
    if "__compiled__" in globals():
        sys.meta_path[:] = [
            f for f in sys.meta_path
            if type(f).__name__ != "nuitka_module_loader"
        ]
        # Nuitka installa anche un hook in sys.path_hooks che registra il suo
        # loader in path_importer_cache per le directory dei pacchetti: i
        # submodule (es. ``http.cookies``) passerebbero dal registry compilato
        # e non si risolverebbero. Rimosso l'hook e svuotato il cache, i
        # FileFinder standard vengono ricreati su richiesta.
        sys.path_hooks[:] = [
            h for h in sys.path_hooks
            if "nuitka" not in type(h).__name__.lower()
            and "nuitka" not in getattr(h, "__name__", "").lower()
        ]
        sys.path_importer_cache.clear()
        # I pacchetti già importati dall'embedded prima di main() tengono il
        # loro __path__ interno (vuoto o inesistente): li epuriamo così il
        # prossimo import li risolve da filesystem.
        for name, module in list(sys.modules.items()):
            pkg_path = getattr(module, "__path__", None)
            if pkg_path is None:
                continue
            try:
                paths = [Path(p) for p in pkg_path]
            except TypeError:
                paths = []
            if not paths or any(not p.exists() for p in paths):
                sys.modules.pop(name, None)

    # In una build --standalone sys.executable è il binario compilato e
    # app.py è distribuita nella stessa cartella.
    app_dir = Path(sys.executable).resolve().parent
    app_path = app_dir / "app.py"
    if not app_path.exists():
        # Fallback per l'esecuzione non compilata (sviluppo/test).
        app_path = Path(__file__).resolve().parent.parent / "app.py"
    sys.argv = [
        "streamlit",
        "run",
        str(app_path),
        "--server.address=127.0.0.1",
        "--server.port=8501",
        "--global.developmentMode=false",
        "--browser.gatherUsageStats=false",
    ]
    from streamlit.web import cli as streamlit_cli

    return streamlit_cli.main()


if __name__ == "__main__":
    sys.exit(main())

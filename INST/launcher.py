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
        # Nelle build onefile i pacchetti interpretati sono dentro ``pylib/``
        # (vedi compile_windows.bat): va in sys.path come una site-packages.
        # Deve precedere l'import di importlib.machinery: il suo __getattr__
        # lazy (Python 3.14) esegue ``import warnings``, risolvibile da pylib.
        app_dir0 = Path(sys.executable).resolve().parent
        pylib = app_dir0 / "pylib"
        if pylib.is_dir():
            sys.path.insert(0, str(pylib))
        # Pre-popoliamo path_importer_cache con FileFinder standard per ogni
        # directory di pacchetto presente su disco: gli hook Nuitka entrano in
        # gioco solo su cache miss, quindi i submodule (es. ``http.cookies``,
        # ``encodings.raw_unicode_escape``) si risolvono sempre da filesystem.
        from importlib.machinery import (
            BYTECODE_SUFFIXES,
            EXTENSION_SUFFIXES,
            SOURCE_SUFFIXES,
            ExtensionFileLoader,
            FileFinder,
            SourceFileLoader,
            SourcelessFileLoader,
        )

        loaders = [
            (ExtensionFileLoader, EXTENSION_SUFFIXES),
            (SourceFileLoader, SOURCE_SUFFIXES),
            (SourcelessFileLoader, BYTECODE_SUFFIXES),
        ]
        pkg_dirs = {str(app_dir0), str(pylib)} | {
            str(p.parent) for p in app_dir0.rglob("__init__.py")
        }
        for d in pkg_dirs:
            sys.path_importer_cache[d] = FileFinder(d, *loaders)
        # Epuriamo OGNI pacchetto già importato prima di main(): quelli
        # embedded (encodings, importlib, http, logging, ...) hanno __path__
        # interni o loader Nuitka. Ri-risolvendoli da filesystem il mondo
        # degli import diventa uniforme; i moduli non-package (os, sys, io,
        # ...) restano embedded — istanza unica, nessun problema di identità.
        evicted = [
            name
            for name, module in list(sys.modules.items())
            if name != "__main__" and getattr(module, "__path__", None) is not None
        ]
        for name in evicted:
            sys.modules.pop(name, None)
        # Re-importiamo subito i pacchetti epurati: si ri-risolvono da
        # filesystem e i loro __path__ puntano alle directory reali (già
        # coperte dai FileFinder seedati sopra).
        for name in evicted:
            try:
                __import__(name)
            except Exception:
                pass
        # Submodule rimasti embedded (es. ``importlib.machinery``) sotto un
        # parent re-importato non avrebbero l'attributo sul nuovo oggetto
        # modulo — pkgutil/pydoc ci accedono come ``importlib.machinery``:
        # ricolleghiamo esplicitamente gli attributi padre→figlio.
        for name, module in list(sys.modules.items()):
            if "." not in name:
                continue
            parent_name, _, child = name.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent is None:
                continue
            try:
                if getattr(parent, child, None) is not module:
                    setattr(parent, child, module)
            except Exception:
                pass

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

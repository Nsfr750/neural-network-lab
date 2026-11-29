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

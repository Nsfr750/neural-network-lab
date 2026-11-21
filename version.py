"""Versione centralizzata di Neural Network Lab.

Modifica VERSION per preparare una nuova release dell'applicazione.
La funzione get_version mantiene un punto di accesso semplice per altri moduli
o script di packaging.
"""

APP_NAME = "Neural Network Lab"
VERSION = "0.4.0"
APP_VERSION = VERSION


def get_version() -> str:
    """Restituisce la versione corrente in formato semver."""

    return VERSION


def get_version_string() -> str:
    """Restituisce nome e versione in formato leggibile."""

    return f"{APP_NAME} v{VERSION}"
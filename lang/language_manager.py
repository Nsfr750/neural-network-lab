"""Sistema di gestione della lingua dell'interfaccia (IT/EN).

La lingua corrente vive in ``st.session_state["language"]`` ed è per sessione
di browser. Le chiavi di traduzione sono le stringhe italiane usate nel codice
(cfr. ``lang/translations.py``): chi non ha traduzione resta in italiano, la
lingua di default.
"""

from __future__ import annotations

import streamlit as st

from lang.translations import DOC_SECTIONS, SUPPORTED_LANGUAGES, TRANSLATIONS

DEFAULT_LANGUAGE = "it"


def get_language() -> str:
    """Codice della lingua attiva nella sessione corrente."""

    language = st.session_state.get("language", DEFAULT_LANGUAGE)
    if language not in SUPPORTED_LANGUAGES:
        return DEFAULT_LANGUAGE
    return language


def set_language(language: str) -> None:
    """Imposta la lingua della sessione (default se non supportata)."""

    st.session_state["language"] = (
        language if language in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE
    )


def t(text: str) -> str:
    """Traduce una stringa italiana nella lingua attiva.

    Le stringhe senza traduzione registrata tornano invariate: la lingua di
    default è l'italiano e i testi nuovi non rompono l'interfaccia.
    """

    language = get_language()
    if language == DEFAULT_LANGUAGE:
        return text
    return TRANSLATIONS.get(language, {}).get(text, text)


def tf(text: str, **kwargs: object) -> str:
    """Come :func:`t` ma formatta i segnaposto ``{name}`` dopo la traduzione."""

    return t(text).format(**kwargs)


def doc_section(section: str) -> str:
    """Testo di una sezione della documentazione nella lingua attiva."""

    entry = DOC_SECTIONS[section]
    return entry.get(get_language(), entry[DEFAULT_LANGUAGE])


def language_selector() -> None:
    """Selettore di lingua mostrato in cima alla sidebar."""

    languages = list(SUPPORTED_LANGUAGES)
    current = get_language()
    choice = st.sidebar.selectbox(
        t("Lingua"),
        languages,
        index=languages.index(current),
        format_func=lambda code: SUPPORTED_LANGUAGES[code],
    )
    if choice != current:
        st.session_state["language"] = choice
        st.rerun()

"""Test per il sistema di lingue (lang/language_manager.py)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import streamlit as st

from lang.language_manager import (
    DEFAULT_LANGUAGE,
    doc_section,
    get_language,
    set_language,
    t,
    tf,
)
from lang.translations import DOC_SECTIONS, EN, SUPPORTED_LANGUAGES


class LanguageManagerTest(unittest.TestCase):
    """t() restituisce l'italiano di default e traduce quando richiesto."""

    def setUp(self) -> None:
        st.session_state.clear()

    def test_default_language_is_italian(self) -> None:
        self.assertEqual(get_language(), "it")
        self.assertEqual(t("Esci"), "Esci")

    def test_english_translation(self) -> None:
        set_language("en")
        self.assertEqual(get_language(), "en")
        self.assertEqual(t("Esci"), "Log out")
        self.assertEqual(t("Documentazione"), "Documentation")

    def test_unknown_language_falls_back(self) -> None:
        set_language("fr")
        self.assertEqual(get_language(), DEFAULT_LANGUAGE)
        self.assertEqual(t("Esci"), "Esci")

    def test_missing_key_returns_source(self) -> None:
        set_language("en")
        self.assertEqual(t("Stringa senza traduzione"), "Stringa senza traduzione")

    def test_tf_formats_placeholders(self) -> None:
        set_language("en")
        self.assertEqual(
            tf("Almeno {n} caratteri.", n=8), "At least 8 characters."
        )

    def test_doc_sections_exist_for_both_languages(self) -> None:
        for section in ("overview", "workflow", "data", "extend"):
            entry = DOC_SECTIONS[section]
            self.assertIn("it", entry)
            self.assertIn("en", entry)
            self.assertTrue(entry["it"].strip())
            self.assertTrue(entry["en"].strip())

    def test_doc_section_uses_active_language(self) -> None:
        set_language("en")
        self.assertIn("Neural Network Lab", doc_section("overview"))
        set_language("it")
        self.assertIn("Neural Network Lab", doc_section("overview"))

    def test_supported_languages(self) -> None:
        self.assertEqual(SUPPORTED_LANGUAGES, {"it": "Italiano", "en": "English"})


class TranslationsConsistencyTest(unittest.TestCase):
    """Le chiavi EN devono essere stringhe italiane plausibili e uniche."""

    def test_en_dict_nonempty(self) -> None:
        self.assertGreater(len(EN), 100)

    def test_en_values_are_strings(self) -> None:
        for key, value in EN.items():
            self.assertIsInstance(key, str)
            self.assertIsInstance(value, str)
            self.assertTrue(value.strip())

    def test_no_self_translations(self) -> None:
        # Una traduzione uguale alla chiave è inutile (salvo termini tecnici).
        allowed = {
            "Learning rate", "Batch size", "Seed", "Device", "Early stopping",
            "Sequence length", "Dropout", "Workspace", "Dashboard", "Dataset",
            "Framework", "Validation loss", "Validation accuracy", "Test loss",
            "Test accuracy", "Precision (macro)", "Recall (macro)",
            "F1 (macro)", "Augmentation", "File CSV", "Model", "Run",
            "Val %", "Seq len", "Layer", "Output", "Password", "no",
            "Validation %", "Test %", "Input / output", "Output {index}",
        }
        identical = {k for k, v in EN.items() if k == v}
        self.assertLessEqual(identical, allowed)


if __name__ == "__main__":
    unittest.main()

"""Autenticazione locale per Neural Network Lab.

Le password sono salvate come PBKDF2-HMAC-SHA256 con salt casuale per utente,
nel formato ``salt_hex$hash_hex``. Nessun dato di autenticazione lascia il file
SQLite locale.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
from typing import Any

from db import _connect, _now

_ITERATIONS = 200_000
MIN_PASSWORD_LENGTH = 4


def _hash_password(password: str, salt: bytes) -> str:
    """Digest PBKDF2 della password con il salt dato, in esadecimale."""

    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _ITERATIONS
    ).hex()


def create_user(db_path: Path, username: str, password: str) -> int:
    """Crea un utente e adotta i modelli senza proprietario (DB pre-multiutente).

    Solleva ValueError con un messaggio leggibile se il nome è vuoto, la
    password è troppo corta o lo username è già in uso.
    """

    username = username.strip()
    if not username:
        raise ValueError("Inserisci un nome utente.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"La password deve contenere almeno {MIN_PASSWORD_LENGTH} caratteri."
        )
    salt = os.urandom(16)
    digest = _hash_password(password, salt)
    with _connect(db_path) as connection:
        if connection.execute(
            "SELECT 1 FROM users WHERE username = ?", (username,)
        ).fetchone():
            raise ValueError("Nome utente già in uso.")
        cursor = connection.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            (username, f"{salt.hex()}${digest}", _now()),
        )
        user_id = int(cursor.lastrowid)
        # I modelli senza proprietario (database creati prima del multiutente o
        # demo iniziali) passano al primo utente che li adotta.
        connection.execute(
            "UPDATE models SET user_id = ? WHERE user_id IS NULL", (user_id,)
        )
    return user_id


def authenticate(
    db_path: Path, username: str, password: str
) -> dict[str, Any] | None:
    """Verifica le credenziali; restituisce {id, username} o None."""

    with _connect(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE username = ?", (username.strip(),)
        ).fetchone()
    if row is None:
        return None
    salt_hex, expected = row["password_hash"].split("$", 1)
    digest = _hash_password(password, bytes.fromhex(salt_hex))
    if hmac.compare_digest(digest, expected):
        return {"id": row["id"], "username": row["username"]}
    return None

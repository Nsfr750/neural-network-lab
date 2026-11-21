import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import auth  # noqa: E402
import db  # noqa: E402


class AuthTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "lab.db"
        db.init_db(self.path)

    def test_create_and_authenticate(self):
        user_id = auth.create_user(self.path, "alice", "segreta")
        user = auth.authenticate(self.path, "alice", "segreta")
        self.assertEqual(user, {"id": user_id, "username": "alice"})

    def test_wrong_password_and_unknown_user_return_none(self):
        auth.create_user(self.path, "alice", "segreta")
        self.assertIsNone(auth.authenticate(self.path, "alice", "sbagliata"))
        self.assertIsNone(auth.authenticate(self.path, "bob", "segreta"))

    def test_duplicate_username_is_rejected(self):
        auth.create_user(self.path, "alice", "segreta")
        with self.assertRaises(ValueError):
            auth.create_user(self.path, "alice", "altra")

    def test_short_password_and_empty_name_are_rejected(self):
        with self.assertRaises(ValueError):
            auth.create_user(self.path, "alice", "ab")
        with self.assertRaises(ValueError):
            auth.create_user(self.path, "   ", "segreta")

    def test_first_user_adopts_orphan_models(self):
        user_id = auth.create_user(self.path, "alice", "segreta")
        models = db.list_models(self.path, user_id=user_id)
        # i due modelli demo (user_id NULL) passano al primo registrato
        self.assertEqual(len(models), 2)
        other_id = auth.create_user(self.path, "bob", "segreta")
        self.assertEqual(db.list_models(self.path, user_id=other_id), [])

    def test_password_is_not_stored_in_plaintext(self):
        import sqlite3

        auth.create_user(self.path, "alice", "segreta")
        with db._connect(self.path) as connection:
            stored = connection.execute(
                "SELECT password_hash FROM users WHERE username = 'alice'"
            ).fetchone()["password_hash"]
        self.assertNotIn("segreta", stored)
        self.assertIn("$", stored)  # formato salt$hash


if __name__ == "__main__":
    unittest.main()

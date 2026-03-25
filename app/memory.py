from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class MemoryMessage:
    role: str
    content: str


class SQLiteMemory:
    def __init__(self, db_path: str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

    def init_db(self) -> None:
        with sqlite3.connect(self._db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_chat_id_id
                ON messages(chat_id, id)
                """
            )
            connection.commit()

    def save_message(self, chat_id: int, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError("Role must be 'user' or 'assistant'")

        with sqlite3.connect(self._db_path) as connection:
            connection.execute(
                """
                INSERT INTO messages (chat_id, role, content)
                VALUES (?, ?, ?)
                """,
                (chat_id, role, content),
            )
            connection.commit()

    def get_recent_messages(self, chat_id: int, limit: int) -> list[MemoryMessage]:
        if limit <= 0:
            return []

        with sqlite3.connect(self._db_path) as connection:
            cursor = connection.execute(
                """
                SELECT role, content
                FROM messages
                WHERE chat_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (chat_id, limit),
            )
            rows = cursor.fetchall()

        rows.reverse()
        return [MemoryMessage(role=row[0], content=row[1]) for row in rows]

    def clear_history(self, chat_id: int) -> None:
        with sqlite3.connect(self._db_path) as connection:
            connection.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            connection.commit()

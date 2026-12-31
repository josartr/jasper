"""Memoria persistente en SQLite para sesiones de J.A.S.P.E.R."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class JasperMemory:
    """Gestiona el historial de mensajes y trazas en una base SQLite local."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._inicializar_esquema()

    def _inicializar_esquema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_name TEXT,
                    tool_calls_json TEXT,
                    has_image INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id, id)
                """
            )

    def guardar_mensaje(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_name: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        has_image: bool = False,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        tool_calls_json = json.dumps(tool_calls, ensure_ascii=False) if tool_calls else None
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO messages (
                    session_id, role, content, tool_name, tool_calls_json, has_image, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    tool_name,
                    tool_calls_json,
                    1 if has_image else 0,
                    now,
                ),
            )

    def cargar_historial(self, session_id: str, limite: int = 24) -> list[dict[str, Any]]:
        """Recupera los últimos mensajes de texto de una sesión para reanudar contexto."""
        cursor = self._conn.execute(
            """
            SELECT role, content, tool_name, tool_calls_json
            FROM messages
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limite),
        )
        filas = list(reversed(cursor.fetchall()))
        mensajes: list[dict[str, Any]] = []
        for fila in filas:
            msg: dict[str, Any] = {
                "role": fila["role"],
                "content": fila["content"],
            }
            if fila["tool_name"]:
                msg["tool_name"] = fila["tool_name"]
            if fila["tool_calls_json"]:
                try:
                    msg["tool_calls"] = json.loads(fila["tool_calls_json"])
                except json.JSONDecodeError:
                    pass
            mensajes.append(msg)
        return mensajes

    def limpiar_sesion(self, session_id: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))

    def cerrar(self) -> None:
        self._conn.close()

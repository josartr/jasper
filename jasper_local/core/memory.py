"""Memoria persistente jerárquica (SQLite WAL + FTS5 + embeddings híbridos) para J.A.S.P.E.R."""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_WS_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "dist", "build"}
_WS_SKIP_EXTS = {
    ".pyc", ".pyo", ".png", ".jpg", ".jpeg", ".gif", ".webp",
    ".pdf", ".zip", ".tar", ".gz", ".db", ".sqlite", ".gguf",
    ".bin", ".exe", ".dll", ".so",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _sanitize_fts_query(query: str) -> str:
    tokens = re.findall(r"[0-9A-Za-zÁÉÍÓÚáéíóúÑñÜü_]+", query or "")
    tokens = [t for t in tokens if len(t) >= 2]
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"*' for t in tokens[:10])


class JasperMemory:
    """
    Gestiona 3 niveles de memoria y estado operativo en SQLite WAL:
      1. Sesiones y mensajes con resúmenes compactados (memoria de trabajo).
      2. Hechos semánticos con FTS5 + embeddings locales opcionales (largo plazo).
      3. Episodios, auditoría inmutable, recordatorios, alertas proactivas y RAG de workspace.
    """

    SCHEMA_VERSION = 4

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._fts_enabled = False
        self._ws_fts_enabled = False
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._inicializar_esquema()

    def _inicializar_esquema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                )
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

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
                    thinking TEXT,
                    metrics_json TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )

            # Migración segura para bases de datos v1 existentes
            existing_cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "thinking" not in existing_cols:
                self._conn.execute("ALTER TABLE messages ADD COLUMN thinking TEXT")
            if "metrics_json" not in existing_cols:
                self._conn.execute("ALTER TABLE messages ADD COLUMN metrics_json TEXT")

            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id, id)
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL DEFAULT 'general',
                    key TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    source TEXT NOT NULL DEFAULT 'user',
                    embedding_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_facts_cat_key
                ON facts(category, key)
                """
            )

            try:
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
                        fact_id UNINDEXED,
                        category,
                        key,
                        content
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS trg_facts_ai AFTER INSERT ON facts BEGIN
                        INSERT INTO facts_fts(fact_id, category, key, content)
                        VALUES (new.id, new.category, new.key, new.content);
                    END
                    """
                )
                self._conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS trg_facts_ad AFTER DELETE ON facts BEGIN
                        DELETE FROM facts_fts WHERE fact_id = old.id;
                    END
                    """
                )
                self._conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS trg_facts_au AFTER UPDATE ON facts BEGIN
                        DELETE FROM facts_fts WHERE fact_id = old.id;
                        INSERT INTO facts_fts(fact_id, category, key, content)
                        VALUES (new.id, new.category, new.key, new.content);
                    END
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    outcome TEXT NOT NULL DEFAULT 'completed',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                )
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    risk_level TEXT NOT NULL DEFAULT 'read_only',
                    status TEXT NOT NULL,
                    args_summary TEXT NOT NULL,
                    result_summary TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_audit_created
                ON audit_log(created_at DESC)
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    details TEXT NOT NULL DEFAULT '',
                    due_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    notified INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                )
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    message TEXT NOT NULL,
                    metric_key TEXT NOT NULL DEFAULT '',
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    acknowledged INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workspace_chunks (
                    id TEXT PRIMARY KEY,
                    workspace_root TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    mtime REAL NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ws_chunks_root_path
                ON workspace_chunks(workspace_root, rel_path)
                """
            )

            if self._fts_enabled:
                try:
                    self._conn.execute(
                        """
                        CREATE VIRTUAL TABLE IF NOT EXISTS workspace_chunks_fts USING fts5(
                            chunk_id UNINDEXED,
                            rel_path,
                            content
                        )
                        """
                    )
                    self._conn.execute(
                        """
                        CREATE TRIGGER IF NOT EXISTS trg_ws_chunks_ai AFTER INSERT ON workspace_chunks BEGIN
                            INSERT INTO workspace_chunks_fts(chunk_id, rel_path, content)
                            VALUES (new.id, new.rel_path, new.content);
                        END
                        """
                    )
                    self._conn.execute(
                        """
                        CREATE TRIGGER IF NOT EXISTS trg_ws_chunks_ad AFTER DELETE ON workspace_chunks BEGIN
                            DELETE FROM workspace_chunks_fts WHERE chunk_id = old.id;
                        END
                        """
                    )
                    self._conn.execute(
                        """
                        CREATE TRIGGER IF NOT EXISTS trg_ws_chunks_au AFTER UPDATE ON workspace_chunks BEGIN
                            DELETE FROM workspace_chunks_fts WHERE chunk_id = old.id;
                            INSERT INTO workspace_chunks_fts(chunk_id, rel_path, content)
                            VALUES (new.id, new.rel_path, new.content);
                        END
                        """
                    )
                    self._ws_fts_enabled = True
                except sqlite3.OperationalError:
                    self._ws_fts_enabled = False

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    list_name TEXT NOT NULL DEFAULT 'general',
                    title TEXT NOT NULL,
                    priority TEXT NOT NULL DEFAULT 'media',
                    status TEXT NOT NULL DEFAULT 'pending',
                    due_date TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tasks_list_status
                ON tasks(list_name, status)
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS calendar_events (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    start_at TEXT NOT NULL,
                    end_at TEXT NOT NULL DEFAULT '',
                    location TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'local',
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_calendar_start
                ON calendar_events(start_at)
                """
            )

            self._conn.execute(
                """
                INSERT OR IGNORE INTO schema_migrations(version, applied_at)
                VALUES (?, ?)
                """,
                (self.SCHEMA_VERSION, _utc_now()),
            )

    # ------------------------------------------------------------------
    # Sesiones
    # ------------------------------------------------------------------
    def _ensure_session_row(self, session_id: str, title: str = "Nueva sesión local") -> None:
        now = _utc_now()
        self._conn.execute(
            """
            INSERT OR IGNORE INTO sessions(id, title, summary, created_at, updated_at)
            VALUES (?, ?, '', ?, ?)
            """,
            (session_id, title, now, now),
        )

    def crear_sesion(self, session_id: str | None = None, title: str = "Nueva sesión local") -> dict[str, Any]:
        sid = session_id or str(uuid.uuid4())
        now = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO sessions(id, title, summary, created_at, updated_at)
                VALUES (?, ?, '', ?, ?)
                """,
                (sid, title.strip() or "Nueva sesión local", now, now),
            )
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
        return dict(row) if row else {"id": sid, "title": title, "summary": "", "created_at": now, "updated_at": now}

    def listar_sesiones(self, limite: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.id, s.title, s.summary, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                GROUP BY s.id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (limite,),
            ).fetchall()
        return [dict(r) for r in rows]

    def obtener_sesion(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return dict(row) if row else None

    def actualizar_titulo_sesion(self, session_id: str, title: str) -> None:
        with self._lock, self._conn:
            self._ensure_session_row(session_id)
            self._conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (title.strip()[:80] or "Sesión local", _utc_now(), session_id),
            )

    def actualizar_resumen_sesion(self, session_id: str, summary: str) -> None:
        with self._lock, self._conn:
            self._ensure_session_row(session_id)
            self._conn.execute(
                "UPDATE sessions SET summary = ?, updated_at = ? WHERE id = ?",
                (summary.strip(), _utc_now(), session_id),
            )

    def eliminar_sesion(self, session_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    # ------------------------------------------------------------------
    # Mensajes (Memoria de trabajo)
    # ------------------------------------------------------------------
    def guardar_mensaje(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_name: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        has_image: bool = False,
        thinking: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> int:
        now = _utc_now()
        tool_calls_json = json.dumps(tool_calls, ensure_ascii=False) if tool_calls else None
        metrics_json = json.dumps(metrics, ensure_ascii=False) if metrics else None
        with self._lock, self._conn:
            self._ensure_session_row(session_id)
            cur = self._conn.execute(
                """
                INSERT INTO messages (
                    session_id, role, content, tool_name, tool_calls_json,
                    has_image, thinking, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    tool_name,
                    tool_calls_json,
                    1 if has_image else 0,
                    thinking,
                    metrics_json,
                    now,
                ),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
            return int(cur.lastrowid or 0)

    def cargar_historial(
        self,
        session_id: str,
        limite: int = 24,
        include_metadata: bool = False,
    ) -> list[dict[str, Any]]:
        """Recupera los últimos mensajes respetando pares tool_call/tool."""
        with self._lock:
            cursor = self._conn.execute(
                """
                SELECT id, role, content, tool_name, tool_calls_json,
                       has_image, thinking, metrics_json, created_at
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
            if include_metadata:
                msg["id"] = fila["id"]
                msg["has_image"] = bool(fila["has_image"])
                msg["created_at"] = fila["created_at"]
                if fila["thinking"]:
                    msg["thinking"] = fila["thinking"]
                if fila["metrics_json"]:
                    try:
                        msg["metrics"] = json.loads(fila["metrics_json"])
                    except json.JSONDecodeError:
                        pass
            mensajes.append(msg)

        # Evitar empezar con mensajes 'tool' huérfanos sin su assistant(tool_calls)
        if not include_metadata:
            while mensajes and mensajes[0].get("role") == "tool":
                mensajes.pop(0)
        return mensajes

    def contar_mensajes(self, session_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def limpiar_sesion(self, session_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._conn.execute(
                "UPDATE sessions SET summary = '', updated_at = ? WHERE id = ?",
                (_utc_now(), session_id),
            )

    # ------------------------------------------------------------------
    # Memoria semántica a largo plazo (Facts + FTS5 + Embeddings)
    # ------------------------------------------------------------------
    def guardar_hecho(
        self,
        content: str,
        category: str = "general",
        key: str = "",
        confidence: float = 1.0,
        source: str = "user",
        embedding: list[float] | None = None,
    ) -> dict[str, Any]:
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("El contenido del hecho no puede estar vacío.")
        clean_cat = category.strip().lower() or "general"
        clean_key = key.strip().lower()
        now = _utc_now()
        emb_json = json.dumps(embedding) if embedding else None

        with self._lock, self._conn:
            existing = None
            if clean_key:
                existing = self._conn.execute(
                    "SELECT id FROM facts WHERE category = ? AND key = ?",
                    (clean_cat, clean_key),
                ).fetchone()

            if existing:
                fact_id = existing["id"]
                self._conn.execute(
                    """
                    UPDATE facts
                    SET content = ?, confidence = ?, source = ?, embedding_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (clean_content, float(confidence), source, emb_json, now, fact_id),
                )
            else:
                fact_id = str(uuid.uuid4())
                self._conn.execute(
                    """
                    INSERT INTO facts(id, category, key, content, confidence, source, embedding_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (fact_id, clean_cat, clean_key, clean_content, float(confidence), source, emb_json, now, now),
                )
            row = self._conn.execute(
                "SELECT id, category, key, content, confidence, source, created_at, updated_at FROM facts WHERE id = ?",
                (fact_id,),
            ).fetchone()
        return dict(row)

    def listar_hechos(self, category: str | None = None, limite: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            if category:
                rows = self._conn.execute(
                    """
                    SELECT id, category, key, content, confidence, source, created_at, updated_at
                    FROM facts WHERE category = ?
                    ORDER BY updated_at DESC LIMIT ?
                    """,
                    (category.strip().lower(), limite),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT id, category, key, content, confidence, source, created_at, updated_at
                    FROM facts ORDER BY updated_at DESC LIMIT ?
                    """,
                    (limite,),
                ).fetchall()
        return [dict(r) for r in rows]

    def eliminar_hecho(self, fact_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
            return cur.rowcount > 0

    def buscar_hechos(
        self,
        query: str,
        query_embedding: list[float] | None = None,
        limite: int = 6,
    ) -> list[dict[str, Any]]:
        """Búsqueda híbrida: FTS5 BM25 + similitud coseno con embeddings si están disponibles."""
        scores: dict[str, float] = {}
        rows_by_id: dict[str, dict[str, Any]] = {}

        with self._lock:
            # 1) Búsqueda léxica FTS5
            fts_q = _sanitize_fts_query(query)
            if self._fts_enabled and fts_q:
                try:
                    fts_rows = self._conn.execute(
                        """
                        SELECT f.id, f.category, f.key, f.content, f.confidence, f.source,
                               f.created_at, f.updated_at, bm25(facts_fts) AS rank
                        FROM facts_fts
                        JOIN facts f ON f.id = facts_fts.fact_id
                        WHERE facts_fts MATCH ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (fts_q, max(limite * 3, 15)),
                    ).fetchall()
                    for idx, row in enumerate(fts_rows):
                        fid = row["id"]
                        rows_by_id[fid] = {
                            k: row[k]
                            for k in ("id", "category", "key", "content", "confidence", "source", "created_at", "updated_at")
                        }
                        scores[fid] = scores.get(fid, 0.0) + (1.0 / (1.0 + idx * 0.25))
                except sqlite3.OperationalError:
                    pass

            # 2) Fallback LIKE si FTS no devolvió coincidencias
            if not rows_by_id and (query or "").strip():
                pattern = f"%{query.strip()}%"
                like_rows = self._conn.execute(
                    """
                    SELECT id, category, key, content, confidence, source, created_at, updated_at
                    FROM facts
                    WHERE content LIKE ? OR key LIKE ? OR category LIKE ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (pattern, pattern, pattern, limite * 2),
                ).fetchall()
                for idx, row in enumerate(like_rows):
                    fid = row["id"]
                    rows_by_id[fid] = dict(row)
                    scores[fid] = scores.get(fid, 0.0) + (0.6 / (1.0 + idx * 0.2))

            # 3) Re-ranking semántico con embeddings locales opcionales
            if query_embedding:
                emb_rows = self._conn.execute(
                    """
                    SELECT id, category, key, content, confidence, source,
                           embedding_json, created_at, updated_at
                    FROM facts WHERE embedding_json IS NOT NULL
                    """
                ).fetchall()
                for row in emb_rows:
                    try:
                        vec = json.loads(row["embedding_json"])
                        if not isinstance(vec, list):
                            continue
                        sim = _cosine_similarity(query_embedding, vec)
                        if sim >= 0.25:
                            fid = row["id"]
                            if fid not in rows_by_id:
                                rows_by_id[fid] = {
                                    k: row[k]
                                    for k in ("id", "category", "key", "content", "confidence", "source", "created_at", "updated_at")
                                }
                            scores[fid] = scores.get(fid, 0.0) + sim * 1.4
                    except (json.JSONDecodeError, TypeError):
                        continue

        ranked = sorted(rows_by_id.values(), key=lambda r: scores.get(r["id"], 0.0), reverse=True)
        for item in ranked:
            item["score"] = round(scores.get(item["id"], 0.0), 4)
        return ranked[:limite]

    # ------------------------------------------------------------------
    # Episodios
    # ------------------------------------------------------------------
    def guardar_episodio(
        self,
        session_id: str,
        title: str,
        summary: str,
        outcome: str = "completed",
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        ep_id = str(uuid.uuid4())
        now = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO episodes(id, session_id, title, summary, outcome, tags_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ep_id, session_id, title.strip(), summary.strip(), outcome, json.dumps(tags or [], ensure_ascii=False), now),
            )
        return {
            "id": ep_id,
            "session_id": session_id,
            "title": title.strip(),
            "summary": summary.strip(),
            "outcome": outcome,
            "tags": tags or [],
            "created_at": now,
        }

    def listar_episodios(self, limite: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM episodes ORDER BY created_at DESC LIMIT ?",
                (limite,),
            ).fetchall()
        results = []
        for r in rows:
            item = dict(r)
            try:
                item["tags"] = json.loads(item.pop("tags_json", "[]"))
            except json.JSONDecodeError:
                item["tags"] = []
            results.append(item)
        return results

    # ------------------------------------------------------------------
    # Auditoría persistente
    # ------------------------------------------------------------------
    def registrar_auditoria(
        self,
        session_id: str,
        tool_name: str,
        status: str,
        args_summary: str,
        result_summary: str,
        duration_ms: int = 0,
        risk_level: str = "read_only",
    ) -> dict[str, Any]:
        entry_id = str(uuid.uuid4())
        now = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO audit_log(
                    id, session_id, tool_name, risk_level, status,
                    args_summary, result_summary, duration_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    session_id,
                    tool_name,
                    risk_level,
                    status,
                    args_summary[:400],
                    result_summary[:600],
                    int(duration_ms),
                    now,
                ),
            )
        return {
            "id": entry_id,
            "timestamp": now,
            "sessionId": session_id,
            "toolName": tool_name,
            "riskLevel": risk_level,
            "status": status,
            "argsSummary": args_summary[:400],
            "resultSummary": result_summary[:600],
            "durationMs": int(duration_ms),
        }

    def listar_auditoria(
        self,
        limite: int = 150,
        status: str | None = None,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limite)

        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM audit_log {where} ORDER BY created_at DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "timestamp": r["created_at"],
                "sessionId": r["session_id"],
                "toolName": r["tool_name"],
                "riskLevel": r["risk_level"],
                "status": r["status"],
                "argsSummary": r["args_summary"],
                "resultSummary": r["result_summary"],
                "durationMs": r["duration_ms"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Recordatorios y agenda proactiva
    # ------------------------------------------------------------------
    def crear_recordatorio(self, title: str, due_at: str, details: str = "") -> dict[str, Any]:
        rid = str(uuid.uuid4())
        now = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO reminders(id, title, details, due_at, status, notified, created_at)
                VALUES (?, ?, ?, ?, 'pending', 0, ?)
                """,
                (rid, title.strip(), details.strip(), due_at.strip(), now),
            )
            row = self._conn.execute("SELECT * FROM reminders WHERE id = ?", (rid,)).fetchone()
        return dict(row)

    def listar_recordatorios(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM reminders WHERE status = ? ORDER BY due_at ASC",
                    (status,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM reminders ORDER BY status ASC, due_at ASC"
                ).fetchall()
        return [dict(r) for r in rows]

    def completar_recordatorio(self, reminder_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                UPDATE reminders SET status = 'completed', completed_at = ?
                WHERE id = ?
                """,
                (_utc_now(), reminder_id),
            )
            return cur.rowcount > 0

    def eliminar_recordatorio(self, reminder_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
            return cur.rowcount > 0

    def obtener_recordatorios_vencidos(self, reference_iso: str | None = None) -> list[dict[str, Any]]:
        now_iso = reference_iso or _utc_now()
        with self._lock, self._conn:
            rows = self._conn.execute(
                """
                SELECT * FROM reminders
                WHERE status = 'pending' AND notified = 0 AND due_at <= ?
                ORDER BY due_at ASC
                """,
                (now_iso,),
            ).fetchall()
            items = [dict(r) for r in rows]
            if items:
                ids = [(item["id"],) for item in items]
                self._conn.executemany(
                    "UPDATE reminders SET notified = 1 WHERE id = ?",
                    ids,
                )
        return items

    # ------------------------------------------------------------------
    # Alertas proactivas
    # ------------------------------------------------------------------
    def registrar_alerta(
        self,
        source: str,
        severity: str,
        message: str,
        metric_key: str = "",
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        aid = str(uuid.uuid4())
        now = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO alerts(id, source, severity, message, metric_key, payload_json, acknowledged, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    aid,
                    source,
                    severity,
                    message,
                    metric_key,
                    json.dumps(payload or {}, ensure_ascii=False),
                    now,
                ),
            )
        return {
            "id": aid,
            "source": source,
            "severity": severity,
            "message": message,
            "metric_key": metric_key,
            "payload": payload or {},
            "acknowledged": False,
            "created_at": now,
        }

    def listar_alertas(self, only_unacked: bool = False, limite: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if only_unacked:
                rows = self._conn.execute(
                    "SELECT * FROM alerts WHERE acknowledged = 0 ORDER BY created_at DESC LIMIT ?",
                    (limite,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM alerts ORDER BY created_at DESC LIMIT ?",
                    (limite,),
                ).fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["acknowledged"] = bool(item["acknowledged"])
            try:
                item["payload"] = json.loads(item.pop("payload_json", "{}"))
            except json.JSONDecodeError:
                item["payload"] = {}
            results.append(item)
        return results

    def reconocer_alerta(self, alert_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE alerts SET acknowledged = 1 WHERE id = ?",
                (alert_id,),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # RAG local incremental sobre workspace/ (SQLite FTS5)
    # ------------------------------------------------------------------
    def sincronizar_workspace(
        self,
        workspace_root: Path,
        chunk_lines: int = 40,
        overlap: int = 8,
        max_file_bytes: int = 256 * 1024,
    ) -> dict[str, int]:
        """Indexa incrementalmente archivos de texto en workspace/ según mtime."""
        root = Path(workspace_root).resolve()
        if not root.exists():
            return {
                "indexed_files": 0,
                "unchanged_files": 0,
                "removed_files": 0,
                "total_chunks": 0,
            }

        root_str = str(root)
        real_root = Path(os.path.realpath(root))
        step = max(1, chunk_lines - overlap)

        with self._lock:
            existing_rows = self._conn.execute(
                "SELECT rel_path, MAX(mtime) AS mtime FROM workspace_chunks WHERE workspace_root = ? GROUP BY rel_path",
                (root_str,),
            ).fetchall()
            existing_mtimes: dict[str, float] = {
                str(r["rel_path"]): float(r["mtime"]) for r in existing_rows
            }

        seen_paths: set[str] = set()
        indexed_files = 0
        unchanged_files = 0
        pending_deletes: list[str] = []
        pending_inserts: list[tuple[str, str, str, float, int, int, str]] = []

        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            try:
                rel_parts = path.relative_to(root).parts
            except ValueError:
                continue
            if any(part.startswith(".") or part in _WS_SKIP_DIRS for part in rel_parts):
                continue
            if path.suffix.lower() in _WS_SKIP_EXTS:
                continue

            try:
                real_target = Path(os.path.realpath(path))
                if real_target != real_root and not real_target.is_relative_to(real_root):
                    continue
                st = path.stat()
            except OSError:
                continue
            if st.st_size > max_file_bytes:
                continue

            rel_path = str(path.relative_to(root)).replace("\\", "/")
            seen_paths.add(rel_path)

            prev_mtime = existing_mtimes.get(rel_path)
            if prev_mtime is not None and abs(prev_mtime - st.st_mtime) <= 1e-3:
                unchanged_files += 1
                continue

            try:
                with path.open("rb") as fh:
                    if b"\x00" in fh.read(1024):
                        continue
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            if prev_mtime is not None:
                pending_deletes.append(rel_path)

            lines = content.splitlines()
            if lines:
                for start in range(0, len(lines), step):
                    block = lines[start : start + chunk_lines]
                    chunk_text = "\n".join(block).strip()
                    if not chunk_text:
                        continue
                    pending_inserts.append(
                        (
                            str(uuid.uuid4()),
                            root_str,
                            rel_path,
                            float(st.st_mtime),
                            start + 1,
                            start + len(block),
                            chunk_text,
                        )
                    )
            indexed_files += 1

        removed_paths = [rp for rp in existing_mtimes if rp not in seen_paths]

        with self._lock, self._conn:
            for rp in removed_paths + pending_deletes:
                self._conn.execute(
                    "DELETE FROM workspace_chunks WHERE workspace_root = ? AND rel_path = ?",
                    (root_str, rp),
                )
            if pending_inserts:
                self._conn.executemany(
                    """
                    INSERT INTO workspace_chunks(
                        id, workspace_root, rel_path, mtime, start_line, end_line, content
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    pending_inserts,
                )
            total_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM workspace_chunks WHERE workspace_root = ?",
                (root_str,),
            ).fetchone()
            total_chunks = int(total_row["cnt"]) if total_row else 0

        return {
            "indexed_files": indexed_files,
            "unchanged_files": unchanged_files,
            "removed_files": len(removed_paths),
            "total_chunks": total_chunks,
        }

    def buscar_workspace(
        self,
        workspace_root: Path,
        query: str,
        limite: int = 5,
    ) -> list[dict[str, Any]]:
        """Busca fragmentos relevantes de workspace/ usando FTS5 BM25 con fallback LIKE."""
        clean_query = (query or "").strip()
        if not clean_query:
            return []
        root_str = str(Path(workspace_root).resolve())
        self.sincronizar_workspace(workspace_root)

        results: list[dict[str, Any]] = []
        with self._lock:
            fts_q = _sanitize_fts_query(clean_query)
            if self._ws_fts_enabled and fts_q:
                try:
                    rows = self._conn.execute(
                        """
                        SELECT wc.rel_path, wc.start_line, wc.end_line, wc.content,
                               bm25(workspace_chunks_fts) AS rank
                        FROM workspace_chunks_fts
                        JOIN workspace_chunks wc ON wc.id = workspace_chunks_fts.chunk_id
                        WHERE wc.workspace_root = ? AND workspace_chunks_fts MATCH ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (root_str, fts_q, limite),
                    ).fetchall()
                    for idx, row in enumerate(rows):
                        score = max(0.01, 1.0 / (1.0 + idx * 0.25))
                        results.append(
                            {
                                "path": row["rel_path"],
                                "start_line": int(row["start_line"]),
                                "end_line": int(row["end_line"]),
                                "snippet": str(row["content"])[:480],
                                "score": round(score, 4),
                            }
                        )
                except sqlite3.OperationalError:
                    results = []

            if not results:
                tokens = [
                    t.lower()
                    for t in re.findall(r"[0-9A-Za-zÁÉÍÓÚáéíóúÑñÜü_]+", clean_query)
                    if len(t) >= 2
                ]
                if tokens:
                    clauses = " OR ".join(
                        "(LOWER(rel_path) LIKE ? OR LOWER(content) LIKE ?)"
                        for _ in tokens[:8]
                    )
                    params: list[Any] = [root_str]
                    for tok in tokens[:8]:
                        pat = f"%{tok}%"
                        params.extend([pat, pat])
                    rows = self._conn.execute(
                        f"""
                        SELECT rel_path, start_line, end_line, content
                        FROM workspace_chunks
                        WHERE workspace_root = ? AND ({clauses})
                        LIMIT ?
                        """,
                        tuple(params + [max(limite * 4, 20)]),
                    ).fetchall()
                    scored: list[tuple[float, dict[str, Any]]] = []
                    for row in rows:
                        haystack = f"{row['rel_path']}\n{row['content']}".lower()
                        sc = float(sum(haystack.count(tok) for tok in tokens))
                        if sc > 0:
                            scored.append(
                                (
                                    sc,
                                    {
                                        "path": row["rel_path"],
                                        "start_line": int(row["start_line"]),
                                        "end_line": int(row["end_line"]),
                                        "snippet": str(row["content"])[:480],
                                        "score": round(sc, 4),
                                    },
                                )
                            )
                    scored.sort(key=lambda pair: pair[0], reverse=True)
                    results = [item for _, item in scored[:limite]]
                else:
                    pat = f"%{clean_query.lower()}%"
                    rows = self._conn.execute(
                        """
                        SELECT rel_path, start_line, end_line, content
                        FROM workspace_chunks
                        WHERE workspace_root = ? AND (LOWER(rel_path) LIKE ? OR LOWER(content) LIKE ?)
                        LIMIT ?
                        """,
                        (root_str, pat, pat, limite),
                    ).fetchall()
                    for row in rows:
                        results.append(
                            {
                                "path": row["rel_path"],
                                "start_line": int(row["start_line"]),
                                "end_line": int(row["end_line"]),
                                "snippet": str(row["content"])[:480],
                                "score": 0.5,
                            }
                        )

        return results[:limite]

    # ------------------------------------------------------------------
    # Tareas y listas del hogar / personales
    # ------------------------------------------------------------------
    def crear_tarea(
        self,
        title: str,
        list_name: str = "general",
        priority: str = "media",
        due_date: str = "",
        notes: str = "",
    ) -> dict[str, Any]:
        tid = str(uuid.uuid4())
        now = _utc_now()
        clean_list = (list_name or "general").strip().lower() or "general"
        clean_prio = (priority or "media").strip().lower()
        if clean_prio not in {"baja", "media", "alta"}:
            clean_prio = "media"
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO tasks(id, list_name, title, priority, status, due_date, notes, created_at)
                VALUES (?, ?, ?, ?, 'pending', ?, ?, ?)
                """,
                (tid, clean_list, title.strip(), clean_prio, (due_date or "").strip(), (notes or "").strip(), now),
            )
            row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()
        return dict(row)

    def listar_tareas(
        self,
        list_name: str = "",
        status: str = "pending",
        priority: str = "",
        limite: int = 50,
    ) -> list[dict[str, Any]]:
        st_raw = (status or "").strip().lower()
        status_map = {
            "pendiente": "pending",
            "pending": "pending",
            "completada": "done",
            "done": "done",
            "completed": "done",
        }
        clauses: list[str] = []
        params: list[Any] = []
        if st_raw and st_raw not in {"todas", "all"}:
            clauses.append("status = ?")
            params.append(status_map.get(st_raw, st_raw))
        clean_list = (list_name or "").strip().lower()
        if clean_list:
            clauses.append("list_name = ?")
            params.append(clean_list)
        clean_prio = (priority or "").strip().lower()
        if clean_prio in {"baja", "media", "alta"}:
            clauses.append("priority = ?")
            params.append(clean_prio)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(200, int(limite or 50)))
        params.append(lim)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM tasks
                {where}
                ORDER BY
                    CASE status WHEN 'pending' THEN 0 ELSE 1 END ASC,
                    CASE priority WHEN 'alta' THEN 0 WHEN 'media' THEN 1 ELSE 2 END ASC,
                    CASE WHEN due_date = '' THEN 1 ELSE 0 END ASC,
                    due_date ASC,
                    created_at ASC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [dict(r) for r in rows]

    def completar_tarea(self, task_id: str = "", title_query: str = "") -> dict[str, Any] | None:
        tid = (task_id or "").strip()
        q = (title_query or "").strip().lower()
        with self._lock, self._conn:
            row = None
            if tid:
                row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()
            elif q:
                row = self._conn.execute(
                    """
                    SELECT * FROM tasks
                    WHERE status = 'pending' AND LOWER(title) LIKE ?
                    ORDER BY created_at ASC
                    LIMIT 1
                    """,
                    (f"%{q}%",),
                ).fetchone()
            if row is None:
                return None
            self._conn.execute(
                """
                UPDATE tasks SET status = 'done', completed_at = ?
                WHERE id = ?
                """,
                (_utc_now(), row["id"]),
            )
            updated = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (row["id"],)).fetchone()
        return dict(updated) if updated is not None else None

    def eliminar_tarea(self, task_id: str = "", title_query: str = "") -> bool:
        tid = (task_id or "").strip()
        q = (title_query or "").strip().lower()
        with self._lock, self._conn:
            if tid:
                cur = self._conn.execute("DELETE FROM tasks WHERE id = ?", (tid,))
                return cur.rowcount > 0
            if q:
                row = self._conn.execute(
                    """
                    SELECT id FROM tasks
                    WHERE LOWER(title) LIKE ?
                    ORDER BY created_at ASC
                    LIMIT 1
                    """,
                    (f"%{q}%",),
                ).fetchone()
                if row is None:
                    return False
                cur = self._conn.execute("DELETE FROM tasks WHERE id = ?", (row["id"],))
                return cur.rowcount > 0
        return False

    # ------------------------------------------------------------------
    # Agenda y eventos locales
    # ------------------------------------------------------------------
    def crear_evento(
        self,
        title: str,
        start_at: str,
        end_at: str = "",
        location: str = "",
        notes: str = "",
        source: str = "local",
    ) -> dict[str, Any]:
        eid = str(uuid.uuid4())
        now = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO calendar_events(id, title, start_at, end_at, location, notes, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    title.strip(),
                    start_at.strip(),
                    (end_at or "").strip(),
                    (location or "").strip(),
                    (notes or "").strip(),
                    (source or "local").strip() or "local",
                    now,
                ),
            )
            row = self._conn.execute("SELECT * FROM calendar_events WHERE id = ?", (eid,)).fetchone()
        return dict(row)

    def listar_eventos(
        self,
        start_iso: str = "",
        end_iso: str = "",
        limite: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if (start_iso or "").strip():
            clauses.append("start_at >= ?")
            params.append(start_iso.strip())
        if (end_iso or "").strip():
            clauses.append("start_at <= ?")
            params.append(end_iso.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(200, int(limite or 50)))
        params.append(lim)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM calendar_events
                {where}
                ORDER BY start_at ASC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [dict(r) for r in rows]

    def eliminar_evento(self, event_id: str = "", title_query: str = "") -> bool:
        eid = (event_id or "").strip()
        q = (title_query or "").strip().lower()
        with self._lock, self._conn:
            if eid:
                cur = self._conn.execute("DELETE FROM calendar_events WHERE id = ?", (eid,))
                return cur.rowcount > 0
            if q:
                row = self._conn.execute(
                    """
                    SELECT id FROM calendar_events
                    WHERE LOWER(title) LIKE ?
                    ORDER BY start_at ASC
                    LIMIT 1
                    """,
                    (f"%{q}%",),
                ).fetchone()
                if row is None:
                    return False
                cur = self._conn.execute("DELETE FROM calendar_events WHERE id = ?", (row["id"],))
                return cur.rowcount > 0
        return False

    def cerrar(self) -> None:
        with self._lock:
            self._conn.close()

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import uuid
from typing import Any


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


def _loads(raw: str | bytes | None) -> dict[str, Any] | None:
    if not raw:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw)


@dataclass
class StoredObject:
    key: str
    url: str
    backend: str


class RuntimeStore:
    """Hybrid persistence for Agent sessions, hot state, memories, and objects.

    Production path:
    - PostgreSQL stores durable sessions, message history, and global LLM config.
    - Redis stores hot session state for fast resume.
    - pgvector stores semantic memory rows when embeddings are supplied.
    - S3-compatible object storage stores uploaded files and large logs.

    Local development path keeps tests runnable without external services.
    """

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.database_url = os.getenv("DATABASE_URL", "")
        self.redis_url = os.getenv("REDIS_URL", "")
        self.s3_endpoint = os.getenv("S3_ENDPOINT_URL", "")
        self.s3_bucket = os.getenv("S3_BUCKET", "job-agent-objects")
        self.s3_access_key = os.getenv("S3_ACCESS_KEY_ID", "")
        self.s3_secret_key = os.getenv("S3_SECRET_ACCESS_KEY", "")
        self.redis_ttl = int(os.getenv("AGENT_REDIS_TTL_SECONDS", "86400"))
        self.local_state: dict[str, dict[str, Any]] = {}
        self.local_llm_config: dict[str, Any] = {}
        self.local_runtime = project_root / "data" / "runtime"
        self.local_sessions = self.local_runtime / "sessions"
        self.local_config_file = self.local_runtime / "llm_config.json"
        self.local_objects = project_root / "data" / "objects"
        self.local_sessions.mkdir(parents=True, exist_ok=True)
        self.local_objects.mkdir(parents=True, exist_ok=True)
        self.local_llm_config = self._load_local_llm_config()
        if self.database_url:
            self._init_postgres()

    @property
    def backend_summary(self) -> dict[str, str]:
        return {
            "session_history": "postgresql" if self.database_url else "local-memory",
            "hot_state": "redis" if self.redis_url else "local-memory",
            "semantic_memory": "pgvector" if self.database_url else "disabled",
            "object_storage": "s3" if self._s3_enabled() else "local-files",
        }

    def load_session(self, session_id: str) -> dict[str, Any] | None:
        hot = self._redis_get(f"agent:session:{session_id}:state")
        if hot:
            return hot
        if self.database_url:
            state = self._pg_get_session(session_id)
            if state:
                self._redis_set(f"agent:session:{session_id}:state", state)
            return state
        if session_id in self.local_state:
            return self.local_state.get(session_id)
        state = self._load_local_session(session_id)
        if state:
            self.local_state[session_id] = state
        return state

    def save_session(self, session_id: str, state: dict[str, Any], title: str = "") -> None:
        _touch_session_metadata(state, session_id)
        self._redis_set(f"agent:session:{session_id}:state", state)
        if self.database_url:
            self._pg_save_session(session_id, state, title)
            self._pg_save_messages(session_id, state.get("messages", []))
        else:
            self.local_state[session_id] = state
            self._save_local_session(session_id, state)

    def list_sessions(self) -> list[dict[str, Any]]:
        if self.database_url:
            return self._pg_list_sessions()
        sessions: list[dict[str, Any]] = []
        seen: set[str] = set()
        for path in self.local_sessions.glob("*.json"):
            state = self._load_local_session(path.stem)
            if not state:
                continue
            sessions.append(_session_summary(path.stem, state))
            seen.add(path.stem)
        for session_id, state in self.local_state.items():
            if session_id not in seen:
                sessions.append(_session_summary(session_id, state))
        return sorted(sessions, key=lambda item: item.get("updated_at") or "", reverse=True)

    def rename_session(self, session_id: str, alias: str) -> dict[str, Any]:
        state = self.load_session(session_id)
        if not state:
            raise KeyError(session_id)
        state["alias"] = alias.strip()
        self.save_session(session_id, state, title=state["alias"])
        return _session_summary(session_id, state)

    def delete_session(self, session_id: str) -> None:
        self.local_state.pop(session_id, None)
        if self.redis_url:
            self._redis_delete(f"agent:session:{session_id}:state")
        if self.database_url:
            self._pg_delete_session(session_id)
            return
        path = self._local_session_path(session_id)
        if path.exists():
            path.unlink()

    def get_llm_config(self) -> dict[str, Any]:
        if self.database_url:
            return self._pg_get_llm_config() or {}
        return dict(self.local_llm_config)

    def save_llm_config(self, config: dict[str, Any]) -> None:
        cleaned = {key: value for key, value in config.items() if value is not None}
        if self.database_url:
            self._pg_save_llm_config(cleaned)
        self.local_llm_config = cleaned
        if not self.database_url:
            self._save_local_llm_config(cleaned)

    def save_object(
        self,
        *,
        session_id: str,
        filename: str,
        content: bytes,
        content_type: str,
        purpose: str,
    ) -> StoredObject:
        key = f"sessions/{session_id}/{uuid.uuid4().hex}-{Path(filename).name}"
        if self._s3_enabled():
            self._s3_put(key, content, content_type)
            stored = StoredObject(key=key, url=f"s3://{self.s3_bucket}/{key}", backend="s3")
        else:
            path = self.local_objects / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            stored = StoredObject(key=key, url=str(path), backend="local-files")
        self._record_object(session_id, stored, filename, content_type, purpose, len(content))
        return stored

    def remember_text(
        self,
        *,
        session_id: str,
        content: str,
        metadata: dict[str, Any],
        embedding: list[float] | None = None,
    ) -> None:
        if not self.database_url:
            return
        self._pg_save_memory(session_id, content, metadata, embedding)

    def _init_postgres(self) -> None:
        with self._pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS agent_sessions (
                        session_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL DEFAULT '',
                        state_json JSONB NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS agent_messages (
                        id BIGSERIAL PRIMARY KEY,
                        session_id TEXT NOT NULL REFERENCES agent_sessions(session_id) ON DELETE CASCADE,
                        position INTEGER NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                        UNIQUE(session_id, position)
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS global_llm_config (
                        id TEXT PRIMARY KEY,
                        config_json JSONB NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS semantic_memories (
                        id UUID PRIMARY KEY,
                        session_id TEXT REFERENCES agent_sessions(session_id) ON DELETE CASCADE,
                        content TEXT NOT NULL,
                        metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                        embedding vector,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS object_refs (
                        id UUID PRIMARY KEY,
                        session_id TEXT REFERENCES agent_sessions(session_id) ON DELETE SET NULL,
                        object_key TEXT NOT NULL,
                        object_url TEXT NOT NULL,
                        backend TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        content_type TEXT NOT NULL,
                        purpose TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
            conn.commit()

    def _pg_conn(self):
        import psycopg

        return psycopg.connect(self.database_url)

    def _pg_get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT state_json FROM agent_sessions WHERE session_id = %s", (session_id,))
                row = cur.fetchone()
        return dict(row[0]) if row else None

    def _pg_list_sessions(self) -> list[dict[str, Any]]:
        with self._pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT session_id, title, state_json, created_at, updated_at
                    FROM agent_sessions
                    ORDER BY updated_at DESC
                    """
                )
                rows = cur.fetchall()
        summaries = []
        for session_id, title, state, created_at, updated_at in rows:
            summary = _session_summary(session_id, dict(state))
            summary["title"] = summary.get("alias") or title or summary["title"]
            summary["created_at"] = created_at.isoformat() if created_at else summary.get("created_at", "")
            summary["updated_at"] = updated_at.isoformat() if updated_at else summary.get("updated_at", "")
            summaries.append(summary)
        return summaries

    def _pg_save_session(self, session_id: str, state: dict[str, Any], title: str) -> None:
        title = title or _session_title(state)
        with self._pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO agent_sessions(session_id, title, state_json, updated_at)
                    VALUES (%s, %s, %s::jsonb, now())
                    ON CONFLICT(session_id) DO UPDATE
                    SET title = EXCLUDED.title, state_json = EXCLUDED.state_json, updated_at = now()
                    """,
                    (session_id, title, _json(state)),
                )
            conn.commit()

    def _pg_save_messages(self, session_id: str, messages: list[dict[str, str]]) -> None:
        with self._pg_conn() as conn:
            with conn.cursor() as cur:
                for position, message in enumerate(messages):
                    cur.execute(
                        """
                        INSERT INTO agent_messages(session_id, position, role, content, metadata_json)
                        VALUES (%s, %s, %s, %s, %s::jsonb)
                        ON CONFLICT(session_id, position) DO UPDATE
                        SET role = EXCLUDED.role, content = EXCLUDED.content, metadata_json = EXCLUDED.metadata_json
                        """,
                        (
                            session_id,
                            position,
                            message.get("role", ""),
                            message.get("content", ""),
                            _json({key: value for key, value in message.items() if key not in {"role", "content"}}),
                        ),
                    )
            conn.commit()

    def _pg_delete_session(self, session_id: str) -> None:
        with self._pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM agent_sessions WHERE session_id = %s", (session_id,))
            conn.commit()

    def _pg_get_llm_config(self) -> dict[str, Any] | None:
        with self._pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT config_json FROM global_llm_config WHERE id = 'global'")
                row = cur.fetchone()
        return dict(row[0]) if row else None

    def _pg_save_llm_config(self, config: dict[str, Any]) -> None:
        with self._pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO global_llm_config(id, config_json, updated_at)
                    VALUES ('global', %s::jsonb, now())
                    ON CONFLICT(id) DO UPDATE
                    SET config_json = EXCLUDED.config_json, updated_at = now()
                    """,
                    (_json(config),),
                )
            conn.commit()

    def _pg_save_memory(
        self,
        session_id: str,
        content: str,
        metadata: dict[str, Any],
        embedding: list[float] | None,
    ) -> None:
        with self._pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO semantic_memories(id, session_id, content, metadata_json, embedding)
                    VALUES (%s, %s, %s, %s::jsonb, %s)
                    """,
                    (str(uuid.uuid4()), session_id, content, _json(metadata), embedding),
                )
            conn.commit()

    def _record_object(
        self,
        session_id: str,
        stored: StoredObject,
        filename: str,
        content_type: str,
        purpose: str,
        size_bytes: int,
    ) -> None:
        if not self.database_url:
            return
        with self._pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO object_refs(id, session_id, object_key, object_url, backend, filename, content_type, purpose, size_bytes)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        str(uuid.uuid4()),
                        session_id,
                        stored.key,
                        stored.url,
                        stored.backend,
                        filename,
                        content_type,
                        purpose,
                        size_bytes,
                    ),
                )
            conn.commit()

    def _redis_get(self, key: str) -> dict[str, Any] | None:
        if not self.redis_url:
            return None
        try:
            import redis

            client = redis.Redis.from_url(self.redis_url)
            return _loads(client.get(key))
        except Exception:
            return None

    def _redis_set(self, key: str, value: dict[str, Any]) -> None:
        if not self.redis_url:
            return
        try:
            import redis

            client = redis.Redis.from_url(self.redis_url)
            client.setex(key, self.redis_ttl, _json(value))
        except Exception:
            return

    def _redis_delete(self, key: str) -> None:
        if not self.redis_url:
            return
        try:
            import redis

            client = redis.Redis.from_url(self.redis_url)
            client.delete(key)
        except Exception:
            return

    def _s3_enabled(self) -> bool:
        return bool(self.s3_endpoint and self.s3_access_key and self.s3_secret_key)

    def _local_session_path(self, session_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9_.-]", "_", session_id)
        return self.local_sessions / f"{safe_id}.json"

    def _load_local_session(self, session_id: str) -> dict[str, Any] | None:
        path = self._local_session_path(session_id)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _save_local_session(self, session_id: str, state: dict[str, Any]) -> None:
        path = self._local_session_path(session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_json(state), encoding="utf-8")

    def _load_local_llm_config(self) -> dict[str, Any]:
        if not self.local_config_file.exists():
            return {}
        try:
            return json.loads(self.local_config_file.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_local_llm_config(self, config: dict[str, Any]) -> None:
        self.local_config_file.parent.mkdir(parents=True, exist_ok=True)
        self.local_config_file.write_text(_json(config), encoding="utf-8")

    def _s3_put(self, key: str, content: bytes, content_type: str) -> None:
        import boto3

        client = boto3.client(
            "s3",
            endpoint_url=self.s3_endpoint,
            aws_access_key_id=self.s3_access_key,
            aws_secret_access_key=self.s3_secret_key,
        )
        try:
            client.head_bucket(Bucket=self.s3_bucket)
        except Exception:
            client.create_bucket(Bucket=self.s3_bucket)
        client.put_object(Bucket=self.s3_bucket, Key=key, Body=content, ContentType=content_type)


def _session_title(state: dict[str, Any]) -> str:
    if state.get("alias"):
        return str(state["alias"])
    prefs = state.get("preferences", {})
    cities = ", ".join(prefs.get("cities") or [])
    keywords = ", ".join((prefs.get("keywords") or [])[:3])
    title = " ".join(part for part in [cities, keywords, prefs.get("job_type", "")] if part)
    if title:
        return title
    resume = state.get("resume_profile", {})
    return resume.get("name") or "未命名会话"


def _touch_session_metadata(state: dict[str, Any], session_id: str) -> None:
    now = _now()
    state["session_id"] = session_id
    state.setdefault("created_at", now)
    state["updated_at"] = now


def _session_summary(session_id: str, state: dict[str, Any]) -> dict[str, Any]:
    messages = [
        message for message in state.get("messages", [])
        if message.get("role") in {"user", "assistant"}
    ]
    prefs = state.get("preferences", {})
    resume = state.get("resume_profile", {})
    zhilian_login = state.get("zhilian_login") or {}
    last_message = messages[-1]["content"] if messages else ""
    return {
        "session_id": session_id,
        "title": _session_title(state),
        "alias": state.get("alias", ""),
        "created_at": state.get("created_at", ""),
        "updated_at": state.get("updated_at", ""),
        "message_count": len(messages),
        "last_message": last_message[:100],
        "has_resume": bool(resume.get("raw_text") or state.get("resume_text")),
        "resume_name": resume.get("name", ""),
        "cities": prefs.get("cities") or [],
        "job_type": prefs.get("job_type", ""),
        "zhilian_login": {
            "logged_in": bool(zhilian_login.get("logged_in")),
            "reason": zhilian_login.get("reason", ""),
            "checked_at": zhilian_login.get("checked_at", ""),
        },
    }

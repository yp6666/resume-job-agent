from __future__ import annotations

from app.runtime_store import RuntimeStore


def test_runtime_store_local_fallback_persists_session_config_and_object(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("S3_ENDPOINT_URL", raising=False)
    store = RuntimeStore(tmp_path)

    state = {"messages": [{"role": "user", "content": "成都 Python 实习"}], "preferences": {"cities": ["成都"]}}
    store.save_session("session-1", state)
    store.save_llm_config(
        {
            "enabled": True,
            "provider": "deepseek",
            "base_url": "https://api.deepseek.com",
            "model": "deepseek-chat",
            "api_key": "test-key",
        }
    )
    stored = store.save_object(
        session_id="session-1",
        filename="resume.txt",
        content=b"hello",
        content_type="text/plain",
        purpose="resume_upload",
    )

    assert store.load_session("session-1") == state
    assert store.get_llm_config()["provider"] == "deepseek"
    assert stored.backend == "local-files"
    assert (tmp_path / "data" / "objects" / stored.key).read_bytes() == b"hello"

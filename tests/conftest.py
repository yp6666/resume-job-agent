from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def block_live_recruitment_searches(monkeypatch):
    """Unit tests never open or act on the real recruitment platform."""
    monkeypatch.setattr("app.agent_graph.search_zhilian_jobs", lambda *args, **kwargs: [])

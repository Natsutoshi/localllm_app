"""API integration tests using the lightweight mock backend."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_client() -> TestClient:
    settings = Settings(
        backend="mock",
        model_id="pfnet/plamo-3-translate-2b-MLX-4bit",
        prompt_format="plamo3",
        max_tokens=256,
        chunk_max_chars=1500,
    )
    app = create_app(settings=settings)
    return TestClient(app)


def test_health_endpoint() -> None:
    client = _make_client()
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["backend"] == "mock"
    assert data["model_loaded"] is True


def test_languages_endpoint() -> None:
    client = _make_client()
    res = client.get("/api/languages")
    assert res.status_code == 200
    codes = [item["code"] for item in res.json()]
    assert "ja" in codes
    assert "en" in codes


def test_translate_endpoint() -> None:
    client = _make_client()
    res = client.post(
        "/api/translate",
        json={"text": "Hello world", "source_lang": "en", "target_lang": "ja"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["translated_text"] == "[mock -> ja] Hello world"
    assert data["chunk_count"] == 1


def test_translate_stream_endpoint() -> None:
    client = _make_client()
    with client.stream(
        "POST",
        "/api/translate/stream",
        json={"text": "Good morning", "source_lang": "auto", "target_lang": "ja"},
    ) as res:
        assert res.status_code == 200
        events = []
        for line in res.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line.removeprefix("data: ")))

    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert tokens == "[mock -> ja] Good morning"
    assert events[-1]["type"] == "done"

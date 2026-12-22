from fastapi.testclient import TestClient

from rag_agent.api import create_app
from rag_agent.config import Settings


def test_health_and_ask(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["chunks"] > 0

        resp = client.post("/ask", json={"question": "What is the API rate limit per token?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["grounded"] is True
        assert "120 requests" in body["answer"]
        assert body["citations"][0]["source"] == "api.md"


def test_ask_validates_input(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        assert client.post("/ask", json={"question": ""}).status_code == 422
        assert client.post("/ask", json={}).status_code == 422

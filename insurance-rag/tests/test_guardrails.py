from fastapi.testclient import TestClient

from insurance_rag.api import create_app


def test_rate_limit_after_ten_requests(offline_pipeline):
    with TestClient(create_app(pipeline=offline_pipeline)) as client:
        body = {"question": "What is the moratorium period?"}
        codes = [client.post("/ask", json=body).status_code for _ in range(11)]
    assert codes == [200] * 10 + [429]


def test_cors_allows_only_listed_origin(offline_pipeline, monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://example.vercel.app")
    with TestClient(create_app(pipeline=offline_pipeline)) as client:
        ok = client.get("/health", headers={"Origin": "https://example.vercel.app"})
        bad = client.get("/health", headers={"Origin": "https://other.example"})
    assert ok.headers["access-control-allow-origin"] == "https://example.vercel.app"
    assert "access-control-allow-origin" not in bad.headers

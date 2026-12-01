from fastapi.testclient import TestClient

from app.graph import Route


def test_chat_api_flow(make_service):
    service, _ = make_service([Route(next="FINISH", response="Hello! How can I help?")])
    from app.api import app

    app.state.service = service
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        r = client.post("/chat", json={"message": "hi"})
        assert r.status_code == 200
        body = r.json()
        assert body["reply"] == "Hello! How can I help?" and body["status"] == "ok"
        assert client.post(f"/threads/{body['thread_id']}/approval", json={"approved": True}).status_code == 404
        assert client.post("/chat", json={"message": ""}).status_code == 422
    del app.state.service


def test_index_page_and_demo_accounts(make_service):
    service, _ = make_service([])
    from app.api import app

    app.state.service = service
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200 and "ShopAssist" in page.text
        accounts = client.get("/demo/accounts").json()
        assert accounts and {"name", "email", "refundable_order_id"} <= accounts[0].keys()
    del app.state.service


def test_rate_limiter_blocks_after_limit():
    import pytest
    from fastapi import HTTPException

    from app.ratelimit import RateLimiter

    limiter = RateLimiter()
    for _ in range(3):
        limiter.check("1.2.3.4", limit=3)
    with pytest.raises(HTTPException) as exc:
        limiter.check("1.2.3.4", limit=3)
    assert exc.value.status_code == 429
    limiter.check("5.6.7.8", limit=3)  # other clients unaffected
    limiter.check("1.2.3.4", limit=0)  # 0 disables limiting


def test_empty_env_vars_fall_back_to_defaults(monkeypatch):
    """Hosting dashboards often save blank values; startup must not crash on them."""
    from app.config import Settings

    monkeypatch.setenv("RATE_LIMIT_PER_HOUR", "")
    monkeypatch.setenv("MAX_AGENT_HOPS", "")
    settings = Settings(_env_file=None)
    assert settings.rate_limit_per_hour == 0 and settings.max_agent_hops == 4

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

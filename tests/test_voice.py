from fastapi.testclient import TestClient

from app import voice
from app.db import repository as repo


def test_spoken_email_is_normalized_and_verifies(db_conn):
    email = db_conn.execute("SELECT email FROM customers WHERE customer_id = 3").fetchone()[0]
    local, domain = email.split("@")
    spoken = f"Hi, my email is {local} at {domain.replace('.', ' dot ')}. Where is my order?"
    text = voice.normalize_transcript(spoken)
    assert email in text
    assert repo.find_customer(text)["customer_id"] == 3
    # Whisper often already writes the dots but keeps the spoken "at"
    assert email in voice.normalize_transcript(f"My email is {local} at {domain}")
    assert voice.normalize_transcript("I'm looking at laptops") == "I'm looking at laptops"


def test_speakable_strips_markdown_and_caps_length():
    text = "**Order 1006**: Rs 3299\n- Delivered\n- ₹500 refund"
    spoken = voice.speakable(text)
    assert "*" not in spoken and "- " not in spoken
    assert "rupees 3299" in spoken and "rupees 500" in spoken
    long = "This is a sentence. " * 100
    assert len(voice.speakable(long, max_chars=120)) <= 120


def _client(make_service):
    service, _ = make_service([])
    from app.api import app

    app.state.service = service
    return app


def test_transcribe_endpoint(make_service, monkeypatch):
    app = _client(make_service)
    monkeypatch.setattr(voice, "transcribe", lambda audio, filename: f"heard {len(audio)} bytes from {filename}")
    with TestClient(app) as client:
        r = client.post("/voice/transcribe", content=b"\x1a\x45\xdf\xa3fake", headers={"Content-Type": "audio/webm;codecs=opus"})
        assert r.status_code == 200 and r.json()["text"] == "heard 8 bytes from speech.webm"
        assert client.post("/voice/transcribe", content=b"x", headers={"Content-Type": "text/plain"}).status_code == 415
        assert client.post("/voice/transcribe", content=b"", headers={"Content-Type": "audio/webm"}).status_code == 400
    del app.state.service


def test_speak_endpoint_and_unavailable_fallback(make_service, monkeypatch):
    app = _client(make_service)
    monkeypatch.setattr(voice, "synthesize", lambda text: b"RIFF....WAVE")
    with TestClient(app) as client:
        r = client.post("/voice/speak", json={"text": "Hello"})
        assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content.startswith(b"RIFF")

        def unavailable(text):
            raise voice.VoiceUnavailableError("terms not accepted")

        monkeypatch.setattr(voice, "synthesize", unavailable)
        r = client.post("/voice/speak", json={"text": "Hello"})
        assert r.status_code == 503  # web UI falls back to browser speech synthesis
    del app.state.service

from types import SimpleNamespace

import pytest

import app as appmod
from app import extract_video_id


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(appmod, "RATE_LIMIT_PER_MIN", 0)
    appmod._hits.clear()
    appmod.app.config["TESTING"] = True
    return appmod.app.test_client()


def fake_snippets(*texts):
    return [SimpleNamespace(text=t) for t in texts]


class FakeApi:
    """Stand-in for YouTubeTranscriptApi."""

    fetch_result = fake_snippets("hello\nworld", "second line")
    fetch_exc = None

    def __init__(self, proxy_config=None):
        pass

    def fetch(self, video_id, languages=None):
        if self.fetch_exc:
            raise self.fetch_exc
        return self.fetch_result

    def list(self, video_id):
        return iter([])


class FakeGemini:
    def __init__(self, text="One line.\n- point a\n- point b", exc=None):
        self.text, self.exc, self.calls = text, exc, []
        self.models = self

    def generate_content(self, model, contents):
        self.calls.append((model, contents))
        if self.exc:
            raise self.exc
        return SimpleNamespace(text=self.text)


# ---------- URL parsing ----------

@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com/watch?feature=share&v=dQw4w9WgXcQ&t=10",
        "https://youtu.be/dQw4w9WgXcQ?si=abc",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
        "https://www.youtube.com/live/dQw4w9WgXcQ",
        "https://m.youtube.com/watch?v=dQw4w9WgXcQ",
        "  dQw4w9WgXcQ  ",
    ],
)
def test_extract_valid(url):
    assert extract_video_id(url) == "dQw4w9WgXcQ"


@pytest.mark.parametrize("url", ["", "hello", "https://vimeo.com/123", None, 123, "x" * 5000])
def test_extract_invalid(url):
    assert extract_video_id(url) is None


# ---------- security ----------

@pytest.mark.parametrize("path", ["/.env", "/app.py", "/requirements.txt", "/static/../.env"])
def test_secrets_and_source_not_served(client, path):
    resp = client.get(path)
    assert resp.status_code == 404
    assert b"GEMINI_API_KEY" not in resp.data


def test_index_and_health(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Summarize a YouTube video" in r.data
    assert "Content-Security-Policy" in r.headers
    assert client.get("/healthz").get_json() == {"status": "ok"}


# ---------- /api/summarize ----------

def test_summarize_success(client, monkeypatch):
    gem = FakeGemini()
    monkeypatch.setattr(appmod, "YouTubeTranscriptApi", FakeApi)
    monkeypatch.setattr(appmod, "_gemini_client", lambda key: gem)
    r = client.post("/api/summarize", json={"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert r.status_code == 200
    assert r.get_json() == {
        "summary": "One line.\n- point a\n- point b", "video_id": "dQw4w9WgXcQ", "source": "transcript"
    }
    assert isinstance(gem.calls[0][1], str)  # transcript path sends plain text, no video part
    assert "hello world second line" in gem.calls[0][1]


def test_bad_url(client):
    r = client.post("/api/summarize", json={"url": "nope"})
    assert r.status_code == 400


def test_non_json_body(client):
    r = client.post("/api/summarize", data="garbage", content_type="text/plain")
    assert r.status_code == 400


def test_missing_key(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    r = client.post("/api/summarize", json={"url": "dQw4w9WgXcQ"})
    assert r.status_code == 500
    assert "API key" in r.get_json()["error"]


def test_payload_too_large(client):
    r = client.post("/api/summarize", json={"url": "a" * 20000})
    assert r.status_code == 413


@pytest.mark.parametrize(
    "exc,status",
    [
        (appmod.TranscriptsDisabled("dQw4w9WgXcQ"), 422),
        (appmod.VideoUnavailable("dQw4w9WgXcQ"), 404),
        (appmod.RequestBlocked("dQw4w9WgXcQ"), 503),
        (RuntimeError("boom"), 422),
    ],
)
def test_transcript_errors_when_fallback_fails(client, monkeypatch, exc, status):
    class Api(FakeApi):
        fetch_exc = exc

    gem = FakeGemini(exc=RuntimeError("video not supported"))
    monkeypatch.setattr(appmod, "YouTubeTranscriptApi", Api)
    monkeypatch.setattr(appmod, "_gemini_client", lambda key: gem)
    r = client.post("/api/summarize", json={"url": "dQw4w9WgXcQ"})
    assert r.status_code == status
    assert r.get_json()["error"]
    assert len(gem.calls) == 1  # the video fallback was attempted


def test_no_transcript_any_language(client, monkeypatch):
    class Api(FakeApi):
        fetch_exc = appmod.NoTranscriptFound("dQw4w9WgXcQ", ["en"], [])

    monkeypatch.setattr(appmod, "YouTubeTranscriptApi", Api)
    monkeypatch.setattr(appmod, "_gemini_client", lambda key: FakeGemini(text=None))
    r = client.post("/api/summarize", json={"url": "dQw4w9WgXcQ"})
    assert r.status_code == 422


def test_fallback_to_other_language(client, monkeypatch):
    other = SimpleNamespace(fetch=lambda: fake_snippets("bonjour"))

    class Api(FakeApi):
        fetch_exc = appmod.NoTranscriptFound("dQw4w9WgXcQ", ["en"], [])

        def list(self, video_id):
            return iter([other])

    gem = FakeGemini()
    monkeypatch.setattr(appmod, "YouTubeTranscriptApi", Api)
    monkeypatch.setattr(appmod, "_gemini_client", lambda key: gem)
    r = client.post("/api/summarize", json={"url": "dQw4w9WgXcQ"})
    assert r.status_code == 200
    assert "bonjour" in gem.calls[0][1]


@pytest.mark.parametrize("gem", [FakeGemini(exc=RuntimeError("quota")), FakeGemini(text=None)])
def test_gemini_failures(client, monkeypatch, gem):
    monkeypatch.setattr(appmod, "YouTubeTranscriptApi", FakeApi)
    monkeypatch.setattr(appmod, "_gemini_client", lambda key: gem)
    r = client.post("/api/summarize", json={"url": "dQw4w9WgXcQ"})
    assert r.status_code == 502
    assert r.get_json()["error"]


def test_transcript_truncated(client, monkeypatch):
    class Api(FakeApi):
        fetch_result = fake_snippets("x" * 100)

    gem = FakeGemini()
    monkeypatch.setattr(appmod, "MAX_CHARS", 10)
    monkeypatch.setattr(appmod, "YouTubeTranscriptApi", Api)
    monkeypatch.setattr(appmod, "_gemini_client", lambda key: gem)
    client.post("/api/summarize", json={"url": "dQw4w9WgXcQ"})
    assert "x" * 10 in gem.calls[0][1] and "x" * 11 not in gem.calls[0][1]


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(appmod, "RATE_LIMIT_PER_MIN", 2)
    codes = [client.post("/api/summarize", json={"url": "bad"}).status_code for _ in range(3)]
    assert codes == [400, 400, 429]


# ---------- video fallback ----------

@pytest.mark.parametrize(
    "exc", [appmod.RequestBlocked("dQw4w9WgXcQ"), appmod.IpBlocked("dQw4w9WgXcQ"),
            appmod.TranscriptsDisabled("dQw4w9WgXcQ")]
)
def test_falls_back_to_video_url(client, monkeypatch, exc):
    from google.genai import types

    class Api(FakeApi):
        fetch_exc = exc

    gem = FakeGemini(text="Video summary.\n- a")
    monkeypatch.setattr(appmod, "YouTubeTranscriptApi", Api)
    monkeypatch.setattr(appmod, "_gemini_client", lambda key: gem)
    r = client.post("/api/summarize", json={"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert r.status_code == 200
    assert r.get_json() == {"summary": "Video summary.\n- a", "video_id": "dQw4w9WgXcQ", "source": "video"}

    model, contents = gem.calls[0]
    assert model == appmod.MODEL
    assert isinstance(contents, types.Content)
    video, prompt = contents.parts
    assert video.file_data.file_uri == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert "4 to 6 bullet points" in prompt.text  # same summary prompt


def test_video_fallback_empty_reply_keeps_transcript_error(client, monkeypatch):
    class Api(FakeApi):
        fetch_exc = appmod.RequestBlocked("dQw4w9WgXcQ")

    monkeypatch.setattr(appmod, "YouTubeTranscriptApi", Api)
    monkeypatch.setattr(appmod, "_gemini_client", lambda key: FakeGemini(text=""))
    r = client.post("/api/summarize", json={"url": "dQw4w9WgXcQ"})
    assert r.status_code == 503
    assert "blocking" in r.get_json()["error"]


def test_gemini_failure_after_transcript_does_not_use_fallback(client, monkeypatch):
    gem = FakeGemini(exc=RuntimeError("quota"))
    monkeypatch.setattr(appmod, "YouTubeTranscriptApi", FakeApi)
    monkeypatch.setattr(appmod, "_gemini_client", lambda key: gem)
    r = client.post("/api/summarize", json={"url": "dQw4w9WgXcQ"})
    assert r.status_code == 502
    assert len(gem.calls) == 1

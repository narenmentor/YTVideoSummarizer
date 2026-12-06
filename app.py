"""YouTube video summarizer: fetches a video's transcript and summarizes it with Gemini."""

import logging
import os
import re
import threading
import time
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.middleware.proxy_fix import ProxyFix
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    AgeRestricted,
    InvalidVideoId,
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    VideoUnplayable,
)
from youtube_transcript_api.proxies import GenericProxyConfig, WebshareProxyConfig

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
MAX_CHARS = int(os.getenv("MAX_TRANSCRIPT_CHARS", "400000"))  # keeps long videos within context
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "10"))  # 0 disables
PREFERRED_LANGS = ["en", "ta", "hi"]
MAX_URL_LEN = 2048

ID_PATTERN = re.compile(
    r"(?:youtu\.be/|youtube\.com/(?:watch\?(?:.*&)?v=|shorts/|embed/|live/))([A-Za-z0-9_-]{11})"
)

PROMPT = """Summarize this YouTube video transcript.

Format:
- One sentence saying what the video is about.
- Then 4 to 6 bullet points (start each line with "- ") with the key ideas.

Keep it short and plain. Reply in the same language as the transcript unless it is
auto-generated and clearly garbled, in which case use English.

Transcript:
{transcript}
"""

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

# Only the static/ folder is served. Never serve the project root: it holds .env.
app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
# Trust one proxy hop (Render, Railway, Fly, nginx) so request.remote_addr is the client IP.
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)


class ApiError(Exception):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.message = message
        self.status = status


# ---------- rate limiting (in-memory, per process) ----------

_hits: dict[str, deque] = defaultdict(deque)
_hits_lock = threading.Lock()


def rate_limited(key: str) -> bool:
    if RATE_LIMIT_PER_MIN <= 0:
        return False
    now = time.monotonic()
    with _hits_lock:
        q = _hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_LIMIT_PER_MIN:
            return True
        q.append(now)
        if len(_hits) > 10_000:  # bound memory
            for k in [k for k, v in _hits.items() if not v]:
                del _hits[k]
        return False


# ---------- helpers ----------


def extract_video_id(url: str):
    if not isinstance(url, str):
        return None
    url = url.strip()
    if not url or len(url) > MAX_URL_LEN:
        return None
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url):
        return url
    match = ID_PATTERN.search(url)
    return match.group(1) if match else None


def _proxy_config():
    user, pw = os.getenv("WEBSHARE_PROXY_USERNAME"), os.getenv("WEBSHARE_PROXY_PASSWORD")
    if user and pw:
        return WebshareProxyConfig(proxy_username=user, proxy_password=pw)
    proxy = os.getenv("TRANSCRIPT_PROXY_URL")
    if proxy:
        return GenericProxyConfig(http_url=proxy, https_url=proxy)
    return None


def get_transcript(video_id: str) -> str:
    api = YouTubeTranscriptApi(proxy_config=_proxy_config())
    try:
        try:
            fetched = api.fetch(video_id, languages=PREFERRED_LANGS)
        except NoTranscriptFound:
            # Fall back to whatever transcript the video has
            first = next(iter(api.list(video_id)), None)
            if first is None:
                raise
            fetched = first.fetch()
    except (TranscriptsDisabled, NoTranscriptFound):
        raise ApiError("This video has no captions, so there's no transcript to summarize.", 422)
    except (VideoUnavailable, InvalidVideoId):
        raise ApiError("That video is unavailable or the link is wrong.", 404)
    except (AgeRestricted, VideoUnplayable):
        raise ApiError("That video is age-restricted or can't be played, so its transcript isn't available.", 422)
    except (RequestBlocked, IpBlocked):
        app.logger.error("YouTube blocked the transcript request; configure a proxy (see README).")
        raise ApiError("YouTube is blocking requests from this server right now. Try again later.", 503)
    except Exception as exc:
        app.logger.warning("Transcript error for %s: %s", video_id, exc)
        raise ApiError("Couldn't get a transcript. The video may be private or have captions turned off.", 422)

    text = " ".join(snippet.text.replace("\n", " ") for snippet in fetched).strip()
    if not text:
        raise ApiError("The transcript for this video is empty.", 422)
    return text


@lru_cache(maxsize=1)
def _gemini_client(api_key: str):
    from google import genai

    return genai.Client(api_key=api_key)


def summarize_text(transcript: str, api_key: str) -> str:
    return _generate(PROMPT.format(transcript=transcript[:MAX_CHARS]), api_key)


VIDEO_NOTE = "(No transcript text is included. Use the attached YouTube video instead.)"


def summarize_video(video_id: str, api_key: str) -> str:
    """Fallback: let Gemini read the YouTube video directly from its URL."""
    from google.genai import types

    contents = types.Content(
        role="user",
        parts=[
            types.Part(file_data=types.FileData(file_uri=f"https://www.youtube.com/watch?v={video_id}")),
            types.Part(text=PROMPT.format(transcript=VIDEO_NOTE)),
        ],
    )
    return _generate(contents, api_key)


def _generate(contents, api_key: str) -> str:
    try:
        response = _gemini_client(api_key).models.generate_content(model=MODEL, contents=contents)
    except Exception as exc:
        app.logger.warning("Gemini error: %s", exc)
        raise ApiError("The summary service failed. Please try again in a moment.", 502)
    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise ApiError("The model returned an empty summary (it may have been blocked). Try another video.", 502)
    return text


# ---------- routes ----------


@app.after_request
def security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    resp.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' https://i.ytimg.com; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; script-src 'self' 'unsafe-inline'; "
        "connect-src 'self'; frame-ancestors 'none'",
    )
    return resp


@app.errorhandler(ApiError)
def handle_api_error(err: ApiError):
    return jsonify(error=err.message), err.status


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Request too large."), 413


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/healthz")
def healthz():
    return jsonify(status="ok")


@app.post("/api/summarize")
def summarize():
    if rate_limited(request.remote_addr or "unknown"):
        return jsonify(error="Too many requests. Please wait a minute and try again."), 429

    url = (request.get_json(silent=True) or {}).get("url", "")
    video_id = extract_video_id(url)
    if not video_id:
        return jsonify(error="That doesn't look like a YouTube link."), 400

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        app.logger.error("GEMINI_API_KEY is not set")
        return jsonify(error="The server isn't configured yet (missing API key)."), 500

    try:
        transcript = get_transcript(video_id)
    except ApiError as transcript_err:
        # Transcript fetch failed (e.g. YouTube blocks the host's IP, as on Vercel).
        # Fall back to Gemini reading the video URL directly.
        app.logger.info("Transcript unavailable for %s (%s); trying video fallback",
                        video_id, transcript_err.message)
        try:
            summary = summarize_video(video_id, api_key)
        except ApiError:
            raise transcript_err  # both failed: the transcript error explains it best
        return jsonify(summary=summary, video_id=video_id, source="video")

    summary = summarize_text(transcript, api_key)
    return jsonify(summary=summary, video_id=video_id, source="transcript")


if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG") == "1",
    )

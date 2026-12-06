# YouTube Video Summarizer

Paste a YouTube link and get a short summary of the video: one sentence on what it's about, then 4–6 key points. The app reads the video's transcript and summarizes it with Google Gemini.

Built with Flask, [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api) and the [google-genai](https://pypi.org/project/google-genai/) SDK.

## Run locally

```bash
python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env               # then put your key in GEMINI_API_KEY
python app.py                      # http://127.0.0.1:5000
```

Get a Gemini API key at <https://aistudio.google.com/apikey>.

## Tests

```bash
python -m pytest
```

The tests mock YouTube and Gemini, so they need no network or API key.

## Configuration

Set these as environment variables (or in `.env` locally):

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | yes | – | Gemini API key |
| `GEMINI_MODEL` | no | `gemini-4-hydrogen` | Model used for summaries |
| `RATE_LIMIT_PER_MIN` | no | `10` | Requests per minute per client IP (`0` turns it off) |
| `MAX_TRANSCRIPT_CHARS` | no | `400000` | Transcript is cut to this length before summarizing |
| `WEBSHARE_PROXY_USERNAME` / `WEBSHARE_PROXY_PASSWORD` | no | – | Webshare residential proxy for transcript requests |
| `TRANSCRIPT_PROXY_URL` | no | – | Any HTTP(S) proxy, e.g. `http://user:pass@host:port` |
| `PORT` | no | `5000` (local), `8080` (Docker) | Port to listen on |

## Deploy

**Render / Railway / Heroku-style hosts:** connect the repo. They pick up the `Procfile` (`gunicorn app:app`). Set `GEMINI_API_KEY` in the host's environment settings. Health check path: `/healthz`.

**Docker (Cloud Run, Fly.io, any VM):**

```bash
docker build -t yt-summarizer .
docker run -p 8080:8080 -e GEMINI_API_KEY=your-key yt-summarizer
```

### YouTube blocks cloud servers

YouTube often refuses transcript requests from cloud provider IPs (Vercel, AWS, GCP, Render, etc.). It works on your laptop but fails once deployed.

The app handles this automatically: if the transcript can't be fetched for any reason, it sends the YouTube URL straight to Gemini (as a `file_data` part) with the same summary prompt, and Gemini summarizes the video itself. The API response's `source` field says which path was used (`"transcript"` or `"video"`). Only if both fail does the user see the original transcript error.

The video path is slower and uses more Gemini tokens than the transcript path, since Gemini processes the audio and frames. To keep using transcripts on a cloud host, route transcript requests through a residential proxy: set `WEBSHARE_PROXY_USERNAME` and `WEBSHARE_PROXY_PASSWORD` (Webshare "Residential" plan), or `TRANSCRIPT_PROXY_URL` for another provider.

## Notes

- Never commit `.env`. It is in `.gitignore`; use `.env.example` as the template.
- Only the `static/` folder is served to the web. Don't put secrets there.
- The rate limiter is in memory and per process, which is fine for a small deployment. Use a shared store (e.g. Redis with Flask-Limiter) if you scale to many instances.

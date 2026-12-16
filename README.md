# Viral YouTube Short Generator

Turns a raw MP4 into a 9:16 YouTube Short with:

- **Dialogue transcription** (local, free) via `faster-whisper` (open-source Whisper) — no API key needed
- **AI viral segment selection + hook** via any **OpenAI-compatible LLM API** (default: OpenCode Zen endpoint; configurable to OpenRouter/DeepSeek/Groq/etc.)
- **Burned-in captions** (word-timed, bold, mobile-readable)
- **Hook overlay** in the first seconds (attention grab)
- **Auto zoom** (slow punch-in + gentle pulse for motion)
- **Logo overlay** (optional)
- Exports a ready-to-upload MP4 (1080x1920, H.264/AAC)

## Setup

1. Install Python 3.10+ and [ffmpeg](https://ffmpeg.org/download.html) (ffmpeg must be on your PATH).
2. Install deps:
   ```bash
   pip install -r requirements.txt
   ```
3. Get an OpenCode Console API key: https://opencode.ai/console (Account -> Personal API keys)
4. Create `.env`:
   ```bash
   copy .env.example .env
   # edit .env and set AI_API_KEY=oc_sk_...
   ```

> Note: OpenCode docs state free-tier chat models are available from within OpenCode; external scripts may get HTTP 403 for free models. If that happens, switch `AI_BASE_URL`/`AI_LLM_MODEL` to a paid OpenCode model or to OpenRouter/DeepSeek/Groq in `.env`.

## Usage

Put your raw video in `input/` (e.g. `input/raw.mp4`) and optionally your logo in `input/`.

```bash
python make_short.py --input input/raw.mp4 --logo input/logo.png --output output/short.mp4
```

Options:
- `--input, -i` (required): path to the raw MP4 video
- `--output, -o`: output file (default: `output/short.mp4`)
- `--logo, -l`: logo image (PNG recommended, optional)
- `--duration, -d`: target short length in seconds (default: 45, max: 58)
- `--no-llm`: skip AI segment picking; use first N seconds (debug)
- `--no-captions`: disable burned-in captions (also skips word-timestamp transcription = much faster)
- `--no-enhance`: disable auto color/temperature enhancement
- `--workers N`: parallel transcription processes (0 = auto: 4 for medium/large, up to 7 for small/tiny)

## Speed tips (CPU only)

Transcription dominates runtime. To use more CPU and finish faster:

1. Use `--no-captions` when you don't need subtitles — this skips word-level alignment.
2. Add `--workers 6` (or higher) to spread transcription across cores. On a 14-core CPU this uses ~12 threads.
   - With `medium`/`large` models keep `--workers 4` max (each model copy uses ~1.5 GB RAM).
3. Set `AI_ASR_VAD=0` in `.env` to skip voice-activity detection (~25% faster, slightly less accurate in noisy audio).
4. Set `AI_ASR_MODEL=small` in `.env` instead of `medium` for ~2x faster transcription (lower Telugu accuracy).
5. Fastest option: use an online ASR API (`AI_ASR_MODE=api`) — no local CPU work at all.

Example (fast, no captions, 6 workers):
```bash
python make_short.py --logo input/logo.png --output output/short.mp4 --duration 45 --no-zoom --keep-dimensions --multi-clip --no-hook --no-llm --no-captions --workers 6
```

## How it works

1. Transcribes the video locally with `faster-whisper` (word-level timestamps, free/offline after model download).
2. Sends the timestamped transcript to the configured LLM (OpenAI-compatible), which picks the most viral contiguous segment and writes a short hook line.
3. Crops the selected segment to vertical 9:16 (face-aware center crop using OpenCV).
4. Applies an auto-zoom (slow punch-in + pulse) for motion.
5. Burns in word-timed captions and a hook banner, overlays your logo.
6. Exports a 1080x1920 MP4 ready for YouTube Shorts.

## Use any API (universal)

Edit `.env` to point at any OpenAI-compatible provider:

- **OpenCode Zen (default):** `AI_BASE_URL=https://opencode.ai/inference/openai/v1`, `AI_LLM_MODEL=big-pickle` (free in OpenCode; external scripts may need a paid/Go model)
- **OpenRouter (universal, many free models):** `AI_BASE_URL=https://openrouter.ai/api/v1`, `AI_LLM_MODEL=qwen/qwen-2.5-7b-instruct:free`
- **DeepSeek (Chinese, open-source):** `AI_BASE_URL=https://api.deepseek.com`, `AI_LLM_MODEL=deepseek-chat`
- **Groq (free):** `AI_BASE_URL=https://api.groq.com/openai/v1`, `AI_LLM_MODEL=llama-3.3-70b-versatile`
- **SiliconFlow (Chinese, free):** `AI_BASE_URL=https://api.siliconflow.cn/v1`, `AI_LLM_MODEL=Qwen/Qwen2.5-7B-Instruct`
- **Any other OpenAI-compatible endpoint:** set `AI_BASE_URL`, `AI_API_KEY`, `AI_LLM_MODEL`

Transcription is local by default (`AI_ASR_MODE=local`). To use an API for transcription instead, set `AI_ASR_MODE=api` and `AI_ASR_MODEL` (e.g. Groq `whisper-large-v3-turbo`).

## Deploy online (Railway + HTTP API)

The `Dockerfile` + `api.py` turn this into a web service: upload a video, poll a job, download the MP4.

**Important:** Railway's CPU is weaker than a desktop. Keep `AI_ASR_MODE=api` so transcription runs on Groq instead of the container CPU, and use `--no-llm` (the API default).

### 1. Deploy

- Push this folder to GitHub.
- In Railway: **New Project → Deploy from GitHub repo** → select the repo. Railway detects `Dockerfile` / `railway.json`.
- Add environment variables in Railway → Variables:
  ```env
  AI_API_KEY=gsk_your_groq_key
  AI_BASE_URL=https://api.groq.com/openai/v1
  AI_ASR_MODE=api
  AI_ASR_MODEL=whisper-large-v3-turbo
  API_MAX_JOBS=2
  ```
- Generate a public domain: **Settings → Networking → Generate Domain**.
- Health check: `GET https://<your-domain>/health`.

Get a free Groq key at https://console.groq.com/keys.

### 2. Use the API

Start a job (returns a `job_id`):
```bash
curl -X POST "https://<your-domain>/process" \
  -F "video=@input/raw.mp4" \
  -F "no_captions=true" \
  -F "no_hook=true" \
  -F "no_llm=true" \
  -F "multi_clip=true" \
  -F "duration=45"
```

Poll status:
``` bash
curl "https://<your-domain>/status/<job_id>"
```
Returns `{"status":"running", ...}` then `{"status":"done", ...}` (or `error` with a log tail).

Download:
```bash
curl -O "https://<your-domain>/download/<job_id>"
```

Open `https://<your-domain>/` in a browser for a simple upload form.

### 3. Run locally with Docker

```bash
docker build -t viral-short .
docker run --env-file .env -p 8000:8000 viral-short
```
Then open `http://localhost:8000`.

Notes:
- Jobs are stored in `/tmp/shorts-jobs` and auto-deleted after 6 hours (`JOB_TTL_SECONDS`).
- Only `API_MAX_JOBS` videos render at once; extra jobs stay queued.
- Never commit `.env` — it is excluded by `.dockerignore`.

## Notes

- Hook is placed in the first ~2.5s (no intro bumper) for Shorts retention.
- Captions stay above the bottom safe zone so the Shorts UI doesn't cover them.
- First run downloads the local Whisper model (one-time).
- If a free model is rate-limited/unavailable, swap `AI_LLM_MODEL` in `.env`.
- Logo is optional; pass a transparent PNG for the cleanest look.

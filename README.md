# Viral YouTube Short Generator

Turns a raw MP4 into a 9:16 YouTube Short with:

- **Dialogue transcription** via **Cloudflare Whisper large-v3-turbo** (accurate Telugu; local Whisper also supported)
- **AI viral segment selection + hook** via **Cloudflare Workers AI** (OpenAI-compatible chat completions)
- **Burned-in captions** (word-timed, bold, mobile-readable)
- **Hook overlay** in the first seconds (attention grab)
- **Logo overlay** (optional)
- Exports a ready-to-upload MP4 (1080x1920, H.264/AAC)

## Setup

1. Install Python 3.10+ and [ffmpeg](https://ffmpeg.org/download.html) (ffmpeg must be on your PATH).
2. Install deps:
   ```bash
   pip install -r requirements.txt
   ```
3. In the Cloudflare dashboard, go to **Workers AI → Use REST API** and copy:
   - `Account ID`
   - API token (create one with `Workers AI - Read` and `Workers AI - Edit`)
4. Create `.env`:
   ```bash
   copy .env.example .env
   ```
   Set:
   ```env
   CLOUDFLARE_ACCOUNT_ID=your_account_id
   CLOUDFLARE_API_TOKEN=your_token
   AI_LLM_MODEL=@cf/meta/llama-3.3-70b-instruct-fp8-fast
   AI_ASR_MODE=cloudflare
   AI_ASR_MODEL=@cf/openai/whisper-large-v3-turbo
   AI_ASR_LANGUAGE=te
   AI_ASR_TASK=transcribe
   ```
   `AI_ASR_TASK=transcribe` keeps Telugu captions; use `translate` if you want English captions. `AI_BASE_URL` and `AI_API_KEY` are optional when the Cloudflare values above are set; `AI_BASE_URL` is built automatically as:
   `https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1`

## Usage

Put your raw video in `input/` (e.g. `input/raw.mp4`) and optionally your logo in `input/`.

```bash
python make_short.py --input input/raw.mp4 --logo input/logo.png --output output/short.mp4
```

Options:
- `--input, -i` (required): path to the raw MP4 video
- `--output, -o`: output file (default: `output/short.mp4`)
- `--transcript, -t`: reuse a saved `*.transcript.json` instead of re-transcribing (useful for re-renders)
- `--logo, -l`: logo image (PNG recommended, optional)
- `--duration, -d`: target short length (default: 45, max: 60). The final clip can be ~15s shorter or longer so dialogue ends cleanly.
- `--multi-clip`: stitch several meaningful clips instead of one contiguous segment
- `--ending-gap`: seconds of silence to hold after the last spoken word (default: 2; use `0` to disable). The final cut is snapped to a completed sentence first, so no word is chopped.
- `--no-llm`: skip AI segment picking; use first N seconds (debug)

## How it works

1. Transcribes the video with Cloudflare Whisper in 60-second chunks (word-level timestamps). Set `AI_ASR_MODE=local` to use offline `faster-whisper` instead.
2. Sends the timestamped transcript to Cloudflare Workers AI, which picks the most viral contiguous segment (or several clips with `--multi-clip`) and writes a short hook.
3. Crops the selected segment to vertical 9:16 (face-aware center crop using OpenCV).
4. Burns in word-timed captions and a hook banner, overlays your logo.
5. Exports a 1080x1920 MP4 ready for YouTube Shorts.

## Use another OpenAI-compatible API

Cloudflare is the default, but the script still works with any OpenAI-compatible provider. Set `AI_BASE_URL`, `AI_API_KEY`, and `AI_LLM_MODEL` in `.env` and leave `CLOUDFLARE_ACCOUNT_ID` empty:

- **OpenCode Zen:** `AI_BASE_URL=https://opencode.ai/inference/openai/v1`, `AI_LLM_MODEL=big-pickle`
- **OpenRouter:** `AI_BASE_URL=https://openrouter.ai/api/v1`, `AI_LLM_MODEL=qwen/qwen-2.5-7b-instruct:free`
- **DeepSeek:** `AI_BASE_URL=https://api.deepseek.com`, `AI_LLM_MODEL=deepseek-chat`
- **Groq:** `AI_BASE_URL=https://api.groq.com/openai/v1`, `AI_LLM_MODEL=llama-3.3-70b-versatile`
- **SiliconFlow:** `AI_BASE_URL=https://api.siliconflow.cn/v1`, `AI_LLM_MODEL=Qwen/Qwen2.5-7B-Instruct`

Transcription uses Cloudflare Whisper by default (`AI_ASR_MODE=cloudflare`). To use offline transcription instead, set `AI_ASR_MODE=local` (first run downloads the Whisper model). To use another transcription API, set `AI_ASR_MODE=api` and `AI_ASR_MODEL` (e.g. Groq `whisper-large-v3-turbo`).

## Notes

- Hook is placed in the first ~2.5s (no intro bumper) for Shorts retention.
- Captions stay above the bottom safe zone so the Shorts UI doesn't cover them.
- Telugu works best with `AI_ASR_LANGUAGE=te` and `AI_ASR_TASK=transcribe`. Captions auto-select a font that actually contains Telugu glyphs (Nirmala/Noto); override with `AI_CAPTION_FONT` if needed.
- Caption wrapping is grapheme-safe, so vowel signs never split across lines.
- Cloudflare fallback models are tried automatically if the primary model is unavailable.
- Cloudflare ASR uploads audio in 60-second chunks; lower `AI_ASR_CHUNK_SECONDS` if you hit request-size limits.
- Logo is optional; pass a transparent PNG for the cleanest look.

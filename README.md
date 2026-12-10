# YT Sinhala Pro (සජීවී සිංහල හඬ පරිවර්තකය)

**YT Sinhala Pro** is a mobile-first dark Progressive Web App (PWA) powered by **FastAPI**, **WebSockets**, **yt-dlp**, **FFmpeg**, and the **Google Gemini Live API** (`google-genai`). It translates any YouTube video, Short, or Live stream in real time into **natural spoken Sri Lankan Sinhala (සිංහල)** with synchronized muted video playback and live Sinhala Unicode subtitles.

---

## Key Features

1. **Strict Sri Lankan Sinhala Language Lock**
   - Uses `GEMINI_LIVE_MODEL` (defaults to `gemini-4-live-translate`) with a strict simultaneous-interpreter `system_instruction` and Sinhala anchor sentences (`"ආයුබෝවන්, අද අපි මේ වීඩියෝවෙන් කතා කරන්නේ..."`), explicitly forbidding Telugu, Tamil, Hindi, Malayalam, or source-language echoing.
2. **Built-In YouTube & FFmpeg 403 Bypass**
   - Automatically detects `cookies.txt` from `YT_COOKIES_PATH`, `/content/drive/MyDrive/YT-Sinhala-Live/cookies.txt`, `/content/cookies.txt`, or `./cookies.txt`.
   - Configures `yt-dlp` with `js_runtimes={"deno": {}, "node": {}}` and `player_client=["tv", "mweb", "web"]`.
   - Extracts `User-Agent` and `Cookie` headers directly from `yt-dlp`'s `cookiejar` and injects `-reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 5 -user_agent <UA> -headers "Referer: ...\r\nOrigin: ...\r\nCookie: ...\r\n"` before `-i <stream_url>` in `ffmpeg`.
3. **One-Tap Paste & Start + Voice & Pitch-Locked Speed Controls**
   - Prominent **📋 Paste & Start** button reads the YouTube URL from clipboard and starts translation immediately.
   - Supports Gemini Voices: **Aoede**, **Kore**, **Puck**, **Charon**, and **Fenrir**.
   - Real-time pitch-preserving **WSOLA** Web Audio time-stretcher (`0.85x`, `1.0x`, `1.15x`, `1.3x`) for distortion-free Sinhala speech speed adjustment.
4. **Smart Video-Audio Sync**
   - Keeps the muted YouTube IFrame (`mute=1`) paused/cued until the very first translated Sinhala audio chunk begins playing.
   - **Auto-Sync Catchup** (default ON) pauses the video if the Sinhala audio buffer exceeds `6s` behind real-time and resumes automatically once caught up, paired with **🔄 Sync Now** and a `-5s` to `+5s` fine-tune offset control.
5. **Live Subtitles & Full Sinhala Transcript**
   - Live rolling Sinhala captions beneath the video player plus a full timestamped **Sinhala Transcript** panel with **📋 Copy All** and **💾 Save .txt** (UTF-8 BOM safe for Windows Notepad).

---

## Prerequisites

- **Python 3.10+**
- **FFmpeg** installed and available in `PATH` (or set `FFMPEG_PATH`)
  - Ubuntu / Colab: `sudo apt-get update && sudo apt-get install -y ffmpeg`
  - Windows (winget): `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
- **Node.js** or **Deno** recommended in `PATH` for `yt-dlp` JavaScript challenge solving
- **Gemini API Key** (`GEMINI_API_KEY`)

---

## Quick Start

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Set your Gemini API key (and optional model / cookies path)
# Linux / macOS / Colab:
export GEMINI_API_KEY="your-gemini-api-key"
export GEMINI_LIVE_MODEL="gemini-4-live-translate"

# Windows PowerShell:
$env:GEMINI_API_KEY="your-gemini-api-key"
$env:GEMINI_LIVE_MODEL="gemini-4-live-translate"

# 3. (Optional) Place exported Netscape-format YouTube cookies.txt in ./cookies.txt
# or set $env:YT_COOKIES_PATH="path/to/cookies.txt"

# 4. Run the production server
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open **`http://localhost:8000`** in Chrome, Edge, or Safari (or install it to your home screen as a standalone PWA).

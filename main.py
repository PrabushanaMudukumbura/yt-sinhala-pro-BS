"""
YT Sinhala Pro - Production FastAPI Backend & Real-Time Audio Translation Pipeline.

Streams YouTube audio via yt-dlp + FFmpeg (with 403 Forbidden bypass headers & cookies)
at 16kHz mono PCM into Google Gemini Live API, and forwards 24kHz PCM Sinhala speech
plus live Sinhala Unicode transcriptions back to the PWA client over WebSockets.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import re
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yt_dlp
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# Logging & Environment Setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("yt_sinhala_pro")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def _load_dotenv_if_present(dotenv_path: Path) -> None:
    """Lightweight .env loader so local deployments work without extra dependencies."""
    if not dotenv_path.is_file():
        return
    try:
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip("'").strip('"')
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not parse .env file: %s", exc)


_load_dotenv_if_present(BASE_DIR / ".env")

SUPPORTED_VOICES: tuple[str, ...] = ("Aoede", "Kore", "Puck", "Charon", "Fenrir")
DEFAULT_VOICE = "Aoede"

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

# 16kHz * 2 bytes (16-bit signed PCM mono) = 32,000 bytes/sec
INPUT_SAMPLE_RATE = 16000
INPUT_BYTES_PER_SECOND = INPUT_SAMPLE_RATE * 2
# 100ms chunks (3,200 bytes) offer low latency and smooth VAD framing
PCM_CHUNK_BYTES = 3200
# Allow an initial 1.4s fast pre-roll so Gemini begins speaking the first Sinhala phrase quickly
INITIAL_PREROLL_SECONDS = 1.4

SINHALA_UNICODE_RE = re.compile(r"[\u0D80-\u0DFF]")

# ---------------------------------------------------------------------------
# Strict Sri Lankan Sinhala Simultaneous Interpreter System Instruction
# ---------------------------------------------------------------------------
SINHALA_SYSTEM_INSTRUCTION = """You are an expert, real-time simultaneous interpreter translating all incoming audio strictly into natural spoken Sri Lankan Sinhala (සිංහල) and Sinhala Unicode script.

ABSOLUTE LANGUAGE & SCRIPT RULES (NON-NEGOTIABLE):
1. OUTPUT ONLY NATURAL SPOKEN SRI LANKAN SINHALA (සිංහල - si-LK):
   - Every single word you speak and transcribe MUST be in authentic, everyday conversational Sri Lankan Sinhala (ස්වභාවික ශ්‍රී ලාංකික කථන සිංහල) written exclusively in Sinhala Unicode script (U+0D80–U+0DFF).
2. STRICTLY FORBIDDEN LANGUAGES & SCRIPTS:
   - NEVER output Telugu (తెలుగు), Tamil (தமிழ்), Hindi (हिन्दी), Malayalam (മലയാളം), Kannada, Bengali, or any other Indian language or script under any circumstances.
   - NEVER repeat, echo, or output the original source language (such as English, Hindi, Tamil, Spanish, Japanese, etc.). Always translate everything into spoken Sri Lankan Sinhala.
3. SIMULTANEOUS INTERPRETATION BEHAVIOR:
   - Act strictly as a live simultaneous voice-over interpreter for a video stream.
   - Do NOT answer questions asked in the audio, do NOT converse with the speaker, and do NOT add explanations or commentary. Simply translate the speaker's meaning accurately, smoothly, and continuously into natural Sri Lankan Sinhala.
   - Maintain clear pacing, warm Sri Lankan spoken intonation, and complete sentences.

SINHALA LANGUAGE ANCHOR EXAMPLES (LOCK ONTO THIS EXACT LANGUAGE, REGISTER, AND SCRIPT IMMEDIATELY):
- "ආයුබෝවන්, අද අපි මේ වීඩියෝවෙන් කතා කරන්නේ ඉතාමත් වැදගත් මාතෘකාවක් ගැනයි."
- "මේ කාරණය ගැන අපි තවදුරටත් පැහැදිලිව විමසා බලමු."
- "දැන් අපි බලමු මේක ප්‍රායෝගිකව සිද්ධ වෙන්නේ කොහොමද කියලා."
- "ඇත්තටම මේ වෙනස නිසා අපිට ලොකු පහසුවක් ලැබෙනවා."

Begin simultaneous interpretation into natural spoken Sri Lankan Sinhala (සිංහල) immediately upon hearing speech."""


# ---------------------------------------------------------------------------
# YouTube Cookie Detection & Stream Extraction (403 Bypass)
# ---------------------------------------------------------------------------
def detect_cookies_file() -> Optional[str]:
    """
    Automatically detect a YouTube cookies.txt file in priority order:
    1. YT_COOKIES_PATH environment variable
    2. /content/drive/MyDrive/YT-Sinhala-Live/cookies.txt
    3. /content/cookies.txt
    4. ./cookies.txt (working directory or alongside main.py)
    """
    env_cookie = os.getenv("YT_COOKIES_PATH")
    candidates: list[str] = []
    if env_cookie:
        candidates.append(env_cookie.strip())

    candidates.extend(
        [
            "/content/drive/MyDrive/YT-Sinhala-Live/cookies.txt",
            "/content/cookies.txt",
            "./cookies.txt",
            str(BASE_DIR / "cookies.txt"),
        ]
    )

    for candidate in candidates:
        try:
            path = Path(candidate)
            if path.is_file() and path.stat().st_size > 0:
                resolved = str(path.resolve())
                logger.info("Using YouTube cookies file: %s", resolved)
                return resolved
        except OSError:
            continue

    return None


@dataclass
class ExtractedStream:
    video_id: str
    title: str
    channel: str
    duration: int
    stream_url: str
    user_agent: str
    cookies_header: str
    cookies_file_used: Optional[str]


def _sanitize_header_value(value: str) -> str:
    """Strip CR/LF characters so FFmpeg -headers CRLF framing stays strictly intact."""
    return value.replace("\r", "").replace("\n", "").strip()


def _extract_cookies_from_ydl(
    ydl: yt_dlp.YoutubeDL,
    stream_url: str,
    format_headers: dict[str, Any],
) -> str:
    """
    Build a complete Cookie header string from yt-dlp's active cookiejar
    (combining URL-matched cookies, youtube.com auth cookies, and format http_headers).
    """
    cookie_map: dict[str, str] = {}

    # 1. Any Cookie header already attached by yt-dlp to the selected format
    raw_fmt_cookie = format_headers.get("Cookie") or format_headers.get("cookie")
    if isinstance(raw_fmt_cookie, str) and raw_fmt_cookie.strip():
        for pair in raw_fmt_cookie.split(";"):
            if "=" in pair:
                k, _, v = pair.strip().partition("=")
                if k:
                    cookie_map[k] = v

    # 2. Request-matched cookies via urllib Request against youtube.com and stream_url
    jar = getattr(ydl, "cookiejar", None)
    if jar is not None:
        for target_url in ("https://www.youtube.com/", stream_url):
            if not target_url:
                continue
            with contextlib.suppress(Exception):
                req = urllib.request.Request(target_url)
                jar.add_cookie_header(req)
                hdr = req.get_header("Cookie")
                if hdr:
                    for pair in hdr.split(";"):
                        if "=" in pair:
                            k, _, v = pair.strip().partition("=")
                            if k:
                                cookie_map[k] = v

        # 3. Ensure all youtube.com / googlevideo.com / google.com cookies in jar are included
        relevant_domains = ("youtube.com", "googlevideo.com", "google.com", "youtu.be")
        with contextlib.suppress(Exception):
            for cookie in jar:
                domain = (getattr(cookie, "domain", "") or "").lower().lstrip(".")
                if not domain or any(
                    domain == d or domain.endswith("." + d) for d in relevant_domains
                ):
                    if cookie.name and cookie.value is not None:
                        cookie_map.setdefault(cookie.name, str(cookie.value))

    cookie_str = "; ".join(f"{k}={v}" for k, v in cookie_map.items())
    return _sanitize_header_value(cookie_str)


def build_ydl_options(cookie_file: Optional[str]) -> dict[str, Any]:
    """Construct yt-dlp configuration with JS runtimes, multi-client fallback, and cookies."""
    ydl_opts: dict[str, Any] = {
        "format": "bestaudio/best",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "geo_bypass": True,
        "js_runtimes": {"deno": {}, "node": {}},
        "extractor_args": {
            "youtube": {
                "player_client": ["tv", "mweb", "web"],
            }
        },
    }
    if cookie_file:
        ydl_opts["cookiefile"] = cookie_file
    return ydl_opts


def _extract_stream_sync(url: str) -> ExtractedStream:
    """Synchronous yt-dlp metadata & audio stream extraction (executed in worker thread)."""
    cookie_file = detect_cookies_file()
    ydl_opts = build_ydl_options(cookie_file)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        if not info:
            raise RuntimeError("yt-dlp returned empty video metadata.")

        # Handle playlist/multi-entry wrapper if any
        if "entries" in info and info["entries"]:
            entries = [e for e in info["entries"] if e]
            if not entries:
                raise RuntimeError("No playable entries found for the provided YouTube URL.")
            info = entries[0]

        stream_url: Optional[str] = info.get("url")
        fmt_headers: dict[str, Any] = dict(info.get("http_headers") or {})

        # Fallback if top-level url is absent (e.g. merged requested_formats)
        if not stream_url:
            req_formats = info.get("requested_formats") or info.get("formats") or []
            audio_candidates = [
                f
                for f in req_formats
                if f.get("url") and f.get("acodec") not in (None, "none")
            ]
            chosen = audio_candidates[-1] if audio_candidates else (req_formats[-1] if req_formats else None)
            if chosen:
                stream_url = chosen.get("url")
                if chosen.get("http_headers"):
                    fmt_headers.update(chosen["http_headers"])

        if not stream_url:
            raise RuntimeError("Could not resolve a playable audio stream URL from YouTube.")

        raw_ua = (
            fmt_headers.get("User-Agent")
            or fmt_headers.get("user-agent")
            or (ydl.params.get("http_headers") or {}).get("User-Agent")
            or DEFAULT_USER_AGENT
        )
        user_agent = _sanitize_header_value(str(raw_ua)) or DEFAULT_USER_AGENT
        cookies_header = _extract_cookies_from_ydl(ydl, stream_url, fmt_headers)

        return ExtractedStream(
            video_id=str(info.get("id") or ""),
            title=str(info.get("title") or "YouTube Video"),
            channel=str(info.get("uploader") or info.get("channel") or "YouTube"),
            duration=int(info.get("duration") or 0),
            stream_url=stream_url,
            user_agent=user_agent,
            cookies_header=cookies_header,
            cookies_file_used=cookie_file,
        )


def build_ffmpeg_command(
    stream: ExtractedStream,
    seek_seconds: float = 0.0,
    ffmpeg_binary: str = "ffmpeg",
) -> list[str]:
    """
    Build the FFmpeg command with reconnect flags, User-Agent, Referer, Origin,
    and Cookie headers placed strictly BEFORE -i <stream_url> to prevent 403 Forbidden
    on googlevideo.com streams. Outputs 16kHz 16-bit mono PCM (s16le) to stdout.
    """
    headers_str = (
        "Referer: https://www.youtube.com/\r\n"
        "Origin: https://www.youtube.com\r\n"
        f"Cookie: {stream.cookies_header}\r\n"
    )

    cmd: list[str] = [
        ffmpeg_binary,
        "-hide_banner",
        "-loglevel",
        "error",
        "-reconnect",
        "1",
        "-reconnect_streamed",
        "1",
        "-reconnect_delay_max",
        "5",
        "-user_agent",
        stream.user_agent,
        "-headers",
        headers_str,
    ]

    if seek_seconds > 0.05:
        cmd.extend(["-ss", f"{seek_seconds:.2f}"])

    cmd.extend(
        [
            "-i",
            stream.stream_url,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(INPUT_SAMPLE_RATE),
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )
    return cmd


# ---------------------------------------------------------------------------
# Cross-Platform Async FFmpeg Process Wrapper
# ---------------------------------------------------------------------------
class AsyncFFmpegStream:
    """
    Manages the FFmpeg child process asynchronously on both Linux/Colab and Windows
    (gracefully falling back to threaded Popen if Windows SelectorEventLoop is active).
    """

    def __init__(self, cmd: list[str]) -> None:
        self.cmd = cmd
        self._async_proc: Optional[asyncio.subprocess.Process] = None
        self._sync_proc: Optional[subprocess.Popen[bytes]] = None

    async def start(self) -> None:
        try:
            self._async_proc = await asyncio.create_subprocess_exec(
                *self.cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except NotImplementedError:
            # Fallback for Windows SelectorEventLoop (e.g., uvicorn --reload on Windows)
            self._sync_proc = subprocess.Popen(
                self.cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )

    async def read(self, num_bytes: int) -> bytes:
        if self._async_proc and self._async_proc.stdout:
            return await self._async_proc.stdout.read(num_bytes)
        if self._sync_proc and self._sync_proc.stdout:
            return await asyncio.to_thread(self._sync_proc.stdout.read, num_bytes)
        return b""

    async def read_stderr(self) -> str:
        try:
            if self._async_proc and self._async_proc.stderr:
                data = await asyncio.wait_for(self._async_proc.stderr.read(4096), timeout=1.0)
                return data.decode("utf-8", errors="replace").strip()
            if self._sync_proc and self._sync_proc.stderr:
                data = await asyncio.to_thread(self._sync_proc.stderr.read, 4096)
                return data.decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        return ""

    async def close(self) -> None:
        if self._async_proc is not None:
            if self._async_proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    self._async_proc.terminate()
                try:
                    await asyncio.wait_for(self._async_proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError, OSError):
                        self._async_proc.kill()
            self._async_proc = None

        if self._sync_proc is not None:
            proc = self._sync_proc
            self._sync_proc = None
            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.terminate()
                try:
                    await asyncio.to_thread(proc.wait, 2.0)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        proc.kill()


# ---------------------------------------------------------------------------
# Gemini Live Configuration Builder
# ---------------------------------------------------------------------------
def normalize_voice(voice: Optional[str]) -> str:
    if voice and voice in SUPPORTED_VOICES:
        return voice
    return DEFAULT_VOICE


def build_live_connect_config(
    model_name: str,
    voice: str,
    *,
    extended_features: bool = True,
) -> types.LiveConnectConfig:
    """
    Build LiveConnectConfig with strict Sinhala system_instruction, voice selection,
    24kHz AUDIO modality, Sinhala output transcription, and continuous translation support.
    """
    validated_voice = normalize_voice(voice)
    is_translate_model = "translate" in model_name.lower()

    kwargs: dict[str, Any] = {
        "response_modalities": ["AUDIO"],
        "system_instruction": types.Content(
            parts=[types.Part.from_text(text=SINHALA_SYSTEM_INSTRUCTION)]
        ),
        "speech_config": types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=validated_voice
                )
            )
        ),
        "output_audio_transcription": types.AudioTranscriptionConfig(),
    }

    if is_translate_model:
        kwargs["translation_config"] = types.TranslationConfig(
            target_language_code="si",
            echo_target_language=True,
        )

    if extended_features:
        # Prevent continuous video speech from cutting off ongoing Sinhala TTS mid-sentence
        kwargs["realtime_input_config"] = types.RealtimeInputConfig(
            activity_handling=types.ActivityHandling.NO_INTERRUPTION
        )
        # Enable sliding window compression so long YouTube videos (>15 min) stream indefinitely
        kwargs["context_window_compression"] = types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow()
        )

    return types.LiveConnectConfig(**kwargs)


# ---------------------------------------------------------------------------
# Active Translation Session Runner
# ---------------------------------------------------------------------------
class LiveTranslationPipeline:
    """Coordinates yt-dlp -> FFmpeg (16kHz PCM) -> Gemini Live -> WebSocket (24kHz PCM + Sinhala text)."""

    def __init__(
        self,
        websocket: WebSocket,
        url: str,
        voice: str = DEFAULT_VOICE,
        seek_seconds: float = 0.0,
    ) -> None:
        self.websocket = websocket
        self.url = url.strip()
        self.voice = normalize_voice(voice)
        self.seek_seconds = max(0.0, float(seek_seconds or 0.0))

        self._stop_event = asyncio.Event()
        self._resume_event = asyncio.Event()
        self._resume_event.set()  # Unpaused initially
        self._send_lock = asyncio.Lock()
        self._task: Optional[asyncio.Task[None]] = None
        self._ffmpeg: Optional[AsyncFFmpegStream] = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="live-sinhala-pipeline")

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._resume_event.clear()
        else:
            self._resume_event.set()

    async def stop(self) -> None:
        self._stop_event.set()
        self._resume_event.set()
        if self._ffmpeg is not None:
            await self._ffmpeg.close()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    async def _ws_send_json(self, payload: dict[str, Any]) -> None:
        if self._stop_event.is_set():
            return
        async with self._send_lock:
            with contextlib.suppress(Exception):
                await self.websocket.send_text(json.dumps(payload, ensure_ascii=False))

    async def _ws_send_bytes(self, data: bytes) -> None:
        if self._stop_event.is_set() or not data:
            return
        async with self._send_lock:
            with contextlib.suppress(Exception):
                await self.websocket.send_bytes(data)

    async def _run(self) -> None:
        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if not api_key:
            await self._ws_send_json(
                {
                    "type": "error",
                    "code": "MISSING_API_KEY",
                    "message": (
                        "GEMINI_API_KEY environment variable is not set on the server. "
                        "Export GEMINI_API_KEY and try again."
                    ),
                }
            )
            return

        ffmpeg_bin = os.getenv("FFMPEG_PATH") or shutil.which("ffmpeg")
        if not ffmpeg_bin:
            await self._ws_send_json(
                {
                    "type": "error",
                    "code": "MISSING_FFMPEG",
                    "message": (
                        "FFmpeg executable was not found in PATH. "
                        "Install FFmpeg (or set FFMPEG_PATH) to stream YouTube audio."
                    ),
                }
            )
            return

        model_name = os.getenv("GEMINI_LIVE_MODEL", "gemini-4-live-translate").strip()

        # 1. Extract YouTube stream URL, User-Agent, and Cookie header via yt-dlp
        await self._ws_send_json(
            {
                "type": "status",
                "stage": "extracting",
                "message": "Extracting YouTube audio stream & bypass headers...",
            }
        )

        try:
            stream = await asyncio.to_thread(_extract_stream_sync, self.url)
        except Exception as exc:
            logger.exception("yt-dlp extraction failed for %s", self.url)
            await self._ws_send_json(
                {
                    "type": "error",
                    "code": "YTDLP_ERROR",
                    "message": f"YouTube audio extraction failed: {exc}",
                }
            )
            return

        if self._stop_event.is_set():
            return

        await self._ws_send_json(
            {
                "type": "video_info",
                "video_id": stream.video_id,
                "title": stream.title,
                "channel": stream.channel,
                "duration": stream.duration,
                "cookies_active": bool(stream.cookies_file_used or stream.cookies_header),
                "cookies_file": Path(stream.cookies_file_used).name if stream.cookies_file_used else None,
                "voice": self.voice,
                "model": model_name,
            }
        )

        # 2. Launch FFmpeg audio decoder (16kHz mono s16le PCM)
        ffmpeg_cmd = build_ffmpeg_command(
            stream,
            seek_seconds=self.seek_seconds,
            ffmpeg_binary=ffmpeg_bin,
        )
        self._ffmpeg = AsyncFFmpegStream(ffmpeg_cmd)
        try:
            await self._ffmpeg.start()
        except Exception as exc:
            logger.exception("Failed to launch FFmpeg")
            await self._ws_send_json(
                {
                    "type": "error",
                    "code": "FFMPEG_START_ERROR",
                    "message": f"Failed to start FFmpeg audio pipeline: {exc}",
                }
            )
            return

        # 3. Connect to Gemini Live API (with automatic config fallback if custom model differs)
        await self._ws_send_json(
            {
                "type": "status",
                "stage": "connecting",
                "message": f"Connecting to Gemini Live ({model_name} • {self.voice})...",
            }
        )

        api_version = os.getenv("GEMINI_API_VERSION", "v1beta")
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version=api_version),
        )

        try:
            await self._connect_and_stream(client, model_name)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Gemini Live session error")
            if not self._stop_event.is_set():
                await self._ws_send_json(
                    {
                        "type": "error",
                        "code": "GEMINI_LIVE_ERROR",
                        "message": f"Gemini Live translation error: {exc}",
                    }
                )
        finally:
            if self._ffmpeg is not None:
                await self._ffmpeg.close()

    async def _connect_and_stream(self, client: genai.Client, model_name: str) -> None:
        """Connect to Gemini Live with full config, falling back cleanly if a custom model rejects extended flags."""
        primary_config = build_live_connect_config(
            model_name, self.voice, extended_features=True
        )
        try:
            async with client.aio.live.connect(
                model=model_name, config=primary_config
            ) as session:
                await self._bridge_audio(session)
                return
        except asyncio.CancelledError:
            raise
        except Exception as first_err:
            err_text = str(first_err).lower()
            recoverable_keywords = (
                "1007",
                "invalid",
                "unsupported",
                "unknown name",
                "realtimeinputconfig",
                "contextwindowcompression",
                "translationconfig",
            )
            if self._stop_event.is_set() or not any(k in err_text for k in recoverable_keywords):
                raise

            logger.warning(
                "Retrying Gemini Live connection with core config after setup error: %s",
                first_err,
            )
            fallback_config = build_live_connect_config(
                model_name, self.voice, extended_features=False
            )
            async with client.aio.live.connect(
                model=model_name, config=fallback_config
            ) as session:
                await self._bridge_audio(session)

    async def _bridge_audio(self, session: Any) -> None:
        """Concurrently stream 16kHz PCM from FFmpeg to Gemini and forward 24kHz PCM + Sinhala text to client."""
        await self._ws_send_json(
            {
                "type": "status",
                "stage": "buffering",
                "message": "Listening & preparing first Sinhala audio phrase...",
            }
        )

        ffmpeg_done = asyncio.Event()

        async def pump_ffmpeg_to_gemini() -> None:
            assert self._ffmpeg is not None
            bytes_sent = 0
            active_clock_start = time.monotonic()
            paused_accumulated = 0.0
            last_telemetry_sent = 0.0

            try:
                while not self._stop_event.is_set():
                    if not self._resume_event.is_set():
                        pause_started = time.monotonic()
                        await self._resume_event.wait()
                        paused_accumulated += time.monotonic() - pause_started
                        if self._stop_event.is_set():
                            break

                    chunk = await self._ffmpeg.read(PCM_CHUNK_BYTES)
                    if not chunk:
                        if bytes_sent == 0:
                            stderr_msg = await self._ffmpeg.read_stderr()
                            raise RuntimeError(
                                f"FFmpeg exited without producing audio. {stderr_msg}".strip()
                            )
                        with contextlib.suppress(Exception):
                            await session.send_realtime_input(audio_stream_end=True)
                        break

                    await session.send_realtime_input(
                        audio=types.Blob(
                            data=chunk,
                            mime_type=f"audio/pcm;rate={INPUT_SAMPLE_RATE}",
                        )
                    )
                    bytes_sent += len(chunk)

                    # Send periodic source timestamp telemetry (~every 0.5s) for accurate video sync
                    source_seconds = self.seek_seconds + (bytes_sent / INPUT_BYTES_PER_SECOND)
                    now = time.monotonic()
                    if now - last_telemetry_sent >= 0.5:
                        last_telemetry_sent = now
                        await self._ws_send_json(
                            {
                                "type": "sync_telemetry",
                                "source_time": round(source_seconds, 2),
                            }
                        )

                    # Real-time pacing after initial pre-roll burst so Gemini's input buffer never overflows
                    audio_duration_sent = bytes_sent / INPUT_BYTES_PER_SECOND
                    target_elapsed = audio_duration_sent - INITIAL_PREROLL_SECONDS
                    actual_elapsed = (time.monotonic() - active_clock_start) - paused_accumulated
                    if target_elapsed > actual_elapsed:
                        await asyncio.sleep(min(target_elapsed - actual_elapsed, 0.25))
                    else:
                        # Small yield during initial pre-roll burst
                        await asyncio.sleep(0.012)
            finally:
                ffmpeg_done.set()

        async def pump_gemini_to_browser() -> None:
            first_audio_emitted = False
            saw_output_transcription = False

            it = session.receive().__aiter__()
            while not self._stop_event.is_set():
                try:
                    if ffmpeg_done.is_set():
                        response = await asyncio.wait_for(it.__anext__(), timeout=8.0)
                    else:
                        response = await it.__anext__()
                except StopAsyncIteration:
                    if ffmpeg_done.is_set():
                        # Current turn completed after source EOF; check briefly for any final trailing turn
                        it = session.receive().__aiter__()
                        try:
                            response = await asyncio.wait_for(it.__anext__(), timeout=3.5)
                        except (StopAsyncIteration, asyncio.TimeoutError):
                            break
                    else:
                        it = session.receive().__aiter__()
                        continue
                except asyncio.TimeoutError:
                    break

                if self._stop_event.is_set():
                    return

                sc = response.server_content
                if sc is None:
                    continue

                # 1. Forward 24kHz PCM translated Sinhala audio bytes
                if sc.model_turn and sc.model_turn.parts:
                    for part in sc.model_turn.parts:
                        inline = getattr(part, "inline_data", None)
                        if inline and inline.data:
                            raw_audio = inline.data
                            if isinstance(raw_audio, str):
                                raw_audio = base64.b64decode(raw_audio)
                            if raw_audio:
                                if not first_audio_emitted:
                                    first_audio_emitted = True
                                    await self._ws_send_json(
                                        {
                                            "type": "status",
                                            "stage": "translating",
                                            "message": "Live Sinhala interpretation active",
                                        }
                                    )
                                await self._ws_send_bytes(raw_audio)
                        elif (
                            not saw_output_transcription
                            and isinstance(getattr(part, "text", None), str)
                            and not getattr(part, "thought", False)
                            and SINHALA_UNICODE_RE.search(part.text)
                        ):
                            await self._ws_send_json(
                                {
                                    "type": "transcript",
                                    "text": part.text,
                                    "finished": False,
                                }
                            )

                # 2. Forward live Sinhala output transcription text
                out_tr = getattr(sc, "output_transcription", None)
                if out_tr and getattr(out_tr, "text", None):
                    saw_output_transcription = True
                    await self._ws_send_json(
                        {
                            "type": "transcript",
                            "text": out_tr.text,
                            "finished": bool(getattr(out_tr, "finished", False)),
                        }
                    )

                # 3. Signal turn completion so transcript UI seals completed sentences cleanly
                if getattr(sc, "turn_complete", False):
                    await self._ws_send_json({"type": "turn_complete"})

            if not self._stop_event.is_set():
                await self._ws_send_json(
                    {
                        "type": "status",
                        "stage": "ended",
                        "message": "Video translation stream completed.",
                    }
                )

        sender_task = asyncio.create_task(pump_ffmpeg_to_gemini(), name="ffmpeg-to-gemini")
        receiver_task = asyncio.create_task(pump_gemini_to_browser(), name="gemini-to-browser")

        try:
            done, pending = await asyncio.wait(
                {sender_task, receiver_task},
                return_when=asyncio.FIRST_EXCEPTION,
            )
            for task in done:
                exc = task.exception()
                if exc is not None:
                    raise exc
        finally:
            for task in (sender_task, receiver_task):
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task


# ---------------------------------------------------------------------------
# FastAPI Application & Routes
# ---------------------------------------------------------------------------
app = FastAPI(
    title="YT Sinhala Pro",
    description="Real-time YouTube to Sri Lankan Sinhala AI Simultaneous Interpreter PWA",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health_check() -> JSONResponse:
    """Return runtime readiness info (API key status, FFmpeg availability, cookies detection, model)."""
    cookies_file = detect_cookies_file()
    ffmpeg_bin = os.getenv("FFMPEG_PATH") or shutil.which("ffmpeg")
    api_key_present = bool((os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip())
    model_name = os.getenv("GEMINI_LIVE_MODEL", "gemini-4-live-translate")

    return JSONResponse(
        {
            "status": "ok",
            "app": "YT Sinhala Pro",
            "model": model_name,
            "api_key_configured": api_key_present,
            "ffmpeg_available": bool(ffmpeg_bin),
            "cookies_detected": bool(cookies_file),
            "cookies_source": Path(cookies_file).name if cookies_file else None,
            "supported_voices": list(SUPPORTED_VOICES),
            "default_voice": DEFAULT_VOICE,
        }
    )


@app.websocket("/ws/translate")
async def websocket_translate(websocket: WebSocket) -> None:
    """
    Bidirectional WebSocket endpoint (/ws/translate):
    - Receives JSON commands: `start` (url, voice, seek_seconds), `flow_control` (paused), `stop`, `ping`
    - Streams 24kHz 16-bit mono PCM audio chunks (binary frames) + Sinhala transcript & sync events (JSON frames)
    """
    await websocket.accept()
    pipeline: Optional[LiveTranslationPipeline] = None

    try:
        while True:
            raw_msg = await websocket.receive_text()
            try:
                msg = json.loads(raw_msg)
            except json.JSONDecodeError:
                await websocket.send_text(
                    json.dumps({"type": "error", "code": "BAD_JSON", "message": "Invalid JSON message."})
                )
                continue

            msg_type = msg.get("type")

            if msg_type == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))

            elif msg_type == "start":
                url = str(msg.get("url") or "").strip()
                if not url:
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "error",
                                "code": "MISSING_URL",
                                "message": "Please provide a valid YouTube URL.",
                            }
                        )
                    )
                    continue

                voice = normalize_voice(msg.get("voice", DEFAULT_VOICE))
                seek_seconds = float(msg.get("seek_seconds") or 0.0)

                if pipeline is not None:
                    await pipeline.stop()

                pipeline = LiveTranslationPipeline(
                    websocket=websocket,
                    url=url,
                    voice=voice,
                    seek_seconds=seek_seconds,
                )
                pipeline.start()

            elif msg_type == "flow_control":
                if pipeline is not None:
                    paused = bool(msg.get("paused", False))
                    pipeline.set_paused(paused)

            elif msg_type == "stop":
                if pipeline is not None:
                    await pipeline.stop()
                    pipeline = None
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "status",
                            "stage": "stopped",
                            "message": "Translation stopped.",
                        }
                    )
                )

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    except Exception as exc:
        logger.exception("Unexpected WebSocket handler error: %s", exc)
    finally:
        if pipeline is not None:
            await pipeline.stop()


# ---------------------------------------------------------------------------
# PWA Root Assets & Static File Serving
# ---------------------------------------------------------------------------
@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        media_type="text/html",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/manifest.json")
async def serve_manifest() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "manifest.json",
        media_type="application/manifest+json",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/sw.js")
async def serve_service_worker() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "sw.js",
        media_type="application/javascript",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Service-Worker-Allowed": "/",
        },
    )


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
else:
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)

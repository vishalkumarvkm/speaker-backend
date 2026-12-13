"""
ESP32-S3 <-> Gemini Live real-time voicebot backend (FastAPI).

Endpoints
  GET  /                 dashboard
  GET  /camera           camera "eyes" page
  GET  /wifi             Wi-Fi setup page
  GET  /api/status       JSON status
  GET  /api/transcripts  recent conversation turns
  WS   /ws/audio         full-duplex ESP32 audio  (16 kHz mono PCM16 in/out)
  WS   /ws/camera        JPEG frames from laptop / phone camera
  POST /api/chat-audio   legacy HTTP one-shot endpoint
"""

import os
import sys
import hmac
import hashlib
import secrets
import math
import time
import json
import base64
import struct
import asyncio
import logging
import zipfile
import urllib.request
try:
    import vosk
    vosk.SetLogLevel(-1)
except ImportError:
    vosk = None
try:
    import audioop
except ImportError:
    audioop = None
from array import array
from collections import deque
from contextlib import asynccontextmanager
from urllib.parse import quote

import miniaudio
try:
    import numpy as np
except ImportError:
    np = None  # Pure-Python fallback when running outside Docker without numpy
from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from google import genai
from google.genai import types

from prompts import (
    ASSISTANT_SYSTEM_PROMPT,
    VOICE_ONLY_SYSTEM_PROMPT,
    SHARED_SPEECH_DNA,
    US_SPEECH_DNA,
    REGIONAL_LANG_RULES,
    ASSISTANT_TOOLS,
    OPENING_VISION_GREETING,
    OPENING_VOICE_GREETING,
)
from vision import vision_coordinator

# ==============================================================================
# Configuration
# ==============================================================================

load_dotenv(override=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("gemini-backend")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live")
VOICE_NAME = os.getenv("GEMINI_VOICE", "Aoede")  # Aoede, Charon, Fenrir, Kore, Puck
OUTPUT_VOLUME_SCALE = float(os.getenv("OUTPUT_VOLUME_SCALE", "0.3"))
SILENCE_RMS_THRESHOLD = float(os.getenv("SILENCE_RMS_THRESHOLD", "35.0"))
SPEECH_PEAK_THRESHOLD = int(os.getenv("SPEECH_PEAK_THRESHOLD", "90"))
MIN_SPEECH_MS = int(os.getenv("MIN_SPEECH_MS", "120"))
END_OF_SPEECH_MS = int(os.getenv("END_OF_SPEECH_MS", "180"))
LIVE_TIMEOUT_SECONDS = float(os.getenv("LIVE_TIMEOUT_SECONDS", "10.0"))
WAKE_WORD_ENABLED = os.getenv("WAKE_WORD_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
WAKE_WORD = os.getenv("WAKE_WORD", "pravakta").strip().lower() or "pravakta"
WAKE_WORD_ALIASES = tuple({
    WAKE_WORD,
    "pravakta", "pravaktha", "prabhakta", "provakta", "parvakta", "parbhakta", "paravakta",
    "pravakta ai", "hey pravakta", "ok pravakta",
})
IDLE_SLEEP_SECONDS = float(os.getenv("IDLE_SLEEP_SECONDS", "30.0"))
VOSK_MODEL_DIR = os.getenv("VOSK_MODEL_DIR", os.path.join(BASE_DIR, "models", "vosk-model-small-en-in-0.4")).strip()
VOSK_MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-in-0.4.zip"
ECHO_TAIL_SECONDS = float(os.getenv("ECHO_TAIL_SECONDS", "0.04"))
PLAYBACK_LEAD_SECONDS = float(os.getenv("PLAYBACK_LEAD_SECONDS", "0.02"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(2 * 1024 * 1024)))
MAX_FRAME_BYTES = int(os.getenv("MAX_FRAME_BYTES", str(3 * 1024 * 1024)))
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
] or ["*"]

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin").strip()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "pravakta123").strip()
AUTH_SECRET = os.getenv("AUTH_SECRET", "").strip() or secrets.token_hex(32)
AUTH_COOKIE_NAME = "pravakta_session"
AUTH_TTL_SECONDS = int(os.getenv("AUTH_TTL_SECONDS", str(86400 * 7)))

PCM_BYTES_PER_MS = 32  # 16 kHz * 2 bytes / 1000
OUT_CHUNK_BYTES = 1024  # 32 ms of 16 kHz PCM16
NON_SPEECH_MARKERS = ("<no", "speech>", "{pause}")

active_speakers: set[str] = set()
active_speaker_sockets: dict[str, WebSocket] = {}
device_registry: dict[str, dict] = {}
device_personas: dict[str, dict] = {}
device_labels: dict[str, str] = {}
disabled_devices: set[str] = set()
device_resumption_handles: dict[str, str] = {}
device_history: dict[str, list[dict]] = {}
_device_open_turns: dict[str, dict[str, str]] = {}
_background_tasks: set[asyncio.Task] = set()
_client: genai.Client | None = None
_persona_restart_events: set[asyncio.Event] = set()
_device_restart_events: dict[str, asyncio.Event] = {}
_redis_client = None
_redis_warned = False

YSPEAK_CLOSE_REPLACED = 4009
REDIS_URL = os.getenv("REDIS_URL", "").strip()
REDIS_KEY_PREFIX = os.getenv("REDIS_KEY_PREFIX", "pravakta").strip() or "pravakta"

VALID_GEMINI_VOICES = {"Aoede", "Charon", "Fenrir", "Kore", "Puck", "Leda", "Orus", "Zephyr"}

active_persona: dict = {
    "id": "Pravakta",
    "name": "Pravakta Voice AI",
    "role": "Company AI Agent",
    "agentRole": "Voice-Only Company AI Agent",
    "voice": VOICE_NAME,
    "greeting": OPENING_VOICE_GREETING,
    "system_instruction": VOICE_ONLY_SYSTEM_PROMPT,
}


def _sign_session_token(username: str) -> str:
    exp = int(time.time()) + AUTH_TTL_SECONDS
    payload = f"{username}:{exp}"
    sig = hmac.new(AUTH_SECRET.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}:{sig}"


def _verify_session_token(token: str | None) -> str | None:
    if not token or token.count(":") != 2:
        return None
    username, exp_str, sig = token.split(":", 2)
    try:
        if int(exp_str) < int(time.time()):
            return None
    except ValueError:
        return None
    expected = hmac.new(
        AUTH_SECRET.encode("utf-8"),
        f"{username}:{exp_str}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    if hmac.compare_digest(sig, expected):
        return username
    return None


def _extract_token_from_headers_or_cookies(cookies: dict, auth_header: str | None, query_token: str | None = None) -> str | None:
    if auth_header and auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    if query_token:
        return query_token.strip()
    return cookies.get(AUTH_COOKIE_NAME)


def require_auth(request: Request) -> str:
    tok = _extract_token_from_headers_or_cookies(
        request.cookies,
        request.headers.get("authorization"),
        request.query_params.get("token"),
    )
    user = _verify_session_token(tok)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    return user


def _is_gemini_billing_error(err: Exception) -> bool:
    msg = str(err).lower()
    return any(k in msg for k in ("prepayment", "credits are depleted", "spending cap", "quota"))


async def _get_redis():
    global _redis_client, _redis_warned
    if not REDIS_URL:
        return None
    if _redis_client is not None:
        return _redis_client
    try:
        import redis.asyncio as aioredis  # type: ignore
        _redis_client = aioredis.from_url(REDIS_URL, decode_responses=True)
        await _redis_client.ping()
        logger.info("🗄️ [Redis] Connected for persona & config persistence")
        return _redis_client
    except Exception as e:
        if not _redis_warned:
            _redis_warned = True
            logger.warning(f"⚠️ [Redis] Unavailable ({e}); using in-memory state")
        _redis_client = None
        return None


async def _redis_set_json(suffix: str, value: dict, ttl_seconds: int = 86400 * 7):
    client = await _get_redis()
    if not client:
        return
    try:
        await client.set(f"{REDIS_KEY_PREFIX}:{suffix}", json.dumps(value, ensure_ascii=False), ex=ttl_seconds)
    except Exception:
        pass


async def _redis_get_json(suffix: str) -> dict | None:
    client = await _get_redis()
    if not client:
        return None
    try:
        raw = await client.get(f"{REDIS_KEY_PREFIX}:{suffix}")
        return json.loads(raw) if raw else None
    except Exception:
        return None


def _resolve_gemini_voice(voice: str | None) -> str:
    if voice and voice in VALID_GEMINI_VOICES:
        return voice
    return VOICE_NAME


def _build_persona_instruction(payload: dict) -> str:
    pid = str(payload.get("id") or "").strip()
    if pid == "pravakta-vision-ai":
        return ASSISTANT_SYSTEM_PROMPT
    if pid in ("Pravakta", ""):
        return VOICE_ONLY_SYSTEM_PROMPT
    name = str(payload.get("name") or "Pravakta Agent").strip()
    agent_role = str(payload.get("agentRole") or payload.get("role") or "AI Assistant").strip()
    lang = str(payload.get("language") or "Hindi / English").strip()
    desc = str(payload.get("description") or "").strip()
    custom_sys = str(payload.get("systemInstruction") or "").strip()
    body = custom_sys or f"You are {name}, {agent_role}. {desc}".strip()

    pid_l = pid.lower()
    lang_l = lang.lower()
    is_us = ("-us" in pid_l) or ("us english" in lang_l) or any(
        k in pid_l for k in ("elevenlabs-lauren", "elevenlabs-sarah", "elevenlabs-eryn", "elevenlabs-emily")
    )
    speech_dna = US_SPEECH_DNA if is_us else SHARED_SPEECH_DNA
    regional_blocks = [
        rule for key, rule in REGIONAL_LANG_RULES.items() if key in pid_l or key in lang_l
    ]
    regional_text = ("\n\n" + "\n\n".join(regional_blocks)) if regional_blocks else ""

    return (
        f"{speech_dna}{regional_text}\n\n"
        f"ACTIVE PERSONA: {name} ({agent_role}).\n"
        f"ASSIGNED LANGUAGE(S): {lang}.\n\n"
        "STRICT LANGUAGE RULE:\n"
        f"- You MUST ONLY speak in your assigned language(s): {lang}.\n"
        f"- Even if the user speaks in a different language, STILL reply ONLY in {lang}. Never switch to any unassigned language.\n\n"
        f"{body}\n\n"
        "VOICE-ONLY SMART SPEAKER GUIDELINES:\n"
        "- You are a voice-only agent speaking through the Pravakta Smart Speaker. You do NOT have a camera and cannot see anything.\n"
        "- Use capture_lead_and_send_email when the user wants to share contact details."
    )


def api_key_configured() -> bool:
    key = os.getenv("GEMINI_API_KEY")
    return bool(key) and key != "YOUR_GEMINI_API_KEY_HERE"


def get_client() -> genai.Client:
    """One shared client instead of a new one per connection."""
    global _client
    if _client is None:
        _client = genai.Client(
            api_key=os.getenv("GEMINI_API_KEY"),
            http_options={"api_version": "v1alpha"},
        )
    return _client


def get_device_persona(device_id: str | None = None) -> dict:
    if device_id and device_id in device_personas:
        return device_personas[device_id]
    return active_persona


def _record_device_turn(device_id: str | None, role: str, chunk: str, close: bool = False):
    if not device_id:
        return
    open_map = _device_open_turns.setdefault(device_id, {})
    if chunk:
        open_map[role] = open_map.get(role, "") + chunk
        hist = device_history.setdefault(device_id, [])
        if hist and hist[-1].get("role") == role and hist[-1].get("_open"):
            hist[-1]["text"] = open_map[role].strip()
        else:
            # Close any other open role first
            for h in hist[-2:]:
                h.pop("_open", None)
            hist.append({"role": role, "text": open_map[role].strip(), "_open": True})
            if len(hist) > 20:
                del hist[:-20]
    if close:
        open_map.pop(role, None)
        hist = device_history.get(device_id)
        if hist:
            for h in hist:
                h.pop("_open", None)
        spawn(_redis_set_json("device_history", device_history, ttl_seconds=86400))


def _format_device_history(device_id: str | None) -> str:
    if not device_id:
        return ""
    hist = device_history.get(device_id) or []
    lines = []
    for item in hist[-12:]:
        txt = (item.get("text") or "").strip()
        if not txt:
            continue
        who = "User" if item.get("role") == "user" else "You"
        lines.append(f"- {who}: {txt}")
    if not lines:
        return ""
    joined = "\n".join(lines)
    if len(joined) > 3000:
        joined = joined[-3000:]
    return (
        "\n\n[PREVIOUS CONVERSATION IN THIS SESSION — REMEMBER AND USE THIS CONTEXT]\n"
        f"{joined}"
    )


def build_live_config(device_id: str | None = None, use_resumption: bool = True) -> types.LiveConnectConfig:
    persona = get_device_persona(device_id)
    voice_name = _resolve_gemini_voice(persona.get("voice"))
    sys_prompt = persona.get("system_instruction") or ASSISTANT_SYSTEM_PROMPT
    resume_handle = device_resumption_handles.get(device_id) if (device_id and use_resumption) else None
    if not resume_handle:
        sys_prompt += _format_device_history(device_id)
    kwargs: dict = dict(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
            )
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        context_window_compression=types.ContextWindowCompressionConfig(
            trigger_tokens=16000,
            sliding_window=types.SlidingWindow(target_tokens=8000),
        ),
        tools=[ASSISTANT_TOOLS],
        system_instruction=types.Content(parts=[types.Part(text=sys_prompt)]),
    )
    if use_resumption:
        kwargs["session_resumption"] = types.SessionResumptionConfig(handle=resume_handle)
    return types.LiveConnectConfig(**kwargs)


def spawn(coro) -> asyncio.Task:
    """create_task that keeps a strong reference and logs failures."""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)

    def _done(t: asyncio.Task):
        _background_tasks.discard(t)
        if not t.cancelled() and t.exception():
            logger.error(f"Background task failed: {t.exception()}")

    task.add_done_callback(_done)
    return task


# ==============================================================================
# Transcript log (merges streamed chunks into one bubble per turn)
# ==============================================================================

class TranscriptLog:
    def __init__(self, maxlen: int = 40):
        self._items: deque[dict] = deque(maxlen=maxlen)
        self._open: dict[str, dict] = {}

    def append(self, role: str, text: str) -> str:
        # A new speaker closes the other speaker's open turn.
        for other in [r for r in self._open if r != role]:
            del self._open[other]
        item = self._open.get(role)
        if item is None:
            item = {"role": role, "text": "", "time": time.strftime("%H:%M:%S")}
            self._items.append(item)
            self._open[role] = item
        item["text"] += text
        return item["text"]

    def close(self, role: str):
        self._open.pop(role, None)
        spawn(_redis_set_json("transcripts", {"items": self.snapshot()}, ttl_seconds=86400))

    def clear(self):
        self._items.clear()
        self._open.clear()
        spawn(_redis_set_json("transcripts", {"items": []}, ttl_seconds=86400))

    def restore(self, items: list[dict]):
        self._items.clear()
        self._open.clear()
        for item in items[-40:]:
            if isinstance(item, dict) and "role" in item and "text" in item:
                self._items.append(dict(item))

    def snapshot(self) -> list[dict]:
        return [dict(i) for i in self._items]


transcripts = TranscriptLog()

AGENTS_JSON_PATH = os.path.join(STATIC_DIR, "agents.json")


def _load_agent_catalog() -> tuple[list[dict], dict[str, dict]]:
    if not os.path.isfile(AGENTS_JSON_PATH):
        return [], {}
    try:
        with open(AGENTS_JSON_PATH, "r", encoding="utf-8") as f:
            items = json.load(f)
        if isinstance(items, list):
            by_id = {str(a["id"]): a for a in items if isinstance(a, dict) and a.get("id")}
            logger.info(f"📚 [Catalog] Loaded {len(by_id)} personas from {AGENTS_JSON_PATH}")
            return items, by_id
    except Exception as e:
        logger.error(f"Failed to load agent catalog: {e}")
    return [], {}


AGENT_CATALOG_LIST, AGENT_CATALOG = _load_agent_catalog()

# ==============================================================================
# Audio helpers (pure Python, 16-bit little-endian PCM)
# ==============================================================================

def _to_samples(pcm: bytes) -> array:
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) & ~1])
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def _to_bytes(samples: array) -> bytes:
    if sys.byteorder == "big":
        samples = array("h", samples)
        samples.byteswap()
    return samples.tobytes()


def _clamp(v: int) -> int:
    return -32768 if v < -32768 else 32767 if v > 32767 else v


_PCM_LE_DTYPE = np.dtype("<i2") if np is not None else None
_vosk_model = None
_vosk_load_attempted = False


def _get_vosk_model():
    """Load (or download once) the lightweight Vosk model for wake-word detection."""
    global _vosk_model, _vosk_load_attempted
    if _vosk_model is not None or _vosk_load_attempted or vosk is None:
        return _vosk_model
    _vosk_load_attempted = True
    try:
        if not os.path.isdir(VOSK_MODEL_DIR):
            models_parent = os.path.dirname(VOSK_MODEL_DIR)
            os.makedirs(models_parent, exist_ok=True)
            zip_path = os.path.join(models_parent, "vosk-model.zip")
            logger.info(f"⬇️ [WakeWord] Downloading Vosk model to {VOSK_MODEL_DIR}...")
            urllib.request.urlretrieve(VOSK_MODEL_URL, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(models_parent)
            if os.path.exists(zip_path):
                os.remove(zip_path)
        if os.path.isdir(VOSK_MODEL_DIR):
            _vosk_model = vosk.Model(VOSK_MODEL_DIR)
            logger.info(f"🎙️ [WakeWord] Vosk model ready ({VOSK_MODEL_DIR})")
    except Exception as ex:
        logger.warning(f"⚠️ [WakeWord] Vosk unavailable ({ex}); falling back to voice/button wake")
        _vosk_model = None
    return _vosk_model


def _matches_wake_word(text: str) -> bool:
    norm = " ".join((text or "").lower().strip().split())
    if not norm:
        return False
    return any(alias in norm for alias in WAKE_WORD_ALIASES)


def highpass_pcm16(pcm: bytes, prev_in: float = 0.0, prev_out: float = 0.0) -> tuple[bytes, float, float]:
    """1st-order ~100 Hz high-pass filter at 16 kHz to remove AC/fan hum and thumps."""
    usable = len(pcm) & ~1
    if usable < 2:
        return pcm, prev_in, prev_out
    alpha = 0.96
    samples = _to_samples(pcm)
    out = array("h")
    x_prev, y_prev = prev_in, prev_out
    for x in samples:
        y = alpha * (y_prev + x - x_prev)
        x_prev = float(x)
        y_prev = y
        out.append(_clamp(int(y)))
    return _to_bytes(out), x_prev, y_prev


def calculate_rms(pcm: bytes) -> tuple[float, int]:
    """RMS level and peak amplitude of 16-bit PCM."""
    usable = len(pcm) & ~1
    if usable < 2:
        return 0.0, 0
    if np is not None:
        arr = np.frombuffer(pcm, dtype=_PCM_LE_DTYPE, count=usable // 2).astype(np.float32)
        rms = float(np.sqrt(np.mean(arr * arr)))
        peak = int(np.max(np.abs(arr)))
        return rms, peak
    samples = _to_samples(pcm)
    rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    peak = max(abs(s) for s in samples)
    return rms, peak


def scale_volume(pcm: bytes, scale: float = 0.4) -> bytes:
    """Scale output volume to avoid distortion on the small speaker."""
    usable = len(pcm) & ~1
    if scale >= 1.0 or scale <= 0 or usable < 2:
        return pcm
    if np is not None:
        arr = np.frombuffer(pcm, dtype=_PCM_LE_DTYPE, count=usable // 2).astype(np.float32)
        return np.clip(arr * scale, -32768.0, 32767.0).astype(_PCM_LE_DTYPE).tobytes()
    samples = _to_samples(pcm)
    return _to_bytes(array("h", (_clamp(int(s * scale)) for s in samples)))


def clean_and_normalize_audio(pcm: bytes) -> bytes:
    """Remove DC bias and lift very quiet signals without clipping."""
    usable = len(pcm) & ~1
    if usable < 2:
        return pcm
    if np is not None:
        arr = np.frombuffer(pcm, dtype=_PCM_LE_DTYPE, count=usable // 2).astype(np.float32)
        arr = arr - float(np.mean(arr))
        peak = float(np.max(np.abs(arr)))
        if peak < 10.0:
            return pcm
        if peak < 12000.0:
            gain = min(6.0, 14000.0 / peak)
            arr = arr * gain
        return np.clip(arr, -32768.0, 32767.0).astype(_PCM_LE_DTYPE).tobytes()
    samples = _to_samples(pcm)
    if not samples:
        return pcm
    mean = int(sum(samples) / len(samples))
    samples = array("h", (_clamp(s - mean) for s in samples))
    peak = max(abs(s) for s in samples)
    if peak < 10:
        return pcm
    if peak < 12000:
        gain = min(6.0, 14000.0 / peak)
        samples = array("h", (_clamp(int(s * gain)) for s in samples))
    return _to_bytes(samples)


def resample_24k_to_16k(pcm_24k: bytes) -> bytes:
    pcm_24k = pcm_24k[: len(pcm_24k) & ~1]  # never feed an odd byte count
    if not pcm_24k:
        return b""
    out = miniaudio.convert_frames(
        miniaudio.SampleFormat.SIGNED16, 1, 24000, pcm_24k,
        miniaudio.SampleFormat.SIGNED16, 1, 16000,
    )
    return bytes(out)


def extract_pcm_from_wav(body: bytes) -> bytes:
    """Walk the RIFF chunks to find 'data'; return body unchanged if it isn't WAV."""
    if body[:4] != b"RIFF" or body[8:12] != b"WAVE":
        return body
    pos = 12
    while pos + 8 <= len(body):
        chunk_id = body[pos:pos + 4]
        size = struct.unpack_from("<I", body, pos + 4)[0]
        if chunk_id == b"data":
            start = pos + 8
            # Streaming WAVs may carry size 0 / 0xFFFFFFFF: take the rest.
            if size == 0 or start + size > len(body):
                return body[start:]
            return body[start:start + size]
        pos += 8 + size + (size & 1)
    return body[44:]


# ==============================================================================
# App
# ==============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    saved_persona = await _redis_get_json("active_persona")
    if isinstance(saved_persona, dict) and saved_persona.get("id"):
        active_persona.update(saved_persona)
        logger.info(f"🗄️ [Redis] Restored active persona: '{active_persona.get('name')}'")
    saved_cfg = await _redis_get_json("config")
    if isinstance(saved_cfg, dict) and "volume_scale" in saved_cfg:
        global OUTPUT_VOLUME_SCALE
        OUTPUT_VOLUME_SCALE = float(saved_cfg["volume_scale"])
    saved_fleet = await _redis_get_json("device_personas")
    if isinstance(saved_fleet, dict):
        device_personas.update(saved_fleet)
    saved_labels = await _redis_get_json("device_labels")
    if isinstance(saved_labels, dict):
        device_labels.update(saved_labels)
    saved_disabled = await _redis_get_json("disabled_devices")
    if isinstance(saved_disabled, dict) and isinstance(saved_disabled.get("ids"), list):
        disabled_devices.update(str(x) for x in saved_disabled["ids"])
    saved_tr = await _redis_get_json("transcripts")
    if isinstance(saved_tr, dict) and isinstance(saved_tr.get("items"), list):
        transcripts.restore(saved_tr["items"])
    saved_hist = await _redis_get_json("device_history")
    if isinstance(saved_hist, dict):
        device_history.update(saved_hist)
    if not api_key_configured():
        logger.warning("⚠️  GEMINI_API_KEY is not set in backend/.env!")
    else:
        logger.info(
            f"✨ Gemini Live Voicebot Ready | Model: '{LIVE_MODEL}' | Voice: '{VOICE_NAME}' "
            f"| Modes: WebSocket (/ws/audio) & HTTP (/api/chat-audio) & Dashboard (/)"
        )
    yield
    await vision_coordinator.close()


app = FastAPI(title="ESP32-S3 Gemini Live Real-Time Voicebot", lifespan=lifespan)

# Wildcard origins cannot be combined with credentials, so credentials are off.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def read_root():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return {
        "service": "Pravakta Hardware Backend",
        "status": "online",
        "health": "/healthz",
        "api_status": "/api/status",
    }


@app.get("/healthz")
def healthz():
    return {"ok": True, "api_key_configured": api_key_configured()}


@app.get("/api/status")
def get_status():
    return {
        "status": "online",
        "service": "ESP32 Gemini Live Real-Time Voicebot",
        "model": LIVE_MODEL,
        "voice": _resolve_gemini_voice(active_persona.get("voice")),
        "volume_scale": OUTPUT_VOLUME_SCALE,
        "connected_speakers": len(active_speakers),
        "connected_devices": len(active_speaker_sockets),
        "connected_cameras": len(vision_coordinator.active_cameras),
        "vision_enabled": vision_coordinator.vision_enabled,
        "agent_mode": "vision" if vision_coordinator.vision_enabled else "voice",
        "frames_received": vision_coordinator.frame_count,
        "active_agent": {
            "id": active_persona["id"],
            "name": active_persona["name"],
            "role": active_persona["role"],
            "agentRole": active_persona["agentRole"],
            "voice": _resolve_gemini_voice(active_persona.get("voice")),
        },
        "websocket_endpoint": "/ws/audio",
        "camera_endpoint": "/ws/camera",
        "http_endpoint": "/api/chat-audio",
    }


class AgentSwitchRequest(BaseModel):
    id: str
    name: str = ""
    role: str = ""
    agentRole: str = ""
    voice: str = ""
    language: str = ""
    description: str = ""
    greeting: str = ""
    announce: str = ""
    systemInstruction: str = ""


class ConfigUpdateRequest(BaseModel):
    volume: int | None = None


class LoginRequest(BaseModel):
    username: str
    password: str


@app.post("/api/login")
def login(req: LoginRequest, response: Response):
    u_ok = hmac.compare_digest(req.username.strip(), ADMIN_USERNAME)
    p_ok = hmac.compare_digest(req.password, ADMIN_PASSWORD)
    if not (u_ok and p_ok):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = _sign_session_token(ADMIN_USERNAME)
    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=AUTH_TTL_SECONDS,
        path="/",
    )
    logger.info(f"🔐 [Auth] User '{ADMIN_USERNAME}' signed in")
    return {"status": "ok", "username": ADMIN_USERNAME, "token": token}


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie(key=AUTH_COOKIE_NAME, path="/")
    return {"status": "ok"}


@app.get("/api/auth/me")
def auth_me(user: str = Depends(require_auth)):
    return {"authenticated": True, "username": user}


@app.get("/api/agents")
def list_agents(user: str = Depends(require_auth)):
    voice_agents = [a for a in AGENT_CATALOG_LIST if a.get("id") != "pravakta-vision-ai"]
    return {"agents": voice_agents, "count": len(voice_agents)}


@app.get("/agents.json")
def get_agents_json_protected(user: str = Depends(require_auth)):
    return AGENT_CATALOG_LIST


class FleetRenameRequest(BaseModel):
    device_id: str
    label: str


class FleetToggleRequest(BaseModel):
    device_id: str
    active: bool


@app.get("/api/devices")
def list_devices(user: str = Depends(require_auth)):
    enriched = []
    seen = set()
    for dev_id, info in device_registry.items():
        seen.add(dev_id)
        p = get_device_persona(dev_id)
        enriched.append({
            **info,
            "label": device_labels.get(dev_id, info.get("label", "")),
            "online": dev_id in active_speaker_sockets,
            "active": dev_id not in disabled_devices,
            "assigned_agent": {"id": p.get("id", ""), "name": p.get("name", "")},
        })
    for dev_id, lbl in device_labels.items():
        if dev_id not in seen:
            p = get_device_persona(dev_id)
            enriched.append({
                "device_id": dev_id,
                "label": lbl,
                "status": "offline",
                "online": False,
                "active": dev_id not in disabled_devices,
                "assigned_agent": {"id": p.get("id", ""), "name": p.get("name", "")},
            })
    return {
        "connected_count": len(active_speaker_sockets),
        "devices": enriched,
    }


@app.post("/api/fleet/toggle")
async def toggle_fleet_device(req: FleetToggleRequest, user: str = Depends(require_auth)):
    dev_id = req.device_id.strip().lower()
    if not dev_id:
        raise HTTPException(status_code=400, detail="device_id required")
    if req.active:
        disabled_devices.discard(dev_id)
    else:
        disabled_devices.add(dev_id)
        device_resumption_handles.pop(dev_id, None)
    await _redis_set_json("disabled_devices", {"ids": sorted(disabled_devices)})
    ev = _device_restart_events.get(dev_id)
    if ev:
        ev.set()
    logger.info(f"🔌 [Fleet] Device '{dev_id}' {'ACTIVATED' if req.active else 'DEACTIVATED'}")
    return {"status": "ok", "device_id": dev_id, "active": dev_id not in disabled_devices}


@app.post("/api/fleet/rename")
async def rename_fleet_device(req: FleetRenameRequest, user: str = Depends(require_auth)):
    dev_id = req.device_id.strip().lower()
    lbl = req.label.strip()[:40]
    if not dev_id:
        raise HTTPException(status_code=400, detail="device_id required")
    if lbl:
        device_labels[dev_id] = lbl
    else:
        device_labels.pop(dev_id, None)
    if dev_id in device_registry:
        device_registry[dev_id]["label"] = lbl
    await _redis_set_json("device_labels", device_labels)
    return {"status": "ok", "device_id": dev_id, "label": lbl}


@app.post("/api/device/heartbeat")
async def device_heartbeat(request: Request):
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    client_ip = request.client.host if request.client else "unknown"
    device_id = str(payload.get("device_id") or request.headers.get("x-device-id") or client_ip).strip().lower()
    entry = device_registry.get(device_id, {"device_id": device_id})
    entry.update({
        "device_id": device_id,
        "ip": payload.get("ip") or client_ip,
        "mac": payload.get("mac") or entry.get("mac", ""),
        "ssid": payload.get("ssid") or entry.get("ssid", ""),
        "rssi": payload.get("rssi") if payload.get("rssi") is not None else entry.get("rssi"),
        "status": "online" if device_id in active_speaker_sockets else "standby",
        "last_seen": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    device_registry[device_id] = entry
    return {"status": "ok", "device": entry, "active_agent_id": active_persona.get("id")}


@app.post("/api/agent")
async def switch_agent(req: AgentSwitchRequest, user: str = Depends(require_auth)):
    stored = AGENT_CATALOG.get(req.id, {})
    payload = {
        "id": req.id,
        "name": req.name or stored.get("name") or req.id,
        "role": req.role or stored.get("role") or "AI Agent",
        "agentRole": req.agentRole or stored.get("agentRole") or req.role or stored.get("role") or "AI Assistant",
        "voice": req.voice or stored.get("voice") or VOICE_NAME,
        "language": req.language or stored.get("language") or "Hindi / English",
        "description": req.description or stored.get("description") or "",
        "greeting": (req.greeting or stored.get("greeting") or "").strip(),
        "systemInstruction": req.systemInstruction or stored.get("systemInstruction") or "",
    }
    voice = _resolve_gemini_voice(payload["voice"])

    old_name = active_persona.get("name", "")
    # Delete old persona state & wipe old transcripts before loading the new persona
    active_persona.clear()
    active_persona.update({
        "id": payload["id"],
        "name": payload["name"],
        "role": payload["role"],
        "agentRole": payload["agentRole"],
        "voice": voice,
        "greeting": payload["greeting"],
        "announce": req.announce.strip(),
        "system_instruction": _build_persona_instruction(payload),
    })
    transcripts.clear()
    device_personas.clear()
    device_resumption_handles.clear()
    device_history.clear()
    _device_open_turns.clear()
    await _redis_set_json("device_personas", device_personas)
    await _redis_set_json("device_history", device_history)

    logger.info(
        f"🧹 [Persona] Deleted '{old_name}' & loaded '{active_persona['name']}' "
        f"(id={payload['id']}, voice={voice}) | active_speakers={len(active_speakers)}"
    )
    await _redis_set_json("active_persona", dict(active_persona))
    for ev in list(_persona_restart_events):
        ev.set()
    agent_summary = {
        "id": active_persona["id"],
        "name": active_persona["name"],
        "role": active_persona["role"],
        "agentRole": active_persona["agentRole"],
        "voice": voice,
    }
    await vision_coordinator.broadcast_to_cameras({
        "type": "agent_changed",
        "active_agent": agent_summary,
    })
    return {
        "status": "loaded",
        "previous_agent_deleted": old_name,
        "active_agent": agent_summary,
        "speaker_connected": len(active_speakers) > 0,
    }


class FleetAssignRequest(BaseModel):
    device_id: str
    agent_id: str


@app.post("/api/fleet/assign")
async def assign_fleet_device(req: FleetAssignRequest, user: str = Depends(require_auth)):
    dev_id = req.device_id.strip().lower()
    stored = AGENT_CATALOG.get(req.agent_id)
    if not stored:
        raise HTTPException(status_code=404, detail=f"Agent '{req.agent_id}' not found")
    payload = dict(stored)
    voice = _resolve_gemini_voice(payload.get("voice"))
    persona_obj = {
        "id": payload["id"],
        "name": payload["name"],
        "role": payload.get("role") or "AI Agent",
        "agentRole": payload.get("agentRole") or payload.get("role") or "AI Assistant",
        "voice": voice,
        "greeting": (payload.get("greeting") or "").strip(),
        "system_instruction": _build_persona_instruction(payload),
    }
    device_personas[dev_id] = persona_obj
    device_resumption_handles.pop(dev_id, None)
    device_history.pop(dev_id, None)
    _device_open_turns.pop(dev_id, None)
    await _redis_set_json("device_personas", device_personas)
    await _redis_set_json("device_history", device_history)
    ev = _device_restart_events.get(dev_id)
    if ev:
        ev.set()
    logger.info(f"📌 [Fleet] Assigned '{persona_obj['name']}' to device_id='{dev_id}'")
    return {
        "status": "assigned",
        "device_id": dev_id,
        "agent": {"id": persona_obj["id"], "name": persona_obj["name"], "voice": voice},
        "device_connected": dev_id in active_speaker_sockets,
    }


@app.post("/api/config")
async def update_config(req: ConfigUpdateRequest, user: str = Depends(require_auth)):
    global OUTPUT_VOLUME_SCALE
    if req.volume is not None:
        clamped = max(5, min(100, int(req.volume)))
        OUTPUT_VOLUME_SCALE = round(clamped / 100.0, 2)
        await _redis_set_json("config", {"volume_scale": OUTPUT_VOLUME_SCALE})
        logger.info(f"🔊 [Config] Speaker volume set to {clamped}% (scale={OUTPUT_VOLUME_SCALE})")
    return {"status": "ok", "volume_scale": OUTPUT_VOLUME_SCALE}


@app.get("/api/transcripts")
def get_transcripts(user: str = Depends(require_auth)):
    return transcripts.snapshot()


# ==============================================================================
# Tool-call handling
# ==============================================================================

LEADS_PATH = os.path.join(
    os.getenv("FACE_DATA_DIR", os.path.join(BASE_DIR, "face-service", "face_data")),
    "leads.jsonl",
)


def _save_lead(args: dict) -> dict:
    full_name = " ".join(str(args.get("full_name") or "").split())
    email = str(args.get("email") or "").strip()
    digits = "".join(ch for ch in str(args.get("phone") or "") if ch.isdigit())
    phone = digits[-10:] if len(digits) >= 10 else digits
    industry = " ".join(str(args.get("industry") or "").split())

    if not full_name:
        return {"status": "error", "message": "Full name is required."}
    if "@" not in email or "." not in email.split("@", 1)[-1]:
        return {"status": "error", "message": "Please provide and confirm a valid email address."}
    if len(phone) != 10:
        return {"status": "error", "message": "Phone number must be a valid 10-digit mobile number."}

    record = {
        "full_name": full_name,
        "email": email,
        "phone": phone,
        "industry": industry,
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    os.makedirs(os.path.dirname(LEADS_PATH), exist_ok=True)
    with open(LEADS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info(f"📋 [Lead] Captured: {full_name} <{email}> ({phone})")
    return {"status": "captured", "message": "Lead saved and Pravakta team notified."}


async def handle_tool_calls(session, tool_call):
    """Run every function call and answer them all in ONE tool response.

    Unknown tools still get an answer; otherwise Gemini waits forever for a response
    that never comes.
    """
    responses = []
    for fc in tool_call.function_calls:
        args = fc.args or {}
        try:
            if fc.name == "remember_person":
                name = (args.get("name") or "").strip()
                logger.info(f"🪪 [Face] Enrolling person: {name}")
                result = await vision_coordinator.enroll_last_frame(name)
            elif fc.name == "forget_person":
                name = (args.get("name") or "").strip()
                logger.info(f"🗑️ [Face] Forgetting person: {name}")
                result = await vision_coordinator.forget_person(name)
            elif fc.name == "capture_lead_and_send_email":
                result = _save_lead(args)
            else:
                logger.info(f"🔧 [Tool] {fc.name}({args})")
                result = {"result": "ok"}
        except Exception as err:
            logger.error(f"[Tool] '{fc.name}' failed: {err}")
            result = {"error": str(err)}
        responses.append(types.FunctionResponse(id=fc.id, name=fc.name, response=result))

    if responses:
        await session.send_tool_response(function_responses=responses)


# ==============================================================================
# FULL-DUPLEX WEBSOCKET: ESP32 <-> Gemini Live
# ==============================================================================

@app.websocket("/ws/audio")
async def websocket_audio_endpoint(websocket: WebSocket):
    """
    ESP32 streams 16 kHz mono PCM16 up; Gemini's 24 kHz reply is resampled to
    16 kHz and streamed back, paced in real time so the ESP32 ring buffer stays stable.
    """
    client_host = websocket.client.host if websocket.client else "unknown"
    device_id = (
        websocket.headers.get("x-device-id")
        or websocket.query_params.get("device_id")
        or client_host
    ).strip().lower()
    mac_addr = (websocket.query_params.get("mac") or "").strip().lower()
    use_adpcm = ((websocket.query_params.get("codec") or "pcm").strip().lower() == "adpcm") and (audioop is not None)
    adpcm_in_state = None
    adpcm_out_state = None

    if device_id in active_speaker_sockets:
        old_ws = active_speaker_sockets[device_id]
        logger.warning(f"⚠️ [Single Session] Device '{device_id}' reconnected; closing stale socket (code={YSPEAK_CLOSE_REPLACED})")
        try:
            await old_ws.close(code=YSPEAK_CLOSE_REPLACED, reason="Replaced by newer connection")
        except Exception:
            pass

    await websocket.accept()

    if not api_key_configured():
        logger.error("❌ [WebSocket] Rejecting connection: GEMINI_API_KEY not configured")
        await websocket.close(code=1011, reason="GEMINI_API_KEY not configured")
        return

    active_speakers.add(client_host)
    active_speaker_sockets[device_id] = websocket
    device_registry[device_id] = {
        "device_id": device_id,
        "label": device_labels.get(device_id, ""),
        "ip": client_host,
        "mac": mac_addr,
        "codec": "adpcm" if use_adpcm else "pcm",
        "status": "online",
        "last_seen": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    logger.info(f"⚡ [WebSocket] ESP32 Speaker connected: device_id='{device_id}' ip={client_host} codec={'adpcm' if use_adpcm else 'pcm'}")

    loop = asyncio.get_running_loop()
    out_queue: asyncio.Queue = asyncio.Queue()   # items: (bytes, level) or None (= end of turn)
    gate_until = 0.0                              # speaker playback active until this loop-time
    session = None
    registered = False
    restart_event = asyncio.Event()
    _persona_restart_events.add(restart_event)
    _device_restart_events[device_id] = restart_event

    use_resumption = True
    needs_wake = WAKE_WORD_ENABLED
    woke_from_sleep = False
    hp_x, hp_y = 0.0, 0.0

    async def _wait_for_wake_word() -> bool:
        """Listen in low-cost standby until 'Pravakta' (or manual wake / persona switch) triggers."""
        nonlocal adpcm_in_state, hp_x, hp_y
        model = await asyncio.to_thread(_get_vosk_model)
        rec = vosk.KaldiRecognizer(model, 16000) if (model is not None and vosk is not None) else None
        noise_floor = SILENCE_RMS_THRESHOLD
        logger.info(f"👂 [WakeWord] '{device_id}' in standby — say '{WAKE_WORD}' to activate...")
        while device_id not in disabled_devices:
            recv_task = asyncio.create_task(websocket.receive())
            rst_task = asyncio.create_task(restart_event.wait())
            done, pending = await asyncio.wait({recv_task, rst_task}, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

            if rst_task in done and restart_event.is_set():
                restart_event.clear()
                logger.info(f"⚡ [WakeWord] '{device_id}' woken by persona/UI change")
                return True

            if recv_task not in done:
                continue
            msg = recv_task.result()
            if msg.get("type") == "websocket.disconnect":
                return False
            if msg.get("text"):
                try:
                    ctrl = json.loads(msg["text"])
                    if isinstance(ctrl, dict):
                        if ctrl.get("type") == "wake":
                            logger.info(f"🎙️ [WakeWord] '{device_id}' woken by device button/event")
                            return True
                        if ctrl.get("type") == "heartbeat":
                            entry = device_registry.get(device_id, {"device_id": device_id})
                            entry.update({
                                "device_id": device_id,
                                "ip": client_host,
                                "mac": ctrl.get("mac") or entry.get("mac", ""),
                                "ssid": ctrl.get("ssid") or entry.get("ssid", ""),
                                "rssi": ctrl.get("rssi") if ctrl.get("rssi") is not None else entry.get("rssi"),
                                "status": "online",
                                "last_seen": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            })
                            device_registry[device_id] = entry
                except Exception:
                    pass
                continue

            raw_in = msg.get("bytes")
            if not raw_in:
                continue
            if use_adpcm and audioop is not None:
                pcm, adpcm_in_state = audioop.adpcm2lin(raw_in, 2, adpcm_in_state)
            else:
                pcm = raw_in
            if not pcm or len(pcm) < 64:
                continue

            pcm_hp, hp_x, hp_y = highpass_pcm16(pcm, hp_x, hp_y)
            rms, peak = calculate_rms(pcm_hp)
            vad_thresh = max(SILENCE_RMS_THRESHOLD, noise_floor * 2.2)
            if rms <= vad_thresh or peak <= SPEECH_PEAK_THRESHOLD:
                noise_floor = 0.92 * noise_floor + 0.08 * min(rms, 120.0)
                continue

            if rec is not None:
                if rec.AcceptWaveform(pcm_hp):
                    res = json.loads(rec.Result() or "{}")
                    heard = res.get("text", "")
                else:
                    res = json.loads(rec.PartialResult() or "{}")
                    heard = res.get("partial", "")
                if _matches_wake_word(heard):
                    logger.info(f"🎙️ [WakeWord] Detected '{heard}' on '{device_id}' -> Activating Gemini Live!")
                    return True
            else:
                # Fallback if Vosk model couldn't load: wake on clear sustained voice
                logger.info(f"🎙️ [WakeWord] Voice activity detected on '{device_id}' -> Activating Gemini Live!")
                return True
        return True

    try:
        while True:
            restart_event.clear()
            registered = False
            adpcm_out_state = None
            if device_id in disabled_devices:
                logger.info(f"⏸️ [Fleet] Device '{device_id}' is deactivated; waiting to resume...")
                while device_id in disabled_devices:
                    drain_task = asyncio.create_task(websocket.receive())
                    wake_task = asyncio.create_task(restart_event.wait())
                    done, pending = await asyncio.wait({drain_task, wake_task}, return_when=asyncio.FIRST_COMPLETED)
                    for t in pending:
                        t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    if drain_task in done:
                        msg = drain_task.result()
                        if msg.get("type") == "websocket.disconnect":
                            return
                    if restart_event.is_set():
                        restart_event.clear()
                logger.info(f"▶️ [Fleet] Device '{device_id}' reactivated; opening Gemini session.")
            if WAKE_WORD_ENABLED and needs_wake:
                woke = await _wait_for_wake_word()
                if not woke:
                    return
                if device_id in disabled_devices:
                    continue
                needs_wake = False
            cur_persona = get_device_persona(device_id)
            try:
                async with get_client().aio.live.connect(
                    model=LIVE_MODEL,
                    config=build_live_config(device_id, use_resumption=use_resumption),
                ) as session:
                    logger.info(
                        f"✨ [WebSocket] Connected to Gemini Live API session | Device: '{device_id}' | Persona: '{cur_persona['name']}' "
                        f"(voice={_resolve_gemini_voice(cur_persona.get('voice'))})"
                    )
                    vision_coordinator.register_session(session)
                    registered = True
                    await vision_coordinator.broadcast_to_cameras({
                        "type": "speaker_status", "speaker_connected": True, "speaker_ip": client_host,
                    })

                    announce = (cur_persona.get("announce") or "").strip()
                    if announce:
                        startup_prompt = (
                            f"[SYSTEM: Say ONLY these exact words briefly and clearly, nothing else: \"{announce}\"]"
                        )
                        cur_persona["announce"] = ""
                    elif woke_from_sleep and (device_history.get(device_id) or device_resumption_handles.get(device_id)):
                        startup_prompt = (
                            "[SYSTEM: You just woke up from brief standby. Continue the existing conversation naturally. "
                            "Say only a quick 1-2 word acknowledgement like \"Ji, boliye\" or \"Yes, go ahead\" in the user's language.]"
                        )
                    else:
                        custom_greeting = cur_persona.get("greeting") or ""
                        greeting = custom_greeting or (
                            OPENING_VISION_GREETING if vision_coordinator.vision_enabled else OPENING_VOICE_GREETING
                        )
                        startup_prompt = (
                            f"[SYSTEM: Session started as {cur_persona['name']}. Greet the user warmly right now using this exact vibe: \"{greeting}\"]"
                        )
                    woke_from_sleep = False
                    await session.send_client_content(
                        turns=types.Content(
                            role="user",
                            parts=[types.Part(text=startup_prompt)],
                        ),
                        turn_complete=True,
                    )

                    def enqueue_audio(pcm_24k: bytes):
                        raw = resample_24k_to_16k(pcm_24k)
                        if not raw:
                            return
                        scaled = scale_volume(raw, OUTPUT_VOLUME_SCALE)
                        for off in range(0, len(scaled), OUT_CHUNK_BYTES):
                            chunk = scaled[off:off + OUT_CHUNK_BYTES]
                            rms, _ = calculate_rms(raw[off:off + OUT_CHUNK_BYTES])
                            out_queue.put_nowait((chunk, round(min(1.0, rms / 5000.0), 2)))

                    def flush_playback():
                        nonlocal gate_until, adpcm_out_state
                        gate_until = 0.0
                        adpcm_out_state = None
                        while not out_queue.empty():
                            out_queue.get_nowait()
                        out_queue.put_nowait(None)

                    async def gemini_to_queue_loop():
                        """Gemini -> transcripts / tool calls / playback queue."""
                        while True:
                            async for response in session.receive():
                                res_up = getattr(response, "session_resumption_update", None)
                                if res_up and getattr(res_up, "new_handle", None) and getattr(res_up, "resumable", True):
                                    device_resumption_handles[device_id] = res_up.new_handle

                                if response.tool_call and response.tool_call.function_calls:
                                    spawn(handle_tool_calls(session, response.tool_call))
                                    continue

                                sc = response.server_content
                                if not sc:
                                    continue

                                if sc.interrupted:
                                    logger.info("✋ [WebSocket] Gemini turn interrupted")
                                    flush_playback()

                                if sc.input_transcription and sc.input_transcription.text:
                                    u_chunk = sc.input_transcription.text
                                    if not any(m in u_chunk for m in NON_SPEECH_MARKERS):
                                        u_text = transcripts.append("user", u_chunk)
                                        _record_device_turn(device_id, "user", u_chunk)
                                        spawn(vision_coordinator.broadcast_to_cameras({
                                            "type": "transcript", "role": "user",
                                            "text": u_text.strip(), "time": time.strftime("%H:%M:%S"),
                                        }))

                                if sc.output_transcription and sc.output_transcription.text:
                                    chunk = sc.output_transcription.text
                                    if not any(m in chunk for m in NON_SPEECH_MARKERS):
                                        turn_text = transcripts.append("gemini", chunk)
                                        _record_device_turn(device_id, "assistant", chunk)
                                        spawn(vision_coordinator.broadcast_to_cameras({
                                            "type": "transcript", "role": "gemini",
                                            "text": turn_text.strip(), "time": time.strftime("%H:%M:%S"),
                                        }))

                                if sc.model_turn and sc.model_turn.parts:
                                    for part in sc.model_turn.parts:
                                        if part.inline_data and part.inline_data.data:
                                            enqueue_audio(part.inline_data.data)

                                if sc.generation_complete or sc.turn_complete:
                                    transcripts.close("gemini")
                                    _record_device_turn(device_id, "assistant", "", close=True)
                                    out_queue.put_nowait(None)
                            # receive() ends after each turn; yield immediately to minimize latency
                            await asyncio.sleep(0)

                    async def playback_loop():
                        """Queue -> ESP32, paced against a monotonic clock (no cumulative drift)."""
                        nonlocal gate_until, adpcm_out_state
                        next_t = 0.0
                        last_bcast = 0.0
                        while True:
                            item = await out_queue.get()
                            if item is None:
                                next_t = 0.0
                                adpcm_out_state = None
                                gate_until = min(gate_until, loop.time() + ECHO_TAIL_SECONDS)
                                if vision_coordinator.active_cameras:
                                    spawn(vision_coordinator.broadcast_to_cameras({
                                        "type": "speech_state", "speaking": False, "level": 0.0,
                                    }))
                                continue

                            chunk, level = item
                            now = loop.time()
                            if next_t < now:
                                next_t = now
                            out_bytes = chunk
                            if use_adpcm and audioop is not None:
                                out_bytes, adpcm_out_state = audioop.lin2adpcm(chunk, 2, adpcm_out_state)
                            await websocket.send_bytes(out_bytes)
                            next_t += len(chunk) / 2 / 16000
                            gate_until = next_t + ECHO_TAIL_SECONDS

                            if now - last_bcast >= 0.10 and vision_coordinator.active_cameras:
                                last_bcast = now
                                spawn(vision_coordinator.broadcast_to_cameras({
                                    "type": "speech_state", "speaking": True, "level": level,
                                }))

                            delay = next_t - loop.time() - PLAYBACK_LEAD_SECONDS
                            if delay > 0:
                                await asyncio.sleep(delay)

                    async def esp32_to_gemini_loop():
                        """ESP32 mic -> 100 Hz high-pass + adaptive VAD + hold + pre-roll -> Gemini."""
                        nonlocal adpcm_in_state, hp_x, hp_y, last_activity_ts
                        silence_ms = 0.0
                        speech_hold_ms = 0.0
                        speaking_active = False
                        noise_floor = SILENCE_RMS_THRESHOLD
                        pre_roll: deque[bytes] = deque(maxlen=4)  # ~128ms pre-speech buffer so word starts aren't clipped
                        while True:
                            msg = await websocket.receive()
                            if msg["type"] == "websocket.disconnect":
                                logger.info("🔌 [WebSocket] ESP32 disconnected.")
                                return
                            if msg.get("text"):
                                try:
                                    ctrl = json.loads(msg["text"])
                                    if isinstance(ctrl, dict) and ctrl.get("type") == "heartbeat":
                                        entry = device_registry.get(device_id, {"device_id": device_id})
                                        entry.update({
                                            "device_id": device_id,
                                            "ip": client_host,
                                            "mac": ctrl.get("mac") or entry.get("mac", ""),
                                            "ssid": ctrl.get("ssid") or entry.get("ssid", ""),
                                            "rssi": ctrl.get("rssi") if ctrl.get("rssi") is not None else entry.get("rssi"),
                                            "status": "online",
                                            "last_seen": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                        })
                                        device_registry[device_id] = entry
                                except Exception:
                                    pass
                                continue
                            raw_in = msg.get("bytes")
                            if not raw_in:
                                continue
                            if use_adpcm and audioop is not None:
                                pcm, adpcm_in_state = audioop.adpcm2lin(raw_in, 2, adpcm_in_state)
                            else:
                                pcm = raw_in
                            if not pcm or len(pcm) < 64:
                                continue

                            pcm_hp, hp_x, hp_y = highpass_pcm16(pcm, hp_x, hp_y)

                            # Echo gate: ignore the mic while the speaker is (or just was) playing.
                            if loop.time() < gate_until or not out_queue.empty():
                                speaking_active = False
                                silence_ms = 0.0
                                speech_hold_ms = 0.0
                                last_activity_ts = loop.time()
                                pre_roll.append(pcm_hp)
                                continue

                            rms, peak = calculate_rms(pcm_hp)
                            vad_rms_thresh = max(SILENCE_RMS_THRESHOLD, noise_floor * 2.2)
                            frame_ms = len(pcm_hp) / PCM_BYTES_PER_MS

                            if rms > vad_rms_thresh and peak > SPEECH_PEAK_THRESHOLD:
                                speech_hold_ms += frame_ms
                                if not speaking_active:
                                    pre_roll.append(pcm_hp)
                                    if speech_hold_ms >= MIN_SPEECH_MS:
                                        speaking_active = True
                                        last_activity_ts = loop.time()
                                        for pre in pre_roll:
                                            await session.send_realtime_input(
                                                audio=types.Blob(data=clean_and_normalize_audio(pre), mime_type="audio/pcm;rate=16000")
                                            )
                                        pre_roll.clear()
                                else:
                                    last_activity_ts = loop.time()
                                    silence_ms = 0.0
                                    await session.send_realtime_input(
                                        audio=types.Blob(data=clean_and_normalize_audio(pcm_hp), mime_type="audio/pcm;rate=16000")
                                    )
                            elif speaking_active:
                                last_activity_ts = loop.time()
                                silence_ms += frame_ms
                                await session.send_realtime_input(
                                    audio=types.Blob(data=clean_and_normalize_audio(pcm_hp), mime_type="audio/pcm;rate=16000")
                                )
                                if silence_ms >= END_OF_SPEECH_MS:
                                    logger.info("⚡ [WebSocket] User finished speaking -> Triggering Gemini response!")
                                    await session.send_realtime_input(audio_stream_end=True)
                                    speaking_active = False
                                    silence_ms = 0.0
                                    speech_hold_ms = 0.0
                            else:
                                speech_hold_ms = 0.0
                                # Smoothly track ambient room noise floor while idle
                                noise_floor = 0.92 * noise_floor + 0.08 * min(rms, 120.0)
                                pre_roll.append(pcm_hp)

                    last_activity_ts = loop.time()
                    sleep_triggered = False

                    async def idle_watchdog():
                        nonlocal sleep_triggered
                        if not WAKE_WORD_ENABLED or IDLE_SLEEP_SECONDS <= 0:
                            await asyncio.Future()
                            return
                        while True:
                            await asyncio.sleep(1.0)
                            if not out_queue.empty() or loop.time() < gate_until:
                                continue
                            if (loop.time() - last_activity_ts) >= IDLE_SLEEP_SECONDS:
                                logger.info(
                                    f"😴 [IdleSleep] No speech for {int(IDLE_SLEEP_SECONDS)}s on '{device_id}' "
                                    f"-> closing Gemini session & returning to wake-word standby"
                                )
                                sleep_triggered = True
                                return

                    tasks = [
                        asyncio.create_task(gemini_to_queue_loop(), name="gemini_to_queue"),
                        asyncio.create_task(playback_loop(), name="playback"),
                        asyncio.create_task(esp32_to_gemini_loop(), name="esp32_to_gemini"),
                        asyncio.create_task(idle_watchdog(), name="idle_watchdog"),
                        asyncio.create_task(restart_event.wait(), name="persona_restart"),
                    ]
                    try:
                        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        for t in done:
                            if t.cancelled():
                                continue
                            if t.exception():
                                logger.error(f"❌ [WebSocket] Task '{t.get_name()}' failed: {t.exception()!r}")
                            else:
                                logger.info(f"ℹ️ [WebSocket] Task '{t.get_name()}' completed.")
                    finally:
                        for t in tasks:
                            t.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)

                if sleep_triggered:
                    if registered:
                        vision_coordinator.unregister_session(session)
                        registered = False
                    flush_playback()
                    try:
                        await websocket.send_text('{"type":"sleep"}')
                    except Exception:
                        pass
                    needs_wake = True
                    woke_from_sleep = True
                    continue

                if restart_event.is_set():
                    if registered:
                        vision_coordinator.unregister_session(session)
                        registered = False
                    flush_playback()
                    try:
                        await websocket.send_text('{"type":"flush"}')
                    except Exception:
                        pass
                    logger.info(f"🔄 [Persona] Hot-swapping speaker session to '{active_persona['name']}'...")
                    continue
                break
            except Exception as live_err:
                if use_resumption and any(k in str(live_err).lower() for k in ("1008", "session not found", "expired")):
                    logger.warning(f"⚠️ [Resume] Stale/unsupported session resumption for '{device_id}' ({live_err}); retrying without resumption...")
                    device_resumption_handles.pop(device_id, None)
                    use_resumption = False
                    continue
                raise

    except WebSocketDisconnect:
        logger.info(f"🔌 [WebSocket] ESP32 '{device_id}' disconnected.")
    except Exception as e:
        if _is_gemini_billing_error(e):
            err_msg = "Gemini API credits depleted — add billing credits at https://ai.studio/projects"
            logger.error(f"💳 [Gemini Billing] {err_msg}")
            await vision_coordinator.broadcast_to_cameras({"type": "error", "code": "gemini_billing", "message": err_msg})
        else:
            logger.error(f"❌ [WebSocket] Session error: {e}", exc_info=True)
    finally:
        _persona_restart_events.discard(restart_event)
        if _device_restart_events.get(device_id) is restart_event:
            _device_restart_events.pop(device_id, None)
        if registered:
            vision_coordinator.unregister_session(session)
        await vision_coordinator.broadcast_to_cameras({"type": "speaker_status", "speaker_connected": False})
        if active_speaker_sockets.get(device_id) is websocket:
            active_speaker_sockets.pop(device_id, None)
        if device_id in device_registry:
            device_registry[device_id]["status"] = "offline"
        active_speakers.discard(client_host)
        try:
            await websocket.close()
        except Exception:
            pass
        logger.info("🔒 [WebSocket] Connection closed.")


# ==============================================================================
# WEBSOCKET: CAMERA EYE
# ==============================================================================

@app.websocket("/ws/camera")
async def websocket_camera_endpoint(websocket: WebSocket):
    """Receives JPEG frames (binary, or JSON {type:'frame', data:<base64>}) and forwards them to Gemini."""
    tok = _extract_token_from_headers_or_cookies(
        websocket.cookies,
        websocket.headers.get("authorization"),
        websocket.query_params.get("token"),
    )
    if not _verify_session_token(tok):
        await websocket.close(code=4401, reason="Authentication required")
        return
    await websocket.accept()
    client_host = websocket.client.host if websocket.client else "unknown"
    vision_coordinator.active_cameras.add(websocket)
    logger.info(f"👀 [Vision] Camera Eye connected from {client_host}")

    async def send_json(payload: dict):
        await websocket.send_text(json.dumps(payload))

    async def forward_frame(jpeg: bytes):
        if len(jpeg) > MAX_FRAME_BYTES:
            logger.warning(f"[Vision] Dropping oversized frame ({len(jpeg)} bytes)")
            return
        sent = await vision_coordinator.forward_video_frame(jpeg)
        await send_json({
            "type": "ack",
            "frames_count": vision_coordinator.frame_count,
            "delivered_to_gemini": sent,
        })

    try:
        await send_json({
            "type": "init",
            "speaker_connected": vision_coordinator.session is not None,
            "vision_enabled": vision_coordinator.vision_enabled,
            "model": LIVE_MODEL,
        })

        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes"):
                await forward_frame(message["bytes"])
                continue

            text = message.get("text")
            if not text:
                continue
            try:
                data = json.loads(text)
                kind = data.get("type")
                if kind == "mode":
                    await vision_coordinator.set_vision_mode(bool(data.get("vision_enabled", False)))
                    await send_json({
                        "type": "mode_ack",
                        "vision_enabled": vision_coordinator.vision_enabled,
                        "agent_mode": "vision" if vision_coordinator.vision_enabled else "voice",
                    })
                elif kind in ("frame", "video_frame") and "data" in data:
                    if not vision_coordinator.vision_enabled:
                        await vision_coordinator.set_vision_mode(True)
                    raw_b64 = data["data"]
                    if "," in raw_b64:
                        raw_b64 = raw_b64.split(",", 1)[1]
                    await forward_frame(base64.b64decode(raw_b64))
            except (ValueError, KeyError, TypeError) as ex:   # bad JSON / bad base64
                logger.debug(f"[Vision] Frame parse error: {ex}")
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"❌ [Vision] Camera WebSocket error: {e}")
    finally:
        logger.info(f"👀 [Vision] Camera Eye disconnected from {client_host}")
        vision_coordinator.active_cameras.discard(websocket)
        if not vision_coordinator.active_cameras:
            await vision_coordinator.set_vision_mode(False)


# ==============================================================================
# HTTP POST endpoint (legacy firmware)
# ==============================================================================

async def call_gemini_live_http(pcm_16k_mono: bytes) -> tuple[bytes, str]:
    """Send one utterance, collect the full reply. Returns (pcm16k, model_text)."""
    model_parts: list[str] = []
    audio_parts: list[bytes] = []

    async with get_client().aio.live.connect(model=LIVE_MODEL, config=build_live_config()) as session:
        # Live API takes audio via realtime input (client_content is for text turns).
        await session.send_realtime_input(
            audio=types.Blob(data=pcm_16k_mono, mime_type="audio/pcm;rate=16000")
        )
        await session.send_realtime_input(audio_stream_end=True)

        async def collect():
            async for resp in session.receive():
                sc = resp.server_content
                if not sc:
                    continue
                if sc.output_transcription and sc.output_transcription.text:
                    model_parts.append(sc.output_transcription.text)
                if sc.model_turn and sc.model_turn.parts:
                    for part in sc.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            audio_parts.append(part.inline_data.data)
                if sc.generation_complete or sc.turn_complete:
                    return

        try:
            await asyncio.wait_for(collect(), timeout=LIVE_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            logger.warning("[HTTP] Gemini Live timed out; returning what was collected")

    model_text = "".join(model_parts).strip()
    pcm_out = resample_24k_to_16k(b"".join(audio_parts))
    return scale_volume(pcm_out, OUTPUT_VOLUME_SCALE), model_text


def _header_text(text: str) -> str:
    """HTTP headers must be latin-1; percent-encode so Hindi/emoji/etc. can't crash the response."""
    return quote(" ".join(text.split())[:500])


@app.post("/api/chat-audio")
async def chat_audio(request: Request):
    if not api_key_configured():
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY not configured")

    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio body too large")
    body = await request.body()
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio body too large")
    if len(body) < 100:
        raise HTTPException(status_code=400, detail="Audio body too short")

    pcm_raw = extract_pcm_from_wav(body)
    rms, peak = calculate_rms(pcm_raw)
    if rms < SILENCE_RMS_THRESHOLD and peak < 50:
        return Response(content=b"", media_type="application/octet-stream",
                        headers={"X-Gemini-Status": "Silence"})

    pcm_clean = clean_and_normalize_audio(pcm_raw)
    try:
        pcm_out, model_text = await call_gemini_live_http(pcm_clean)
    except Exception as e:
        logger.error(f"HTTP Live error: {e}", exc_info=True)
        pcm_out, model_text = b"", ""

    if model_text:
        transcripts.append("gemini", model_text)
        transcripts.close("gemini")

    return Response(
        content=pcm_out,  # Content-Length is set automatically
        media_type="application/octet-stream",
        headers={
            "X-Gemini-Model": LIVE_MODEL,
            "X-Gemini-Voice": VOICE_NAME,
            "X-Text-Encoding": "url",
            "X-Gemini-Text": _header_text(model_text),
        },
    )


if os.path.isdir(STATIC_DIR):
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8008))
    logger.info(f"🚀 Starting server on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)
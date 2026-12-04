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
import math
import time
import json
import base64
import struct
import asyncio
import logging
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
    FastAPI,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types

from prompts import (
    ASSISTANT_SYSTEM_PROMPT,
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

LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live")
VOICE_NAME = os.getenv("GEMINI_VOICE", "Aoede")  # Aoede, Charon, Fenrir, Kore, Puck
OUTPUT_VOLUME_SCALE = float(os.getenv("OUTPUT_VOLUME_SCALE", "0.3"))
SILENCE_RMS_THRESHOLD = float(os.getenv("SILENCE_RMS_THRESHOLD", "10.0"))
SPEECH_PEAK_THRESHOLD = int(os.getenv("SPEECH_PEAK_THRESHOLD", "40"))
BARGE_IN_RMS_THRESHOLD = float(os.getenv("BARGE_IN_RMS_THRESHOLD", "350.0"))
BARGE_IN_PEAK_THRESHOLD = int(os.getenv("BARGE_IN_PEAK_THRESHOLD", "950"))
BARGE_IN_ECHO_RATIO = float(os.getenv("BARGE_IN_ECHO_RATIO", "0.35"))
BARGE_IN_CONSECUTIVE_FRAMES = int(os.getenv("BARGE_IN_CONSECUTIVE_FRAMES", "3"))
END_OF_SPEECH_MS = int(os.getenv("END_OF_SPEECH_MS", "280"))
LIVE_TIMEOUT_SECONDS = float(os.getenv("LIVE_TIMEOUT_SECONDS", "10.0"))
ECHO_TAIL_SECONDS = float(os.getenv("ECHO_TAIL_SECONDS", "0.35"))
PLAYBACK_LEAD_SECONDS = float(os.getenv("PLAYBACK_LEAD_SECONDS", "0.02"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(2 * 1024 * 1024)))
MAX_FRAME_BYTES = int(os.getenv("MAX_FRAME_BYTES", str(3 * 1024 * 1024)))
WIFI_UI_PATH = os.getenv("WIFI_UI_PATH", os.path.join(BASE_DIR, "wifi_config_ui.html"))
CAMERA_UI_PATH = os.path.join(BASE_DIR, "camera.html")
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
] or ["*"]

PCM_BYTES_PER_MS = 32  # 16 kHz * 2 bytes / 1000
OUT_CHUNK_BYTES = 1024  # 32 ms of 16 kHz PCM16
NON_SPEECH_MARKERS = ("<no", "speech>", "{pause}")

active_speakers: set[str] = set()
_background_tasks: set[asyncio.Task] = set()
_client: genai.Client | None = None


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


def build_live_config() -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE_NAME)
            )
        ),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        tools=[ASSISTANT_TOOLS],
        system_instruction=types.Content(parts=[types.Part(text=ASSISTANT_SYSTEM_PROMPT)]),
    )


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

    def snapshot(self) -> list[dict]:
        return [dict(i) for i in self._items]


transcripts = TranscriptLog()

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
# Dashboard
# ==============================================================================

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Gemini Live Assistant Dashboard</title>
<style>
:root { --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0; --text: #0f172a; --muted: #64748b; --primary: #4f46e5; --accent: #7c3aed; }
* { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
body { background: var(--bg); color: var(--text); padding: 24px; min-height: 100vh; }
.container { max-width: 900px; margin: 0 auto; }
.header { display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px; }
.header h1 { font-size: 24px; font-weight: 700; background: linear-gradient(135deg, #4f46e5, #7c3aed); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.status-pill { display: flex; align-items: center; gap: 8px; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 600; background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
.status-pill.offline { background: #fef2f2; color: #991b1b; border-color: #fecaca; }
.pulse-dot { width: 8px; height: 8px; border-radius: 50%; background: #10b981; animation: pulse 2s infinite; }
.offline .pulse-dot { background: #ef4444; animation: none; }
@keyframes pulse { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.4; transform: scale(1.3); } }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
.card-title { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); margin-bottom: 6px; }
.card-value { font-size: 18px; font-weight: 700; }
.chat-section { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
.chat-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 16px; border-bottom: 1px solid var(--border); padding-bottom: 12px; }
.chat-title { font-size: 16px; font-weight: 600; }
.chat-feed { display: flex; flex-direction: column; gap: 12px; max-height: 420px; overflow-y: auto; padding-right: 6px; }
.bubble { max-width: 80%; padding: 12px 16px; border-radius: 12px; font-size: 14px; line-height: 1.5; white-space: pre-wrap; overflow-wrap: anywhere; }
.bubble-user { align-self: flex-end; background: #e0e7ff; color: #1e1b4b; border-bottom-right-radius: 2px; }
.bubble-gemini { align-self: flex-start; background: #f8fafc; border: 1px solid var(--border); border-left: 3px solid var(--accent); border-bottom-left-radius: 2px; }
.bubble-meta { font-size: 11px; opacity: 0.7; margin-top: 4px; }
.setup-banner { background: linear-gradient(135deg, #eef2ff, #faf5ff); border: 1px solid #c7d2fe; border-radius: 12px; padding: 16px 20px; margin-bottom: 24px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; }
.setup-banner.vision { background: linear-gradient(135deg, #e0f2fe, #f0fdf4); border-color: #bae6fd; }
.setup-banner .sub { font-size: 13px; color: var(--muted); margin-top: 2px; }
.btn-setup { background: var(--primary); color: #fff; padding: 8px 16px; border-radius: 8px; text-decoration: none; font-size: 13px; font-weight: 600; box-shadow: 0 2px 4px rgba(79, 70, 229, 0.2); }
.btn-setup.vision { background: #0284c7; box-shadow: 0 2px 4px rgba(2, 132, 199, 0.25); }
.btn-setup:hover { opacity: 0.95; }
.empty-msg { text-align: center; color: var(--muted); padding: 40px 0; font-size: 14px; }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>⚡ Gemini Live Assistant</h1>
    <div class="status-pill" id="pill"><div class="pulse-dot"></div><span id="pill-text">Live Relay Online</span></div>
  </div>

  <div class="setup-banner vision">
    <div>
      <strong style="color:#0369a1;">👀 Vision Eye: Laptop &amp; Mobile Camera</strong>
      <div class="sub">Turn your phone or laptop camera into the eyes of your ESP32 speaker.</div>
    </div>
    <a href="/camera" class="btn-setup vision">Launch Camera Eyes 📷</a>
  </div>

  <div class="setup-banner">
    <div>
      <strong>Configure Speaker Wi-Fi &amp; Settings</strong>
      <div class="sub">If your Wi-Fi changes, connect to 'speaker' or open the setup portal.</div>
    </div>
    <a href="/wifi" class="btn-setup">Open Wi-Fi Setup Tool ↗</a>
  </div>

  <div class="grid">
    <div class="card"><div class="card-title">Live Model</div><div class="card-value" id="model-val">-</div></div>
    <div class="card"><div class="card-title">Camera Eye</div><div class="card-value" id="cameras-online">0 Connected</div></div>
    <div class="card"><div class="card-title">Active Voice</div><div class="card-value" id="voice-val">-</div></div>
    <div class="card"><div class="card-title">Connected Speakers</div><div class="card-value" id="speakers-online">0 Active</div></div>
  </div>

  <div class="chat-section">
    <div class="chat-header">
      <div class="chat-title">🗣️ Live Conversation Stream</div>
      <span style="font-size:12px;color:var(--muted);">Sub-second voice turns</span>
    </div>
    <div class="chat-feed" id="chatFeed">
      <div class="empty-msg">Waiting for speech... Speak into the ESP32 microphone to start!</div>
    </div>
  </div>
</div>

<script>
let lastSnapshot = "";
let busy = false;

function renderTranscripts(data) {
  const snap = JSON.stringify(data);
  if (snap === lastSnapshot) return;          // nothing changed: don't rebuild the DOM
  lastSnapshot = snap;
  const feed = document.getElementById('chatFeed');
  const stick = feed.scrollTop + feed.clientHeight >= feed.scrollHeight - 40;
  feed.replaceChildren();
  data.forEach(item => {
    const b = document.createElement('div');
    b.className = 'bubble bubble-' + (item.role === 'user' ? 'user' : 'gemini');
    const body = document.createElement('div');
    body.textContent = (item.role === 'user' ? '🗣️ ' : '✨ ') + item.text;   // textContent => no XSS
    const meta = document.createElement('div');
    meta.className = 'bubble-meta';
    meta.textContent = item.time;
    b.append(body, meta);
    feed.appendChild(b);
  });
  if (stick) feed.scrollTop = feed.scrollHeight;
}

async function refresh() {
  if (busy) return;
  busy = true;
  const pill = document.getElementById('pill');
  try {
    const [t, s] = await Promise.all([
      fetch('/api/transcripts').then(r => r.json()),
      fetch('/api/status').then(r => r.json()),
    ]);
    if (t.length) renderTranscripts(t);
    document.getElementById('model-val').textContent = s.model;
    document.getElementById('voice-val').textContent = s.voice;
    document.getElementById('speakers-online').textContent = s.connected_speakers + ' Active';
    document.getElementById('cameras-online').textContent = s.connected_cameras + ' Connected';
    pill.classList.remove('offline');
    document.getElementById('pill-text').textContent = 'Live Relay Online';
  } catch (e) {
    pill.classList.add('offline');
    document.getElementById('pill-text').textContent = 'Relay Offline';
  } finally {
    busy = false;
  }
}
setInterval(refresh, 1000);
refresh();
</script>
</body>
</html>
"""

# ==============================================================================
# App
# ==============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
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


def _serve_file(path: str, missing_msg: str) -> HTMLResponse:
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content=f"<h2>{missing_msg}</h2>", status_code=404)


@app.get("/", response_class=HTMLResponse)
def read_root():
    return HTMLResponse(content=DASHBOARD_HTML)


@app.get("/camera", response_class=HTMLResponse)
def camera_page():
    return _serve_file(CAMERA_UI_PATH, "camera.html not found")


@app.get("/wifi", response_class=HTMLResponse)
def wifi_setup_page():
    return _serve_file(WIFI_UI_PATH, "Wi-Fi UI not found (set WIFI_UI_PATH)")


@app.get("/healthz")
def healthz():
    return {"ok": True, "api_key_configured": api_key_configured()}


@app.get("/api/status")
def get_status():
    return {
        "status": "online",
        "service": "ESP32 Gemini Live Real-Time Voicebot",
        "model": LIVE_MODEL,
        "voice": VOICE_NAME,
        "volume_scale": OUTPUT_VOLUME_SCALE,
        "connected_speakers": len(active_speakers),
        "connected_cameras": len(vision_coordinator.active_cameras),
        "vision_enabled": vision_coordinator.vision_enabled,
        "agent_mode": "vision" if vision_coordinator.vision_enabled else "voice",
        "frames_received": vision_coordinator.frame_count,
        "websocket_endpoint": "/ws/audio",
        "camera_endpoint": "/ws/camera",
        "http_endpoint": "/api/chat-audio",
    }


@app.get("/api/transcripts")
def get_transcripts():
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
    await websocket.accept()
    client_host = websocket.client.host if websocket.client else "unknown"

    if not api_key_configured():
        logger.error("❌ [WebSocket] Rejecting connection: GEMINI_API_KEY not configured")
        await websocket.close(code=1011, reason="GEMINI_API_KEY not configured")
        return

    active_speakers.add(client_host)
    logger.info(f"⚡ [WebSocket] ESP32 Speaker connected from {client_host}")

    loop = asyncio.get_running_loop()
    out_queue: asyncio.Queue = asyncio.Queue()   # items: (bytes, level, rms) or None (= end of turn)
    gate_until = 0.0                              # speaker playback active until this loop-time
    active_out_rms = 0.0                          # RMS of the currently playing speaker chunk
    gemini_generating = False                     # True while Gemini is actively streaming a model_turn
    barge_in_discarding = False                   # drop stale chunks from interrupted Gemini turn
    barge_in_discard_deadline = 0.0
    session = None
    registered = False

    try:
        async with get_client().aio.live.connect(model=LIVE_MODEL, config=build_live_config()) as session:
            logger.info("✨ [WebSocket] Connected to Gemini Live API session.")
            vision_coordinator.register_session(session)
            registered = True
            await vision_coordinator.broadcast_to_cameras({
                "type": "speaker_status", "speaker_connected": True, "speaker_ip": client_host,
            })

            greeting = OPENING_VISION_GREETING if vision_coordinator.vision_enabled else OPENING_VOICE_GREETING
            await session.send_client_content(
                turns=types.Content(
                    role="user",
                    parts=[types.Part(
                        text=f"[SYSTEM: Session started. Greet the user warmly right now using this exact vibe: \"{greeting}\"]"
                    )],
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
                    scaled_rms, _ = calculate_rms(chunk)
                    out_queue.put_nowait((chunk, round(min(1.0, rms / 5000.0), 2), scaled_rms))

            async def flush_playback(notify_esp32: bool = False):
                nonlocal gate_until, active_out_rms
                gate_until = 0.0
                active_out_rms = 0.0
                while not out_queue.empty():
                    out_queue.get_nowait()
                out_queue.put_nowait(None)
                if notify_esp32:
                    try:
                        await websocket.send_text("STOP_AUDIO")
                    except Exception:
                        pass

            async def gemini_to_queue_loop():
                """Gemini -> transcripts / tool calls / playback queue."""
                nonlocal gemini_generating, barge_in_discarding
                while True:
                    async for response in session.receive():
                        if response.tool_call and response.tool_call.function_calls:
                            spawn(handle_tool_calls(session, response.tool_call))
                            continue

                        sc = response.server_content
                        if not sc:
                            continue

                        if barge_in_discarding and loop.time() > barge_in_discard_deadline:
                            barge_in_discarding = False

                        if sc.interrupted:
                            logger.info("✋ [WebSocket] Gemini turn interrupted")
                            gemini_generating = False
                            barge_in_discarding = False
                            await flush_playback(notify_esp32=True)

                        if sc.output_transcription and sc.output_transcription.text and not barge_in_discarding:
                            chunk = sc.output_transcription.text
                            if not any(m in chunk for m in NON_SPEECH_MARKERS):
                                turn_text = transcripts.append("gemini", chunk)
                                spawn(vision_coordinator.broadcast_to_cameras({
                                    "type": "transcript", "role": "gemini",
                                    "text": turn_text.strip(), "time": time.strftime("%H:%M:%S"),
                                }))

                        if sc.model_turn and sc.model_turn.parts:
                            gemini_generating = True
                            if not barge_in_discarding:
                                for part in sc.model_turn.parts:
                                    if part.inline_data and part.inline_data.data:
                                        enqueue_audio(part.inline_data.data)

                        if sc.generation_complete or sc.turn_complete:
                            gemini_generating = False
                            barge_in_discarding = False
                            transcripts.close("gemini")
                            out_queue.put_nowait(None)
                    # receive() ends after each turn; yield immediately to minimize latency
                    await asyncio.sleep(0)

            async def playback_loop():
                """Queue -> ESP32, paced against a monotonic clock (no cumulative drift)."""
                nonlocal gate_until, active_out_rms
                next_t = 0.0
                last_bcast = 0.0
                while True:
                    item = await out_queue.get()
                    if item is None:
                        next_t = 0.0
                        active_out_rms = 0.0
                        if vision_coordinator.active_cameras:
                            spawn(vision_coordinator.broadcast_to_cameras({
                                "type": "speech_state", "speaking": False, "level": 0.0,
                            }))
                        continue

                    chunk, level, chunk_rms = item
                    now = loop.time()
                    if next_t < now:
                        next_t = now
                    await websocket.send_bytes(chunk)
                    active_out_rms = chunk_rms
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
                """ESP32 mic -> pre-roll + RMS VAD + adaptive Barge-In -> Gemini."""
                nonlocal gate_until, barge_in_discarding, barge_in_discard_deadline
                silence_ms = 0.0
                speaking_active = False
                barge_in_streak = 0
                pre_roll: deque[bytes] = deque(maxlen=3)  # ~96ms pre-speech buffer so word starts aren't clipped
                while True:
                    msg = await websocket.receive()
                    if msg["type"] == "websocket.disconnect":
                        logger.info("🔌 [WebSocket] ESP32 disconnected.")
                        return
                    pcm = msg.get("bytes")
                    if not pcm or len(pcm) < 64:
                        continue

                    rms, peak = calculate_rms(pcm)
                    speaker_active = (loop.time() < gate_until) or (not out_queue.empty())

                    if speaker_active and not speaking_active:
                        # Adaptive barge-in detection: reject speaker's own acoustic echo, trigger on louder human speech
                        echo_floor = max(BARGE_IN_RMS_THRESHOLD, active_out_rms * BARGE_IN_ECHO_RATIO)
                        if rms > echo_floor and peak > BARGE_IN_PEAK_THRESHOLD:
                            barge_in_streak += 1
                            if barge_in_streak >= BARGE_IN_CONSECUTIVE_FRAMES:
                                logger.info(
                                    f"⚡ [Barge-In] User interrupted Gemini "
                                    f"(rms={rms:.1f}, floor={echo_floor:.1f}, peak={peak})!"
                                )
                                barge_in_streak = 0
                                speaking_active = True
                                silence_ms = 0.0
                                if gemini_generating:
                                    barge_in_discarding = True
                                    barge_in_discard_deadline = loop.time() + 1.5
                                await flush_playback(notify_esp32=True)
                                for pre in pre_roll:
                                    await session.send_realtime_input(
                                        audio=types.Blob(data=clean_and_normalize_audio(pre), mime_type="audio/pcm;rate=16000")
                                    )
                                pre_roll.clear()
                                await session.send_realtime_input(
                                    audio=types.Blob(data=clean_and_normalize_audio(pcm), mime_type="audio/pcm;rate=16000")
                                )
                        else:
                            barge_in_streak = 0
                            pre_roll.append(pcm)
                        continue

                    barge_in_streak = 0
                    if rms > SILENCE_RMS_THRESHOLD and peak > SPEECH_PEAK_THRESHOLD:
                        if not speaking_active:
                            speaking_active = True
                            for pre in pre_roll:
                                await session.send_realtime_input(
                                    audio=types.Blob(data=clean_and_normalize_audio(pre), mime_type="audio/pcm;rate=16000")
                                )
                            pre_roll.clear()
                        silence_ms = 0.0
                        await session.send_realtime_input(
                            audio=types.Blob(data=clean_and_normalize_audio(pcm), mime_type="audio/pcm;rate=16000")
                        )
                    elif speaking_active:
                        silence_ms += len(pcm) / PCM_BYTES_PER_MS
                        await session.send_realtime_input(
                            audio=types.Blob(data=clean_and_normalize_audio(pcm), mime_type="audio/pcm;rate=16000")
                        )
                        if silence_ms >= END_OF_SPEECH_MS:
                            logger.info("⚡ [WebSocket] User finished speaking -> Triggering Gemini response!")
                            await session.send_realtime_input(audio_stream_end=True)
                            speaking_active = False
                            silence_ms = 0.0
                    else:
                        pre_roll.append(pcm)

            tasks = [
                asyncio.create_task(gemini_to_queue_loop(), name="gemini_to_queue"),
                asyncio.create_task(playback_loop(), name="playback"),
                asyncio.create_task(esp32_to_gemini_loop(), name="esp32_to_gemini"),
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

    except WebSocketDisconnect:
        logger.info("🔌 [WebSocket] ESP32 disconnected.")
    except Exception as e:
        logger.error(f"❌ [WebSocket] Session error: {e}", exc_info=True)
    finally:
        if registered:
            vision_coordinator.unregister_session(session)
        await vision_coordinator.broadcast_to_cameras({"type": "speaker_status", "speaker_connected": False})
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
                elif kind == "frame" and "data" in data:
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


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8008))
    logger.info(f"🚀 Starting server on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)
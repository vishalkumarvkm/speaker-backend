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
    OPENING_VISION_GREETING,
    OPENING_VOICE_GREETING,
    STAY_SILENT_TOOL,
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
SILENCE_RMS_THRESHOLD = float(os.getenv("SILENCE_RMS_THRESHOLD", "15.0"))
SPEECH_PEAK_THRESHOLD = int(os.getenv("SPEECH_PEAK_THRESHOLD", "60"))
END_OF_SPEECH_MS = int(os.getenv("END_OF_SPEECH_MS", "400"))
LIVE_TIMEOUT_SECONDS = float(os.getenv("LIVE_TIMEOUT_SECONDS", "10.0"))
ECHO_TAIL_SECONDS = float(os.getenv("ECHO_TAIL_SECONDS", "0.4"))
PLAYBACK_LEAD_SECONDS = float(os.getenv("PLAYBACK_LEAD_SECONDS", "0.06"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(2 * 1024 * 1024)))
MAX_FRAME_BYTES = int(os.getenv("MAX_FRAME_BYTES", str(3 * 1024 * 1024)))
WIFI_UI_PATH = os.getenv("WIFI_UI_PATH", os.path.join(BASE_DIR, "wifi_config_ui.html"))
CAMERA_UI_PATH = os.path.join(BASE_DIR, "camera.html")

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
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        tools=[STAY_SILENT_TOOL],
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


def calculate_rms(pcm: bytes) -> tuple[float, int]:
    """RMS level and peak amplitude of 16-bit PCM."""
    samples = _to_samples(pcm)
    if not samples:
        return 0.0, 0
    rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    peak = max(abs(s) for s in samples)
    return rms, peak


def scale_volume(pcm: bytes, scale: float = 0.4) -> bytes:
    """Scale output volume to avoid distortion on the small speaker."""
    if scale >= 1.0 or scale <= 0 or len(pcm) < 2:
        return pcm
    samples = _to_samples(pcm)
    return _to_bytes(array("h", (_clamp(int(s * scale)) for s in samples)))


def clean_and_normalize_audio(pcm: bytes) -> bytes:
    """Remove DC bias and lift very quiet signals without clipping."""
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


app = FastAPI(title="ESP32-S3 Gemini Live Real-Time Voicebot", lifespan=lifespan)

# Wildcard origins cannot be combined with credentials, so credentials are off.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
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

async def handle_tool_calls(session, tool_call):
    """Run every function call and answer them all in ONE tool response.

    Unknown tools (e.g. the stay-silent tool) still get an answer; otherwise
    Gemini waits forever for a response that never comes.
    """
    responses = []
    for fc in tool_call.function_calls:
        args = fc.args or {}
        try:
            if fc.name == "set_expression":
                mood = args.get("mood", "neutral")
                logger.info(f"🎭 [Expression] Switched UI face to: {mood}")
                spawn(vision_coordinator.broadcast_to_cameras({"type": "expression", "mood": mood}))
                result = {"result": "expression_updated", "mood": mood}
            elif fc.name == "remember_person":
                name = (args.get("name") or "").strip()
                logger.info(f"🪪 [Face] Enrolling person: {name}")
                result = await vision_coordinator.enroll_last_frame(name)
            elif fc.name == "forget_person":
                name = (args.get("name") or "").strip()
                logger.info(f"🗑️ [Face] Forgetting person: {name}")
                result = await vision_coordinator.forget_person(name)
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
    out_queue: asyncio.Queue = asyncio.Queue()   # items: (bytes, level) or None (= end of turn)
    gate_until = 0.0                              # mic is muted until this loop-time (echo gate)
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
                    rms, _ = calculate_rms(raw[off:off + OUT_CHUNK_BYTES])
                    out_queue.put_nowait((scaled[off:off + OUT_CHUNK_BYTES], round(min(1.0, rms / 5000.0), 2)))

            def flush_playback():
                while not out_queue.empty():
                    out_queue.get_nowait()
                out_queue.put_nowait(None)

            async def gemini_to_queue_loop():
                """Gemini -> transcripts / tool calls / playback queue."""
                while True:
                    async for response in session.receive():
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
                            chunk = sc.input_transcription.text
                            logger.info(f"🗣️ User: '{chunk}'")
                            turn_text = transcripts.append("user", chunk)
                            await vision_coordinator.broadcast_to_cameras({
                                "type": "transcript", "role": "user",
                                "text": turn_text.strip(), "time": time.strftime("%H:%M:%S"),
                            })

                        if sc.output_transcription and sc.output_transcription.text:
                            chunk = sc.output_transcription.text
                            if not any(m in chunk for m in NON_SPEECH_MARKERS):
                                logger.info(f"✨ Gemini: '{chunk}'")
                                turn_text = transcripts.append("gemini", chunk)
                                await vision_coordinator.broadcast_to_cameras({
                                    "type": "transcript", "role": "gemini",
                                    "text": turn_text.strip(), "time": time.strftime("%H:%M:%S"),
                                })

                        if sc.model_turn:
                            transcripts.close("user")
                            for part in sc.model_turn.parts:
                                if part.inline_data and part.inline_data.data:
                                    enqueue_audio(part.inline_data.data)

                        if sc.generation_complete or sc.turn_complete:
                            transcripts.close("gemini")
                            out_queue.put_nowait(None)
                    # receive() ends after each turn; yield briefly, then listen again
                    await asyncio.sleep(0.05)

            async def playback_loop():
                """Queue -> ESP32, paced against a monotonic clock (no cumulative drift)."""
                nonlocal gate_until
                next_t = 0.0
                last_bcast = 0.0
                while True:
                    item = await out_queue.get()
                    if item is None:
                        next_t = 0.0
                        if vision_coordinator.active_cameras:
                            spawn(vision_coordinator.broadcast_to_cameras({
                                "type": "speech_state", "speaking": False, "level": 0.0,
                            }))
                        continue

                    chunk, level = item
                    now = loop.time()
                    if next_t < now:
                        next_t = now
                    await websocket.send_bytes(chunk)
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
                """ESP32 mic -> simple RMS VAD -> Gemini."""
                silence_ms = 0.0
                speaking_active = False
                while True:
                    msg = await websocket.receive()
                    if msg["type"] == "websocket.disconnect":
                        logger.info("🔌 [WebSocket] ESP32 disconnected.")
                        return
                    pcm = msg.get("bytes")
                    if not pcm or len(pcm) < 64:
                        continue

                    # Echo gate: ignore the mic while the speaker is (or just was) playing.
                    if loop.time() < gate_until or not out_queue.empty():
                        speaking_active = False
                        silence_ms = 0.0
                        continue

                    rms, peak = calculate_rms(pcm)
                    if rms > SILENCE_RMS_THRESHOLD and peak > SPEECH_PEAK_THRESHOLD:
                        speaking_active = True
                        silence_ms = 0.0
                        await session.send_realtime_input(
                            audio=types.Blob(data=clean_and_normalize_audio(pcm), mime_type="audio/pcm;rate=16000")
                        )
                    elif speaking_active:
                        silence_ms += len(pcm) / PCM_BYTES_PER_MS
                        await session.send_realtime_input(
                            audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000")
                        )
                        if silence_ms >= END_OF_SPEECH_MS:
                            logger.info("⚡ [WebSocket] User finished speaking -> Triggering Gemini response!")
                            await session.send_realtime_input(audio_stream_end=True)
                            speaking_active = False
                            silence_ms = 0.0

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

async def call_gemini_live_http(pcm_16k_mono: bytes) -> tuple[bytes, str, str]:
    """Send one utterance, collect the full reply. Returns (pcm16k, model_text, user_text)."""
    user_parts: list[str] = []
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
                if sc.input_transcription and sc.input_transcription.text:
                    user_parts.append(sc.input_transcription.text)
                if sc.output_transcription and sc.output_transcription.text:
                    model_parts.append(sc.output_transcription.text)
                if sc.model_turn:
                    for part in sc.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            audio_parts.append(part.inline_data.data)
                if sc.generation_complete or sc.turn_complete:
                    return

        try:
            await asyncio.wait_for(collect(), timeout=LIVE_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            logger.warning("[HTTP] Gemini Live timed out; returning what was collected")

    user_text = "".join(user_parts).strip()
    model_text = "".join(model_parts).strip()
    pcm_out = resample_24k_to_16k(b"".join(audio_parts))
    return scale_volume(pcm_out, OUTPUT_VOLUME_SCALE), model_text, user_text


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
        pcm_out, model_text, user_text = await call_gemini_live_http(pcm_clean)
    except Exception as e:
        logger.error(f"HTTP Live error: {e}", exc_info=True)
        pcm_out, model_text, user_text = b"", "", ""

    if user_text:
        transcripts.append("user", user_text)
        transcripts.close("user")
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
            "X-User-Text": _header_text(user_text),
            "X-Gemini-Text": _header_text(model_text),
        },
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8008))
    logger.info(f"🚀 Starting server on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)
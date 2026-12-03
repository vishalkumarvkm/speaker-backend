import os
import io
import time
import wave
import math
import struct
import asyncio
import logging
import json
import base64
from collections import deque
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Response, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import aiohttp
import miniaudio
from google import genai
from google.genai import types

# Load .env file
load_dotenv(override=True)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("gemini-backend")

# Configuration
LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live")
VOICE_NAME = os.getenv("GEMINI_VOICE", "Aoede")  # Options: Aoede, Charon, Fenrir, Kore, Puck
OUTPUT_VOLUME_SCALE = float(os.getenv("OUTPUT_VOLUME_SCALE", "0.3"))
SILENCE_RMS_THRESHOLD = float(os.getenv("SILENCE_RMS_THRESHOLD", "15.0"))
LIVE_TIMEOUT_SECONDS = float(os.getenv("LIVE_TIMEOUT_SECONDS", "10.0"))
FACE_SERVICE_URL = os.getenv("FACE_SERVICE_URL", "http://127.0.0.1:8100")

from prompts import (
    ASSISTANT_SYSTEM_PROMPT,
    OPENING_VISION_GREETING,
    OPENING_VOICE_GREETING,
    STAY_SILENT_TOOL,
)
from vision import vision_coordinator

recent_transcripts = deque(maxlen=40)
active_speakers = set()

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Gemini Live Assistant Dashboard</title>
<style>
:root { --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0; --text: #0f172a; --muted: #64748b; --primary: #4f46e5; --accent: #7c3aed; --success: #059669; }
* { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
body { background: var(--bg); color: var(--text); padding: 24px; min-height: 100vh; }
.container { max-width: 900px; margin: 0 auto; }
.header { display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px; }
.logo-title { display: flex; align-items: center; gap: 12px; }
.logo-title h1 { font-size: 24px; font-weight: 700; background: linear-gradient(135deg, #4f46e5, #7c3aed); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.status-pill { display: flex; align-items: center; gap: 8px; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 600; background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
.pulse-dot { width: 8px; height: 8px; border-radius: 50%; background: #10b981; animation: pulse 2s infinite; }
@keyframes pulse { 0% { opacity: 1; transform: scale(1); } 50% { opacity: 0.4; transform: scale(1.3); } 100% { opacity: 1; transform: scale(1); } }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
.card-title { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); margin-bottom: 6px; }
.card-value { font-size: 18px; font-weight: 700; color: #0f172a; }
.chat-section { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
.chat-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 16px; border-bottom: 1px solid var(--border); padding-bottom: 12px; }
.chat-title { font-size: 16px; font-weight: 600; color: #0f172a; }
.chat-feed { display: flex; flex-direction: column; gap: 12px; max-height: 420px; overflow-y: auto; padding-right: 6px; }
.bubble { max-width: 80%; padding: 12px 16px; border-radius: 12px; font-size: 14px; line-height: 1.5; }
.bubble-user { align-self: flex-end; background: #e0e7ff; color: #1e1b4b; border-bottom-right-radius: 2px; }
.bubble-gemini { align-self: flex-start; background: #f8fafc; color: #0f172a; border: 1px solid var(--border); border-left: 3px solid var(--accent); border-bottom-left-radius: 2px; }
.bubble-meta { font-size: 11px; opacity: 0.7; margin-top: 4px; }
.setup-banner { background: linear-gradient(135deg, #eef2ff, #faf5ff); border: 1px solid #c7d2fe; border-radius: 12px; padding: 16px 20px; margin-bottom: 24px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; }
.btn-setup { background: var(--primary); color: #fff; padding: 8px 16px; border-radius: 8px; text-decoration: none; font-size: 13px; font-weight: 600; box-shadow: 0 2px 4px rgba(79, 70, 229, 0.2); }
.btn-setup:hover { opacity: 0.95; }
.empty-msg { text-align: center; color: var(--muted); padding: 40px 0; font-size: 14px; }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div class="logo-title">
      <h1>⚡ Gemini Live Assistant</h1>
    </div>
    <div class="status-pill">
      <div class="pulse-dot"></div>
      <span id="speaker-count">Live Relay Online</span>
    </div>
  </div>

  <div class="setup-banner" style="background: linear-gradient(135deg, #e0f2fe, #f0fdf4); border-color: #bae6fd;">
    <div>
      <strong style="color: #0369a1;">👀 Vision Eye: Laptop & Mobile Camera</strong>
      <div style="font-size:13px;color:var(--muted);margin-top:2px;">Turn your phone or laptop camera into the eyes of your ESP32 speaker. Point and ask questions in real time!</div>
    </div>
    <a href="/camera" class="btn-setup" style="background: #0284c7; box-shadow: 0 2px 4px rgba(2, 132, 199, 0.25);">Launch Camera Eyes 📷</a>
  </div>

  <div class="setup-banner">
    <div>
      <strong>Configure Speaker Wi-Fi & Settings</strong>
      <div style="font-size:13px;color:var(--muted);margin-top:2px;">If your Wi-Fi changes, connect to 'speaker' or open the setup portal.</div>
    </div>
    <a href="/wifi" class="btn-setup">Open Wi-Fi Setup Tool ↗</a>
  </div>

  <div class="grid">
    <div class="card">
      <div class="card-title">Live Model</div>
      <div class="card-value" id="model-val">gemini-3.8-live</div>
    </div>
    <div class="card">
      <div class="card-title">Camera Eye</div>
      <div class="card-value" id="cameras-online">0 Connected</div>
    </div>
    <div class="card">
      <div class="card-title">Active Voice</div>
      <div class="card-value" id="voice-val">Aoede</div>
    </div>
    <div class="card">
      <div class="card-title">Connected Speakers</div>
      <div class="card-value" id="speakers-online">0 Active</div>
    </div>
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
function updateTranscripts() {
  fetch('/api/transcripts')
    .then(r => r.json())
    .then(data => {
      var feed = document.getElementById('chatFeed');
      if (!data || data.length === 0) return;
      feed.innerHTML = '';
      data.forEach(item => {
        var b = document.createElement('div');
        b.className = 'bubble bubble-' + item.role;
        b.innerHTML = '<div>' + (item.role === 'user' ? '🗣️ ' : '✨ ') + item.text + '</div><div class="bubble-meta">' + item.time + '</div>';
        feed.appendChild(b);
      });
      feed.scrollTop = feed.scrollHeight;
    }).catch(e => console.log(e));

  fetch('/api/status')
    .then(r => r.json())
    .then(data => {
      document.getElementById('model-val').innerText = data.model;
      document.getElementById('voice-val').innerText = data.voice;
      document.getElementById('speakers-online').innerText = data.connected_speakers + ' Active';
      if (document.getElementById('cameras-online')) {
        document.getElementById('cameras-online').innerText = data.connected_cameras + ' Connected';
      }
    }).catch(e => console.log(e));
}
setInterval(updateTranscripts, 1000);
updateTranscripts();
</script>
</body>
</html>
"""

@asynccontextmanager
async def lifespan(app: FastAPI):
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key or gemini_key == "YOUR_GEMINI_API_KEY_HERE":
        logger.warning("⚠️  GEMINI_API_KEY is not set in backend/.env!")
    else:
        logger.info(
            f"✨ Gemini Live Voicebot Ready | Model: '{LIVE_MODEL}' | Voice: '{VOICE_NAME}' "
            f"| Modes: WebSocket (/ws/audio) & HTTP (/api/chat-audio) & Dashboard (/)"
        )
    yield

app = FastAPI(title="ESP32-S3 Gemini Live Real-Time Voicebot", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse)
def read_root():
    return HTMLResponse(content=DASHBOARD_HTML)

@app.get("/camera", response_class=HTMLResponse)
def camera_page():
    camera_path = os.path.join(os.path.dirname(__file__), "camera.html")
    if os.path.exists(camera_path):
        with open(camera_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h2>camera.html not found</h2>")

@app.get("/wifi", response_class=HTMLResponse)
def wifi_setup_page():
    ui_path = "/home/vishal_kumar/.gemini/antigravity/brain/8a184041-623b-4e16-8ac6-ca02a5794cbf/wifi_config_ui.html"
    if os.path.exists(ui_path):
        with open(ui_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h2>Wi-Fi UI not found</h2>")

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
        "http_endpoint": "/api/chat-audio"
    }

@app.get("/api/transcripts")
def get_transcripts():
    return list(recent_transcripts)

# ==============================================================================
# Helper Functions
# ==============================================================================

def calculate_rms(pcm_bytes: bytes) -> tuple[float, int]:
    """Calculates RMS audio level and peak amplitude for 16-bit signed PCM."""
    sample_count = len(pcm_bytes) // 2
    if sample_count == 0:
        return 0.0, 0
    samples = struct.unpack(f"{sample_count}h", pcm_bytes[:sample_count * 2])
    sum_sq = sum(s * s for s in samples)
    rms = math.sqrt(sum_sq / sample_count)
    peak = max(abs(s) for s in samples)
    return rms, peak

def scale_volume(pcm_bytes: bytes, scale: float = 0.4) -> bytes:
    """Scales output audio volume to prevent loud distortion on speaker."""
    if scale >= 1.0 or scale <= 0:
        return pcm_bytes
    count = len(pcm_bytes) // 2
    if count == 0:
        return pcm_bytes
    samples = struct.unpack(f"{count}h", pcm_bytes[:count * 2])
    scaled = [max(-32768, min(32767, int(s * scale))) for s in samples]
    return struct.pack(f"{count}h", *scaled)

def clean_and_normalize_audio(pcm_bytes: bytes) -> bytes:
    """Removes DC bias and ensures healthy signal amplitude without distorting."""
    sample_count = len(pcm_bytes) // 2
    if sample_count == 0:
        return pcm_bytes
    samples = list(struct.unpack(f"{sample_count}h", pcm_bytes[:sample_count * 2]))
    
    mean_val = int(sum(samples) / sample_count)
    samples = [s - mean_val for s in samples]
    
    peak = max(abs(s) for s in samples)
    if peak < 10:
        return pcm_bytes
    
    if peak < 12000:
        gain = min(6.0, 14000.0 / max(peak, 1))
        samples = [max(-32768, min(32767, int(s * gain))) for s in samples]
    else:
        samples = [max(-32768, min(32767, s)) for s in samples]
        
    return struct.pack(f"{sample_count}h", *samples)

def extract_pcm_from_wav(body: bytes) -> bytes:
    """Extracts raw 16-bit PCM bytes from a WAV payload or returns body if raw."""
    if body.startswith(b"RIFF"):
        data_pos = body.find(b"data")
        if data_pos != -1 and len(body) >= data_pos + 8:
            return body[data_pos + 8:]
        return body[44:]
    return body

# ==============================================================================
# FULL-DUPLEX WEBSOCKET ENDPOINT (Ultra-Low Latency Voicebot)
# ==============================================================================

@app.websocket("/ws/audio")
async def websocket_audio_endpoint(websocket: WebSocket):
    """
    Bidirectional streaming WebSocket between ESP32 and Gemini Live.
    ESP32 streams 16kHz Mono PCM chunks -> Server streams directly to Gemini Live.
    Gemini Live streams 24kHz PCM -> Server converts to 16kHz -> Streams to ESP32 speaker.
    Latency: < 400ms!
    """
    await websocket.accept()
    client_host = websocket.client.host if websocket.client else "unknown"
    active_speakers.add(client_host)
    logger.info(f"⚡ [WebSocket] ESP32 Speaker connected from {client_host}")

    api_key = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1alpha"})

    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE_NAME)
            )
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        tools=[STAY_SILENT_TOOL],
        system_instruction=types.Content(
            parts=[types.Part(text=ASSISTANT_SYSTEM_PROMPT)]
        ),
    )

    gemini_is_speaking = asyncio.Event()

    try:
        async with client.aio.live.connect(model=LIVE_MODEL, config=config) as session:
            logger.info("✨ [WebSocket] Connected to Gemini Live API session.")
            vision_coordinator.register_session(session)
            await vision_coordinator.broadcast_to_cameras({
                "type": "speaker_status",
                "speaker_connected": True,
                "speaker_ip": client_host
            })

            # Trigger opening greeting immediately when speaker connects
            opening_greeting = OPENING_VISION_GREETING if vision_coordinator.vision_enabled else OPENING_VOICE_GREETING
            await session.send_client_content(
                turns=types.Content(
                    role="user",
                    parts=[types.Part(text=f"[SYSTEM: Session started. Greet the user warmly right now using this exact vibe: \"{opening_greeting}\"]")]
                ),
                turn_complete=True,
            )

            async def gemini_to_esp32_loop():
                """Receives audio from Gemini Live across all conversation turns and streams to ESP32 speaker."""
                suppress_audio_this_turn = False
                current_user_turn = ""
                current_gemini_turn = ""
                last_speech_bcast = 0.0
                try:
                    while True:
                        async for response in session.receive():
                            if response.tool_call and response.tool_call.function_calls:
                                for fc in response.tool_call.function_calls:
                                    if fc.name == "stay_silent":
                                        suppress_audio_this_turn = True
                                        current_gemini_turn = ""
                                        logger.info(f"🤫 [Filter] Ignored room/multi-person speech: {fc.args}")
                                        await session.send_tool_response(
                                            function_responses=[
                                                types.FunctionResponse(
                                                    id=fc.id,
                                                    name=fc.name,
                                                    response={
                                                        "result": "silent_ok",
                                                        "instruction": "Stay completely silent. Do not generate any spoken audio for this turn."
                                                    }
                                                )
                                            ]
                                        )
                                    elif fc.name == "set_expression":
                                        mood = (fc.args or {}).get("mood", "neutral")
                                        logger.info(f"🎭 [Expression] Switched UI face to: {mood}")
                                        asyncio.create_task(vision_coordinator.broadcast_to_cameras({
                                            "type": "expression",
                                            "mood": mood
                                        }))
                                        await session.send_tool_response(
                                            function_responses=[
                                                types.FunctionResponse(
                                                    id=fc.id,
                                                    name=fc.name,
                                                    response={"result": "expression_updated", "mood": mood}
                                                )
                                            ]
                                        )
                                    elif fc.name == "remember_person":
                                        person_name = ((fc.args or {}).get("name") or "").strip()
                                        logger.info(f"🪪 [Face] Enrolling person: {person_name}")
                                        enroll_res = await vision_coordinator.enroll_last_frame(person_name)
                                        await session.send_tool_response(
                                            function_responses=[
                                                types.FunctionResponse(
                                                    id=fc.id,
                                                    name=fc.name,
                                                    response=enroll_res
                                                )
                                            ]
                                        )
                                    elif fc.name == "forget_person":
                                        person_name = ((fc.args or {}).get("name") or "").strip()
                                        logger.info(f"🗑️ [Face] Forgetting person: {person_name}")
                                        forget_res = await vision_coordinator.forget_person(person_name)
                                        await session.send_tool_response(
                                            function_responses=[
                                                types.FunctionResponse(
                                                    id=fc.id,
                                                    name=fc.name,
                                                    response=forget_res
                                                )
                                            ]
                                        )
                                continue

                            sc = response.server_content
                            if sc:
                                if sc.input_transcription and sc.input_transcription.text:
                                    chunk_txt = sc.input_transcription.text
                                    current_user_turn = f"{current_user_turn}{chunk_txt}"
                                    logger.info(f"🗣️ User: '{chunk_txt}'")
                                    recent_transcripts.append({
                                        "role": "user",
                                        "text": chunk_txt,
                                        "time": time.strftime("%H:%M:%S")
                                    })
                                    await vision_coordinator.broadcast_to_cameras({
                                        "type": "transcript",
                                        "role": "user",
                                        "text": current_user_turn.strip(),
                                        "time": time.strftime("%H:%M:%S")
                                    })

                                if sc.output_transcription and sc.output_transcription.text and not suppress_audio_this_turn:
                                    out_text = sc.output_transcription.text
                                    if "<no" not in out_text and "speech>" not in out_text and "{pause}" not in out_text:
                                        current_gemini_turn = f"{current_gemini_turn}{out_text}"
                                        logger.info(f"✨ Gemini: '{out_text}'")
                                        recent_transcripts.append({
                                            "role": "gemini",
                                            "text": out_text,
                                            "time": time.strftime("%H:%M:%S")
                                        })
                                        await vision_coordinator.broadcast_to_cameras({
                                            "type": "transcript",
                                            "role": "gemini",
                                            "text": current_gemini_turn.strip(),
                                            "time": time.strftime("%H:%M:%S")
                                        })

                                if sc.model_turn and not suppress_audio_this_turn:
                                    gemini_is_speaking.set()
                                    current_user_turn = ""
                                    for part in sc.model_turn.parts:
                                        if part.inline_data and part.inline_data.data:
                                            # Resample 24kHz to 16kHz PCM for ESP32 DAC
                                            pcm_16k = miniaudio.convert_frames(
                                                miniaudio.SampleFormat.SIGNED16, 1, 24000, part.inline_data.data,
                                                miniaudio.SampleFormat.SIGNED16, 1, 16000
                                            )
                                            raw_pcm = bytes(pcm_16k)
                                            scaled_pcm = scale_volume(raw_pcm, OUTPUT_VOLUME_SCALE)
                                            # Stream paced chunks (1024 bytes = 512 samples = 32ms audio at 16kHz)
                                            # Pacing delay 31ms matches real-time playback to keep ESP32 ringbuffer stable
                                            CHUNK_SIZE = 1024
                                            for offset in range(0, len(scaled_pcm), CHUNK_SIZE):
                                                chunk = scaled_pcm[offset:offset + CHUNK_SIZE]
                                                await websocket.send_bytes(chunk)
                                                now = time.time()
                                                if now - last_speech_bcast >= 0.10 and vision_coordinator.active_cameras:
                                                    last_speech_bcast = now
                                                    raw_slice = raw_pcm[offset:offset + CHUNK_SIZE]
                                                    rms, _ = calculate_rms(raw_slice)
                                                    level = round(min(1.0, rms / 5000.0), 2)
                                                    asyncio.create_task(vision_coordinator.broadcast_to_cameras({
                                                        "type": "speech_state",
                                                        "speaking": True,
                                                        "level": level
                                                    }))
                                                await asyncio.sleep(0.031)

                                if sc.generation_complete or sc.turn_complete:
                                    suppress_audio_this_turn = False
                                    current_gemini_turn = ""
                                    async def delayed_clear():
                                        await asyncio.sleep(0.4)
                                        gemini_is_speaking.clear()
                                        await vision_coordinator.broadcast_to_cameras({
                                            "type": "speech_state",
                                            "speaking": False,
                                            "level": 0.0
                                        })
                                    asyncio.create_task(delayed_clear())
                        # Yield briefly so the event loop can process incoming mic packets between turns
                        await asyncio.sleep(0.05)
                except asyncio.CancelledError:
                    pass
                except Exception as err:
                    logger.error(f"[WebSocket] Gemini receive loop error: {err}")

            async def esp32_to_gemini_loop():
                """Receives audio chunks from ESP32 mic and streams to Gemini Live."""
                silence_count = 0
                speaking_active = False

                try:
                    while True:
                        pcm_chunk = await websocket.receive_bytes()
                        if not pcm_chunk or len(pcm_chunk) < 64:
                            continue

                        # Echo gate: when Gemini is speaking, don't feed speaker audio back into mic
                        if gemini_is_speaking.is_set():
                            continue

                        # RMS Voice Activity Detection
                        rms, peak = calculate_rms(pcm_chunk)

                        if rms > SILENCE_RMS_THRESHOLD and peak > 60:
                            speaking_active = True
                            silence_count = 0
                            # Clean and stream chunk
                            clean_chunk = clean_and_normalize_audio(pcm_chunk)
                            await session.send_realtime_input(
                                audio=types.Blob(data=clean_chunk, mime_type="audio/pcm;rate=16000")
                            )
                        elif speaking_active:
                            # Stream trailing silence
                            silence_count += 1
                            await session.send_realtime_input(
                                audio=types.Blob(data=pcm_chunk, mime_type="audio/pcm;rate=16000")
                            )
                            # After ~400ms of quiet (about 12 chunks of 32ms), finalize turn
                            if silence_count >= 12:
                                logger.info("⚡ [WebSocket] User finished speaking -> Triggering Gemini response!")
                                await session.send_realtime_input(audio_stream_end=True)
                                speaking_active = False
                                silence_count = 0

                except WebSocketDisconnect:
                    logger.info("🔌 [WebSocket] ESP32 disconnected.")
                except asyncio.CancelledError:
                    pass
                except Exception as err:
                    logger.error(f"[WebSocket] ESP32 receive error: {err}")

            # Run both streaming loops simultaneously
            task_g2e = asyncio.create_task(gemini_to_esp32_loop(), name="gemini_to_esp32")
            task_e2g = asyncio.create_task(esp32_to_gemini_loop(), name="esp32_to_gemini")

            done, pending = await asyncio.wait(
                [task_g2e, task_e2g],
                return_when=asyncio.FIRST_COMPLETED
            )
            for t in done:
                if t.exception():
                    logger.error(f"❌ [WebSocket] Task '{t.get_name()}' failed with: {t.exception()}")
                else:
                    logger.info(f"ℹ️ [WebSocket] Task '{t.get_name()}' completed.")
            for t in pending:
                t.cancel()

    except Exception as e:
        logger.error(f"❌ [WebSocket] Session error: {e}", exc_info=True)
    finally:
        vision_coordinator.unregister_session(session if 'session' in locals() else None)
        await vision_coordinator.broadcast_to_cameras({
            "type": "speaker_status",
            "speaker_connected": False
        })
        active_speakers.discard(client_host)
        logger.info("🔒 [WebSocket] Connection closed.")

# ==============================================================================
# WEBSOCKET ENDPOINT: CAMERA EYE (Real-Time Vision Stream)
# ==============================================================================

@app.websocket("/ws/camera")
async def websocket_camera_endpoint(websocket: WebSocket):
    """
    Receives live camera frames (JPEG) from laptop or phone camera.
    Instantly forwards them to active Gemini Live session so Gemini can 'see'.
    """
    await websocket.accept()
    client_host = websocket.client.host if websocket.client else "unknown"
    vision_coordinator.active_cameras.add(websocket)
    logger.info(f"👀 [Vision] Camera Eye connected from {client_host}")

    # Send initial state
    await websocket.send_text(json.dumps({
        "type": "init",
        "speaker_connected": vision_coordinator.session is not None,
        "vision_enabled": vision_coordinator.vision_enabled,
        "model": LIVE_MODEL
    }))

    try:
        while True:
            message = await websocket.receive()
            if "bytes" in message and message["bytes"]:
                jpeg_bytes = message["bytes"]
                sent = await vision_coordinator.forward_video_frame(jpeg_bytes)
                await websocket.send_text(json.dumps({
                    "type": "ack",
                    "frames_count": vision_coordinator.frame_count,
                    "delivered_to_gemini": sent
                }))
            elif "text" in message and message["text"]:
                try:
                    data = json.loads(message["text"])
                    if data.get("type") == "mode":
                        enabled = bool(data.get("vision_enabled", False))
                        await vision_coordinator.set_vision_mode(enabled)
                        await websocket.send_text(json.dumps({
                            "type": "mode_ack",
                            "vision_enabled": vision_coordinator.vision_enabled,
                            "agent_mode": "vision" if vision_coordinator.vision_enabled else "voice"
                        }))
                    elif data.get("type") == "frame" and "data" in data:
                        if not vision_coordinator.vision_enabled:
                            await vision_coordinator.set_vision_mode(True)
                        raw_b64 = data["data"]
                        if "," in raw_b64:
                            raw_b64 = raw_b64.split(",")[1]
                        jpeg_bytes = base64.b64decode(raw_b64)
                        sent = await vision_coordinator.forward_video_frame(jpeg_bytes)
                        await websocket.send_text(json.dumps({
                            "type": "ack",
                            "frames_count": vision_coordinator.frame_count,
                            "delivered_to_gemini": sent
                        }))
                except Exception as ex:
                    logger.debug(f"[Vision] Frame parse error: {ex}")
    except WebSocketDisconnect:
        logger.info(f"👀 [Vision] Camera Eye disconnected from {client_host}")
    except Exception as e:
        logger.error(f"❌ [Vision] Camera WebSocket error: {e}")
    finally:
        vision_coordinator.active_cameras.discard(websocket)
        if not vision_coordinator.active_cameras:
            await vision_coordinator.set_vision_mode(False)

# ==============================================================================
# HTTP POST ENDPOINT (Backwards-Compatible with HTTP firmware)
# ==============================================================================

async def call_gemini_live_http(pcm_16k_mono: bytes) -> tuple[bytes, str, str]:
    api_key = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1alpha"})

    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE_NAME)
            )
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        tools=[STAY_SILENT_TOOL],
        system_instruction=types.Content(
            parts=[types.Part(text=ASSISTANT_SYSTEM_PROMPT)]
        ),
    )

    async with client.aio.live.connect(model=LIVE_MODEL, config=config) as session:
        await session.send_client_content(
            turns=[
                types.Content(
                    role="user",
                    parts=[types.Part.from_bytes(data=pcm_16k_mono, mime_type="audio/pcm;rate=16000")]
                )
            ],
            turn_complete=True
        )

        user_transcript_parts = []
        model_transcript_parts = []
        audio_24k_parts = []

        try:
            while True:
                resp = await asyncio.wait_for(session.receive().__anext__(), timeout=LIVE_TIMEOUT_SECONDS)
                sc = resp.server_content
                if sc:
                    if sc.input_transcription and sc.input_transcription.text:
                        user_transcript_parts.append(sc.input_transcription.text)
                    if sc.output_transcription and sc.output_transcription.text:
                        model_transcript_parts.append(sc.output_transcription.text)
                    if sc.model_turn:
                        for part in sc.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                audio_24k_parts.append(part.inline_data.data)
                    if sc.generation_complete or sc.turn_complete:
                        break
        except asyncio.TimeoutError:
            if not audio_24k_parts:
                return b"", "", ""

        user_text = "".join(user_transcript_parts).strip()
        model_text = "".join(model_transcript_parts).strip()
        raw_24k_pcm = b"".join(audio_24k_parts)

        if not raw_24k_pcm:
            return b"", model_text, user_text

        pcm_16k_out = miniaudio.convert_frames(
            miniaudio.SampleFormat.SIGNED16, 1, 24000, raw_24k_pcm,
            miniaudio.SampleFormat.SIGNED16, 1, 16000
        )
        scaled_pcm_out = scale_volume(bytes(pcm_16k_out), OUTPUT_VOLUME_SCALE)
        return scaled_pcm_out, model_text, user_text

@app.post("/api/chat-audio")
async def chat_audio(request: Request):
    body = await request.body()
    if not body or len(body) < 100:
        raise HTTPException(status_code=400, detail="Audio body too short")

    pcm_16k_raw = extract_pcm_from_wav(body)
    rms, peak = calculate_rms(pcm_16k_raw)

    if rms < SILENCE_RMS_THRESHOLD and peak < 50:
        return Response(content=b"", media_type="application/octet-stream", headers={"X-Gemini-Status": "Silence"})

    pcm_16k_clean = clean_and_normalize_audio(pcm_16k_raw)
    try:
        pcm_output, model_transcript, user_transcript = await call_gemini_live_http(pcm_16k_clean)
    except Exception as e:
        logger.error(f"HTTP Live error: {e}")
        pcm_output = b""
        model_transcript = ""
        user_transcript = ""

    return Response(
        content=pcm_output,
        media_type="application/octet-stream",
        headers={
            "X-Gemini-Model": LIVE_MODEL,
            "X-Gemini-Voice": VOICE_NAME,
            "X-User-Text": user_transcript.replace("\n", " "),
            "X-Gemini-Text": model_transcript.replace("\n", " "),
            "Content-Length": str(len(pcm_output))
        }
    )

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8008))
    logger.info(f"🚀 Starting server on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)

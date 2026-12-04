# Pravakta Speaker Backend

Real-time voice + live vision backend connecting an ESP32-S3 smart speaker (`/ws/audio`) and camera client (`/ws/camera`) to the Gemini Live API, with local InsightFace recognition.

## Architecture

- `server.py` — FastAPI server (port `8008`) for ESP32 PCM16 audio streaming, camera frame relay, and live transcripts
- `vision.py` — `VisionCoordinator` managing live video frames and per-frame face verification
- `prompts.py` — Pravakta persona, Hindi-default language rules, and Gemini Live tool declarations
- `face-service/app.py` — Local InsightFace (`buffalo_sc`) service (port `8100` internal) storing embeddings in `face-service/face_data/faces.json`

## Quick Start (Docker)

1. Create `.env` from the template:
   ```bash
   cp .env.example .env
   ```
   Set `GEMINI_API_KEY` inside `.env`.

2. Build and start:
   ```bash
   docker compose up -d --build
   ```

3. Verify health:
   ```bash
   curl -s http://127.0.0.1:8008/healthz
   curl -s http://127.0.0.1:8008/api/status
   ```

## Endpoints

| Endpoint | Description |
|---|---|
| `GET /healthz` | Liveness & API key check |
| `GET /api/status` | Live model, voice, connected speakers/cameras, vision mode |
| `GET /api/transcripts` | Recent user & Gemini conversation turns |
| `WS /ws/audio` | Full-duplex 16 kHz mono PCM16 audio for ESP32-S3 |
| `WS /ws/camera` | Live JPEG camera frames & expression/face events |
| `POST /api/chat-audio` | One-shot WAV/PCM HTTP endpoint |

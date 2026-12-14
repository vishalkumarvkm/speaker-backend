import asyncio
import json
import logging
import os
import time

from google.genai import types

logger = logging.getLogger("gemini-backend")

VIDEO_MIN_INTERVAL = float(os.getenv("VIDEO_MIN_INTERVAL", "1.0"))  # cap video frames sent to Gemini to 1 FPS


class VisionCoordinator:
    def __init__(self):
        self.session = None
        self.active_cameras = set()
        self.last_frame_bytes = None
        self.frame_count = 0
        self.last_frame_time = 0.0
        self.vision_enabled = False
        self._last_video_sent = 0.0

    async def close(self):
        """Call on app shutdown."""
        return

    async def _notify_session(self, note: str, label: str):
        """Send a [SYSTEM: ...] note to Gemini without ending the user's turn."""
        if not self.session:
            return
        try:
            await self.session.send_client_content(
                turns=types.Content(role="user", parts=[types.Part(text=note)]),
                turn_complete=False,
            )
        except Exception as e:
            logger.debug(f"[{label}] Could not notify active session: {e}")

    def register_session(self, session):
        self.session = session
        logger.info(
            f"✨ [Vision] Registered active Gemini Live session (mode={'VISION' if self.vision_enabled else 'VOICE'})."
        )

    def unregister_session(self, session):
        if session is None or self.session is session:
            self.session = None
            logger.info("🔒 [Vision] Unregistered Gemini Live session.")

    async def set_vision_mode(self, enabled: bool):
        if self.vision_enabled == enabled:
            return
        self.vision_enabled = enabled
        if not enabled:
            self.last_frame_bytes = None
        logger.info(f"🔄 [Agent Mode] Switched to {'VISION AGENT (Camera ON)' if enabled else 'VOICE AGENT (Camera OFF)'}")

        note = (
            "[SYSTEM: Camera is now ON. You are now acting as a Vision + Voice Agent. Use the live camera frames to answer what you see.]"
            if enabled
            else "[SYSTEM: Camera is now OFF. You are now acting strictly as a Voice-Only Agent. Do not reference or mention any earlier camera images.]"
        )
        await self._notify_session(note, "Agent Mode")

    async def forward_video_frame(self, frame_bytes: bytes) -> bool:
        if not self.vision_enabled:
            return False

        self.last_frame_bytes = frame_bytes
        self.frame_count += 1
        self.last_frame_time = time.time()

        if not self.session:
            return False

        now = time.monotonic()
        if VIDEO_MIN_INTERVAL > 0 and now - self._last_video_sent < VIDEO_MIN_INTERVAL:
            return False
        try:
            await self.session.send_realtime_input(
                video=types.Blob(data=frame_bytes, mime_type="image/jpeg")
            )
            self._last_video_sent = now
            return True
        except Exception as e:
            logger.error(f"❌ [Vision] Error sending frame to Gemini: {e}")
            return False

    async def broadcast_to_cameras(self, message: dict):
        if not self.active_cameras:
            return
        payload = json.dumps(message)
        targets = list(self.active_cameras)
        results = await asyncio.gather(*(ws.send_text(payload) for ws in targets), return_exceptions=True)
        for ws, result in zip(targets, results):
            if isinstance(result, Exception):
                self.active_cameras.discard(ws)


vision_coordinator = VisionCoordinator()

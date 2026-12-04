import asyncio
import json
import logging
import os
import re
import time
from urllib.parse import quote

import aiohttp
from google.genai import types

logger = logging.getLogger("gemini-backend")

FACE_SERVICE_URL = os.getenv("FACE_SERVICE_URL", "http://127.0.0.1:8100").rstrip("/")
FACE_MIN_INTERVAL = float(os.getenv("FACE_MIN_INTERVAL", "0.8"))       # min seconds between checks while searching
FACE_RECOGNIZED_INTERVAL = float(os.getenv("FACE_RECOGNIZED_INTERVAL", "2.5"))  # slower cadence once someone is recognized
FACE_BACKOFF_SECONDS = float(os.getenv("FACE_BACKOFF_SECONDS", "5"))   # pause after the face service fails
FACE_RECOGNIZE_TIMEOUT = float(os.getenv("FACE_RECOGNIZE_TIMEOUT", "3"))
FACE_ADMIN_TIMEOUT = float(os.getenv("FACE_ADMIN_TIMEOUT", "10"))      # enroll / forget can be slower
ENROLL_MAX_FRAME_AGE = float(os.getenv("ENROLL_MAX_FRAME_AGE", "5"))   # don't enroll from a stale frame
VIDEO_MIN_INTERVAL = float(os.getenv("VIDEO_MIN_INTERVAL", "1.0"))     # cap video frames sent to Gemini to 1 FPS
EMPTY_FRAMES_BEFORE_CLEAR = 4
STABLE_FRAMES_BEFORE_NOTIFY = 2

_NAME_STRIP = re.compile(r"[\[\]{}<>\r\n\t]")


def clean_name(name) -> str:
    """Names end up inside [SYSTEM: ...] notes and URLs, so strip anything that could break out."""
    return _NAME_STRIP.sub("", str(name or "")).strip()[:40]


class VisionCoordinator:
    def __init__(self):
        self.session = None
        self.active_cameras = set()
        self.last_frame_bytes = None
        self.frame_count = 0
        self.last_frame_time = 0.0
        self.vision_enabled = False

        # Face recognition state
        self._face_task: asyncio.Task | None = None
        self._face_pending_frame = None
        self._face_backoff_until = 0.0
        self._last_face_check = 0.0
        self._candidate_key = None
        self._candidate_streak = 0
        self._empty_streak = 0
        self.recognized_names: list[str] = []
        self.unknown_face_count = 0

        self._last_video_sent = 0.0
        self._http_session: aiohttp.ClientSession | None = None

    # ------------------------------------------------------------------ infra

    async def _get_http_session(self) -> aiohttp.ClientSession:
        if self._http_session is None or self._http_session.closed:
            self._http_session = aiohttp.ClientSession()
        return self._http_session

    async def close(self):
        """Call on app shutdown."""
        if self._face_task and not self._face_task.done():
            self._face_task.cancel()
            await asyncio.gather(self._face_task, return_exceptions=True)
        if self._http_session and not self._http_session.closed:
            await self._http_session.close()

    def _reset_face_state(self):
        self._candidate_key = None
        self._candidate_streak = 0
        self._empty_streak = 0
        self.recognized_names = []
        self.unknown_face_count = 0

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

    async def _broadcast_faces(self):
        await self.broadcast_to_cameras({
            "type": "face_recognition",
            "known_names": self.recognized_names,
            "unknown_count": self.unknown_face_count,
        })

    # --------------------------------------------------------------- sessions

    def register_session(self, session):
        self.session = session
        self._reset_face_state()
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
            self._face_pending_frame = None
            self._reset_face_state()
            await self._broadcast_faces()
        logger.info(f"🔄 [Agent Mode] Switched to {'VISION AGENT (Camera ON)' if enabled else 'VOICE AGENT (Camera OFF)'}")

        note = (
            "[SYSTEM: Camera is now ON. You are now acting as a Vision + Voice Agent. Use the live camera frames to answer what you see.]"
            if enabled
            else "[SYSTEM: Camera is now OFF. You are now acting strictly as a Voice-Only Agent. Do not reference or mention any earlier camera images.]"
        )
        await self._notify_session(note, "Agent Mode")

    # ------------------------------------------------------ face recognition

    async def _face_loop(self):
        """Single worker: always checks the newest frame, never queues stale ones."""
        while self.vision_enabled:
            frame = self._face_pending_frame
            if frame is None:
                return
            self._face_pending_frame = None

            interval = FACE_RECOGNIZED_INTERVAL if self.recognized_names else FACE_MIN_INTERVAL
            wait = max(
                self._face_backoff_until - time.monotonic(),
                self._last_face_check + interval - time.monotonic(),
            )
            if wait > 0:
                await asyncio.sleep(wait)
                frame = self._face_pending_frame or frame   # prefer a fresher frame
                self._face_pending_frame = None

            self._last_face_check = time.monotonic()
            await self._verify_face_frame(frame)

    async def _verify_face_frame(self, frame_bytes: bytes):
        try:
            http = await self._get_http_session()
            form = aiohttp.FormData()
            form.add_field("file", frame_bytes, filename="frame.jpg", content_type="image/jpeg")
            async with http.post(
                f"{FACE_SERVICE_URL}/recognize", data=form,
                timeout=aiohttp.ClientTimeout(total=FACE_RECOGNIZE_TIMEOUT),
            ) as resp:
                if resp.status != 200:
                    logger.debug(f"[Face] Recognition service returned HTTP {resp.status}")
                    self._face_backoff_until = time.monotonic() + FACE_BACKOFF_SECONDS
                    return
                data = await resp.json(content_type=None)
        except Exception as e:
            logger.debug(f"[Face] Recognition service unreachable: {e}")
            self._face_backoff_until = time.monotonic() + FACE_BACKOFF_SECONDS
            return

        known_names = sorted(n for n in (clean_name(x) for x in (data.get("known_names") or [])) if n)
        unknown_count = int(data.get("unknown_count") or 0)

        # Nobody in frame: only clear state after several empty frames (avoids flicker).
        if not known_names and unknown_count == 0:
            self._candidate_key = None
            self._candidate_streak = 0
            self._empty_streak += 1
            if self._empty_streak >= EMPTY_FRAMES_BEFORE_CLEAR and (self.recognized_names or self.unknown_face_count > 0):
                self.recognized_names = []
                self.unknown_face_count = 0
                await self._broadcast_faces()
            return

        self._empty_streak = 0
        key = (tuple(known_names), 1 if unknown_count > 0 else 0)
        if key == self._candidate_key:
            self._candidate_streak += 1
        else:
            self._candidate_key = key
            self._candidate_streak = 1

        # Debounce: the same result must be seen on consecutive frames.
        if self._candidate_streak < STABLE_FRAMES_BEFORE_NOTIFY:
            return
        if key == (tuple(self.recognized_names), 1 if self.unknown_face_count > 0 else 0):
            return

        self.recognized_names = known_names
        self.unknown_face_count = unknown_count
        logger.info(f"🪪 [Face] Verified frame -> known={known_names}, unknown={unknown_count}")
        await self._broadcast_faces()

        if known_names and unknown_count > 0:
            note = (
                f"[SYSTEM: Recognized person(s) in front of camera: {', '.join(known_names)}, "
                f"plus {unknown_count} unrecognized person(s). Address the recognized person(s) naturally by name.]"
            )
        elif known_names:
            note = (
                f"[SYSTEM: Recognized person(s) in front of camera: {', '.join(known_names)}. "
                f"Address them naturally by name if appropriate.]"
            )
        else:
            note = (
                "[SYSTEM: Unrecognized person in front of camera (not yet saved in face memory). "
                "Do not call them by any previous person's name.]"
            )
        await self._notify_session(note, "Face")

    async def enroll_last_frame(self, name: str) -> dict:
        name = clean_name(name)
        if not name:
            return {"status": "error", "message": "A name is required to remember someone."}
        if not self.vision_enabled or not self.last_frame_bytes:
            return {"status": "no_camera", "message": "Camera is off or no frame is available yet."}
        if time.time() - self.last_frame_time > ENROLL_MAX_FRAME_AGE:
            return {"status": "no_camera", "message": "The last camera frame is too old. Ask the person to face the camera."}
        try:
            http = await self._get_http_session()
            form = aiohttp.FormData()
            form.add_field("name", name)
            form.add_field("file", self.last_frame_bytes, filename="enroll.jpg", content_type="image/jpeg")
            async with http.post(
                f"{FACE_SERVICE_URL}/enroll", data=form,
                timeout=aiohttp.ClientTimeout(total=FACE_ADMIN_TIMEOUT),
            ) as resp:
                data = await resp.json(content_type=None)
            if isinstance(data, dict) and data.get("status") == "enrolled":
                enrolled = clean_name(data.get("name", name)) or name
                if enrolled not in self.recognized_names:
                    self.recognized_names = sorted(self.recognized_names + [enrolled])
                await self._broadcast_faces()
            return data
        except Exception as e:
            logger.error(f"❌ [Face] Enroll error: {e}")
            return {"status": "error", "message": str(e)}

    async def forget_person(self, name: str) -> dict:
        name = clean_name(name)
        if not name:
            return {"status": "error", "message": "A name is required to forget someone."}
        try:
            http = await self._get_http_session()
            # Percent-encode the name so it can't alter the URL path (spaces, '/', '..', '?').
            async with http.delete(
                f"{FACE_SERVICE_URL}/faces/{quote(name, safe='')}",
                timeout=aiohttp.ClientTimeout(total=FACE_ADMIN_TIMEOUT),
            ) as resp:
                data = await resp.json(content_type=None)
            if isinstance(data, dict) and data.get("status") == "deleted":
                deleted = clean_name(data.get("name", name)) or name
                self.recognized_names = [n for n in self.recognized_names if n.lower() != deleted.lower()]
                await self._broadcast_faces()
            return data
        except Exception as e:
            logger.error(f"❌ [Face] Delete error: {e}")
            return {"status": "error", "message": str(e)}

    # ------------------------------------------------------------------ video

    async def forward_video_frame(self, frame_bytes: bytes) -> bool:
        if not self.vision_enabled:
            return False

        self.last_frame_bytes = frame_bytes
        self.frame_count += 1
        self.last_frame_time = time.time()

        # Hand the newest frame to the single face worker (no task per frame).
        self._face_pending_frame = frame_bytes
        if self._face_task is None or self._face_task.done():
            self._face_task = asyncio.create_task(self._face_loop(), name="face_loop")

        if not self.session:
            return False

        now = time.monotonic()
        if VIDEO_MIN_INTERVAL > 0 and now - self._last_video_sent < VIDEO_MIN_INTERVAL:
            return False   # throttled: frame is still kept for face checks / enrollment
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
        # Send concurrently so one slow client can't stall the rest (or the audio loop).
        results = await asyncio.gather(*(ws.send_text(payload) for ws in targets), return_exceptions=True)
        for ws, result in zip(targets, results):
            if isinstance(result, Exception):
                self.active_cameras.discard(ws)


vision_coordinator = VisionCoordinator()
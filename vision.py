import asyncio
import json
import logging
import os
import time

import aiohttp
from google.genai import types

logger = logging.getLogger("gemini-backend")
FACE_SERVICE_URL = os.getenv("FACE_SERVICE_URL", "http://127.0.0.1:8100")


class VisionCoordinator:
    def __init__(self):
        self.session = None
        self.active_cameras = set()
        self.last_frame_bytes = None
        self.frame_count = 0
        self.last_frame_time = 0.0
        self.vision_enabled = False
        # Per-frame face recognition state
        self._face_in_flight = False
        self._face_pending_frame = None
        self._candidate_key = None
        self._candidate_streak = 0
        self._empty_streak = 0
        self.recognized_names = []
        self.unknown_face_count = 0
        self._http_session = None

    async def _get_http_session(self) -> aiohttp.ClientSession:
        if self._http_session is None or self._http_session.closed:
            timeout = aiohttp.ClientTimeout(total=3.0)
            self._http_session = aiohttp.ClientSession(timeout=timeout)
        return self._http_session

    def _reset_face_state(self):
        self._candidate_key = None
        self._candidate_streak = 0
        self._empty_streak = 0
        self.recognized_names = []
        self.unknown_face_count = 0

    def register_session(self, session):
        self.session = session
        self._reset_face_state()
        logger.info(
            f"✨ [Vision] Registered active Gemini Live session (mode={'VISION' if self.vision_enabled else 'VOICE'})."
        )

    def unregister_session(self, session):
        if self.session == session:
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
            await self.broadcast_to_cameras({
                "type": "face_recognition",
                "known_names": [],
                "unknown_count": 0,
            })
        logger.info(f"🔄 [Agent Mode] Switched to {'VISION AGENT (Camera ON)' if enabled else 'VOICE AGENT (Camera OFF)'}")

        if self.session:
            try:
                note = (
                    "[SYSTEM: Camera is now ON. You are now acting as a Vision + Voice Agent. Use the live camera frames to answer what you see.]"
                    if enabled
                    else "[SYSTEM: Camera is now OFF. You are now acting strictly as a Voice-Only Agent. Do not reference or mention any earlier camera images.]"
                )
                await self.session.send_client_content(
                    turns=types.Content(role="user", parts=[types.Part(text=note)]),
                    turn_complete=False,
                )
            except Exception as e:
                logger.debug(f"[Agent Mode] Could not notify active session: {e}")

    async def _schedule_face_check(self, frame_bytes: bytes):
        if self._face_in_flight:
            self._face_pending_frame = frame_bytes
            return
        self._face_in_flight = True
        current_frame = frame_bytes
        try:
            while current_frame is not None and self.vision_enabled:
                self._face_pending_frame = None
                await self._verify_face_frame(current_frame)
                current_frame = self._face_pending_frame
        finally:
            self._face_in_flight = False

    async def _verify_face_frame(self, frame_bytes: bytes):
        try:
            http = await self._get_http_session()
            form = aiohttp.FormData()
            form.add_field("file", frame_bytes, filename="frame.jpg", content_type="image/jpeg")
            async with http.post(f"{FACE_SERVICE_URL}/recognize", data=form) as resp:
                if resp.status != 200:
                    return
                data = await resp.json()
        except Exception as e:
            logger.debug(f"[Face] Recognition service unreachable: {e}")
            return

        known_names = sorted(data.get("known_names") or [])
        unknown_count = int(data.get("unknown_count") or 0)

        if not known_names and unknown_count == 0:
            self._candidate_key = None
            self._candidate_streak = 0
            self._empty_streak += 1
            if self._empty_streak >= 4 and (self.recognized_names or self.unknown_face_count > 0):
                self.recognized_names = []
                self.unknown_face_count = 0
                await self.broadcast_to_cameras({
                    "type": "face_recognition",
                    "known_names": [],
                    "unknown_count": 0,
                })
            return

        self._empty_streak = 0
        key = (tuple(known_names), 1 if unknown_count > 0 else 0)
        if key == self._candidate_key:
            self._candidate_streak += 1
        else:
            self._candidate_key = key
            self._candidate_streak = 1

        if self._candidate_streak < 2:
            return

        prev_key = (tuple(self.recognized_names), 1 if self.unknown_face_count > 0 else 0)
        if prev_key == key:
            return

        self.recognized_names = known_names
        self.unknown_face_count = unknown_count
        logger.info(f"🪪 [Face] Verified frame -> known={known_names}, unknown={unknown_count}")
        await self.broadcast_to_cameras({
            "type": "face_recognition",
            "known_names": known_names,
            "unknown_count": unknown_count,
        })

        if self.session:
            try:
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
                await self.session.send_client_content(
                    turns=types.Content(role="user", parts=[types.Part(text=note)]),
                    turn_complete=False,
                )
            except Exception as e:
                logger.debug(f"[Face] Could not notify active session: {e}")

    async def enroll_last_frame(self, name: str) -> dict:
        if not self.vision_enabled or not self.last_frame_bytes:
            return {"status": "no_camera", "message": "Camera is off or no frame is available yet."}
        try:
            http = await self._get_http_session()
            form = aiohttp.FormData()
            form.add_field("name", name)
            form.add_field("file", self.last_frame_bytes, filename="enroll.jpg", content_type="image/jpeg")
            async with http.post(f"{FACE_SERVICE_URL}/enroll", data=form) as resp:
                data = await resp.json()
                if data.get("status") == "enrolled":
                    enrolled_name = data.get("name", name)
                    if enrolled_name not in self.recognized_names:
                        self.recognized_names = sorted(self.recognized_names + [enrolled_name])
                    await self.broadcast_to_cameras({
                        "type": "face_recognition",
                        "known_names": self.recognized_names,
                        "unknown_count": self.unknown_face_count,
                    })
                return data
        except Exception as e:
            logger.error(f"❌ [Face] Enroll error: {e}")
            return {"status": "error", "message": str(e)}

    async def forget_person(self, name: str) -> dict:
        try:
            http = await self._get_http_session()
            async with http.delete(f"{FACE_SERVICE_URL}/faces/{name}") as resp:
                data = await resp.json()
                if data.get("status") == "deleted":
                    deleted_name = data.get("name", name)
                    self.recognized_names = [n for n in self.recognized_names if n.lower() != deleted_name.lower()]
                    await self.broadcast_to_cameras({
                        "type": "face_recognition",
                        "known_names": self.recognized_names,
                        "unknown_count": self.unknown_face_count,
                    })
                return data
        except Exception as e:
            logger.error(f"❌ [Face] Delete error: {e}")
            return {"status": "error", "message": str(e)}

    async def forward_video_frame(self, frame_bytes: bytes) -> bool:
        if not self.vision_enabled:
            return False
        self.last_frame_bytes = frame_bytes
        self.frame_count += 1
        self.last_frame_time = time.time()
        asyncio.create_task(self._schedule_face_check(frame_bytes))
        if self.session:
            try:
                await self.session.send_realtime_input(
                    video=types.Blob(data=frame_bytes, mime_type="image/jpeg")
                )
                return True
            except Exception as e:
                logger.error(f"❌ [Vision] Error sending frame to Gemini: {e}")
                return False
        return False

    async def broadcast_to_cameras(self, message: dict):
        if not self.active_cameras:
            return
        payload = json.dumps(message)
        for ws in list(self.active_cameras):
            try:
                await ws.send_text(payload)
            except Exception:
                self.active_cameras.discard(ws)


vision_coordinator = VisionCoordinator()

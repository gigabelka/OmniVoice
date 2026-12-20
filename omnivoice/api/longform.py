#!/usr/bin/env python3
# Copyright    2026  Xiaomi Corp.        (authors:  Han Zhu)
#
# See ../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FastAPI transport for long-form streaming synthesis.

Exposes the CosyVoice-compatible long-form protocol documented in
``LONGFORM.md`` plus voice-management routes (save / delete saved voices).
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import tempfile
import threading
from dataclasses import asdict
from pathlib import Path
from time import time

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import HTMLResponse, StreamingResponse

from omnivoice.cli.longform import (
    DEFAULT_BOUNDARY_OVERLAP_MS,
    DEFAULT_FLOW_STEPS,
    DEFAULT_LEAD_SECONDS,
    DEFAULT_SEED,
    DEFAULT_TARGET_TOKENS,
    FAST_FLOW_STEPS,
    FULL_QUALITY_FLOW_STEPS,
    MAX_BOUNDARY_OVERLAP_MS,
    MAX_FLOW_STEPS,
    MAX_SEED,
    MAX_TARGET_TOKENS,
    MIN_BOUNDARY_OVERLAP_MS,
    MIN_FLOW_STEPS,
    MIN_SEED,
    MIN_TARGET_TOKENS,
    SAMPLING_LIMITS,
    LongformError,
    LongformSession,
    VoiceStore,
    create_saved_voice,
    parse_longform_settings,
    prepare_longform_request,
)

PAGE_PATH = Path(__file__).with_name("longform_player.html")
IDLE_SESSION_SECONDS = 15 * 60


class LongformManager:
    def __init__(
        self,
        model,
        voice_store: VoiceStore,
        *,
        inference_lock=None,
        default_language=None,
        full_steps=FULL_QUALITY_FLOW_STEPS,
        fast_steps=FAST_FLOW_STEPS,
    ):
        self.model = model
        self.voice_store = voice_store
        self.inference_lock = inference_lock
        self.default_language = (default_language or "").strip() or None
        self.full_steps = int(full_steps)
        self.fast_steps = int(fast_steps)
        self._lock = threading.Lock()
        self._sessions = {}

    def create(self, **kwargs):
        language = (kwargs.pop("language", None) or "").strip() or self.default_language
        policy = (kwargs.pop("default_voice", None) or "auto").strip().lower()
        if policy not in ("auto", "off"):
            raise LongformError('The default_voice flag must be "auto" or "off".')
        lead_seconds = kwargs.pop("lead_seconds", None) or DEFAULT_LEAD_SECONDS
        target_tokens = kwargs.pop("target_tokens", None)
        settings = parse_longform_settings(
            seed=kwargs.pop("seed", None),
            flow_steps=kwargs.pop("flow_steps", None),
            target_tokens=target_tokens,
            boundary_overlap_ms=kwargs.pop("boundary_overlap_ms", None),
            top_p=kwargs.pop("top_p", None),
            top_k=kwargs.pop("top_k", None),
            win_size=kwargs.pop("win_size", None),
            tau_r=kwargs.pop("tau_r", None),
        )
        mode = (kwargs.get("mode") or "").strip().lower()
        if mode == "instruct":
            mode = "instruct2"
        if (
            policy != "off"
            and mode in ("zero_shot", "cross_lingual")
            and not (kwargs.get("spk_id") or "").strip()
        ):
            fallback = self.voice_store.get_default()
            if fallback:
                kwargs["spk_id"] = fallback
                kwargs["prompt_wav"] = None
                kwargs["prompt_text"] = ""
        request = prepare_longform_request(
            self.model,
            self.voice_store,
            target_tokens=settings.target_tokens,
            language=language,
            inference_lock=self.inference_lock,
            **kwargs,
        )
        session = LongformSession(
            request,
            lead_seconds=lead_seconds,
            settings=settings,
            inference_lock=self.inference_lock,
            full_steps=self.full_steps,
            fast_steps=self.fast_steps,
        )
        session_id = secrets.token_urlsafe(18)
        now = time()
        with self._lock:
            self._prune(now)
            self._sessions[session_id] = {
                "session": session,
                "created": now,
                "claimed": False,
            }
        return session_id, session

    def save_voice(self, name, prompt_text, prompt_wav):
        prompt = create_saved_voice(
            self.model, prompt_wav, prompt_text, self.inference_lock
        )
        self.voice_store.save(name, prompt)
        return prompt

    def delete_voice(self, name):
        self.voice_store.delete(name)

    def claim(self, session_id):
        with self._lock:
            record = self._sessions.get(session_id)
            if record is None:
                return None, "Session not found."
            if record["claimed"]:
                return None, "Session is already in use."
            record["claimed"] = True
            return record["session"], None

    def discard(self, session_id):
        with self._lock:
            record = self._sessions.pop(session_id, None)
        if record is not None:
            record["session"].close()

    def _prune(self, now):
        stale = []
        for session_id, record in self._sessions.items():
            if not record["claimed"] and now - record["created"] > IDLE_SESSION_SECONDS:
                stale.append((session_id, record))
        for session_id, record in stale:
            self._sessions.pop(session_id, None)
            record["session"].close()

    def options(self):
        modes = [
            {"value": "zero_shot", "label": "Zero-shot voice cloning"},
            {"value": "cross_lingual", "label": "Cross-language voice cloning"},
            {"value": "instruct2", "label": "Natural-language control"},
        ]
        languages = []
        try:
            from omnivoice.utils.lang_map import LANG_NAMES, lang_display_name

            languages = sorted(lang_display_name(name) for name in LANG_NAMES)
        except Exception:
            logging.exception("Could not build the language list")
        limits = {
            "target_tokens": {
                "min": MIN_TARGET_TOKENS,
                "max": MAX_TARGET_TOKENS,
                "step": 1,
            },
            "flow_steps": {"min": MIN_FLOW_STEPS, "max": MAX_FLOW_STEPS, "step": 1},
            "boundary_overlap_ms": {
                "min": MIN_BOUNDARY_OVERLAP_MS,
                "max": MAX_BOUNDARY_OVERLAP_MS,
                "step": 1,
            },
            "top_p": {
                "min": SAMPLING_LIMITS["top_p"][0],
                "max": SAMPLING_LIMITS["top_p"][1],
                "step": 0.01,
            },
            "top_k": {
                "min": SAMPLING_LIMITS["top_k"][0],
                "max": SAMPLING_LIMITS["top_k"][1],
                "step": 1,
            },
            "win_size": {
                "min": SAMPLING_LIMITS["win_size"][0],
                "max": SAMPLING_LIMITS["win_size"][1],
                "step": 1,
            },
            "tau_r": {
                "min": SAMPLING_LIMITS["tau_r"][0],
                "max": SAMPLING_LIMITS["tau_r"][1],
                "step": 0.01,
            },
        }
        return {
            "modes": modes,
            "pretrained_voices": [],
            "saved_voices": self.voice_store.names(),
            "default_voice": self.voice_store.get_default(),
            "defaults": {
                "seed": DEFAULT_SEED,
                "flow_steps": DEFAULT_FLOW_STEPS,
                "target_tokens": DEFAULT_TARGET_TOKENS,
                "boundary_overlap_ms": DEFAULT_BOUNDARY_OVERLAP_MS,
                "sampling": {},
            },
            "limits": limits,
            "seed_range": {"min": MIN_SEED, "max": MAX_SEED},
            "sampling_supported": False,
            "steps": {"default": self.full_steps, "fast": self.fast_steps},
            "languages": languages,
            "model": {
                "engine": "OmniVoice",
                "precision": "fp16"
                if "float16" in str(getattr(self.model, "dtype", "")).lower()
                else "fp32",
                "tensorrt": False,
                "vllm": False,
            },
        }


def _safe_suffix(filename):
    suffix = Path(filename or "").suffix.lower()
    return suffix if suffix in (".wav", ".flac", ".mp3", ".ogg", ".m4a") else ".wav"


async def _save_upload_to_temp(prompt_wav):
    if prompt_wav is None:
        return None
    data = await prompt_wav.read()
    if not data:
        raise LongformError("The reference audio file is empty.")
    fd, temporary = tempfile.mkstemp(
        prefix="omnivoice-longform-", suffix=_safe_suffix(prompt_wav.filename)
    )
    with os.fdopen(fd, "wb") as output:
        output.write(data)
    return temporary


async def _create_from_form(
    manager,
    *,
    tts_text,
    mode,
    spk_id,
    prompt_text,
    instruct_text,
    seed,
    lead_seconds,
    prompt_wav,
    default_voice="auto",
    flow_steps=None,
    target_tokens=None,
    boundary_overlap_ms=None,
    top_p=None,
    top_k=None,
    win_size=None,
    tau_r=None,
    language="",
):
    temporary = None
    try:
        temporary = await _save_upload_to_temp(prompt_wav)
        return await asyncio.to_thread(
            manager.create,
            mode=mode,
            tts_text=tts_text,
            spk_id=spk_id,
            prompt_text=prompt_text,
            prompt_wav=temporary,
            instruct_text=instruct_text,
            seed=seed,
            lead_seconds=lead_seconds,
            default_voice=default_voice,
            flow_steps=flow_steps,
            target_tokens=target_tokens,
            boundary_overlap_ms=boundary_overlap_ms,
            top_p=top_p,
            top_k=top_k,
            win_size=win_size,
            tau_r=tau_r,
            language=language,
        )
    finally:
        if temporary:
            try:
                os.unlink(temporary)
            except OSError:
                logging.warning(
                    "Could not remove temporary reference audio %s", temporary
                )


def _json_error(error):
    raise HTTPException(status_code=400, detail=str(error)) from error


def build_longform_router(manager):
    router = APIRouter()

    @router.get("/longform", response_class=HTMLResponse)
    async def player_page():
        return HTMLResponse(PAGE_PATH.read_text(encoding="utf-8"))

    @router.get("/longform/options")
    async def longform_options():
        return manager.options()

    @router.post("/longform/default-voice")
    async def set_default_voice(spk_id: str = Form("")):
        try:
            name = await asyncio.to_thread(manager.voice_store.set_default, spk_id)
        except LongformError as error:
            _json_error(error)
        return {"default_voice": name}

    @router.post("/longform/voices")
    async def save_voice(
        spk_id: str = Form(""),
        prompt_text: str = Form(""),
        prompt_wav: UploadFile | None = File(None),
    ):
        temporary = None
        try:
            name = manager.voice_store.check_name(spk_id)
            if manager.voice_store.exists(name):
                raise LongformError(
                    "That voice name already exists. Choose a different name."
                )
            if not (prompt_text or "").strip():
                raise LongformError("Enter the transcript of the reference audio.")
            temporary = await _save_upload_to_temp(prompt_wav)
            if temporary is None:
                raise LongformError("Upload a reference audio clip.")
            prompt = await asyncio.to_thread(
                manager.save_voice, name, prompt_text.strip(), temporary
            )
            duration = 0.0
            try:
                duration = (
                    prompt.ref_audio_tokens.size(-1)
                    / manager.model.audio_tokenizer.config.frame_rate
                )
            except Exception:
                pass
        except LongformError as error:
            _json_error(error)
        finally:
            if temporary:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
        return {
            "spk_id": name,
            "saved_voices": manager.voice_store.names(),
            "duration": round(duration, 2),
        }

    @router.delete("/longform/voices/{spk_id}")
    async def delete_voice(spk_id: str):
        try:
            await asyncio.to_thread(manager.delete_voice, spk_id)
        except LongformError as error:
            _json_error(error)
        return {
            "saved_voices": manager.voice_store.names(),
            "default_voice": manager.voice_store.get_default(),
        }

    @router.post("/longform/sessions")
    async def create_session(
        tts_text: str = Form(...),
        mode: str = Form("zero_shot"),
        spk_id: str = Form(""),
        prompt_text: str = Form(""),
        instruct_text: str = Form(""),
        seed: int | None = Form(None),
        lead_seconds: float | None = Form(None),
        default_voice: str = Form("auto"),
        flow_steps: str | None = Form(None),
        target_tokens: str | None = Form(None),
        boundary_overlap_ms: str | None = Form(None),
        top_p: str | None = Form(None),
        top_k: str | None = Form(None),
        win_size: str | None = Form(None),
        tau_r: str | None = Form(None),
        language: str = Form(""),
        prompt_wav: UploadFile | None = File(None),
    ):
        try:
            session_id, session = await _create_from_form(
                manager,
                tts_text=tts_text,
                mode=mode,
                spk_id=spk_id,
                prompt_text=prompt_text,
                instruct_text=instruct_text,
                seed=seed,
                lead_seconds=lead_seconds,
                prompt_wav=prompt_wav,
                default_voice=default_voice,
                flow_steps=flow_steps,
                target_tokens=target_tokens,
                boundary_overlap_ms=boundary_overlap_ms,
                top_p=top_p,
                top_k=top_k,
                win_size=win_size,
                tau_r=tau_r,
                language=language,
            )
        except LongformError as error:
            _json_error(error)
        except (AssertionError, RuntimeError, ValueError, OSError) as error:
            logging.exception("Could not prepare long-form session")
            raise HTTPException(
                status_code=400, detail="Could not prepare the reference voice or text."
            ) from error
        return {
            "session_id": session_id,
            "sample_rate": session.sample_rate,
            "segments": len(session.request.segments),
            "lead_seconds": session.lead_seconds,
            "spk_id": session.request.voice_id,
            "settings": asdict(session.settings),
        }

    @router.post("/longform/stream")
    async def stream_audio(
        tts_text: str = Form(...),
        mode: str = Form("zero_shot"),
        spk_id: str = Form(""),
        prompt_text: str = Form(""),
        instruct_text: str = Form(""),
        seed: int | None = Form(None),
        lead_seconds: float | None = Form(None),
        default_voice: str = Form("auto"),
        flow_steps: str | None = Form(None),
        target_tokens: str | None = Form(None),
        boundary_overlap_ms: str | None = Form(None),
        top_p: str | None = Form(None),
        top_k: str | None = Form(None),
        win_size: str | None = Form(None),
        tau_r: str | None = Form(None),
        language: str = Form(""),
        prompt_wav: UploadFile | None = File(None),
    ):
        try:
            session_id, session = await _create_from_form(
                manager,
                tts_text=tts_text,
                mode=mode,
                spk_id=spk_id,
                prompt_text=prompt_text,
                instruct_text=instruct_text,
                seed=seed,
                lead_seconds=lead_seconds,
                prompt_wav=prompt_wav,
                default_voice=default_voice,
                flow_steps=flow_steps,
                target_tokens=target_tokens,
                boundary_overlap_ms=boundary_overlap_ms,
                top_p=top_p,
                top_k=top_k,
                win_size=win_size,
                tau_r=tau_r,
                language=language,
            )
        except LongformError as error:
            _json_error(error)
        except (AssertionError, RuntimeError, ValueError, OSError) as error:
            logging.exception("Could not prepare long-form stream")
            raise HTTPException(
                status_code=400, detail="Could not prepare the reference voice or text."
            ) from error

        session, error = manager.claim(session_id)
        if error:
            manager.discard(session_id)
            raise HTTPException(status_code=409, detail=error)

        async def audio_stream():
            session.start()
            try:
                while True:
                    event = await asyncio.to_thread(session.next_event, 0.2)
                    if event is None:
                        continue
                    kind, payload = event
                    if kind == "audio":
                        yield payload
                        session.add_credit(len(payload) / (2 * session.sample_rate))
                        continue
                    event_type = payload.get("type")
                    if event_type in ("done", "cancelled"):
                        break
                    if event_type == "error":
                        raise RuntimeError(
                            payload.get("message", "Speech synthesis failed.")
                        )
            finally:
                session.cancel()
                manager.discard(session_id)

        return StreamingResponse(
            audio_stream(),
            media_type="audio/L16",
            headers={
                "X-Sample-Rate": str(session.sample_rate),
                "X-Audio-Channels": "1",
                "X-Audio-Format": "s16le",
                "Cache-Control": "no-store",
            },
        )

    @router.websocket("/ws/longform/{session_id}")
    async def stream_socket(websocket: WebSocket, session_id: str):
        session, error = manager.claim(session_id)
        if error:
            await websocket.accept()
            await websocket.close(code=4404 if "not found" in error else 4409)
            return
        await websocket.accept()
        disconnected = asyncio.Event()

        async def receive_commands():
            try:
                while True:
                    message = await websocket.receive_json()
                    command = message.get("type") if isinstance(message, dict) else None
                    if command == "credit":
                        session.add_credit(message.get("seconds", 0))
                    elif command == "underrun":
                        session.report_underrun()
                    elif command == "pause":
                        session.set_paused(True)
                    elif command == "resume":
                        session.set_paused(False)
                    elif command == "cancel":
                        session.cancel()
            except WebSocketDisconnect:
                pass
            except (RuntimeError, ValueError):
                logging.debug("Long-form WebSocket input closed", exc_info=True)
            finally:
                disconnected.set()
                session.cancel()

        receiver = asyncio.create_task(receive_commands())
        session.start()
        try:
            while not disconnected.is_set():
                event = await asyncio.to_thread(session.next_event, 0.2)
                if event is None:
                    continue
                kind, payload = event
                if kind == "audio":
                    await websocket.send_bytes(payload)
                    continue
                await websocket.send_json(payload)
                if payload.get("type") in ("done", "error", "cancelled"):
                    break
        except (WebSocketDisconnect, RuntimeError):
            session.cancel()
        finally:
            session.cancel()
            receiver.cancel()
            try:
                await receiver
            except (asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                pass
            manager.discard(session_id)
            try:
                await websocket.close()
            except RuntimeError:
                pass

    return router

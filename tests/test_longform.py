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

"""Tests for the OmniVoice long-form server (no model weights required)."""

import json
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi import FastAPI
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from omnivoice.api.longform import LongformManager, build_longform_router
from omnivoice.cli.longform import (
    MAX_SEGMENT_SECONDS,
    LongformError,
    LongformSession,
    LongformSettings,
    PlannedSegment,
    VoiceStore,
    parse_longform_settings,
    plan_segments,
    split_phrases,
)
from omnivoice.models.omnivoice import VoiceClonePrompt

# ---------------------------------------------------------------------------
# Fake model
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text)


class _FakeAudioConfig:
    frame_rate = 25


class _FakeAudioTokenizer:
    config = _FakeAudioConfig()


class _FakeModel:
    sample_rate = 24000
    dtype = torch.float16

    def __init__(self):
        self.text_tokenizer = _FakeTokenizer()
        self.audio_tokenizer = _FakeAudioTokenizer()
        self.generate_calls = []

    def _estimate_target_tokens(self, text, ref_text, num_ref_tokens, speed=1.0):
        return max(1, len(text) // 2)

    def create_voice_clone_prompt(
        self, ref_audio, ref_text=None, preprocess_prompt=True
    ):
        return VoiceClonePrompt(
            ref_audio_tokens=torch.zeros((2, 4)),
            ref_text=ref_text or "ref.",
            ref_rms=0.5,
        )

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        text = kwargs["text"]
        seconds = max(0.4, len(text) / 12.0)
        n = int(self.sample_rate * seconds)
        return [np.linspace(-0.1, 0.1, n, dtype=np.float32)]


def _build_app(model, tmp_path):
    voice_store = VoiceStore(tmp_path / "voices")
    manager = LongformManager(model, voice_store)
    app = FastAPI()
    app.include_router(build_longform_router(manager))
    return app, manager


def _collect_session(session):
    """Drive a session to its terminal event; return (json_events, audio_bytes)."""
    session.start()
    events = []
    audio = bytearray()
    while True:
        event = session.next_event(10)
        if event is None:
            continue
        kind, payload = event
        if kind == "audio":
            audio.extend(payload)
            continue
        events.append(payload)
        if payload.get("type") in ("done", "error", "cancelled"):
            return events, bytes(audio)


# ---------------------------------------------------------------------------
# Text segmentation
# ---------------------------------------------------------------------------


def test_split_phrases_sentence_boundaries():
    assert split_phrases("Привет! Как дела?") == ["Привет!", "Как дела?"]
    assert split_phrases("Первое. Второе. Третье.") == ["Первое.", "Второе.", "Третье."]


def test_split_phrases_decimal_and_abbreviations():
    assert split_phrases("У меня 1.5 яблока. Потом ушёл.") == [
        "У меня 1.5 яблока.",
        "Потом ушёл.",
    ]
    # A known Russian abbreviation keeps its following words in one phrase.
    assert split_phrases("Книги, диски и т.д. лежат тут.") == [
        "Книги, диски и т.д. лежат тут.",
    ]
    assert split_phrases("См. example.com. Конец.") == ["См. example.com.", "Конец."]
    # A dot inside an ASCII name or a number is still not a boundary.
    assert split_phrases("Открой example.com. Потом закрой.") == [
        "Открой example.com.",
        "Потом закрой.",
    ]


def test_split_phrases_russian_postal_abbreviations_and_initials():
    assert split_phrases("Это случилось в г. Москва, ул. Ленина, д. 5.") == [
        "Это случилось в г. Москва, ул. Ленина, д. 5."
    ]
    assert split_phrases("А. С. Пушкин родился в Москве. Потом была учеба.") == [
        "А. С. Пушкин родился в Москве.",
        "Потом была учеба.",
    ]
    # A real sentence break after a lower-case word is still recognized.
    assert split_phrases("Это конец.дальше начало.") == [
        "Это конец.",
        "дальше начало.",
    ]


def test_split_phrases_keeps_colon_and_direct_speech_together():
    assert split_phrases("Он сказал: «Привет!» И ушёл.") == [
        "Он сказал: «Привет!»",
        "И ушёл.",
    ]


def test_split_phrases_run_with_closing_marks():
    assert split_phrases("Он крикнул «Стой?!» Уходя.") == [
        "Он крикнул «Стой?!»",
        "Уходя.",
    ]


def test_split_phrases_newline_appends_terminal():
    assert split_phrases("Первая строка\nвторая строка") == [
        "Первая строка.",
        "вторая строка.",
    ]


def test_split_phrases_cjk():
    assert split_phrases("你好。世界！再见。") == ["你好。", "世界！", "再见。"]


def test_split_phrases_empty():
    assert split_phrases("") == []


def test_plan_segments_merges_to_budget():
    phrases = ["Один.", "Два.", "Три.", "Четыре."]
    segments = plan_segments(phrases, lambda t: len(t), target_tokens=10)
    assert segments[0] == "Один."
    for segment in segments[1:]:
        assert len(segment) <= 10


def test_plan_segments_splits_overbudget_phrase():
    phrase = "ab, " * 20
    segments = plan_segments([phrase], lambda t: len(t), target_tokens=20)
    assert all(len(segment) <= 20 for segment in segments)
    assert len(segments) >= 3


def test_plan_segments_does_not_split_decimal_or_thousands_comma():
    phrase = (
        "Сегодня мы получили 10,5 миллиона рублей, "
        "а завтра ожидаем ещё 20,5 миллиона рублей, "
        "и это только начало."
    )
    segments = plan_segments(
        [phrase],
        lambda text: max(1, len(text.split())),
        target_tokens=12,
    )
    assert len(segments) > 1
    joined = " ".join(segments)
    assert "10,5" in joined
    assert "20,5" in joined
    assert all("10," not in segment or "10,5" in segment for segment in segments)
    assert all("20," not in segment or "20,5" in segment for segment in segments)


def test_plan_segments_cjk_join_without_spaces():
    # The first phrase always stays a short segment (reference behavior);
    # later phrases merge without inserting spaces between CJK pieces.
    segments = plan_segments(
        ["你好。", "世界！", "再见。"], lambda t: len(t), target_tokens=6
    )
    assert segments == ["你好。", "世界！再见。"]


def test_plan_segments_respects_seconds_budget():
    phrases = ["aaaa.", "bbbb.", "cccc."]
    segments = plan_segments(
        phrases,
        lambda t: 2,
        target_tokens=100,
        measure_seconds=lambda t: 5.0,
        max_seconds=12.0,
    )
    assert segments == ["aaaa.", "bbbb. cccc."]


def test_plan_segments_cjk_split_fallback():
    text = "这" * 60 + "。"
    segments = plan_segments([text], lambda t: len(t), target_tokens=20)
    assert all(len(s) <= 21 for s in segments)


def test_plan_segments_respects_max_segment_seconds():
    # Segments are capped at 15 s of estimated audio: one masked-diffusion pass
    # over 20-30 s of multi-sentence text can drop words.
    assert MAX_SEGMENT_SECONDS == 15.0
    phrases = ["aaaa."] * 10
    segments = plan_segments(
        phrases,
        lambda t: 1,
        target_tokens=1000,
        measure_seconds=lambda t: 5.0,
        max_seconds=MAX_SEGMENT_SECONDS,
    )
    assert len(segments) >= 4
    assert all(segment.count("aaaa.") <= 3 for segment in segments)


# ---------------------------------------------------------------------------
# Segment audio emission: crossfade only at segment boundaries
# ---------------------------------------------------------------------------


def _sine_session(boundary_overlap_ms):
    request = SimpleNamespace(sample_rate=24000, est_seconds=[3.0])
    settings = LongformSettings(seed=1, boundary_overlap_ms=boundary_overlap_ms)
    return LongformSession(request, settings=settings)


def _drained_audio(session):
    pcm = b"".join(payload for kind, payload in session.events if kind == "audio")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32767.0


def _sine(seconds, freq):
    t = np.arange(int(24000 * seconds), dtype=np.float32) / 24000
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


def test_emit_segment_keeps_samples_within_segment():
    """A mid-segment frame pipeline loses no samples (only its boundary carry is held)."""
    session = _sine_session(boundary_overlap_ms=10)
    sine = _sine(3.0, 220)
    session._synthesize_with_retries = lambda segment, steps: sine.copy()
    session._emit_segment(PlannedSegment(0, "x"), final_segment=False, steps=32)
    out = _drained_audio(session)
    assert len(out) == len(sine) - session._boundary_overlap
    np.testing.assert_allclose(out, sine[: len(out)], atol=1e-3)


def test_final_segment_fades_and_pads_the_tail():
    """The fixed-length model's hot final frame gets a release and zero padding."""
    session = _sine_session(boundary_overlap_ms=10)
    sine = _sine(3.0, 220)
    session._synthesize_with_retries = lambda segment, steps: sine.copy()
    session._emit_segment(PlannedSegment(0, "x"), final_segment=True, steps=32)
    out = _drained_audio(session)
    fade = session._final_fade_samples
    pad = session._final_pad_samples
    assert len(out) == len(sine) + pad
    np.testing.assert_allclose(
        out[: len(sine) - fade], sine[: len(sine) - fade], atol=1e-3
    )
    assert abs(out[-pad - 1]) < 1e-6
    np.testing.assert_allclose(out[-pad:], 0.0, atol=1e-6)


def test_emit_segment_crossfades_only_at_boundary():
    """Two segments lose exactly `overlap` samples, only at their junction."""
    session = _sine_session(boundary_overlap_ms=10)
    first, second = _sine(1.0, 220), _sine(1.0, 440)
    overlap = session._boundary_overlap
    audio = iter([first, second])
    session._synthesize_with_retries = lambda segment, steps: next(audio)
    session._emit_segment(PlannedSegment(0, "x"), final_segment=False, steps=32)
    session._emit_segment(PlannedSegment(1, "y"), final_segment=True, steps=32)
    out = _drained_audio(session)
    assert len(out) == len(first) + len(second) - overlap + session._final_pad_samples
    # Everything before the junction is the first segment, unchanged.
    np.testing.assert_allclose(
        out[: len(first) - overlap], first[: len(first) - overlap], atol=1e-3
    )
    # The junction itself was cross-faded, not just concatenated or dropped.
    seam = out[len(first) - overlap : len(first)]
    assert np.max(np.abs(seam - first[len(first) - overlap :])) > 0.01
    assert np.max(np.abs(seam - second[:overlap])) > 0.01


def test_adaptive_mode_uses_fast_steps_for_first_segment_only():
    """First audio does not wait for a full-quality first segment."""
    session = _sine_session(boundary_overlap_ms=10)
    assert session._flow_steps_for_next_segment() == (True, session.fast_steps)
    assert session._flow_steps_for_next_segment() == (False, session.full_steps)
    session.report_underrun()
    assert session._flow_steps_for_next_segment() == (True, session.fast_steps)


def test_fixed_flow_steps_disables_startup_fast_and_underrun():
    request = SimpleNamespace(sample_rate=24000, est_seconds=[3.0])
    session = LongformSession(
        request,
        settings=LongformSettings(seed=1, boundary_overlap_ms=10, flow_steps=48),
    )
    assert session._flow_steps_for_next_segment() == (False, 48)
    session.report_underrun()
    assert session._flow_steps_for_next_segment() == (False, 48)


# ---------------------------------------------------------------------------
# Settings parsing
# ---------------------------------------------------------------------------


def test_parse_settings_defaults_and_random_seed():
    settings = parse_longform_settings()
    assert settings.target_tokens == 120
    assert settings.boundary_overlap_ms == 10.0
    assert settings.flow_steps is None
    assert 0 <= settings.seed <= 2**31 - 1


def test_parse_settings_ranges():
    settings = parse_longform_settings(
        seed=7, flow_steps="16", target_tokens="200", boundary_overlap_ms="0"
    )
    assert settings.seed == 7
    assert settings.flow_steps == 16
    assert settings.target_tokens == 200
    assert settings.boundary_overlap_ms == 0.0


def test_parse_settings_errors():
    with pytest.raises(LongformError):
        parse_longform_settings(seed=-1)
    with pytest.raises(LongformError):
        parse_longform_settings(target_tokens="10")
    with pytest.raises(LongformError):
        parse_longform_settings(flow_steps="3")
    with pytest.raises(LongformError):
        parse_longform_settings(flow_steps="65")
    with pytest.raises(LongformError):
        parse_longform_settings(boundary_overlap_ms="51")


def test_parse_settings_sampling_rejected():
    with pytest.raises(LongformError):
        parse_longform_settings(top_p="0.9")


def test_parse_settings_sampling_empty_ok():
    settings = parse_longform_settings(top_p="", top_k="", win_size="", tau_r="")
    assert settings.sampling.overrides() == {}


# ---------------------------------------------------------------------------
# VoiceStore
# ---------------------------------------------------------------------------


def _prompt():
    return VoiceClonePrompt(
        ref_audio_tokens=torch.zeros((2, 4)),
        ref_text="Test transcript.",
        ref_rms=0.5,
    )


def test_voice_store_roundtrip(tmp_path):
    store = VoiceStore(tmp_path / "voices")
    store.save("alice", _prompt())
    assert store.names() == ["alice"]
    loaded = store.load("alice")
    assert loaded.ref_text == "Test transcript."
    assert store.exists("alice")


def test_voice_store_default_voice(tmp_path):
    store = VoiceStore(tmp_path / "voices")
    assert store.get_default() == ""
    store.save("bob", _prompt())
    store.set_default("bob")
    assert store.get_default() == "bob"
    store.delete("bob")
    assert store.get_default() == ""
    assert store.names() == []


def test_voice_store_invalid_names(tmp_path):
    store = VoiceStore(tmp_path / "voices")
    for bad in ("", "longform-x", "../evil", "a/b", "a b"):
        with pytest.raises(LongformError):
            store.save(bad, _prompt())
    with pytest.raises(LongformError):
        store.delete("ghost")


# ---------------------------------------------------------------------------
# HTTP API (fake model)
# ---------------------------------------------------------------------------


@pytest.fixture()
def api(tmp_path):
    model = _FakeModel()
    app, manager = _build_app(model, tmp_path)
    return TestClient(app), manager, model


def test_options_shape(api):
    client, manager, model = api
    data = client.get("/longform/options").json()
    assert [m["value"] for m in data["modes"]] == [
        "zero_shot",
        "cross_lingual",
        "instruct2",
    ]
    assert data["pretrained_voices"] == []
    assert data["sampling_supported"] is False
    assert data["defaults"]["sampling"] == {}
    assert data["steps"] == {"default": 32, "fast": 16}
    assert data["model"]["engine"] == "OmniVoice"
    assert data["default_voice"] == ""
    assert "Russian" in data["languages"]


def test_session_validation_errors(api):
    client, manager, model = api
    form = {"tts_text": "Привет.", "mode": "zero_shot"}
    r = client.post("/longform/sessions", data=form)
    assert r.status_code == 400
    assert (
        r.json()["detail"] == "Upload a reference audio clip or select a saved voice."
    )

    r = client.post("/longform/sessions", data={"tts_text": "   ", "mode": "zero_shot"})
    assert r.json()["detail"] == "Enter text to synthesize."

    r = client.post(
        "/longform/sessions", data={"tts_text": "Привет.", "mode": "cross_lingual"}
    )
    assert r.json()["detail"] == (
        "Upload a reference audio clip or select a saved voice for cross-language synthesis."
    )

    r = client.post(
        "/longform/sessions", data={"tts_text": "Привет.", "mode": "instruct2"}
    )
    assert (
        r.json()["detail"]
        == "Upload a reference audio clip for natural-language control."
    )

    r = client.post("/longform/sessions", data={"tts_text": "Привет.", "mode": "bogus"})
    assert r.json()["detail"] == "Unsupported synthesis mode."


def _wav_bytes(tmp_path):
    import soundfile as sf

    wav = tmp_path / "ref.wav"
    sf.write(str(wav), np.zeros(24000, dtype=np.float32), 24000)
    return wav.read_bytes()


def test_save_voice_and_run_session(api, tmp_path):
    client, manager, model = api
    wav = _wav_bytes(tmp_path)

    # Without a clip the save fails.
    r = client.post(
        "/longform/voices", data={"spk_id": "anna", "prompt_text": "Транскрипт."}
    )
    assert r.status_code == 400

    r = client.post(
        "/longform/voices",
        data={"spk_id": "anna", "prompt_text": "Транскрипт."},
        files={"prompt_wav": ("ref.wav", wav, "audio/wav")},
    )
    assert r.status_code == 200, r.text
    assert r.json()["spk_id"] == "anna"
    assert "anna" in r.json()["saved_voices"]

    # Duplicate name is rejected.
    r = client.post(
        "/longform/voices",
        data={"spk_id": "anna", "prompt_text": "Транскрипт."},
        files={"prompt_wav": ("ref.wav", wav, "audio/wav")},
    )
    assert r.status_code == 400
    assert "already exists" in r.json()["detail"]

    # Create a session the way the DeepSeek Harness plugin does.
    r = client.post(
        "/longform/sessions",
        data={
            "tts_text": "Первый ответ готов. Второй пункт списка.",
            "mode": "zero_shot",
            "spk_id": "anna",
            "lead_seconds": 90,
            "target_tokens": 120,
            "boundary_overlap_ms": 10,
        },
    )
    assert r.status_code == 200, r.text
    payload = r.json()
    assert payload["sample_rate"] == 24000
    assert payload["spk_id"] == "anna"
    assert payload["segments"] >= 1
    assert 0 <= payload["settings"]["seed"] <= 2**31 - 1
    assert payload["settings"]["target_tokens"] == 120
    assert payload["settings"]["sampling"] == {
        "top_p": None,
        "top_k": None,
        "win_size": None,
        "tau_r": None,
    }

    # Drive the session through the engine API to its terminal event.
    session, error = manager.claim(payload["session_id"])
    assert error is None
    events, audio = _collect_session(session)
    assert events[0]["type"] == "started"
    assert events[-1]["type"] == "done"
    assert any(
        event["type"] == "segment" and event["state"] == "start" for event in events
    )
    assert len(audio) > 1000
    assert len(audio) / 2 / 24000 >= 0.8


def test_target_tokens_reaches_longform_planner(api):
    client, manager, _model = api
    manager.voice_store.save("anna", _prompt())
    text = (
        "Первое короткое предложение. "
        "Второе короткое предложение. "
        "Третье короткое предложение."
    )
    counts = {}
    for target_tokens in (32, 120):
        response = client.post(
            "/longform/sessions",
            data={
                "tts_text": text,
                "mode": "zero_shot",
                "spk_id": "anna",
                "target_tokens": target_tokens,
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["settings"]["target_tokens"] == target_tokens
        session, error = manager.claim(response.json()["session_id"])
        assert error is None
        counts[target_tokens] = len(session.request.segments)
    assert counts[32] > counts[120]


def test_default_voice_flow(api):
    client, manager, model = api
    r = client.post("/longform/default-voice", data={"spk_id": "ghost"})
    assert r.status_code == 400

    store = manager.voice_store
    store.save("carol", _prompt())
    r = client.post("/longform/default-voice", data={"spk_id": "carol"})
    assert r.json() == {"default_voice": "carol"}
    assert client.get("/longform/options").json()["default_voice"] == "carol"

    # An empty spk_id resolves to the default voice at session creation.
    r = client.post(
        "/longform/sessions",
        data={"tts_text": "Проверка. Два предложения.", "mode": "zero_shot"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["spk_id"] == "carol"

    # default_voice=off bypasses the default: without a clip the request fails.
    r = client.post(
        "/longform/sessions",
        data={"tts_text": "Проверка.", "mode": "zero_shot", "default_voice": "off"},
    )
    assert r.status_code == 400
    assert (
        r.json()["detail"] == "Upload a reference audio clip or select a saved voice."
    )


def test_delete_voice_resets_default(api):
    client, manager, model = api
    store = manager.voice_store
    store.save("dave", _prompt())
    store.set_default("dave")
    r = client.delete("/longform/voices/dave")
    assert r.status_code == 200
    data = r.json()
    assert data["default_voice"] == ""
    assert "dave" not in data["saved_voices"]
    r = client.delete("/longform/voices/ghost")
    assert r.status_code == 400
    assert r.json()["detail"] == "The selected saved voice is not available."


def test_stream_endpoint(api):
    client, manager, model = api
    manager.voice_store.save("erin", _prompt())
    r = client.post(
        "/longform/stream",
        data={
            "tts_text": "Стрим. Ещё одно предложение. И третье.",
            "mode": "zero_shot",
            "spk_id": "erin",
            "lead_seconds": 90,
            "target_tokens": 120,
        },
    )
    assert r.status_code == 200
    assert r.headers["x-sample-rate"] == "24000"
    assert r.headers["x-audio-channels"] == "1"
    assert r.headers["x-audio-format"] == "s16le"
    assert len(r.content) > 2000


def test_ws_lifecycle_and_claim(api):
    client, manager, model = api
    manager.voice_store.save("erin", _prompt())
    r = client.post(
        "/longform/sessions",
        data={"tts_text": "Одно. Два. Три.", "mode": "zero_shot", "spk_id": "erin"},
    )
    assert r.status_code == 200, r.text
    url = f"/ws/longform/{r.json()['session_id']}"

    with client.websocket_connect(url) as ws:
        started = ws.receive_json()
        assert started["type"] == "started"
        assert started["sample_rate"] == 24000

        # A second connection must be rejected: the session is already claimed.
        with client.websocket_connect(url) as second:
            with pytest.raises(WebSocketDisconnect) as exc_info:
                second.receive_json()
        assert exc_info.value.code == 4409

        # Drain binary audio and JSON events until the terminal event.
        got_audio = False
        payload = None
        while True:
            message = ws.receive()
            if message.get("bytes") is not None:
                got_audio = True
                continue
            payload = json.loads(message["text"])
            if payload.get("type") in ("done", "error", "cancelled"):
                break
        assert got_audio
        assert payload["type"] == "done"

    # After done the session is discarded: reconnecting yields 4404.
    with client.websocket_connect(url) as again:
        with pytest.raises(WebSocketDisconnect) as exc_info:
            again.receive_json()
    assert exc_info.value.code == 4404


def test_ws_missing_session(api):
    client, manager, model = api
    with client.websocket_connect("/ws/longform/missing-id") as ws:
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
    assert exc_info.value.code == 4404


# ---------------------------------------------------------------------------
# Demo saved voices (Gradio UI)
# ---------------------------------------------------------------------------


from omnivoice.cli.demo import (
    USE_REFERENCE_AUDIO,
    delete_voice as delete_demo_voice,
    saved_voice_choices,
    save_voice as save_demo_voice,
)


def test_demo_save_voice_validation(api):
    _client, manager, model = api
    store = manager.voice_store
    wav = str(tmp_wav())

    with pytest.raises(LongformError):
        save_demo_voice(store, model, "", wav, "Транскрипт.")
    with pytest.raises(LongformError):
        save_demo_voice(store, model, "anna", None, "Транскрипт.")
    # The fake model has no ASR loaded: an empty transcript is rejected.
    with pytest.raises(LongformError):
        save_demo_voice(store, model, "anna", wav, "")
    for bad in ("longform-x", "../evil", "a/b"):
        with pytest.raises(LongformError):
            save_demo_voice(store, model, bad, wav, "Транскрипт.")


def tmp_wav():
    import os
    import tempfile

    import soundfile as sf

    fd, path = tempfile.mkstemp(prefix="demo-ref-", suffix=".wav")
    os.close(fd)
    sf.write(path, np.zeros(24000, dtype=np.float32), 24000)
    return path


def test_demo_save_delete_voice_roundtrip(api):
    _client, manager, model = api
    store = manager.voice_store
    wav = str(tmp_wav())

    prompt = save_demo_voice(store, model, "anna", wav, "Транскрипт.")
    assert "anna" in store.names()
    assert store.load("anna").ref_text == "Транскрипт."

    # Duplicate name is rejected.
    with pytest.raises(LongformError):
        save_demo_voice(store, model, "anna", wav, "Другой транскрипт.")

    # Delete works, then the voice is gone.
    delete_demo_voice(store, "anna")
    assert "anna" not in store.names()
    with pytest.raises(LongformError):
        delete_demo_voice(store, "anna")
    with pytest.raises(LongformError):
        delete_demo_voice(store, "")


def test_demo_saved_voice_choices():
    store = VoiceStore(tempfile.mkdtemp(prefix="demo-voices-"))
    assert [c[0] for c in saved_voice_choices(store)] == [USE_REFERENCE_AUDIO]
    store.save("bob", _prompt())
    choices = saved_voice_choices(store)
    assert choices == [(USE_REFERENCE_AUDIO, ""), ("bob", "bob")]


def _demo_model():
    model = _FakeModel()
    model.sampling_rate = 24000
    return model


def _dropdown_value(update):
    """Extract the value from a dropdown update payload (dict) or plain value."""
    if isinstance(update, dict):
        return update.get("value")
    return update


def _build_demo_app(tmp_path, voice_names=()):
    from omnivoice.cli.demo import build_demo

    model = _demo_model()
    store = VoiceStore(tmp_path / "voices")
    # Choices are fixed when the demo is built; browsers additionally refresh
    # them via the demo.load event, which gradio_client does not fire.
    for name in voice_names:
        store.save(name, _prompt())
    demo = build_demo(model, "fake-checkpoint", voice_store=store)
    return model, store, demo


def test_demo_generate_with_saved_voice(tmp_path):
    gradio_client = pytest.importorskip("gradio_client")
    model, store, demo = _build_demo_app(tmp_path, voice_names=("carol",))

    _, local_url, _ = demo.launch(prevent_thread_lock=True, server_port=None)
    try:
        client = gradio_client.Client(local_url)
        result = client.predict(
            "Тест.",  # text
            "Auto",  # language
            None,  # ref audio (none: the saved voice replaces it)
            "",  # ref text
            "",  # instruct
            32,  # steps
            2.0,  # guidance
            True,  # denoise
            1.0,  # speed
            None,  # duration
            True,  # preprocess prompt
            True,  # postprocess output
            "carol",  # saved voice
            api_name="/generate_clone",
        )
    finally:
        demo.close()
    # The Audio output component is serialized by gradio_client as a
    # downloaded .wav path plus the status line.
    audio_path, status = result
    assert str(audio_path).endswith(".wav")
    assert status == "Done."
    # The prompt came from the store, not from a fresh reference clip.
    sent = model.generate_calls[-1]
    assert sent["voice_clone_prompt"] is store.load("carol")
    assert sent["text"] == "Тест."


def test_demo_save_voice_via_gradio(tmp_path):
    gradio_client = pytest.importorskip("gradio_client")
    _model, store, demo = _build_demo_app(tmp_path)
    wav = tmp_wav()

    _, local_url, _ = demo.launch(prevent_thread_lock=True, server_port=None)
    try:
        client = gradio_client.Client(local_url)
        # Saving returns the dropdown updated to the new voice, the stored
        # transcript, and a status line.
        saved_name, ref_text, _status = client.predict(
            "grace",  # voice name
            gradio_client.file(wav),  # ref audio
            "Транскрипт.",  # ref text
            api_name="/save_voice",
        )
        assert "grace" in store.names()
        assert ref_text == "Транскрипт."
        # The dropdown update arrives as {choices, value, __type__}.
        assert _dropdown_value(saved_name) == "grace"

        # Duplicate name is rejected with an HTTP error.
        from gradio_client.exceptions import AppError

        with pytest.raises(AppError):
            client.predict(
                "grace",
                gradio_client.file(wav),
                "Транскрипт.",
                api_name="/save_voice",
            )

        # Delete the voice through the UI; the dropdown falls back to
        # "Use reference audio" (an empty value).
        deleted_name, _status = client.predict("grace", api_name="/delete_voice")
        assert "grace" not in store.names()
        assert _dropdown_value(deleted_name) == ""
    finally:
        demo.close()

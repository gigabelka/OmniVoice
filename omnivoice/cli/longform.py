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

"""Plan, synthesize and buffer long texts in small sequential audio frames.

Long-form engine for the OmniVoice HTTP server: request validation, text
segmentation, saved-voice storage and the streaming session worker. The
FastAPI transport lives in :mod:`omnivoice.api.longform`; the user-facing
protocol is documented in ``LONGFORM.md``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import threading
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np

from omnivoice.models.omnivoice import (
    OmniVoiceGenerationConfig,
    VoiceClonePrompt,
)
from omnivoice.utils.common import fix_random_seed

logger = logging.getLogger(__name__)

DEFAULT_TARGET_TOKENS = 120
DEFAULT_FLOW_STEPS = None  # adaptive: full steps, dropping to fast after underrun
DEFAULT_SEED = None  # random seed unless the client pins one
MIN_TARGET_TOKENS = 32
MAX_TARGET_TOKENS = 240
DEFAULT_LEAD_SECONDS = 90.0
MAX_LEAD_SECONDS = 120.0
DEFAULT_BOUNDARY_OVERLAP_MS = 10.0
MIN_BOUNDARY_OVERLAP_MS = 0.0
MAX_BOUNDARY_OVERLAP_MS = 50.0
FULL_QUALITY_FLOW_STEPS = 32
FAST_FLOW_STEPS = 16
MIN_FLOW_STEPS = 4
MAX_FLOW_STEPS = 64
MIN_SEED = 0
MAX_SEED = 2**31 - 1
FAST_MODE_STABLE_SECONDS = 30.0
SYNTH_ATTEMPTS = 5
FRAME_SECONDS = 0.25
# The model fills its fixed target length, so a segment can end on a loud frame.
# Give only the end of the whole answer a short release and trailing silence;
# intermediate junctions already have their own crossfade.
FINAL_FADE_SECONDS = 0.12
FINAL_PAD_SECONDS = 0.15
# Segments are capped well below the 30 s generation limit: in one masked-diffusion
# pass the model reads multi-sentence segments of 20-30 s unreliably and can drop
# words. 15 s (3-4 sentences) matches the chunk size the model's own chunked
# generation uses and measured clean on Whisper word recall (32 and 16 steps).
MAX_SEGMENT_SECONDS = 15.0
SAMPLING_LIMITS = {
    "top_p": (0.05, 1.0),
    "top_k": (1, 100),
    "win_size": (1, 50),
    "tau_r": (0.0, 1.0),
}
SUPPORTED_MODES = ("zero_shot", "cross_lingual", "instruct2")
REFERENCE_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
VOICE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
DEFAULT_VOICE_FILE = "longform_default_voice.json"


class LongformError(ValueError):
    """The request cannot be synthesized as a long-form session."""


@dataclass(frozen=True)
class PlannedSegment:
    index: int
    text: str


# ---------------------------------------------------------------------------
# Settings parsing (same wire format as the CosyVoice long-form API)
# ---------------------------------------------------------------------------


def normalize_flow_steps(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        try:
            value = int(value)
        except ValueError as error:
            raise LongformError(
                f"Flow steps must be a whole number from {MIN_FLOW_STEPS} "
                f"to {MAX_FLOW_STEPS}."
            ) from error
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not MIN_FLOW_STEPS <= value <= MAX_FLOW_STEPS
    ):
        raise LongformError(
            f"Flow steps must be a whole number from {MIN_FLOW_STEPS} "
            f"to {MAX_FLOW_STEPS}."
        )
    return value


def _parse_int_in_range(value, label, minimum, maximum, *, default=None):
    if value is None:
        return default
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return default
    if isinstance(value, bool) or isinstance(value, float):
        raise LongformError(
            f"{label} must be a whole number from {minimum} to {maximum}."
        )
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise LongformError(
            f"{label} must be a whole number from {minimum} to {maximum}."
        ) from error
    if str(parsed) != str(value).strip():
        raise LongformError(
            f"{label} must be a whole number from {minimum} to {maximum}."
        )
    if not minimum <= parsed <= maximum:
        raise LongformError(
            f"{label} must be a whole number from {minimum} to {maximum}."
        )
    return parsed


def _parse_float_in_range(value, label, minimum, maximum, *, default=None):
    if value is None:
        return default
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return default
    if isinstance(value, bool):
        raise LongformError(f"{label} must be a number from {minimum} to {maximum}.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise LongformError(
            f"{label} must be a number from {minimum} to {maximum}."
        ) from error
    if (
        parsed != parsed
        or parsed in (float("inf"), float("-inf"))
        or not minimum <= parsed <= maximum
    ):
        raise LongformError(f"{label} must be a number from {minimum} to {maximum}.")
    return parsed


@dataclass(frozen=True)
class SamplingSettings:
    top_p: float | None = None
    top_k: int | None = None
    win_size: int | None = None
    tau_r: float | None = None

    def overrides(self):
        return {
            name: value
            for name, value in (
                ("top_p", self.top_p),
                ("top_k", self.top_k),
                ("win_size", self.win_size),
                ("tau_r", self.tau_r),
            )
            if value is not None
        }


def parse_sampling_settings(*, top_p=None, top_k=None, win_size=None, tau_r=None):
    """Parse the LLM sampling override fields.

    OmniVoice has no LLM sampling controls, so the fields are validated with
    the same ranges as the CosyVoice API and any actual override is rejected.
    """
    sampling = SamplingSettings(
        top_p=_parse_float_in_range(top_p, "Top-p", *SAMPLING_LIMITS["top_p"]),
        top_k=_parse_int_in_range(top_k, "Top-k", *SAMPLING_LIMITS["top_k"]),
        win_size=_parse_int_in_range(
            win_size, "Repeat window", *SAMPLING_LIMITS["win_size"]
        ),
        tau_r=_parse_float_in_range(
            tau_r, "Repeat threshold", *SAMPLING_LIMITS["tau_r"]
        ),
    )
    if sampling.overrides():
        raise LongformError("LLM sampling overrides are not available for this model.")
    return sampling


@dataclass(frozen=True)
class LongformSettings:
    seed: int | None = None
    flow_steps: int | None = None
    target_tokens: int = DEFAULT_TARGET_TOKENS
    boundary_overlap_ms: float = DEFAULT_BOUNDARY_OVERLAP_MS
    sampling: SamplingSettings = field(default_factory=SamplingSettings)

    @property
    def boundary_overlap_seconds(self):
        return self.boundary_overlap_ms / 1000.0


def parse_longform_settings(
    *,
    seed=None,
    flow_steps=None,
    target_tokens=None,
    boundary_overlap_ms=None,
    top_p=None,
    top_k=None,
    win_size=None,
    tau_r=None,
):
    parsed_seed = _parse_int_in_range(seed, "Seed", MIN_SEED, MAX_SEED)
    if parsed_seed is None:
        parsed_seed = secrets.randbelow(MAX_SEED + 1)
    return LongformSettings(
        seed=parsed_seed,
        flow_steps=normalize_flow_steps(flow_steps),
        target_tokens=_parse_int_in_range(
            target_tokens,
            "Segment size",
            MIN_TARGET_TOKENS,
            MAX_TARGET_TOKENS,
            default=DEFAULT_TARGET_TOKENS,
        ),
        boundary_overlap_ms=_parse_float_in_range(
            boundary_overlap_ms,
            "Boundary overlap",
            MIN_BOUNDARY_OVERLAP_MS,
            MAX_BOUNDARY_OVERLAP_MS,
            default=DEFAULT_BOUNDARY_OVERLAP_MS,
        ),
        sampling=parse_sampling_settings(
            top_p=top_p, top_k=top_k, win_size=win_size, tau_r=tau_r
        ),
    )


# ---------------------------------------------------------------------------
# Text segmentation
# ---------------------------------------------------------------------------

_POUNC = ".?!;:…。？！；："
_CLOSING = '"”»’)]}」』）】》'
_TERMINAL = "."
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
# Common Russian abbreviations whose trailing dot is not a sentence boundary.
# Without this list the planner treats "г. Москва" as two sentences (or as
# separate segments), and the synthesis model has to guess what the fragment
# means. Single-letter entries also cover spaced forms such as "т. е.".
_RU_ABBREVIATIONS = frozenset(
    {
        "г",
        "гг",
        "д",
        "е",
        "им",
        "кв",
        "коп",
        "корп",
        "млн",
        "млрд",
        "наб",
        "обл",
        "оф",
        "пер",
        "пл",
        "пос",
        "пр",
        "просп",
        "пгт",
        "р-н",
        "рис",
        "руб",
        "с",
        "см",
        "ср",
        "стр",
        "табл",
        "т",
        "тыс",
        "ул",
        "чел",
        "экз",
    }
)


def _abbreviation_before(text, position):
    """Whether a dot at ``position`` closes a Russian abbreviation."""
    start = position - 1
    while start >= 0 and (text[start].isalpha() or text[start] == "-"):
        start -= 1
    word = text[start + 1 : position]
    if not word or not word.casefold().strip("abcdefghijklmnopqrstuvwxyz"):
        return False
    lowered = word.casefold().replace("ё", "е")
    if lowered in _RU_ABBREVIATIONS:
        return True
    # Initials such as "А. С. Пушкин": one upper-case Cyrillic letter followed by
    # another upper-case letter or an initial. Lower-case letters after a full
    # stop remain sentence boundaries.
    if len(word) == 1 and word.isupper():
        cursor = position + 1
        while cursor < len(text) and text[cursor] in " \t":
            cursor += 1
        return cursor < len(text) and text[cursor].isupper()
    return False


def _dot_inside_token(text, position):
    """Whether ``.`` / ``:`` at position joins parts of one number or name."""
    if position <= 0 or position >= len(text) - 1:
        return False
    # Check abbreviations even when the dot is followed by a space: "г. Москва",
    # "т. е.", "См. example.com" must not become isolated one-word phrases.
    if text[position] == "." and _abbreviation_before(text, position):
        return True
    left, right = text[position - 1], text[position + 1]
    if not (left.isalnum() and right.isalnum()):
        return False
    if left.isdigit() and right.isdigit():
        return True
    return bool(left.isascii() and right.isascii())


def _split_clauses(text):
    """Split after clause punctuation without breaking decimal/thousands commas."""
    clauses = []
    start = 0
    for index, char in enumerate(text):
        if char not in ",;:—–，、":
            continue
        # "1,5", "10,000" and "12:30" are parts of one number, not clauses.
        if (
            0 < index < len(text) - 1
            and text[index - 1].isdigit()
            and text[index + 1].isdigit()
        ):
            continue
        clause = text[start : index + 1].strip()
        if clause:
            clauses.append(clause)
        start = index + 1
    tail = text[start:].strip()
    if tail:
        clauses.append(tail)
    return clauses


def _has_terminal(piece):
    piece = piece.rstrip()
    while piece and piece[-1] in _CLOSING:
        piece = piece[:-1]
    return bool(piece) and piece[-1] in _POUNC


def split_phrases(text):
    """Split text at sentence boundaries, keeping closing marks attached.

    A dot inside a number (`1.5`, `03.05.2026`) or an ASCII / lowercase
    abbreviation (`example.com`, `т.д.`) does not end a phrase. A line break
    ends a phrase; a missing sentence mark is appended so every phrase can be
    spoken on its own.
    """
    if not text:
        return []
    phrases = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char in _POUNC:
            if char in ".:" and _dot_inside_token(text, index):
                index += 1
                continue
            # A colon introducing a direct quote is not an utterance boundary:
            # "Он сказал: «Привет!»" should be synthesized as one sentence.
            if char == ":":
                cursor = index + 1
                while cursor < length and text[cursor] in " \t":
                    cursor += 1
                if cursor < length and text[cursor] in "«\"„“'":
                    index += 1
                    continue
            # Keep a run such as "?!" together with closing quotes and
            # brackets (`!»`, `?)`) so the closing mark does not begin the
            # next phrase.
            end = index + 1
            while end < length and (text[end] in _POUNC or text[end] in _CLOSING):
                end += 1
            if text[start:end].strip():
                phrases.append(text[start:end])
            start = end
            index = end
            continue
        if char == "\n":
            piece = text[start:index]
            if piece.strip():
                piece = piece.rstrip()
                if not _has_terminal(piece):
                    piece += _TERMINAL
                phrases.append(piece)
            start = index + 1
        index += 1

    tail = text[start:]
    if tail.strip():
        tail = tail.rstrip()
        if not _has_terminal(tail):
            tail += _TERMINAL
        phrases.append(tail)
    return [phrase.strip() for phrase in phrases if phrase.strip()]


def _join_pieces(parts):
    """Join phrases with spaces, except across CJK boundaries."""
    out = ""
    for part in parts:
        if not out:
            out = part
        elif _CJK_RE.search(out[-1]) or _CJK_RE.search(part[:1]):
            out += part
        else:
            out += " " + part
    return out


def _split_phrase_to_budget(
    text, measure_tokens, limit, measure_seconds=None, max_seconds=None
):
    """Split one over-budget phrase at clause boundaries, spaces, then chars."""

    def over(part):
        if measure_tokens(part) > limit:
            return True
        return (
            max_seconds is not None
            and measure_seconds is not None
            and measure_seconds(part) > max_seconds
        )

    if not over(text):
        return [text]
    clauses = _split_clauses(text)
    if len(clauses) == 1:
        clauses = [part for part in text.split() if part]
    if len(clauses) > 1:
        chunks = []
        current = []
        for clause in clauses:
            if not current:
                current = [clause]
            elif not over(_join_pieces(current + [clause])):
                current.append(clause)
            else:
                chunks.append(_join_pieces(current))
                current = [clause]
        if current:
            chunks.append(_join_pieces(current))
        if len(chunks) > 1 or (chunks and not over(chunks[0])):
            pieces = []
            for chunk in chunks:
                if over(chunk):
                    pieces.extend(
                        _split_phrase_to_budget(
                            chunk, measure_tokens, limit, measure_seconds, max_seconds
                        )
                    )
                else:
                    pieces.append(chunk)
            return pieces
    # A single word longer than the budget (or an endless unbreakable clause):
    # a character split is the last resort, still preferable to one enormous
    # segment on which the speech model can stop early or start repeating.
    chunks = []
    current = ""
    for char in text:
        if current and over(current + char):
            chunks.append(current)
            current = char
        else:
            current += char
    if current:
        chunks.append(current)
    return chunks


def plan_segments(
    phrases,
    measure_tokens,
    target_tokens=DEFAULT_TARGET_TOKENS,
    measure_seconds=None,
    max_seconds=None,
):
    """Keep the first phrase short, merge later ones, and split over-budget phrases."""
    target_tokens = max(target_tokens, 1)
    phrases = [phrase.strip() for phrase in phrases if phrase and phrase.strip()]
    if not phrases:
        return []

    def over(phrase):
        if measure_tokens(phrase) > target_tokens:
            return True
        return (
            max_seconds is not None
            and measure_seconds is not None
            and measure_seconds(phrase) > max_seconds
        )

    budgeted = []
    for phrase in phrases:
        if over(phrase):
            budgeted.extend(
                _split_phrase_to_budget(
                    phrase, measure_tokens, target_tokens, measure_seconds, max_seconds
                )
            )
        else:
            budgeted.append(phrase)
    phrases = [phrase for phrase in budgeted if phrase]
    if not phrases:
        return []

    segments = [phrases[0]]
    merged = []
    merged_tokens = 0
    merged_seconds = 0.0
    for phrase in phrases[1:]:
        tokens = measure_tokens(phrase)
        seconds = measure_seconds(phrase) if measure_seconds is not None else 0.0
        if merged and (
            merged_tokens + tokens > target_tokens
            or (max_seconds is not None and merged_seconds + seconds > max_seconds)
        ):
            segments.append(_join_pieces(merged))
            merged, merged_tokens, merged_seconds = [], 0, 0.0
        merged.append(phrase)
        merged_tokens += tokens
        merged_seconds += seconds
    if merged:
        segments.append(_join_pieces(merged))
    return segments


def _count_tokens(model, text):
    tokenizer = getattr(model, "text_tokenizer", None)
    if tokenizer is None:
        return max(1, len(text.split()))
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        try:
            return len(tokenizer.encode(text))
        except Exception:
            return max(1, len(text.split()))
    except Exception:
        return max(1, len(text.split()))


def _model_frame_rate(model):
    tokenizer = getattr(model, "audio_tokenizer", None)
    config = getattr(tokenizer, "config", None)
    return int(getattr(config, "frame_rate", 25) or 25)


# ---------------------------------------------------------------------------
# Saved voices
# ---------------------------------------------------------------------------


class VoiceStore:
    """Saved voice clone profiles kept as ``VoiceClonePrompt`` files on disk."""

    def __init__(self, root_dir):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache = {}
        self._lock = threading.Lock()

    @staticmethod
    def check_name(name):
        name = (name or "").strip()
        if not name:
            raise LongformError("Enter a name for the voice.")
        if name.startswith("longform-") or not VOICE_NAME_RE.fullmatch(name):
            raise LongformError(
                "The voice name may contain only Latin letters, digits, dots, "
                "dashes and underscores, and must not start with longform-."
            )
        return name

    def _path(self, name):
        return self.root / f"{name}.pt"

    def names(self):
        try:
            entries = list(self.root.glob("*.pt"))
        except OSError:
            return []
        return sorted(
            entry.stem for entry in entries if VOICE_NAME_RE.fullmatch(entry.stem)
        )

    def exists(self, name):
        return self._path(name).is_file()

    def load(self, name):
        name = self.check_name(name)
        path = self._path(name)
        with self._lock:
            cached = self._cache.get(name)
            if cached is not None and cached[0] == path.stat().st_mtime:
                return cached[1]
        try:
            prompt = VoiceClonePrompt.load(str(path))
        except Exception as error:
            raise LongformError("The selected saved voice is not available.") from error
        with self._lock:
            self._cache[name] = (path.stat().st_mtime, prompt)
        return prompt

    def save(self, name, prompt):
        name = self.check_name(name)
        path = self._path(name)
        temporary = path.with_suffix(".pt.tmp")
        prompt.save(str(temporary))
        os.replace(temporary, path)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        with self._lock:
            self._cache[name] = (mtime, prompt)

    def delete(self, name):
        name = self.check_name(name)
        path = self._path(name)
        if not path.is_file():
            raise LongformError("The selected saved voice is not available.")
        path.unlink()
        with self._lock:
            self._cache.pop(name, None)
        if self.get_default() == name:
            self.set_default("")

    def _default_path(self):
        return self.root / DEFAULT_VOICE_FILE

    def get_default(self):
        try:
            with open(self._default_path(), encoding="utf-8") as source:
                name = json.load(source).get("default_voice", "")
        except (OSError, ValueError):
            return ""
        name = (name or "").strip()
        return name if self.exists(name) else ""

    def set_default(self, name):
        name = (name or "").strip()
        path = self._default_path()
        if not name:
            try:
                os.unlink(path)
            except OSError:
                pass
            return ""
        if not self.exists(name):
            raise LongformError("The selected saved voice is not available.")
        temporary = path.with_suffix(".json.tmp")
        with open(temporary, "w", encoding="utf-8") as output:
            json.dump({"default_voice": name}, output)
        os.replace(temporary, path)
        return name


# ---------------------------------------------------------------------------
# Request preparation
# ---------------------------------------------------------------------------


def _validate_reference(prompt_wav):
    if prompt_wav is None:
        raise LongformError("A reference audio clip is required for this mode.")
    if not isinstance(prompt_wav, (str, os.PathLike)):
        return
    path = os.fspath(prompt_wav)
    if not os.path.isfile(path):
        raise LongformError("The reference audio file was not found.")
    if not path.lower().endswith(REFERENCE_EXTENSIONS):
        raise LongformError("The reference audio file was not found.")
    try:
        import torchaudio

        info = torchaudio.info(path)
    except Exception as error:
        raise LongformError("Could not read the reference audio.") from error
    if info.sample_rate < 16000:
        raise LongformError(
            "The reference audio sample rate must be at least 16000 Hz."
        )
    if not 0 < info.num_frames <= 30 * info.sample_rate:
        raise LongformError(
            "The reference audio must be longer than zero and at most 30 seconds."
        )


def create_saved_voice(model, prompt_wav, prompt_text, inference_lock=None):
    """Build a ``VoiceClonePrompt`` from a reference clip under the model lock."""
    _validate_reference(prompt_wav)
    if inference_lock is None:
        return model.create_voice_clone_prompt(
            ref_audio=prompt_wav, ref_text=prompt_text
        )
    with inference_lock:
        return model.create_voice_clone_prompt(
            ref_audio=prompt_wav, ref_text=prompt_text
        )


class LongformRequest:
    """Everything needed to synthesize planned segments with one voice profile."""

    def __init__(
        self,
        model,
        mode,
        segments,
        est_seconds,
        voice_id,
        prompt,
        instruction,
        seed,
        language,
    ):
        self.model = model
        self.mode = mode
        self.segments = segments
        self.est_seconds = est_seconds
        self.voice_id = voice_id
        self.prompt = prompt
        self.instruction = instruction
        self.seed = seed
        self.language = language
        self.sample_rate = int(getattr(model, "sample_rate", 0) or getattr(model, "sampling_rate", 0) or 24000)
        self.frame_rate = _model_frame_rate(model)

    def synthesize(self, text, steps, seed):
        config = OmniVoiceGenerationConfig(
            num_step=int(steps),
            pad_duration=0.0,
            fade_duration=0.0,
            audio_chunk_threshold=1e9,
            postprocess_output=True,
        )
        fix_random_seed(seed)
        audio = self.model.generate(
            text=text,
            language=self.language,
            voice_clone_prompt=self.prompt,
            instruct=self.instruction,
            generation_config=config,
        )
        return audio[0]


def prepare_longform_request(
    model,
    voice_store,
    *,
    mode,
    tts_text,
    spk_id="",
    prompt_text="",
    prompt_wav=None,
    instruct_text="",
    seed=None,
    target_tokens=DEFAULT_TARGET_TOKENS,
    language=None,
    inference_lock=None,
):
    """Validate a request, resolve the voice and split the text into segments."""
    mode = (mode or "zero_shot").strip().lower()
    if mode == "instruct":
        mode = "instruct2"
    if mode not in SUPPORTED_MODES:
        raise LongformError("Unsupported synthesis mode.")

    tts_text = (tts_text or "").strip()
    if not tts_text:
        raise LongformError("Enter text to synthesize.")
    spk_id = (spk_id or "").strip()
    prompt_text = (prompt_text or "").strip()
    instruct_text = (instruct_text or "").strip()
    language = (language or "").strip() or None

    prompt = None
    voice_id = ""
    instruction = None
    if mode == "zero_shot":
        if spk_id:
            prompt = voice_store.load(spk_id)
            voice_id = spk_id
        else:
            if prompt_wav is None:
                raise LongformError(
                    "Upload a reference audio clip or select a saved voice."
                )
            if not prompt_text:
                raise LongformError("Enter the transcript of the reference audio.")
            prompt = create_saved_voice(model, prompt_wav, prompt_text, inference_lock)
            voice_id = f"longform-{uuid.uuid4().hex}"
    elif mode == "cross_lingual":
        if spk_id:
            prompt = voice_store.load(spk_id)
            voice_id = spk_id
        else:
            if prompt_wav is None:
                raise LongformError(
                    "Upload a reference audio clip or select a saved voice for "
                    "cross-language synthesis."
                )
            # Without a transcript, let the ASR model transcribe when it is
            # loaded; otherwise fall back to an empty transcript.
            resolved_text = prompt_text or (
                None if getattr(model, "_asr_pipe", None) else ""
            )
            prompt = create_saved_voice(
                model, prompt_wav, resolved_text, inference_lock
            )
            voice_id = f"longform-{uuid.uuid4().hex}"
    else:  # instruct2
        if prompt_wav is None:
            raise LongformError(
                "Upload a reference audio clip for natural-language control."
            )
        if not instruct_text:
            raise LongformError("Enter a speech instruction.")
        prompt = create_saved_voice(
            model, prompt_wav, prompt_text or None, inference_lock
        )
        voice_id = f"longform-{uuid.uuid4().hex}"
        try:
            # Validate the instruction early; generate() would raise the same
            # error later, at synthesis time.
            from omnivoice.models.omnivoice import _resolve_instruct

            instruction = _resolve_instruct(instruct_text)
        except ValueError as error:
            raise LongformError(str(error)) from error

    phrases = split_phrases(tts_text)
    if not phrases:
        raise LongformError("The text contains nothing to pronounce.")

    ref_tokens = prompt.ref_audio_tokens.size(-1) if prompt is not None else None
    ref_text = prompt.ref_text if prompt is not None else None
    frame_rate = _model_frame_rate(model)

    def measure_tokens(text):
        return _count_tokens(model, text)

    def measure_seconds(text):
        try:
            tokens = model._estimate_target_tokens(
                text, ref_text, ref_tokens, speed=1.0
            )
            return tokens / max(frame_rate, 1)
        except Exception:
            return 0.0

    segments = plan_segments(
        phrases,
        measure_tokens,
        target_tokens=target_tokens,
        measure_seconds=measure_seconds,
        max_seconds=MAX_SEGMENT_SECONDS,
    )
    if not segments:
        raise LongformError("The text contains nothing to pronounce.")
    est_seconds = [measure_seconds(segment) for segment in segments]
    return LongformRequest(
        model,
        mode,
        segments,
        est_seconds,
        voice_id,
        prompt,
        instruction,
        seed,
        language,
    )


# ---------------------------------------------------------------------------
# Session worker
# ---------------------------------------------------------------------------


class LongformSession:
    """A worker synthesizes ahead while consumers read ordered events."""

    def __init__(
        self,
        request,
        *,
        lead_seconds=DEFAULT_LEAD_SECONDS,
        settings=None,
        inference_lock=None,
        full_steps=FULL_QUALITY_FLOW_STEPS,
        fast_steps=FAST_FLOW_STEPS,
    ):
        self.request = request
        self.settings = settings or LongformSettings(seed=request.seed)
        self.fixed_flow_steps = normalize_flow_steps(self.settings.flow_steps)
        self.sample_rate = request.sample_rate
        self.lead_seconds = max(1.0, min(float(lead_seconds), MAX_LEAD_SECONDS))
        self.inference_lock = inference_lock
        self.full_steps = int(full_steps)
        self.fast_steps = int(fast_steps)
        self.condition = threading.Condition()
        self.events = deque()
        self.credit = self.lead_seconds
        self.paused = False
        self.fast_mode = False
        self._startup_fast_pending = True
        self.fast_played_seconds = 0.0
        self.cancelled = False
        self.started = False
        self.terminal = False
        self._carry = None
        # True when self._carry holds the tail of a finished segment and must
        # cross-fade onto the next segment; False while it is a mid-segment
        # frame tail that rejoins the next frame unchanged.
        self._carry_is_boundary = False
        self._cleanup_lock = threading.Lock()
        self._released = False
        self._thread = None
        self._boundary_overlap = max(
            0, int(round(self.sample_rate * self.settings.boundary_overlap_seconds))
        )
        self._final_fade_samples = max(
            0, int(round(self.sample_rate * FINAL_FADE_SECONDS))
        )
        self._final_pad_samples = max(
            0, int(round(self.sample_rate * FINAL_PAD_SECONDS))
        )
        self.finished_at = None

    # -- consumer API -------------------------------------------------------

    def start(self):
        with self.condition:
            if self.started or self.cancelled:
                return
            self.started = True
        self._thread = threading.Thread(
            target=self._run, name="omnivoice-longform", daemon=True
        )
        self._thread.start()

    def next_event(self, timeout=None):
        with self.condition:
            if not self.events:
                self.condition.wait(timeout)
            if not self.events:
                return None
            return self.events.popleft()

    def add_credit(self, seconds):
        try:
            seconds = float(seconds)
        except (TypeError, ValueError):
            return
        if not seconds > 0:
            return
        with self.condition:
            if not self.cancelled:
                self.credit = min(self.credit + seconds, MAX_LEAD_SECONDS * 2)
                if self.fast_mode:
                    self.fast_played_seconds += seconds
                self.condition.notify_all()

    def report_underrun(self):
        if self.fixed_flow_steps is not None:
            return
        with self.condition:
            self.fast_mode = True
            self.fast_played_seconds = 0.0

    def set_paused(self, paused):
        with self.condition:
            self.paused = bool(paused)
            self.condition.notify_all()

    def cancel(self):
        with self.condition:
            if self.cancelled:
                return
            self.cancelled = True
            self.events = deque(event for event in self.events if event[0] != "audio")
            self.condition.notify_all()

    def close(self):
        self.cancel()
        with self.condition:
            started = self.started
        if not started:
            self._release_resources()

    # -- worker -------------------------------------------------------------

    def _emit_json(self, payload):
        with self.condition:
            self.events.append(("json", payload))
            if payload.get("type") in ("done", "error", "cancelled"):
                self.terminal = True
                self.finished_at = perf_counter()
            self.condition.notify_all()

    def _emit_audio(self, samples):
        if samples.size == 0:
            return
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        with self.condition:
            if self.cancelled:
                return
            if self.credit is not None:
                self.credit -= samples.size / self.sample_rate
            self.events.append(("audio", pcm))
            self.condition.notify_all()

    def _wait_for_turn(self):
        with self.condition:
            while not self.cancelled and (
                self.paused or (self.credit is not None and self.credit <= 0)
            ):
                self.condition.wait(0.25)
            return not self.cancelled

    def _acquire_model(self):
        """Take the shared inference lock, aborting when the session cancels."""
        lock = self.inference_lock
        if lock is None:
            return True
        while True:
            with self.condition:
                if self.cancelled:
                    return False
            if lock.acquire(timeout=0.25):
                with self.condition:
                    if self.cancelled:
                        lock.release()
                        return False
                return True

    def _flow_steps_for_next_segment(self):
        if self.fixed_flow_steps is not None:
            steps = self.fixed_flow_steps
        else:
            with self.condition:
                # Start quickly: the first sentence alone is synthesized before
                # any audio can be played, so use the fast decoder for it.
                # Later segments return to full quality unless an underrun
                # explicitly puts the session back into fast mode.
                if self._startup_fast_pending:
                    self._startup_fast_pending = False
                    return self.fast_steps < self.full_steps, self.fast_steps
                if (
                    self.fast_mode
                    and self.fast_played_seconds >= FAST_MODE_STABLE_SECONDS
                ):
                    self.fast_mode = False
                steps = self.fast_steps if self.fast_mode else self.full_steps
        return steps < self.full_steps, steps

    def _crossfade(self, previous, current):
        overlap = min(len(previous), len(current), self._boundary_overlap)
        if overlap <= 0:
            return np.concatenate([previous, current])
        ramp = np.linspace(0.0, np.pi / 2, overlap, dtype=np.float32)
        mixed = previous[:overlap] * np.cos(ramp) + current[:overlap] * np.sin(ramp)
        return np.concatenate([mixed, previous[overlap:], current[overlap:]])

    def _apply_final_release(self, samples):
        """Fade and pad the end of the complete answer, not every segment."""
        samples = np.asarray(samples, dtype=np.float32).copy()
        if samples.size == 0:
            return samples
        fade = min(self._final_fade_samples, samples.size // 2)
        if fade > 0:
            ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            samples[-fade:] *= ramp
        if self._final_pad_samples > 0:
            samples = np.concatenate(
                [samples, np.zeros(self._final_pad_samples, dtype=np.float32)]
            )
        return samples

    def _synthesize_with_retries(self, segment, steps):
        """Synthesize one segment, retrying degenerate results with a new seed."""
        estimate = (
            self.request.est_seconds[segment.index]
            if segment.index < len(self.request.est_seconds)
            else 0.0
        )
        min_expected = max(0.5, 0.2 * estimate)
        best = None
        for attempt in range(SYNTH_ATTEMPTS):
            if not self._acquire_model():
                return None
            try:
                audio = self.request.synthesize(
                    segment.text,
                    steps,
                    self.settings.seed + attempt,
                )
            except Exception:
                if attempt == SYNTH_ATTEMPTS - 1:
                    raise
                logger.exception("Long-form segment %d synthesis failed", segment.index)
                continue
            finally:
                if self.inference_lock is not None:
                    self.inference_lock.release()
            samples = np.asarray(audio, dtype=np.float32).reshape(-1)
            if samples.size == 0:
                continue
            if best is None or samples.size > best.size:
                best = samples
            if samples.size / self.sample_rate >= min_expected:
                return samples
        if best is None:
            raise RuntimeError("The segment produced no audio.")
        return best

    def _emit_segment(self, segment, final_segment, steps):
        samples = self._synthesize_with_retries(segment, steps)
        if samples is None:
            return
        if final_segment:
            samples = self._apply_final_release(samples)
        frame_size = max(1, round(self.sample_rate * FRAME_SECONDS))
        overlap = self._boundary_overlap
        offset = 0
        while offset < samples.size:
            if not self._wait_for_turn():
                return
            chunk = samples[offset : offset + frame_size]
            offset += chunk.size
            if self._carry is not None:
                if self._carry_is_boundary:
                    # Segment boundary: blend the previous segment's tail in.
                    chunk = self._crossfade(self._carry, chunk)
                else:
                    # Mid-segment frame tail: rejoin it unchanged so no
                    # samples are re-weighted or dropped inside a segment.
                    chunk = np.concatenate([self._carry, chunk])
                self._carry = None
                self._carry_is_boundary = False
            if overlap == 0:
                self._emit_audio(chunk)
                continue
            # Hold back the last `overlap` samples; they join the next frame
            # (same segment) or cross-fade into the next segment's head.
            if chunk.size > overlap:
                self._emit_audio(chunk[:-overlap])
                self._carry = chunk[-overlap:].copy()
            else:
                self._carry = chunk
        self._carry_is_boundary = self._carry is not None
        if final_segment and not self.cancelled and self._carry is not None:
            self._emit_audio(self._carry)
            self._carry = None

    def _run(self):
        try:
            self._emit_json(
                {
                    "type": "started",
                    "sample_rate": self.sample_rate,
                    "segments": len(self.request.segments),
                    "settings": asdict(self.settings),
                }
            )
            total = len(self.request.segments)
            for position, index in enumerate(range(total)):
                if not self._wait_for_turn():
                    break
                fast, steps = self._flow_steps_for_next_segment()
                with self.condition:
                    if self.cancelled:
                        break
                    self._emit_json(
                        {
                            "type": "segment",
                            "state": "start",
                            "index": index,
                            "text": self.request.segments[index],
                            "fast": fast,
                            "flow_steps": steps,
                        }
                    )
                self._emit_segment(
                    PlannedSegment(index, self.request.segments[index]),
                    position == total - 1,
                    steps,
                )
                with self.condition:
                    if self.cancelled:
                        break
                    self._emit_json({"type": "segment", "state": "end", "index": index})
            with self.condition:
                self._emit_json({"type": "cancelled" if self.cancelled else "done"})
        except Exception:
            logger.exception("Long-form synthesis failed")
            with self.condition:
                if self.cancelled:
                    self._emit_json({"type": "cancelled"})
                else:
                    self._emit_json(
                        {
                            "type": "error",
                            "message": "Speech synthesis failed for this text.",
                        }
                    )
        finally:
            self._carry = None
            self._release_resources()

    def _release_resources(self):
        with self._cleanup_lock:
            if self._released:
                return
            self._released = True
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.exception("Could not release CUDA cache after long-form synthesis")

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

"""Word-recall probe for the long-form segmentation.

Synthesizes the segments a long-form session would plan, transcribes them with
the model's Whisper ASR and reports how many words of each segment survive.
Flags segments whose recall drops below the threshold — the "swallowed words"
failure mode of long multi-sentence masked-diffusion passes.

Nothing is written to disk; everything stays in memory.

Example:
    python tools/longform_recall_probe.py --voice voices/test6.pt --seeds 6
"""

import argparse
import difflib
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from omnivoice.cli.longform import (
    FAST_FLOW_STEPS,
    FULL_QUALITY_FLOW_STEPS,
    VoiceStore,
    prepare_longform_request,
)
from omnivoice.models.omnivoice import (
    OmniVoice,
    OmniVoiceGenerationConfig,
    VoiceClonePrompt,
)
from omnivoice.utils.common import fix_random_seed

DEFAULT_TEXT = (
    "Сегодня мы поговорим о том, как устроена человеческая память. Память — это не "
    "единый процесс, а несколько отдельных систем, которые работают одновременно. "
    "Кратковременная память удерживает информацию всего несколько секунд. "
    "Долговременная память способна хранить знания годами и даже десятилетиями. "
    "Учёные выделяют три основных этапа: запоминание, хранение и воспроизведение. "
    "На этапе запоминания мозг отбирает то, что кажется важным. "
    "Эмоционально окрашенные события запоминаются гораздо лучше. Например, человек "
    "помнит свой первый день в школе, но не помнит, что ел на обед во вторник. "
    "Сон играет ключевую роль в закреплении следов памяти. Во время глубокого сна "
    "гиппокамп повторяет свежие впечатления и передаёт их в кору головного мозга. "
    "Поэтому зубрёжка всю ночь перед экзаменом работает хуже, чем сон. Забывание — "
    "это не сбой, а нормальная часть работы мозга. Мозг удаляет лишнее, чтобы "
    "освободить место для нового. Чтобы запоминать эффективнее, стоит повторять "
    "материал через растущие интервалы: через час, через день, через неделю. "
    "Полезно связывать новые факты с тем, что уже известно. И конечно, важны "
    "движение, прогулки и полноценное питание. В 1968 году эту идею проверили в "
    "эксперименте с двадцатью четырьмя студентами, то есть на небольшой выборке. "
    "Результаты показали рост точности примерно на пятнадцать процентов. "
    "Подведём итог. Память можно тренировать, как мышцу. Регулярная практика, "
    "любопытство и хороший сон — вот три кита, на которых она держится."
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Measure Whisper word recall of long-form segments."
    )
    parser.add_argument("--model", default="k2-fsa/OmniVoice")
    parser.add_argument(
        "--voice", default="voices/test6.pt", help="Saved voice .pt file."
    )
    parser.add_argument(
        "--text", default=None, help="Text file with the text to synthesize."
    )
    parser.add_argument("--seeds", type=int, default=4, help="Random seeds to try.")
    parser.add_argument("--target-tokens", type=int, default=120)
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[FULL_QUALITY_FLOW_STEPS, FAST_FLOW_STEPS],
    )
    parser.add_argument("--recall", type=float, default=0.97, help="Fail threshold.")
    parser.add_argument("--language", default=None)
    return parser


def normalize(text):
    """Lowercase, fold ё→е and split into word tokens."""
    return re.findall(r"\w+", text.lower().replace("ё", "е"), re.UNICODE)


def word_recall(reference, hypothesis):
    """Fraction of reference words present in the ASR hypothesis."""
    left, right = normalize(reference), normalize(hypothesis)
    matcher = difflib.SequenceMatcher(None, left, right, autojunk=False)
    return sum(block.size for block in matcher.get_matching_blocks()) / max(
        1, len(left)
    )


def synthesize(model, prompt, text, steps, seed, language):
    config = OmniVoiceGenerationConfig(
        num_step=int(steps),
        pad_duration=0.0,
        fade_duration=0.0,
        audio_chunk_threshold=1e9,
        postprocess_output=True,
    )
    fix_random_seed(seed)
    audio = model.generate(
        text=text,
        language=language,
        voice_clone_prompt=prompt,
        generation_config=config,
    )
    return np.asarray(audio[0], dtype=np.float32).reshape(-1)


def main(argv=None):
    logging.disable(logging.ERROR)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    args = build_parser().parse_args(argv)

    model = OmniVoice.from_pretrained(
        args.model, device_map="cuda", dtype=torch.float16, load_asr=True
    )
    prompt = VoiceClonePrompt.load(args.voice)
    text = Path(args.text).read_text(encoding="utf-8") if args.text else DEFAULT_TEXT

    voice_path = Path(args.voice)
    voice_store = VoiceStore(voice_path.parent)
    request = prepare_longform_request(
        model,
        voice_store,
        mode="zero_shot",
        tts_text=text,
        spk_id=voice_path.stem,
        target_tokens=args.target_tokens,
    )
    segments = request.segments
    print(
        f"Planned {len(segments)} segments, "
        f"target_tokens={args.target_tokens}, voice={args.voice}"
    )

    failures = 0
    runs = 0
    started = time.perf_counter()
    for seed in range(args.seeds):
        for index, segment in enumerate(segments):
            for steps in args.steps:
                runs += 1
                audio = synthesize(
                    model, prompt, segment, steps, seed + 1, args.language
                )
                hypothesis = model.transcribe((audio, model.sampling_rate))
                recall = word_recall(segment, hypothesis)
                # Words heard vs words expected: ~1.0 with lowered recall
                # means the ASR re-worded content, not that audio dropped it.
                ratio = len(normalize(hypothesis)) / max(1, len(normalize(segment)))
                mark = "ok"
                if recall < args.recall:
                    mark = "FAIL"
                    failures += 1
                print(
                    f"seed={seed + 1} seg={index + 1}/{len(segments)} steps={steps} "
                    f"est={request.est_seconds[index]:.1f}s "
                    f"audio={len(audio) / model.sampling_rate:.1f}s "
                    f"recall={recall:.2f} words={ratio:.2f} {mark}",
                    flush=True,
                )
                if mark == "FAIL":
                    print(f"  text: {segment}", flush=True)
                    print(f"  asr:  {hypothesis.strip()}", flush=True)
    elapsed = time.perf_counter() - started
    print(
        f"Done: {runs} runs, {failures} failures (< {args.recall:.2f}), "
        f"{elapsed:.0f} s wall"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

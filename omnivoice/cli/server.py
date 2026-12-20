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
"""
HTTP server for OmniVoice long-form synthesis.

Serves the CosyVoice-compatible long-form API (see ``LONGFORM.md``) plus the
Gradio demo on ``/``. Designed as a drop-in replacement for the local
CosyVoice deployment consumed by external clients (e.g. the DeepSeek Harness
voice-dialog plugin).

Usage:
    omnivoice-server --model /path/to/checkpoint --port 50000
"""

import argparse
import logging
import threading

import torch

from omnivoice import OmniVoice
from omnivoice.cli.longform import FAST_FLOW_STEPS, FULL_QUALITY_FLOW_STEPS
from omnivoice.utils.common import get_best_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnivoice-server",
        description="Serve OmniVoice long-form synthesis over HTTP.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default="k2-fsa/OmniVoice",
        help="Model checkpoint path or HuggingFace repo id.",
    )
    parser.add_argument(
        "--device", default=None, help="Device to use. Auto-detected if not specified."
    )
    parser.add_argument(
        "--ip", default="127.0.0.1", help="Server IP (default: 127.0.0.1)."
    )
    parser.add_argument(
        "--port", type=int, default=50000, help="Server port (default: 50000)."
    )
    parser.add_argument(
        "--voices-dir",
        default="voices",
        help="Directory for saved voice profiles (created if missing).",
    )
    parser.add_argument(
        "--no-asr",
        action="store_true",
        default=False,
        help="Skip loading the Whisper ASR model; reference transcription "
        "will be unavailable for cross-language clips.",
    )
    parser.add_argument(
        "--asr-model",
        default="openai/whisper-large-v3-turbo",
        help="ASR model path or HuggingFace repo id.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Default language for synthesis when a request does not specify one.",
    )
    parser.add_argument(
        "--num-step",
        type=int,
        default=FULL_QUALITY_FLOW_STEPS,
        help="Full-quality decoding steps used by long-form sessions.",
    )
    parser.add_argument(
        "--fast-num-step",
        type=int,
        default=FAST_FLOW_STEPS,
        help="Fast decoding steps used after a client reports an underrun.",
    )
    parser.add_argument(
        "--no-demo",
        action="store_true",
        default=False,
        help="Do not mount the Gradio demo on /.",
    )
    return parser


def warm_up_model(model, inference_lock):
    """Run one short generation in the background so the first request is fast."""

    def run():
        try:
            if inference_lock is not None:
                with inference_lock:
                    model.generate(text="Hello.", generation_config=None, num_step=4)
            else:
                model.generate(text="Hello.", generation_config=None, num_step=4)
            logging.info("Model warm-up finished.")
        except Exception:
            logging.warning(
                "Model warm-up failed; the first request may be slower", exc_info=True
            )

    thread = threading.Thread(target=run, name="omnivoice-warmup", daemon=True)
    thread.start()
    return thread


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    args = build_parser().parse_args(argv)

    device = args.device or get_best_device()
    logging.info("Loading model from %s, device=%s ...", args.model, device)
    model = OmniVoice.from_pretrained(
        args.model,
        device_map=device,
        dtype=torch.float16,
        load_asr=not args.no_asr,
        asr_model_name=args.asr_model,
    )

    inference_lock = threading.Lock()

    from omnivoice.api.longform import LongformManager, build_longform_router
    from omnivoice.cli.longform import VoiceStore

    voice_store = VoiceStore(args.voices_dir)
    manager = LongformManager(
        model,
        voice_store,
        inference_lock=inference_lock,
        default_language=args.language,
        full_steps=args.num_step,
        fast_steps=args.fast_num_step,
    )

    demo = None
    if not args.no_demo:
        from omnivoice.cli.demo import build_demo

        demo = build_demo(
            model,
            args.model,
            inference_lock=inference_lock,
            voice_store=voice_store,
        )
        demo.queue()

    warm_up_model(model, inference_lock)

    import uvicorn
    from fastapi import FastAPI

    app = FastAPI(title="OmniVoice long-form server", docs_url=None, redoc_url=None)
    app.include_router(build_longform_router(manager))
    if demo is not None:
        import gradio as gr

        app = gr.mount_gradio_app(app, demo, path="/")
    uvicorn.run(app, host=args.ip, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository. All answers must be in Russian.

## Project

OmniVoice: multilingual zero-shot TTS built on a masked-diffusion language model. A Qwen3 LLM backbone is wrapped in a custom HuggingFace `PreTrainedModel` that consumes text tokens and audio codec tokens in one sequence. Inference, training, and data prep are all in the `omnivoice` package; `examples/` holds shell pipelines and JSON configs, `docs/` holds reference material.

## Commands

**Install**
- `uv sync` — uses `uv.lock`; `pyproject.toml` pins `torch==2.8.0`/`torchaudio==2.8.0` from the cu128 index on Linux/Windows.
- Or `pip install -e .` (install torch first for your accelerator).
- Extras: `omnivoice[tn]` (text normalization), `omnivoice[eval]` (WER/similarity/MOS), `omnivoice[lora]` (PEFT).

**Lint / format**
- `pre-commit run --all-files` — ruff + ruff-format (v0.17.7); both hooks exclude `docs/` and `examples/`. Install hooks with `pre-commit install`.
- Ruff lint ignores: `F401, E402, F403, F841, E741`.

**Tests**
- Suites: `tests/test_longform.py` (long-form server, runs without model weights) and `tests/test_lora.py`. pytest is not a declared dependency — `pip install pytest` first.
- `pytest tests/test_longform.py` — segmentation, settings parsing, voice store, and the HTTP/WS API via `TestClient` with a fake model.
- `pytest tests/test_lora.py` — every test is skipped unless `OMNIVOICE_TEST_MODEL_PATH` points at a local OmniVoice model directory (it loads real weights).
- Single test: `pytest tests/test_longform.py::test_split_phrases_decimal_and_abbreviations`.

**Inference CLIs** (installed entry points)
- `omnivoice-infer` — single item; `omnivoice-infer-batch` — multi-GPU batch from a JSONL test list; `omnivoice-demo` — Gradio UI; `omnivoice-merge-lora` — merge a LoRA adapter into a base checkpoint; `omnivoice-server` — long-form HTTP server (CosyVoice-compatible API + Gradio demo on `/`).

**Data prep** (run as modules)
- `python -m omnivoice.scripts.extract_audio_tokens --input_jsonl … --tar_output_pattern … --jsonl_output_pattern … --tokenizer_path bosonai/higgs-audio-v2-tokenizer`
- Variants: `extract_audio_tokens_add_noise` (prompt-denoising samples), `jsonl_to_webdataset`, `denoise_audio`.

**Training**
- `accelerate launch --gpu_ids 0,1 --num_processes 2 -m omnivoice.cli.train --train_config <train_config.json> --data_config <data_config.json> --output_dir <dir>`
- End-to-end pipelines: `examples/run_emilia.sh`, `run_finetune.sh`, `run_finetune_lora.sh` (each has `stage`/`stop_stage` switches).

**Evaluation** (see `examples/run_eval.sh`)
- Generate: `python -m omnivoice.cli.infer_batch --model … --test_list … --res_dir …`
- Score: `python -m omnivoice.eval.speaker_similarity.sim`, `python -m omnivoice.eval.wer.{hubert,seedtts,minimax}`, `python -m omnivoice.eval.mos.utmos` (all take `--wav-path --test-list --decode-path --model-dir`).
- FLEURS WER (`omnivoice/eval/wer/fleurs.py`) needs `omnilingual-asr` in a separate venv.

If HuggingFace downloads fail, set `HF_ENDPOINT=https://hf-mirror.com`.

## Architecture

### Model (`omnivoice/models/omnivoice.py`)
- `OmniVoice(PreTrainedModel)` = an LLM backbone (`self.llm`, loaded via `AutoModel` from `config.llm_config`; default `Qwen/Qwen3-0.6B`) plus two audio I/O layers: `audio_embeddings` and `audio_heads`, both sized `num_audio_codebook (8) × audio_vocab_size (1025)`. Audio token `1024` is the mask id.
- Audio comes from `bosonai/higgs-audio-v2-tokenizer` at 24 kHz. `generate()` returns a list of 1-D numpy arrays at that rate.
- One mixed sequence: `input_ids` is `[B, C, L]` and `audio_mask` is `[B, L]`. Text positions use the LLM's input embedding; audio positions sum per-codebook embeddings offset by `codebook_layer_offsets` (`_prepare_embed_inputs`).
- Attention is **bidirectional**, not causal — it is a masked-diffusion objective. `forward()` takes either a 4-D boolean mask or `document_ids` (converted to a flex-attention block mask).
- Loss: per-codebook cross-entropy on masked positions only (labels are `-100` elsewhere), averaged per codebook and combined with `audio_codebook_weights` (default `[8,8,6,6,4,4,2,2]`).

### Inference: iterative unmasking
- `_generate_iterative` is not autoregressive. The conditional and unconditional sequences are batched together (`2B`) for classifier-free guidance; all target positions start as `audio_mask_id`; each of `num_step` steps predicts every position, scores by confidence (minus `layer_penalty_factor × layer index`), and unmasks the top-k positions per a `t_shift`-warped schedule.
- `_prepare_inference_inputs` fixes the prompt layout: `<|denoise|><|lang_start|>…<|lang_end|><|instruct_start|>…<|instruct_end|><|text_start|>…<|text_end|>` + reference audio tokens + masked target. Voice cloning, voice design, and auto voice differ only in what fills that template.
- `_generate_chunked` handles items longer than `audio_chunk_threshold` (30 s): text is split at punctuation, chunks generated and cross-faded. It does not support mixing items with and without reference audio.
- Target length comes from `RuleDurationEstimator` (`utils/duration.py`) unless `duration` is given; `speed` scales it.
- Whisper ASR is loaded lazily (`load_asr_model`) to auto-transcribe reference audio when `ref_text` is omitted.
- Voice-design attributes and their EN/ZH forms live in `utils/voice_design.py`; `_resolve_instruct` validates and normalizes them.

### Training (`omnivoice/training/`)
- `cli/train.py` → `TrainingConfig` (JSON) → `builder.build_model_and_tokenizer` + `builder.build_dataloaders` → `OmniTrainer` (Accelerate; optional DeepSpeed).
- **Batching follows `attn_implementation`**, so changing it changes the data path:
  - `flex_attention` → sequence packing (`PackingIterableDataset` + `PackingDataCollator`, batch `[1, C, batch_tokens]`, block mask from `document_ids`).
  - anything else (e.g. `sdpa`) → length-grouped padding (`StreamLengthGroupDataset` + `PaddingDataCollator`, batch `[B, C, max_len]`).
- `data/processor.py` mirrors the inference prompt: it randomly chooses a prompt ratio, mask ratio, condition dropout, and language/instruct/pinyin injection. The style/text token strings here must stay identical to `_prepare_inference_inputs` — the special tokens (`<|denoise|>`, `<|lang_start|>`, `<|lang_end|>`, `<|instruct_start|>`, `<|instruct_end|>`, `<|text_start|>`, `<|text_end|>`) are registered in `builder.py`.
- Samples whose label has `clean_start_token_idx` are prompt-denoising samples (from `extract_audio_tokens_add_noise`); the processor treats them specially.
- Checkpoints are `checkpoint-{step}/` directories holding a HuggingFace `save_pretrained` model, tokenizer, and Accelerate state. `resume_from_checkpoint` restores optimizer state and infers the step from the directory name; `init_from_checkpoint` only loads weights.
- LoRA (PEFT): LLM projections get low-rank adapters, while `audio_embeddings` and `audio_heads` stay fully trainable (`modules_to_save`). `omnivoice-merge-lora` produces a plain checkpoint loadable with `OmniVoice.from_pretrained`.

### Data flow
JSONL manifest (`id`, `audio_path`, `text`, optional `language_id`) → `extract_audio_tokens` → WebDataset tar shards plus a `data.lst` manifest → data config JSON (`{"train": [{"manifest_path": [...]}]}`) → `WebDatasetReader` → processor → batching → collator → `OmniVoice.forward`.

### Batch inference and acceleration
- `cli/infer_batch.py` spawns `nj_per_gpu` worker processes per GPU (`spawn` start method) and clusters samples by estimated duration into batches.
- `models/omnivoice_flashinfer.py` patches attention and the generation forward in place via `apply_flashinfer(model)`; CUDA graphs are intended for batch 1.

### Long-form server (`omnivoice/cli/longform.py`, `omnivoice/api/longform.py`, `omnivoice/cli/server.py`)
- `omnivoice-server` serves the CosyVoice-compatible long-form protocol documented in `LONGFORM.md` (routes `/longform/options`, `/longform/sessions`, `/longform/stream`, `/longform/default-voice`, `WS /ws/longform/{id}`, plus voice management `POST/DELETE /longform/voices`) and mounts the Gradio demo on `/` (shared `threading.Lock` serializes GPU access between them).
- Engine: `split_phrases` + `plan_segments` split text by sentence boundaries into segments bounded by `target_tokens` (text tokens, 32–240) and ~15 s of estimated audio (`MAX_SEGMENT_SECONDS` — one masked-diffusion pass over longer multi-sentence segments can drop words); `LongformSession` synthesizes segments in a worker thread with credit-based flow control, boundary crossfade (only at segment junctions — mid-segment frames rejoin losslessly), adaptive decoding steps (32 ↔ 16 after an underrun), and per-segment retry with a re-seeded generation.
- Voices: `VoiceStore` keeps profiles as `voices/<name>.pt` files (`VoiceClonePrompt.save()/load()`); `voices/longform_default_voice.json` holds the default voice. The client plugin `dhs-plugins/dsh-voice-dialog` connects to this server unchanged.
- The Gradio demo's Voice Clone tab uses the same `VoiceStore` (`build_demo(..., voice_store=...)`): **Save voice / Delete voice / Saved voice** dropdown read and write the same `voices/` directory as the long-form API.

## Conventions
- Every source file starts with the Apache-2.0 header (`Copyright 2026 Xiaomi Corp.`); keep it on new files.
- Optional dependencies (peft, flashinfer, WeTextProcessing, eval models) are imported lazily inside functions — keep that pattern so the base install stays importable.
- `docs/` and `examples/` are excluded from ruff; `docs/` is reference material for parameters, data format, and training.

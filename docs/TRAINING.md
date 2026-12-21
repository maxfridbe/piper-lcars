# Training a Custom Embedded Voice for `piper-lcars`

This guide documents the complete methodology used to turn a single **60-second reference WAV** into a compact, self-contained, single-voice **`piper1-gpl`** VITS model embedded directly inside `lcars-say` (desktop CLI), `lcars-tts-android` (Android `TextToSpeechService` APK), and the browser WASM demo.

You can follow the exact same pipeline to swap in **any English voice** (a sci-fi computer, character voice, personal voice, or custom narrator) without changing a single line of Rust code.

---

## Architecture Overview

`piper1-gpl` (VITS) does not perform zero-shot voice cloning at inference time—it requires trained neural weights (`.onnx` + `.onnx.json`). Because training VITS from scratch requires dozens of hours of audio, the fastest high-quality approach from a short sample is **synthetic dataset bootstrapping + base-checkpoint fine-tuning**:

```text
60 s reference WAV
   │
   ├─► tools/slice_sample.py ──► 15 real labeled clips + 13 s cloning prompt
   │
   ├─► Zero-shot cloner (Qwen3-TTS-12Hz-1.7B-Base or F5-TTS)
   │        × tools/lcars_corpus.txt (261 phonetically balanced + domain sentences)
   │        └─► Whisper QA filter (drop misreads) + 22.05 kHz mono s16 + peak norm + 80 ms pad
   │
   ├─► OHF-Voice/piper1-gpl fine-tune (from en_US-lessac-medium epoch 2164, +200 epochs on 16 GB GPU)
   │        └─► piper.train.export_onnx ──► custom.onnx + custom.onnx.json
   │
   └─► tools/pack_voice.py ──► assets/voice.bin (~27.5 MB byte-shuffled FP16 + deflate)
            └─► cargo build --release (re-embeds into CLI, Android APK, and WASM)
```

---

## Hardware & Software Requirements

- **GPU for dataset cloning & fine-tuning**: NVIDIA GPU with **16 GB VRAM** (e.g., RTX A5000 / RTX 4080 / RTX 3090; 12 GB works with `--data.batch_size 8`).
  - Typical end-to-end wall time on a 16 GB Ampere GPU: **~30 minutes** (~5 min cloning + Whisper QA, ~22 min for +200 fine-tune epochs at ~6.5 s/epoch).
- **Host/Container packages**:
  - Python 3.10–3.12, PyTorch with CUDA, `ffmpeg`, `espeak-ng`, `cmake`, `ninja`
  - [`OHF-Voice/piper1-gpl`](https://github.com/OHF-Voice/piper1-gpl) (`pip install -e '.[train]'`)
  - A zero-shot voice cloner: [`Qwen/Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (recommended) or [`SWivid/F5-TTS`](https://github.com/SWivid/F5-TTS)
  - `openai-whisper` (`small` model) for automated transcript QA

---

## Step 1: Prepare the Reference Audio

Start with **30–90 seconds** of clean, single-speaker, dry (low reverb, no background music) audio at 22.05–48 kHz mono.

1. **Extract a 10–15 second cloning prompt** (`ref_prompt.wav` + exact verbatim transcript `ref_prompt.txt`) that is completely free of clicks, breaths, or music.
2. **Slice the real sample into individual sentence clips** (`orig_01.wav`..`orig_NN.wav`) at 22,050 Hz mono 16-bit PCM (`pcm_s16le`) with exact transcripts.
   - Tip: inspect the first 50 ms of each clip for mouth clicks or breaths—small artifacts in the real clips get amplified if repeated during fine-tuning.
   - See [tools/slice_sample.py](../tools/slice_sample.py) for the exact `ffmpeg` slicing script used for the LCARS sample.

---

## Step 2: Bootstrap a Synthetic Training Corpus (~250–500 Clips)

Fine-tuning VITS on only 15 clips causes severe overfitting and robotic pronunciation on unseen words. Synthesize a **phonetically balanced English + domain corpus** using a zero-shot cloner conditioned on `ref_prompt.wav` + `ref_prompt.txt`:

1. **Corpus selection**: Start from [tools/lcars_corpus.txt](../tools/lcars_corpus.txt) (261 lines combining Harvard phonetically balanced sentences, numbers/NATO alphabet, and domain vocabulary). Swap or add ~100 domain-specific sentences for your target voice while keeping the Harvard sentences so general English pronunciation stays clean.
2. **Synthesize with a zero-shot cloner**:
   - **Qwen3-TTS (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `bf16`)**: generates crisp studio-grade clones with natural prosody and minimal drift.
   - **F5-TTS (`SWivid/F5-TTS`, `F5TTS_v1_Base`)**: fast ungated alternative.
3. **Automated Whisper QA pass (critical!)**:
   - Transcribe every generated clip with `whisper` (`small` English) and compare word error rate against the target text.
   - Automatically drop any clip with skipped words, hallucinations, or misreads (in our LCARS run, Whisper-small caught and dropped 3 real misreads out of 261 clips).
   - Ignore benign numeric formatting differences (e.g., `"thirty seven"` vs `"37"`).
4. **Normalize audio & write `metadata.csv`**:
   - Convert every kept clip (plus the real sliced clips—optionally included 2× to anchor the true timbre) to **22,050 Hz, mono, 16-bit signed LE PCM** (`pcm_s16le`).
   - Trim excessive leading/trailing silence, leaving **~80 ms of silence padding** on each end, and peak-normalize.
   - Write a pipe-delimited `metadata.csv`:
     ```text
     orig_01.wav|Working.
     gen_0001.wav|Long range sensors detect a class two nebula.
     ...
     ```
   - Target dataset size: **~250–350 clips (~12–20 minutes of clean audio)**.

---

## Step 3: Fine-Tune `OHF-Voice/piper1-gpl`

Download an official single-speaker English `medium` (22,050 Hz) base checkpoint matching your target voice's general pitch range (female: `en_US-lessac-medium`; male: `en_US-ryan-medium`) from [`rhasspy/piper-checkpoints`](https://huggingface.co/datasets/rhasspy/piper-checkpoints):

```sh
# Female US English base checkpoint (epoch 2164, 22050 Hz)
curl -L -o lessac-medium.ckpt \
  "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/en/en_US/lessac/medium/epoch=2164-step=1355540.ckpt"
```

Clone and install `OHF-Voice/piper1-gpl`:

```sh
git clone https://github.com/OHF-Voice/piper1-gpl.git
cd piper1-gpl
python3 -m pip install -e '.[train]'
./build_monotonic_align.sh
```

Run fine-tuning:

```sh
# Required on PyTorch 2.6+ when loading older Lightning checkpoints
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

python3 -m piper_tts.train fit \
  --data.voice_name "my_voice" \
  --data.csv_path /path/to/dataset/metadata.csv \
  --data.audio_dir /path/to/dataset/wavs \
  --data.cache_dir /path/to/dataset/cache \
  --data.config_path /path/to/out/my_voice.onnx.json \
  --data.espeak_voice "en-us" \
  --data.batch_size 16 \
  --model.sample_rate 22050 \
  --ckpt_path /path/to/lessac-medium.ckpt \
  --trainer.accelerator gpu \
  --trainer.devices 1 \
  --trainer.max_epochs 2365
```

### Key Fine-Tuning Tips & Gotchas

- **`--trainer.max_epochs` MUST exceed the base checkpoint's epoch**: `en_US-lessac-medium` starts at epoch `2164`, so `+200` fine-tuning epochs means `--trainer.max_epochs 2365` (setting `200` exits immediately with 0 steps!).
- **How many epochs?** On a ~13-minute dataset (~288 clips, batch size 16), **+150 to +250 epochs** is the sweet spot:
  - In our LCARS run, `val_vocoder_mel` dropped from `0.453 → 0.333` and `val_mos` rose from `3.10 → 4.05` by epoch `2364` (+200 epochs).
  - Going far beyond ~400–500 epochs on a small (<20 min) dataset risks overfitting to training phrases and hurting generalization on unseen words.
- **Check by ear on unseen sentences** before finalizing: test technical or out-of-domain words that never appeared in `metadata.csv`.

---

## Step 4: Export to ONNX

Export the selected checkpoint with `piper1-gpl`:

```sh
python3 -m piper_tts.train.export_onnx \
  --checkpoint /path/to/lightning_logs/version_0/checkpoints/last.ckpt \
  --output-file /path/to/out/my_voice.onnx
```

Ensure `my_voice.onnx.json` sits beside `my_voice.onnx` with `"audio": {"sample_rate": 22050}`, `"espeak": {"voice": "en-us"}`, `"inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8}`, and the full `phoneme_id_map`.

---

## Step 5: Pack into `assets/voice.bin` and Rebuild

Use the stdlib-only [tools/pack_voice.py](../tools/pack_voice.py) script (zero pip installs required) to convert the 63 MB FP32 ONNX model into a **~27.5 MB** byte-shuffled FP16 + deflate `PLCV` binary blob:

```sh
python3 tools/pack_voice.py \
  --onnx /path/to/out/my_voice.onnx \
  --config /path/to/out/my_voice.onnx.json \
  --out-dir assets
```

*(Optionally pass `--cmudict path/to/cmudict.dict` if you also want to regenerate `assets/cmudict.bin`—or add custom domain pronunciations in `src/g2p.rs` under `espeak_lexical_exceptions`.)*

### What `pack_voice.py` Does

1. Parses the ONNX protobuf graph directly in pure Python (no `onnx` or `onnxruntime` package needed).
2. Recovers canonical VITS tensor names and convolution geometries (`stride`, `pad`, `dilation`), handling **both** PyTorch 1.x (`rhasspy/piper-voices`) and PyTorch 2.x (`piper1-gpl` 1.5+, where `/dp/flows.0/Exp` holds `-logs` un-folded).
3. Drops unused training-only tensors (`dp.flows.1.*` and graph constants).
4. Keeps small sensitive tensors (biases, `LayerNorm` γ/β, spline affine params, relative embeddings; ≤4096 elements) in exact **FP32**, and quantizes all large conv/embedding weights to **byte-shuffled IEEE-754 FP16** (high bytes grouped before low bytes for better deflate compression).
5. Compresses the payload into `assets/voice.bin` (`PLCV` v1 envelope).

---

## Step 6: Rebuild All Targets

Once `assets/voice.bin` is replaced, every target automatically embeds the new voice at compile time via `include_bytes!`:

```sh
# Desktop CLI (Linux / Windows)
cargo build --release
cargo test --release

# Android TTS Service APK (arm64-v8a)
(cd android/rust-jni && cargo ndk -t arm64-v8a -o ../app/src/main/jniLibs build --release)
(cd android && gradle assembleDebug)

# WebAssembly GitHub Pages Demo
(cd web/rust-wasm && cargo build --target wasm32-unknown-unknown --release)
wasm-bindgen --target web --no-typescript --out-dir web/site/pkg \
  web/rust-wasm/target/wasm32-unknown-unknown/release/piper_lcars_wasm.wasm
```

### Tuning Default Pacing & Volume

If your new voice speaks faster/slower or quieter/louder than desired, adjust `DEFAULT_SPEED` and `DEFAULT_VOLUME` in [src/lib.rs](../src/lib.rs) (and matching defaults in [android/rust-jni/src/lib.rs](../android/rust-jni/src/lib.rs) and [web/site/app.js](../web/site/app.js)).

# piper-lcars (`lcars-say`)

<p>
  <a href="https://maxfridbe.github.io/piper-lcars/">
    <img src="https://img.shields.io/badge/TRY%20IT%20LIVE-LCARS%20WASM%20Demo-eb943a?style=for-the-badge&logo=webassembly&logoColor=black" alt="Try It Live — LCARS WASM Demo" />
  </a>
  <a href="https://apps.obtainium.imranr.dev/redirect?r=obtainium://add/https://github.com/maxfridbe/piper-lcars">
    <img src="https://img.shields.io/badge/Install%20with-Obtainium-6c47ff?style=for-the-badge&logo=android&logoColor=white" alt="Install with Obtainium" />
  </a>
  <a href="https://github.com/maxfridbe/piper-lcars/releases/latest">
    <img src="https://img.shields.io/github/v/release/maxfridbe/piper-lcars?style=for-the-badge&color=0284c7&label=Latest%20Release" alt="Latest Release" />
  </a>
  <a href="https://buymeacoffee.com/maxfridbe">
    <img src="https://img.shields.io/badge/Buy%20me%20a-Cup%20of%20Tokens-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black" alt="Buy me a cup of tokens" />
  </a>
</p>

An ultra-minimal, pure-Rust, single-voice embedded [Piper (`piper1-gpl`)](https://github.com/OHF-Voice/piper1-gpl) text-to-speech engine, CLI (`lcars-say`), Android `TextToSpeechService` + document reader APK, and browser WASM console for the Star Trek LCARS computer voice, ported from [Remade-With-Rust/mercury](https://github.com/Remade-With-Rust/mercury).

Everything—the fine-tuned FP16 VITS neural voice weights and embedded eSpeak NG `en-US` phonemizer tables—is compiled directly into a single self-contained binary with **zero external runtime dependencies**.

## Highlights

- **Single self-contained binary (~28 MB)**: ~450 KB of Rust code + ~27.5 MB byte-shuffled FP16+deflate Piper voice + ~292 KB embedded eSpeak NG `en-US` phonemizer tables.
- **Zero C/C++ or Python dependencies**: no ONNX Runtime, no system `libespeak-ng`, no `candle`, no TLS/network stack.
- **Pure safe Rust (`#![forbid(unsafe_code)]`)**: only 2 Rust dependencies (`miniz_oxide` + [`espeak-ng-phonemizer-us`](https://github.com/maxfridbe/espeak-ng-phonemizer-us-rs), both pure safe Rust).
- **Cross-platform builds via GitHub Actions**:
  - **Linux**: `lcars-say-linux-x86_64`
  - **Windows**: `lcars-say-windows-x86_64.exe`
  - **Android**: `lcars-tts-android-arm64.apk` (system-wide `TextToSpeechService` engine **plus** Open/Share document listener for PDF, HTML, Markdown, and TXT with notification dropdown shade controls for Play/Pause, Save WAV, and Share)
  - **Web (GitHub Pages WASM)**: LCARS-themed in-browser voice console (styled after [thelcars.com](https://www.thelcars.com/) Classic Theme) running 100% locally in a Web Worker
- **Deterministic synthesis**: identical text and `--seed` produce byte-identical WAV/PCM output.
- **Speech-ready text preprocessing**: built-in `--expand-text` (dates, times, currency, ordinals, decimals, numbers) and `--collapse-complex-text` (GUIDs, hex hashes, URLs, file paths, IP addresses, code blocks).

## Building Locally

### Linux & Windows CLI (`lcars-say`)

```sh
cargo build --release
```

Emits `target/release/lcars-say` on Linux or `target\release\lcars-say.exe` on Windows.

For maximum local CPU speed (AVX2/FMA/AVX-512 on x86-64 or NEON on ARM64):

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

### Android TTS Service APK (`lcars-tts-android-arm64.apk`)

Requires Android SDK (API 35), Android NDK, `cargo-ndk`, JDK 17, Gradle 8.11+, and `rustup target add aarch64-linux-android`:

```sh
cd android/rust-jni
cargo ndk -t arm64-v8a -o ../app/src/main/jniLibs build --release
cd ..
gradle assembleDebug
```

After installing the APK (`adb install lcars-tts-YY.MMDD.##-arm64.apk`):
- **Type & Speak console**: open **LCARS Voice** directly to type or paste text, adjust speed/volume, and speak immediately on narrow phones, wide phones, or unfolded foldables (responsive 1-pane / 2-pane LCARS UI).
- **System-wide TTS engine**: open **Android Settings → Accessibility / System → Text-to-speech output** (or tap **ANDROID TTS** in the app) and select **LCARS Voice**.
- **Listen to documents (PDF / HTML / Markdown / TXT)**: tap **Open with** or **Share** on any `.pdf`, `.html`, `.md`, or `.txt` file (or shared text snippet) and choose **Listen with LCARS Voice**. HTML chrome (`<script>`, `<style>`, `<nav>`, etc.) and Markdown syntax are stripped automatically, and a short first chunk + pipelined producer/consumer synthesis starts audio in ~1 second even on long documents.
- **Notification dropdown shade controls**: playback streams through a foreground media service with a persistent dropdown shade offering **Play / Pause**, **Save** (exports to `Music/LCARS/<title>.wav`), **Share** (shares the synthesized `.wav` via `FileProvider`), and **Stop**.

### GitHub Pages WASM Demo (`web/`)

The browser demo embeds the full pure-Rust engine and LCARS voice inside a WebAssembly module running off the main thread in a Web Worker, wrapped in a Classic LCARS UI inspired by [thelcars.com](https://www.thelcars.com/) (Antonio typography, curved elbows, Classic palette, live waveform visualizer, IPA preview, and WAV download).

To build and test locally:

```sh
(cd web/rust-wasm && cargo build --target wasm32-unknown-unknown --release)
wasm-bindgen --target web --no-typescript --out-dir web/site/pkg \
  web/rust-wasm/target/wasm32-unknown-unknown/release/piper_lcars_wasm.wasm
python3 -m http.server 8080 --directory web/site
# Open http://localhost:8080
```

Enabling **Settings → Pages → Source: GitHub Actions** on your GitHub repository automatically deploys `web/site/` via [.github/workflows/pages.yml](.github/workflows/pages.yml) on every push to `main`.

### Install & Auto-Update Android APK with Obtainium

1. Tap the **Install with Obtainium** button above (or add `https://github.com/maxfridbe/piper-lcars` in [Obtainium](https://github.com/ImranR98/Obtainium), APK filter: `arm64\.apk$`).
2. Every push to `main` automatically publishes a `YY.MMDD.##` GitHub Release containing `lcars-tts-YY.MMDD.##-arm64.apk`, `lcars-say-YY.MMDD.##-linux-x86_64`, and `lcars-say-YY.MMDD.##-windows-x86_64.exe`.

### GitHub Actions CI/CD

Pushing to `main` builds and publishes a `YY.MMDD.##` release (via [tools/version.sh](tools/version.sh)) with all three artifacts:
- `lcars-say-YY.MMDD.##-linux-x86_64`
- `lcars-say-YY.MMDD.##-windows-x86_64.exe`
- `lcars-tts-YY.MMDD.##-arm64.apk`

And deploys the LCARS WASM browser demo to [https://maxfridbe.github.io/piper-lcars/](https://maxfridbe.github.io/piper-lcars/) via [.github/workflows/pages.yml](.github/workflows/pages.yml).

## CLI Usage (`lcars-say`)

```sh
# Synthesize text directly to a WAV file
lcars-say "Working. Long range sensors detect a class two nebula." -o lcars.wav

# Read from a file, collapse GUIDs/URLs/paths, and expand dates/times/numbers
lcars-say --fromfile report.txt --collapse-complex-text -expandtext -o report.wav

# Stream raw 16-bit LE mono PCM (22050 Hz) directly to an audio player
echo "Red alert. All hands to battle stations." | lcars-say --output-raw | aplay -r 22050 -f S16_LE -t raw -
# or with PipeWire:
echo "Authorization accepted." | lcars-say --output-raw | pw-play --rate 22050 --channels 1 --format s16 -

# Preview preprocessed text without synthesizing audio
lcars-say --collapse-complex-text -expandtext --dry-run \
  "Job 686c7a8a-942b-48ee-b95f-2af69633fea0 completed on 2026-12-21 at 14:30 (99.5%)."
# -> Job identifier completed on December twenty first, twenty twenty six at fourteen thirty (ninety nine point five percent).
```

### Options

| Flag | Aliases | Description |
|---|---|---|
| `-o <PATH>` | `-f`, `--output-file`, `--output_file` | Write 16-bit mono WAV to `PATH` (`-` for stdout; default: `out.wav`) |
| `--output-raw` | `--output_raw` | Write raw 16-bit little-endian mono PCM to stdout |
| `--from-file <PATH>` | `--fromfile`, `-fromfile` | Read UTF-8 input text from `PATH` |
| `--expand-text` | `-expandtext`, `--expandtext` | Expand ISO/slash dates, 12/24h times, currency, ordinals, decimals, negatives, percentages, temperatures, versions, and numbers |
| `--collapse-complex-text` | `-collapsecomplextext` | Collapse GUIDs/UUIDs, hex hashes/addresses, URLs, emails, file paths, IPv4/IPv6 addresses, opaque tokens, and fenced code blocks |
| `--speed <FLOAT>` | | Playback speed multiplier (default: `0.85`) |
| `--volume <FLOAT>` | | Output volume gain multiplier with soft limiting (default: `1.2` = +20%) |
| `--length-scale <FLOAT>` | `--length_scale` | Piper length scale (sets `speed = 1 / length-scale`) |
| `--noise-scale <FLOAT>` | `--noise_scale` | Acoustic noise scale override (`0.0` = fully deterministic) |
| `--noise-w <FLOAT>` | `--noise_w` | Duration noise scale override |
| `--seed <U64>` | | Deterministic PRNG seed (default: `0`) |
| `--sentence-silence <SEC>` | `--sentence_silence` | Silence gap between sentences in seconds (default: `0.2`) |
| `--phonemes` | | Print per-sentence espeak-compatible IPA phonemes and exit |
| `--dry-run` | | Print preprocessed text after collapse/expand transforms and exit |
| `-h`, `--help` | | Show help message |
| `-V`, `--version` | | Show version |

When both `--collapse-complex-text` and `--expand-text` are passed, complex machine tokens are collapsed first so GUIDs, hashes, and URLs are never partially expanded into digit strings.

## Using `piper-lcars` as a Rust Crate from GitHub

Add `piper-lcars` directly from GitHub in your project's `Cargo.toml`:

```toml
[dependencies]
# Track latest main:
piper-lcars = { git = "https://github.com/maxfridbe/piper-lcars", branch = "main" }

# Or pin to an immutable YY.MMDD.## release tag:
# piper-lcars = { git = "https://github.com/maxfridbe/piper-lcars", tag = "26.1221.01" }
```

### What It Takes & What Gets Pulled In

- **Rust toolchain**: Rust `1.87+` (Edition 2024).
- **Zero native/system dependencies**: no C/C++ compiler, no `cmake`, no system `libespeak-ng`, no ONNX Runtime, no Python, and no network calls at runtime. Only **2 pure-Rust dependencies** (`miniz_oxide` and [`espeak-ng-phonemizer-us`](https://github.com/maxfridbe/espeak-ng-phonemizer-us-rs)) are pulled in, and both enforce `#![forbid(unsafe_code)]`.
- **Self-contained voice assets**: `assets/voice.bin` (~27.5 MB) and the 292 KB eSpeak NG `en-US` tables are embedded into your binary via `include_bytes!`. Cargo downloads ~28 MB once when fetching the git dependencies, and your compiled executable needs **zero external model files** at runtime.
- **Initialization & concurrency**: `Synthesizer::new()` decompresses the embedded voice and loads the eSpeak NG tables once (~0.35 s, ~63 MiB resident weights). `Synthesizer` is `Send + Sync`, so create it once (e.g., in a `OnceLock` or `Arc<Synthesizer>`) and reuse it across requests/threads.
- **CPU throughput tip**: Build with `RUSTFLAGS="-C target-cpu=native" cargo build --release` when targeting a known CPU (enables AVX2/FMA/AVX-512 or NEON auto-vectorization for 3–5× faster synthesis).

```rust
use piper_lcars::{
    SynthesisOptions, Synthesizer, collapse_complex_text, expand_text,
};

fn main() -> Result<(), piper_lcars::Error> {
    let synth = Synthesizer::new()?;
    let cleaned = expand_text(&collapse_complex_text(
        "Session 686c7a8a-942b-48ee-b95f-2af69633fea0 verified at 14:30.",
    ));
    let opts = SynthesisOptions {
        seed: 42,
        ..SynthesisOptions::default()
    };
    let audio = synth.synthesize(&cleaned, &opts)?;
    let wav_bytes = audio.to_wav_bytes()?;
    std::fs::write("lcars.wav", wav_bytes)?;
    Ok(())
}
```

## Repository Layout

```
.
├── .github/workflows/
│   ├── build.yml                 CI/CD for Linux, Windows (.exe), and Android (.apk)
│   └── pages.yml                 Builds wasm32 demo and deploys to GitHub Pages
├── docs/
│   └── TRAINING.md               End-to-end guide for training a custom embedded voice
├── assets/
│   └── voice.bin                 Embedded FP16+deflate LCARS Piper VITS voice (~27.5 MB)
├── src/
│   ├── lib.rs                    Public API (Synthesizer, SynthesisOptions, Audio, Error)
│   ├── main.rs                   lcars-say standalone CLI
│   ├── text.rs                   Opt-in collapse_complex_text & expand_text preprocessors
│   ├── g2p.rs                    Sentence splitter, espeak-ng-phonemizer-us wrapper, Piper ID map
│   ├── format.rs                 PLCV asset reader, IEEE-754 f16 decoder, WAV encoder
│   ├── kernels.rs                Safe (#![forbid(unsafe_code)]) DSP & linear algebra kernels
│   ├── vits.rs                   Flat Vec<f32> VITS inference engine
│   └── error.rs                  Canonical Error struct with Backtrace
├── android/
│   ├── rust-jni/                 Minimal JNI cdylib bridge wrapping piper-lcars
│   └── app/                      Kotlin Android TextToSpeechService + PDF/HTML/MD/TXT reader & shade player
├── web/
│   ├── rust-wasm/                Minimal wasm-bindgen cdylib wrapping piper-lcars
│   └── site/                     LCARS-themed static GitHub Pages app + Web Worker
└── tools/
    ├── pack_voice.py             Stdlib-only Piper ONNX -> assets/voice.bin + cmudict.bin packer
    ├── slice_sample.py           Reference WAV slicer for dataset preparation
    └── lcars_corpus.txt          LCARS + Harvard training corpus
```

### Size Breakdown

| Component | Raw Size | Embedded Size |
|---|---:|---:|
| Piper `medium` VITS weights (15.65M params) | 63.2 MB (FP32 `.onnx`) | ~27.5 MB (byte-shuffled FP16 + deflate) |
| eSpeak NG `en-US` phonemizer tables (`en_dict`, `phontab`, `phonindex`) | 292 KB | ~292 KB (embedded in `espeak-ng-phonemizer-us`) |
| `lcars-say` Rust executable (LTO + stripped) | — | ~450 KB |
| **Total standalone binary / Android APK** | — | **~28 MB** |

## Training & Packing a Different Embedded Voice

See **[docs/TRAINING.md](docs/TRAINING.md)** for the full methodology used to create an embedded voice from a 60-second audio sample (reference slicing, zero-shot corpus bootstrapping with Qwen3-TTS/F5-TTS, Whisper QA filtering, `piper1-gpl` base-checkpoint fine-tuning, ONNX export, and FP16 packing).

Any single-speaker en-US `piper1-gpl` `.onnx` + `.onnx.json` checkpoint (`x_low`, `low`, `medium`, or `high`) can be packed into `assets/voice.bin` using Python standard library only:

```sh
python3 tools/pack_voice.py \
  --onnx path/to/lcars.onnx \
  --config path/to/lcars.onnx.json \
  --cmudict path/to/cmudict.dict \
  --out-dir assets

cargo build --release
```

## Credits & License

- **License**: `GPL-3.0-or-later` (matching `piper1-gpl` and `espeak-ng`).
- **VITS engine**: ported from [Remade-With-Rust/mercury](https://github.com/Remade-With-Rust/mercury) (`ffai-mercury`).
- **Voice architecture & training**: [OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl).
- **en-US IPA phonemizer**: [espeak-ng-phonemizer-us-rs](https://github.com/maxfridbe/espeak-ng-phonemizer-us-rs), a pure-Rust port of [eSpeak NG](https://github.com/espeak-ng/espeak-ng).

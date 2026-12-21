// Rust guideline compliant 2026-02-21

//! WebAssembly entry points for the `piper-lcars` GitHub Pages browser demo.
//!
//! Embeds the FP16 LCARS voice and `CMUdict` inside the `.wasm` binary and
//! exposes preprocessing, phonemization, and RIFF/WAV synthesis to a Web Worker.

use std::sync::OnceLock;

use piper_lcars::{SynthesisOptions, Synthesizer, collapse_complex_text, expand_text};
use wasm_bindgen::prelude::*;

static ENGINE: OnceLock<Result<Synthesizer, String>> = OnceLock::new();

fn engine() -> Result<&'static Synthesizer, JsValue> {
    ENGINE
        .get_or_init(|| Synthesizer::new().map_err(|err| err.to_string()))
        .as_ref()
        .map_err(|msg| JsValue::from_str(msg))
}

fn apply_preprocess(text: &str, collapse_complex: bool, expand: bool) -> String {
    let mut out = text.to_string();
    if collapse_complex {
        out = collapse_complex_text(&out);
    }
    if expand {
        out = expand_text(&out);
    }
    out
}

/// Initializes the embedded LCARS voice and returns its native sample rate in Hz.
///
/// # Errors
///
/// Returns a `JsValue` string error if the embedded voice or dictionary fails to decode.
#[wasm_bindgen]
pub fn init_engine() -> Result<u32, JsValue> {
    Ok(engine()?.sample_rate())
}

/// Runs the opt-in complex-token collapser and date/time/number expander on `text`.
#[wasm_bindgen]
#[must_use]
pub fn preprocess_text(text: &str, collapse_complex: bool, expand: bool) -> String {
    apply_preprocess(text, collapse_complex, expand)
}

/// Returns per-sentence espeak-compatible IPA phonemes joined by newlines.
///
/// # Errors
///
/// Returns a `JsValue` string error if the embedded engine fails to initialize.
#[wasm_bindgen]
pub fn phonemize(text: &str, collapse_complex: bool, expand: bool) -> Result<String, JsValue> {
    let synth = engine()?;
    let prepared = apply_preprocess(text, collapse_complex, expand);
    Ok(synth.phonemes(&prepared).join("\n"))
}

/// Synthesizes `text` with the given parameters and returns a complete mono 16-bit WAV buffer.
///
/// # Errors
///
/// Returns a `JsValue` string error if initialization, synthesis, or WAV encoding fails.
#[wasm_bindgen]
#[expect(
    clippy::too_many_arguments,
    reason = "flat scalar arguments cross the wasm-bindgen ABI with zero serde/JSON overhead"
)]
pub fn synthesize_wav(
    text: &str,
    speed: f32,
    volume: f32,
    noise_scale: f32,
    noise_w: f32,
    rng_seed: u32,
    sentence_silence_s: f32,
    collapse_complex: bool,
    expand: bool,
) -> Result<Vec<u8>, JsValue> {
    let synth = engine()?;
    let prepared = apply_preprocess(text, collapse_complex, expand);
    let opts = SynthesisOptions {
        speed,
        volume,
        noise_scale: Some(noise_scale),
        noise_w: Some(noise_w),
        seed: u64::from(rng_seed),
        sentence_silence_s,
    };
    let audio = synth
        .synthesize(&prepared, &opts)
        .map_err(|err| JsValue::from_str(&err.to_string()))?;
    audio
        .to_wav_bytes()
        .map_err(|err| JsValue::from_str(&err.to_string()))
}

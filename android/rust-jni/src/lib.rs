// Rust guideline compliant 2026-02-21

//! JNI entry points for the Android LCARS `TextToSpeechService`.
//!
//! Exposes a lazily initialized singleton [`Synthesizer`] to Kotlin via three
//! safe `jni` functions (`nativeInit`, `nativeSampleRate`, `nativeSynthesizePcm16`).

use std::sync::OnceLock;

use jni::JNIEnv;
use jni::objects::{JByteArray, JClass, JString};
use jni::sys::{jboolean, jfloat, jint};
use piper_lcars::{SynthesisOptions, Synthesizer, collapse_complex_text, expand_text};

static ENGINE: OnceLock<Result<Synthesizer, String>> = OnceLock::new();

fn engine() -> Result<&'static Synthesizer, String> {
    ENGINE
        .get_or_init(|| Synthesizer::new().map_err(|err| err.to_string()))
        .as_ref()
        .map_err(Clone::clone)
}

/// Initializes the embedded LCARS voice once and returns `true` on success.
#[expect(
    unsafe_code,
    reason = "JNI C ABI requires an unmangled exported symbol"
)]
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_lcars_tts_LcarsEngine_nativeInit(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jboolean {
    match engine() {
        Ok(_) => 1,
        Err(msg) => {
            let _ = env.throw_new("java/lang/IllegalStateException", msg);
            0
        }
    }
}

/// Returns the embedded LCARS voice sample rate in Hz (e.g., `22050`).
#[expect(
    unsafe_code,
    reason = "JNI C ABI requires an unmangled exported symbol"
)]
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_lcars_tts_LcarsEngine_nativeSampleRate(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    match engine() {
        Ok(synth) => i32::try_from(synth.sample_rate()).unwrap_or(22_050),
        Err(msg) => {
            let _ = env.throw_new("java/lang/IllegalStateException", msg);
            0
        }
    }
}

/// Synthesizes `text` into signed 16-bit little-endian mono PCM bytes.
#[expect(
    unsafe_code,
    reason = "JNI C ABI requires an unmangled exported symbol"
)]
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_lcars_tts_LcarsEngine_nativeSynthesizePcm16<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    text: JString<'local>,
    speed: jfloat,
    volume: jfloat,
    preprocess: jboolean,
) -> JByteArray<'local> {
    let synth = match engine() {
        Ok(s) => s,
        Err(msg) => {
            let _ = env.throw_new("java/lang/IllegalStateException", msg);
            return JByteArray::default();
        }
    };

    let Ok(raw_text) = env.get_string(&text) else {
        let _ = env.throw_new("java/lang/IllegalArgumentException", "invalid UTF-8 text");
        return JByteArray::default();
    };
    let mut input: String = raw_text.into();
    if preprocess != 0 {
        input = expand_text(&collapse_complex_text(&input));
    }

    let opts = SynthesisOptions {
        speed: if speed > 0.0 { speed } else { 0.85 },
        volume: if volume >= 0.0 { volume } else { 1.2 },
        ..SynthesisOptions::default()
    };

    match synth.synthesize(&input, &opts) {
        Ok(audio) => {
            let pcm = audio.to_pcm16_le();
            match env.byte_array_from_slice(&pcm) {
                Ok(arr) => arr,
                Err(err) => {
                    let _ = env.throw_new("java/lang/OutOfMemoryError", err.to_string());
                    JByteArray::default()
                }
            }
        }
        Err(err) => {
            let _ = env.throw_new("java/lang/RuntimeException", err.to_string());
            JByteArray::default()
        }
    }
}

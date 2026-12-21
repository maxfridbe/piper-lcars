// Rust guideline compliant 2026-02-21

//! Minimal pure-Rust single-voice embedded Piper TTS engine for LCARS.
//!
//! `piper-lcars` embeds a single FP16-packed `piper1-gpl` VITS voice and a
//! compact `CMUdict` lexicon directly inside the compiled binary. It runs
//! completely offline with zero C/C++ bindings, zero ONNX Runtime, zero
//! `espeak-ng`, and zero network calls.
//!
//! # Examples
//!
//! ```no_run
//! use piper_lcars::{SynthesisOptions, Synthesizer};
//!
//! let synth = Synthesizer::new()?;
//! let audio = synth.synthesize("Working. Sensors are online.", &SynthesisOptions::default())?;
//! let wav_bytes = audio.to_wav_bytes()?;
//! # let _ = wav_bytes;
//! # Ok::<(), piper_lcars::Error>(())
//! ```

mod error;
mod format;
mod g2p;
mod kernels;
mod text;
mod vits;

use std::io::Write;

#[doc(inline)]
pub use crate::error::Error;
#[doc(inline)]
pub use crate::text::{collapse_complex_text, expand_text};

use crate::format::{decode_voice, encode_pcm16_le, write_wav};
use crate::g2p::{Lexicon, Phonemizer, sentences};
use crate::vits::{Vits, VitsParams};

/// Embedded FP16-packed Piper LCARS voice asset (`assets/voice.bin`).
const EMBEDDED_VOICE: &[u8] = include_bytes!("../assets/voice.bin");

/// Embedded front-coded `CMUdict` asset (`assets/cmudict.bin`).
const EMBEDDED_CMUDICT: &[u8] = include_bytes!("../assets/cmudict.bin");

/// Default silence inserted between sentences in seconds.
const DEFAULT_SENTENCE_SILENCE_S: f32 = 0.2;

/// Default playback speed multiplier tuned to LCARS computer pacing.
const DEFAULT_SPEED: f32 = 0.85;

/// Default output gain multiplier (`1.2` = +20% volume boost).
const DEFAULT_VOLUME: f32 = 1.2;

/// Soft-limiter knee threshold below full-scale `1.0` to prevent harsh digital clipping.
const SOFT_LIMIT_KNEE: f32 = 0.92;

/// Minimum allowed playback speed multiplier to prevent division by zero.
const MIN_SPEED: f32 = 0.1;

/// Synthesis controls for deterministic speech generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SynthesisOptions {
    /// Playback speed multiplier (`0.85` default; `1.0` uses raw model timing).
    pub speed: f32,
    /// Output volume gain multiplier (`1.2` default = +20% boost, soft-limited).
    pub volume: f32,
    /// Optional acoustic variation override (`Some(0.0)` disables sampling noise).
    pub noise_scale: Option<f32>,
    /// Optional duration variation override (`Some(0.0)` disables duration noise).
    pub noise_w: Option<f32>,
    /// Deterministic PRNG seed; identical text and seed produce identical bytes.
    pub seed: u64,
    /// Silence gap in seconds inserted between synthesized sentences.
    pub sentence_silence_s: f32,
}

impl Default for SynthesisOptions {
    fn default() -> Self {
        Self {
            speed: DEFAULT_SPEED,
            volume: DEFAULT_VOLUME,
            noise_scale: None,
            noise_w: None,
            seed: 0,
            sentence_silence_s: DEFAULT_SENTENCE_SILENCE_S,
        }
    }
}

/// Mono floating-point audio waveform produced by [`Synthesizer::synthesize`].
#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    samples: Vec<f32>,
    sample_rate: u32,
}

impl Audio {
    /// Returns the mono floating-point samples in `[-1.0, 1.0]`.
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Consumes the buffer and returns its underlying mono `f32` samples.
    #[must_use]
    pub fn into_samples(self) -> Vec<f32> {
        self.samples
    }

    /// Returns the audio sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Encodes samples as little-endian signed 16-bit mono PCM bytes.
    #[must_use]
    pub fn to_pcm16_le(&self) -> Vec<u8> {
        encode_pcm16_le(&self.samples)
    }

    /// Writes a mono 16-bit PCM RIFF/WAV file to `writer`.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if writing fails or the waveform exceeds the 4 GiB WAV limit.
    pub fn write_wav(&self, writer: impl Write) -> Result<(), Error> {
        write_wav(&self.samples, self.sample_rate, writer)
    }

    /// Encodes the waveform as a complete in-memory RIFF/WAV byte vector.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if the waveform exceeds the 4 GiB WAV limit.
    pub fn to_wav_bytes(&self) -> Result<Vec<u8>, Error> {
        let mut out = Vec::with_capacity(self.samples.len() * 2 + 44);
        self.write_wav(&mut out)?;
        Ok(out)
    }
}

/// Embedded single-voice Piper TTS synthesizer.
#[derive(Debug)]
pub struct Synthesizer {
    vits: Vits,
    phonemizer: Phonemizer,
}

impl Synthesizer {
    /// Loads the embedded LCARS voice and `CMUdict` lexicon from binary assets.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if the embedded voice or dictionary asset is corrupt.
    pub fn new() -> Result<Self, Error> {
        Self::from_packed_bytes(EMBEDDED_VOICE, EMBEDDED_CMUDICT)
    }

    /// Loads a synthesizer from explicit packed `PLCV` voice and `PLCD` dictionary blobs.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if either binary blob cannot be decoded or fails validation.
    pub fn from_packed_bytes(voice_bytes: &[u8], cmudict_bytes: &[u8]) -> Result<Self, Error> {
        let voice = decode_voice(voice_bytes)?;
        let vits = Vits::from_asset(voice)?;
        let lexicon = Lexicon::from_packed_bytes(cmudict_bytes)?;
        let phonemizer = Phonemizer::new(lexicon);
        Ok(Self { vits, phonemizer })
    }

    /// Returns the embedded voice's native sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.vits.sample_rate()
    }

    /// Converts English `text` into per-sentence espeak-compatible IPA strings.
    #[must_use]
    pub fn phonemes(&self, text: &str) -> Vec<String> {
        sentences(text)
            .iter()
            .map(|s| self.phonemizer.phonemize(s))
            .collect()
    }

    /// Synthesizes English `text` into mono audio using the embedded voice.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if phoneme IDs fall outside the model vocabulary.
    pub fn synthesize(&self, text: &str, options: &SynthesisOptions) -> Result<Audio, Error> {
        let defaults = self.vits.defaults;
        let params = VitsParams {
            length_scale: defaults.length_scale / f64::from(options.speed.max(MIN_SPEED)),
            noise_scale: options.noise_scale.map_or(defaults.noise_scale, f64::from),
            noise_w: options.noise_w.map_or(defaults.noise_w, f64::from),
            seed: options.seed,
        };

        let sample_rate = self.vits.sample_rate();
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "non-negative silence duration in seconds multiplied by sample rate"
        )]
        let gap = (options.sentence_silence_s.max(0.0) * sample_rate as f32) as usize;
        let mut samples = Vec::new();

        for (i, sentence) in sentences(text).iter().enumerate() {
            let ipa = self.phonemizer.phonemize(sentence);
            if ipa.is_empty() {
                continue;
            }
            let (ids, _unknown) = self.vits.id_map.sentence_to_ids(&ipa);
            if i > 0 && gap > 0 {
                samples.extend(std::iter::repeat_n(0.0f32, gap));
            }
            samples.extend(self.vits.synthesize_ids(&ids, params)?);
        }

        apply_volume(&mut samples, options.volume);

        Ok(Audio {
            samples,
            sample_rate,
        })
    }
}

/// Applies linear output gain with a smooth `tanh` soft-limiter above [`SOFT_LIMIT_KNEE`].
fn apply_volume(samples: &mut [f32], volume: f32) {
    let gain = volume.max(0.0);
    let headroom = 1.0 - SOFT_LIMIT_KNEE;
    for s in samples {
        let boosted = *s * gain;
        let mag = boosted.abs();
        *s = if mag <= SOFT_LIMIT_KNEE {
            boosted
        } else {
            boosted.signum()
                * (SOFT_LIMIT_KNEE + headroom * ((mag - SOFT_LIMIT_KNEE) / headroom).tanh())
        };
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<Synthesizer>();
const _: () = assert_send_sync::<SynthesisOptions>();
const _: () = assert_send_sync::<Audio>();

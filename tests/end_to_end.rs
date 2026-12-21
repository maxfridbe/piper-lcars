// Rust guideline compliant 2026-02-21

//! End-to-end integration tests for embedded `piper-lcars` synthesis.

use piper_lcars::{SynthesisOptions, Synthesizer};

#[test]
fn embedded_synthesizer_produces_deterministic_non_silent_wav() {
    let synth = Synthesizer::new().expect("embedded voice and CMUdict load");
    assert!(synth.sample_rate() >= 16_000);

    let phonemes = synth.phonemes("Working. Shield efficiency reduced by 37%.");
    assert_eq!(phonemes.len(), 2);
    assert!(!phonemes[0].is_empty());
    assert!(!phonemes[1].is_empty());

    let opts = SynthesisOptions {
        seed: 42,
        ..SynthesisOptions::default()
    };
    let a = synth
        .synthesize("Working.", &opts)
        .expect("synthesizes first run");
    let b = synth
        .synthesize("Working.", &opts)
        .expect("synthesizes second run");

    assert_eq!(
        a.samples(),
        b.samples(),
        "seeded synthesis must be deterministic"
    );
    assert!(a.samples().len() > synth.sample_rate() as usize / 4);
    assert!(
        a.samples()
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
    );

    let energy: f64 = a
        .samples()
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum();
    #[expect(
        clippy::cast_precision_loss,
        reason = "sample count fits cleanly in f64 for RMS assertion"
    )]
    let rms = (energy / a.samples().len() as f64).sqrt();
    assert!(rms > 0.01, "expected audible speech, got rms={rms}");

    let wav = a.to_wav_bytes().expect("encodes wav");
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
}

// Rust guideline compliant 2026-02-21

//! Sentence splitting, pure-Rust eSpeak NG `en-US` IPA phonemization, and Piper
//! phoneme ID mapping.
//!
//! Phonemization is powered by `espeak-ng-phonemizer-us`, a zero-dependency,
//! `#![forbid(unsafe_code)]` Rust port of eSpeak NG's `en-US` engine that embeds
//! eSpeak NG's compiled binary tables (`en_dict`, `phontab`, `phonindex`).

use std::collections::HashMap;

use crate::error::Error;

/// Maps eSpeak NG IPA characters to Piper VITS model token IDs.
#[derive(Debug)]
pub(crate) struct PhonemeIdMap {
    map: HashMap<String, Vec<i64>>,
    pad: i64,
    bos: i64,
    eos: i64,
}

impl PhonemeIdMap {
    pub(crate) fn new(map: HashMap<String, Vec<i64>>) -> Self {
        let pad = map.get("_").and_then(|v| v.first()).copied().unwrap_or(0);
        let bos = map.get("^").and_then(|v| v.first()).copied().unwrap_or(1);
        let eos = map.get("$").and_then(|v| v.first()).copied().unwrap_or(2);
        Self { map, pad, bos, eos }
    }

    /// Converts one sentence of IPA into BOS/pad/EOS-framed Piper token IDs.
    #[must_use]
    pub(crate) fn sentence_to_ids(&self, ipa: &str) -> (Vec<i64>, usize) {
        let mut ids = Vec::with_capacity(ipa.len() * 2 + 3);
        ids.push(self.bos);
        let mut unknown = 0usize;
        let mut buf = [0u8; 4];
        for ch in ipa.chars() {
            let key = ch.encode_utf8(&mut buf);
            if let Some(v) = self.map.get(key) {
                ids.push(self.pad);
                ids.extend_from_slice(v);
            } else {
                unknown += 1;
            }
        }
        ids.push(self.pad);
        ids.push(self.eos);
        (ids, unknown)
    }
}

/// Pure-Rust eSpeak NG `en-US` phonemizer wrapper.
#[derive(Debug)]
pub(crate) struct Phonemizer {
    inner: espeak_ng_phonemizer_us::Phonemizer,
}

impl Phonemizer {
    /// Initializes the embedded eSpeak NG `en-US` phonemizer tables.
    pub(crate) fn new() -> Result<Self, Error> {
        let inner = espeak_ng_phonemizer_us::Phonemizer::new()
            .map_err(|err| Error::invalid_asset(format!("espeak-ng en-US tables: {err}")))?;
        Ok(Self { inner })
    }

    /// Translates one sentence into `en-US` IPA, preserving clause punctuation for Piper.
    #[must_use]
    pub(crate) fn phonemize(&self, text: &str) -> String {
        self.inner.text_to_ipa(text)
    }
}

/// Splits long-form text into synthesizable sentences while preserving abbreviations
/// and dotted initialisms (such as `U.S.`, `U.S.A.`, `Dr.`, `e.g.`).
#[must_use]
pub(crate) fn sentences(text: &str) -> Vec<String> {
    const ABBREV: &[&str] = &[
        "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc", "g", "e", "i", "no", "lt",
        "cmdr", "capt", "sgt", "gen", "col", "maj", "rev", "gov", "sen", "rep", "inc", "ltd",
        "corp", "co", "fig", "eq", "vol", "ph", "u", "s", "a", "k", "d", "c", "p", "m",
    ];
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut start = 0usize;

    for (i, &c) in chars.iter().enumerate() {
        if matches!(c, '.' | '?' | '!' | ';') {
            let is_abbrev = c == '.' && {
                let mut w_start = i;
                while w_start > start && chars[w_start - 1].is_ascii_alphabetic() {
                    w_start -= 1;
                }
                let word = chars[w_start..i].iter().collect::<String>().to_lowercase();
                // Single-letter dotted initialisms (`U.S.`, `A.M.`, `e.g.`) or known titles.
                let is_single_letter_dot = word.len() == 1
                    && (chars.get(i + 1).is_some_and(char::is_ascii_alphabetic)
                        || (w_start >= 2
                            && chars[w_start - 1] == '.'
                            && chars[w_start - 2].is_ascii_alphabetic()));
                is_single_letter_dot || ABBREV.contains(&word.as_str())
            };
            let next_non_ws = chars[i + 1..].iter().position(|ch| !ch.is_whitespace());
            let is_boundary = match next_non_ws {
                None => true,
                Some(rel) => {
                    let has_ws = rel > 0 || i + 1 == chars.len();
                    let nc = chars[i + 1 + rel];
                    has_ws && (nc.is_uppercase() || nc.is_ascii_digit() || nc == '"' || nc == '\'')
                }
            };
            if is_boundary && !is_abbrev {
                let sentence: String = chars[start..=i].iter().collect();
                let trimmed = sentence.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_string());
                }
                start = i + 1;
            }
        } else if c == '\n' {
            let sentence: String = chars[start..i].iter().collect();
            let trimmed = sentence.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
            start = i + 1;
        }
    }

    if start < chars.len() {
        let tail: String = chars[start..].iter().collect();
        let trimmed = tail.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::decode_voice;

    #[test]
    fn splits_sentences_preserving_abbreviations() {
        assert_eq!(
            sentences("Warning. Dr. Crusher to deck 11! Working."),
            vec!["Warning.", "Dr. Crusher to deck 11!", "Working."]
        );
        assert_eq!(
            sentences("The U.S. Navy launched U.S.A. probes. Done."),
            vec!["The U.S. Navy launched U.S.A. probes.", "Done."]
        );
    }

    #[test]
    fn distinguishes_us_initialism_from_pronoun() -> Result<(), Error> {
        let g2p = Phonemizer::new()?;

        let us_country = g2p.phonemize("The US and U.S. Navy launched a probe.");
        assert!(
            us_country.contains("jˌuːˈɛs"),
            "expected spelled U S in {us_country}"
        );
        let us_pronoun = g2p.phonemize("Come with us now.");
        assert!(
            us_pronoun.contains("ˌʌs"),
            "expected pronoun us in {us_pronoun}"
        );
        let mixed = g2p.phonemize("Tell us about the US.");
        assert!(
            mixed.contains("ˌʌs") && mixed.contains("jˌuːˈɛs"),
            "expected both pronoun us and country US in {mixed}"
        );
        Ok(())
    }

    #[test]
    fn handles_acronyms_heteronyms_numbers_and_morphology() -> Result<(), Error> {
        let g2p = Phonemizer::new()?;

        let tech = g2p.phonemize("Open PDFs via API and HTML.");
        assert!(tech.contains("pˌiːdˌiːˈɛf"), "PDFs: {tech}");
        assert!(tech.contains("ˌeɪpˌiːˈaɪ"), "API: {tech}");
        assert!(tech.contains("ˌeɪtʃtˌiːˌɛmˈɛl"), "HTML: {tech}");

        let heteronym = g2p.phonemize("I will record a new record.");
        assert!(heteronym.contains("ɹᵻkˈɔːɹd"), "verb record: {heteronym}");
        assert!(heteronym.contains("ɹˈɛkɚd"), "noun record: {heteronym}");

        let camel = g2p.phonemize("DiffusionPipeline from_pretrained");
        assert!(camel.contains("pˈaɪplaɪn"), "camelCase: {camel}");
        assert!(camel.contains("pɹɪtɹˈeɪnd"), "prefix+stem: {camel}");

        let morph = g2p.phonemize("Unbelievable colorizable icon in 2026.");
        assert!(morph.contains("ʌnbᵻlˈiːvəbəl"), "prefix+suffix: {morph}");
        assert!(morph.contains("kˈʌlɚɹˌaɪzəbəl"), "morphology: {morph}");
        assert!(
            morph.contains("tˈuː θˈaʊzənd twˈɛnti sˈɪks"),
            "year: {morph}"
        );
        Ok(())
    }

    #[test]
    fn voice_phoneme_map_covers_espeak_ipa_output() -> Result<(), Error> {
        let voice = decode_voice(include_bytes!("../assets/voice.bin"))?;
        let id_map = PhonemeIdMap::new(voice.phoneme_id_map);
        let g2p = Phonemizer::new()?;

        let samples = [
            "Warning. Warp core breach in progress.",
            "The US and U.S.A. Navy launched a probe in 1984 and 2026.",
            "I will record a new record, then read the book we read yesterday.",
            "Dr. Crusher met Mr. Data and Mrs. Troi on St. James Street.",
            "Open PDFs via API, HTTP, TLS, SSH, CPU, GPU, RAM, and ONNX.",
            "Unbelievable, colorizable, pipelined, restarted, caching, retries.",
            "Pi is 3.14159 and gravity is -9.81; 1st, 2nd, 3rd, 21st, 100th.",
            "World War II and Chapter IV and Henry VIII.",
        ];
        for s in samples {
            let ipa = g2p.phonemize(s);
            let (_ids, unknown) = id_map.sentence_to_ids(&ipa);
            assert_eq!(unknown, 0, "unknown IPA symbols in `{ipa}` for `{s}`");
        }
        Ok(())
    }
}

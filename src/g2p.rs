// Rust guideline compliant 2026-02-21

//! Clean-room en-US text normalization, sentence splitting, `CMUdict` lookup,
//! espeak-compatible IPA phonemization, and Piper phoneme ID mapping.
//!
//! Ported from Mercury's permissively licensed G2P pipeline (`Remade-With-Rust/FFAI`)
//! so `piper-lcars` runs with zero `espeak-ng` or GPL runtime dependencies.

use std::collections::HashMap;

use crate::error::Error;
use crate::format::decode_cmudict;

/// The 39 ARPABET symbols in alphabetical order; must match `tools/pack_voice.py`.
const SYMBOLS: [&str; 39] = [
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F", "G", "HH",
    "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH", "T", "TH", "UH",
    "UW", "V", "W", "Y", "Z", "ZH",
];

/// One packed ARPABET phone (`sym` in low 6 bits, `stress` in high 2 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Phone {
    sym: u8,
    stress: u8,
}

impl Phone {
    #[inline]
    const fn from_packed(byte: u8) -> Self {
        Self {
            sym: byte & 0x3F,
            stress: byte >> 6,
        }
    }

    #[inline]
    fn symbol(self) -> &'static str {
        SYMBOLS[usize::from(self.sym)]
    }

    #[inline]
    fn is_vowel(self) -> bool {
        matches!(
            self.symbol(),
            "AA" | "AE"
                | "AH"
                | "AO"
                | "AW"
                | "AY"
                | "EH"
                | "ER"
                | "EY"
                | "IH"
                | "IY"
                | "OW"
                | "OY"
                | "UH"
                | "UW"
        )
    }
}

/// Sorted in-memory `CMUdict` lexicon searched via binary search for minimal RAM.
#[derive(Debug)]
pub(crate) struct Lexicon {
    entries: Vec<(String, Vec<u8>)>,
}

impl Lexicon {
    /// Decodes a packed `PLCD` binary `CMUdict` blob.
    pub(crate) fn from_packed_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let entries = decode_cmudict(bytes)?;
        Ok(Self { entries })
    }

    fn lookup(&self, word: &str) -> Option<Vec<Phone>> {
        let idx = self
            .entries
            .binary_search_by(|(w, _)| w.as_bytes().cmp(word.as_bytes()))
            .ok()?;
        Some(
            self.entries[idx]
                .1
                .iter()
                .map(|&b| Phone::from_packed(b))
                .collect(),
        )
    }
}

/// Maps espeak-compatible IPA characters to Piper model token IDs.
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
        }
    }
    let tail: String = chars[start..].iter().collect();
    let trimmed = tail.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_string());
    }
    out
}

/// Expands digit runs, ordinals, years, and `%` signs into speakable English words,
/// inserting spaces at letter-digit boundaries (`arm64` -> `arm sixty four`, `MP3` -> `MP three`).
#[must_use]
pub(crate) fn normalize(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0usize;

    while i < chars.len() {
        let c = chars[i];
        if c == '%' {
            if !out.ends_with(' ') && !out.is_empty() {
                out.push(' ');
            }
            out.push_str("percent");
            i += 1;
        } else if c.is_ascii_digit() {
            if out
                .chars()
                .last()
                .is_some_and(|ch| ch.is_ascii_alphabetic())
            {
                out.push(' ');
            }
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let run: String = chars[start..i].iter().collect();

            // Check for ordinal suffixes (`1st`, `2nd`, `3rd`, `4th`, `21st`).
            let ord_suffix = if i + 2 <= chars.len()
                && !chars.get(i + 2).is_some_and(char::is_ascii_alphabetic)
            {
                let pair = chars[i..i + 2].iter().collect::<String>().to_lowercase();
                matches!(pair.as_str(), "st" | "nd" | "rd" | "th").then_some(pair)
            } else {
                None
            };

            if let (Some(_), Ok(n)) = (&ord_suffix, run.parse::<u64>())
                && n <= 999
            {
                out.push_str(&ordinal_to_words(n));
                i += 2;
            } else if run.len() == 4
                && let Ok(year @ 1900..=2099) = run.parse::<u64>()
            {
                out.push_str(&year_to_words(year));
            } else if run.len() <= 4 {
                let n: u64 = run.parse().unwrap_or(0);
                out.push_str(&number_to_words(n));
            } else {
                for (d_idx, d) in run.chars().enumerate() {
                    if d_idx > 0 {
                        out.push(' ');
                    }
                    let v = u64::from(d.to_digit(10).unwrap_or(0));
                    out.push_str(&number_to_words(v));
                }
            }

            if chars.get(i).is_some_and(char::is_ascii_alphabetic) {
                out.push(' ');
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

fn year_to_words(year: u64) -> String {
    let hi = year / 100;
    let lo = year % 100;
    match (hi, lo) {
        (20, 0) => "two thousand".to_string(),
        (20, 1..=9) => format!("two thousand {}", number_to_words(lo)),
        (_, 0) => format!("{} hundred", number_to_words(hi)),
        (_, 1..=9) => format!("{} oh {}", number_to_words(hi), number_to_words(lo)),
        _ => format!("{} {}", number_to_words(hi), number_to_words(lo)),
    }
}

fn ordinal_to_words(n: u64) -> String {
    match n {
        0 => "zeroth".to_string(),
        1 => "first".to_string(),
        2 => "second".to_string(),
        3 => "third".to_string(),
        5 => "fifth".to_string(),
        8 => "eighth".to_string(),
        9 => "ninth".to_string(),
        12 => "twelfth".to_string(),
        20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 => {
            let base = number_to_words(n);
            format!("{}ieth", base.trim_end_matches('y'))
        }
        21..=99 => {
            let tens = (n / 10) * 10;
            format!("{} {}", number_to_words(tens), ordinal_to_words(n % 10))
        }
        100..=999 => {
            let h = number_to_words((n / 100) * 100);
            if n.is_multiple_of(100) {
                format!("{h}th")
            } else {
                format!("{h} {}", ordinal_to_words(n % 100))
            }
        }
        _ => format!("{}th", number_to_words(n)),
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "match arms bound every index to ONES[0..20] and TENS[0..10]"
)]
fn number_to_words(n: u64) -> String {
    const ONES: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    match n {
        0..=19 => ONES[n as usize].to_string(),
        20..=99 => {
            let t = TENS[(n / 10) as usize];
            if n.is_multiple_of(10) {
                t.to_string()
            } else {
                format!("{t} {}", ONES[(n % 10) as usize])
            }
        }
        100..=999 => {
            let h = format!("{} hundred", ONES[(n / 100) as usize]);
            if n.is_multiple_of(100) {
                h
            } else {
                format!("{h} {}", number_to_words(n % 100))
            }
        }
        1000..=9999 => {
            let t = format!("{} thousand", ONES[(n / 1000) as usize]);
            if n.is_multiple_of(1000) {
                t
            } else {
                format!("{t} {}", number_to_words(n % 1000))
            }
        }
        _ => n.to_string(),
    }
}

/// Pure-Rust en-US grapheme-to-phoneme engine emitting espeak-compatible IPA.
#[derive(Debug)]
pub(crate) struct Phonemizer {
    lexicon: Lexicon,
    function_words: HashMap<&'static str, [&'static str; 2]>,
    collocations: HashMap<(&'static str, &'static str), [&'static str; 2]>,
}

impl Phonemizer {
    #[must_use]
    pub(crate) fn new(lexicon: Lexicon) -> Self {
        Self {
            lexicon,
            function_words: function_words(),
            collocations: collocations(),
        }
    }

    /// Converts one English sentence into an espeak-compatible IPA string.
    #[must_use]
    pub(crate) fn phonemize(&self, text: &str) -> String {
        const FINAL_PROMOTED: &[&str] = &[
            "in", "on", "up", "out", "off", "over", "down", "through", "by", "about", "around",
        ];
        enum Piece {
            Word(String),
            Punct(char),
        }

        let normalized = normalize(text);
        let tokens = tokenize(&normalized);
        if tokens.is_empty() {
            return String::new();
        }

        // Detect all-caps headings/shouting (e.g. "ALL SYSTEMS NOMINAL") so normal
        // English words in all-caps headings are not misinterpreted as acronyms.
        let word_tokens: Vec<&WordToken> = tokens
            .iter()
            .filter_map(|t| match t {
                Token::Word(w) => Some(w),
                Token::Punct(_) => None,
            })
            .collect();
        let all_caps_sentence = word_tokens.len() >= 3
            && word_tokens
                .iter()
                .all(|w| w.raw.len() == 1 || w.raw.chars().all(|c| !c.is_ascii_lowercase()));

        let mut pieces = Vec::with_capacity(tokens.len());
        let mut i = 0usize;
        while i < tokens.len() {
            match &tokens[i] {
                Token::Punct(c) => {
                    pieces.push(Piece::Punct(*c));
                    i += 1;
                }
                Token::Word(w) => {
                    let next_word = |from: usize| -> Option<&WordToken> {
                        tokens[from..].iter().find_map(|t| match t {
                            Token::Word(word) => Some(word),
                            Token::Punct(_) => None,
                        })
                    };

                    if !self.is_spelled_initialism(w, all_caps_sentence)
                        && let Some(Token::Word(w2)) = tokens.get(i + 1)
                        && !self.is_spelled_initialism(w2, all_caps_sentence)
                        && let Some(forms) = self
                            .collocations
                            .get(&(w.lower.as_str(), w2.lower.as_str()))
                    {
                        let vowel_next = next_word(i + 2)
                            .is_some_and(|nw| self.starts_with_vowel_sound(nw, all_caps_sentence));
                        pieces.push(Piece::Word(forms[usize::from(vowel_next)].to_string()));
                        i += 2;
                        continue;
                    }

                    let is_last_word = next_word(i + 1).is_none();
                    let vowel_next = next_word(i + 1)
                        .is_some_and(|nw| self.starts_with_vowel_sound(nw, all_caps_sentence));
                    let mut ipa = self.word_ipa(w, vowel_next, all_caps_sentence);

                    if vowel_next && ipa.ends_with('ɚ') {
                        ipa.push('ɹ');
                    }
                    if vowel_next
                        && (ipa.ends_with('i') || ipa.ends_with("iː"))
                        && next_word(i + 1).map(|nw| nw.lower.as_str()) != Some("and")
                    {
                        ipa.push('ʲ');
                    }

                    if is_last_word && FINAL_PROMOTED.contains(&w.lower.as_str()) {
                        if let Some(stripped) = ipa.strip_prefix('ˌ') {
                            ipa = format!("ˈ{stripped}");
                        } else if !ipa.contains('ˈ')
                            && let Some(pos) = ipa
                                .char_indices()
                                .find(|(_, c)| "aeiouæɐɑɒɔəɚɛɜɪʊʌᵻ".contains(*c))
                                .map(|(p, _)| p)
                        {
                            ipa.insert(pos, 'ˈ');
                        }
                    }

                    if vowel_next && w.lower == "it" && !w.is_all_caps() && ipa.ends_with('t') {
                        ipa.pop();
                        ipa.push('ɾ');
                    }

                    pieces.push(Piece::Word(ipa));
                    i += 1;
                }
            }
        }

        let mut out = String::new();
        for piece in pieces {
            match piece {
                Piece::Word(w) => {
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    out.push_str(&w);
                }
                Piece::Punct(c) => out.push(c),
            }
        }
        out
    }

    fn is_spelled_initialism(&self, tok: &WordToken, all_caps_sentence: bool) -> bool {
        if tok.dotted_initialism {
            return !matches!(
                tok.lower.as_str(),
                "eg" | "ie" | "vs" | "etc" | "dr" | "mr" | "mrs" | "ms"
            );
        }
        let Some((base, _plural)) = split_initialism_plural(&tok.raw) else {
            return false;
        };
        if ALWAYS_SPELLED_INITIALISMS.contains(&base) {
            return true;
        }
        if !all_caps_sentence && MIXED_CASE_SPELLED_INITIALISMS.contains(&base) {
            return true;
        }
        if PRONOUNCEABLE_ACRONYMS.contains(&base) {
            return false;
        }
        // Any 2..=5 letter all-caps consonant cluster with no vowels (e.g. GTK, JNI, KVM, APK)
        // is always an initialism, never a pronounceable word.
        let has_vowel = base
            .bytes()
            .any(|b| matches!(b, b'A' | b'E' | b'I' | b'O' | b'U' | b'Y'));
        if !has_vowel && (2..=5).contains(&base.len()) {
            return true;
        }
        // Unknown 2..=4 letter all-caps tokens absent from CMUdict and lexical exceptions.
        if (2..=4).contains(&base.len()) && !all_caps_sentence {
            let lower = base.to_ascii_lowercase();
            if espeak_lexical_exceptions(&lower).is_none() && self.lexicon.lookup(&lower).is_none()
            {
                return true;
            }
        }
        false
    }

    fn word_ipa(&self, tok: &WordToken, vowel_next: bool, all_caps_sentence: bool) -> String {
        if tok.dotted_initialism {
            match tok.lower.as_str() {
                "eg" => return "fɔːɹ ɪɡzˈæmpəl".to_string(),
                "ie" => return "ðæt ɪz".to_string(),
                "phd" => return spell_letters("PHD", false),
                _ => return spell_letters(&tok.raw, false),
            }
        }

        if self.is_spelled_initialism(tok, all_caps_sentence)
            && let Some((base, plural)) = split_initialism_plural(&tok.raw)
        {
            return spell_letters(base, plural);
        }

        let word = tok.lower.as_str();
        if let Some(forms) = self.function_words.get(word) {
            let form = forms[usize::from(vowel_next)];
            if !form.is_empty() {
                return form.to_string();
            }
        }
        if let Some(ipa) = espeak_lexical_exceptions(word) {
            return ipa.to_string();
        }
        if let Some(phones) = self.lexicon.lookup(word) {
            return arpa_to_espeak(word, &phones);
        }
        if let Some(ipa) = self.lookup_with_morphology(word) {
            return ipa;
        }
        letter_to_sound(word)
    }

    fn lookup_direct(&self, word: &str) -> Option<String> {
        if let Some(ipa) = espeak_lexical_exceptions(word) {
            return Some(ipa.to_string());
        }
        self.lexicon.lookup(word).map(|p| arpa_to_espeak(word, &p))
    }

    /// Resolves inflected, possessive, prefixed, or compound words via `CMUdict` stems.
    #[expect(
        clippy::too_many_lines,
        reason = "ordered English morphological fallback cascade"
    )]
    fn lookup_with_morphology(&self, word: &str) -> Option<String> {
        const SUFFIXES: &[(&str, &str)] = &[
            ("ization", "ᵻzˈeɪʃən"),
            ("izing", "aɪzɪŋ"),
            ("ized", "aɪzd"),
            ("izes", "aɪzᵻz"),
            ("ize", "aɪz"),
            ("able", "əbəl"),
            ("ible", "ᵻbəl"),
            ("ness", "nəs"),
            ("ment", "mənt"),
            ("less", "ləs"),
            ("ful", "fʊl"),
            ("est", "ᵻst"),
            ("ly", "li"),
            ("er", "ɚ"),
        ];
        const PREFIXES: &[(&str, &str)] = &[
            ("multi", "mˌʌlti"),
            ("micro", "mˌaɪkɹoʊ"),
            ("macro", "mˈækɹoʊ"),
            ("hyper", "hˌaɪpɚ"),
            ("super", "sˌuːpɚ"),
            ("cyber", "sˌaɪbɚ"),
            ("inter", "ˌɪntɚ"),
            ("trans", "tɹˌænz"),
            ("under", "ˌʌndɚ"),
            ("over", "ˌoʊvɚ"),
            ("auto", "ˌɔːɾoʊ"),
            ("anti", "ˌænti"),
            ("tele", "tˌɛlᵻ"),
            ("self", "sˌɛlf"),
            ("post", "pˌoʊst"),
            ("pre", "pɹˌiː"),
            ("non", "nˌɑːn"),
            ("sub", "sˌʌb"),
            ("dis", "dˌɪs"),
            ("mis", "mˌɪs"),
            ("out", "ˌaʊt"),
            ("mid", "mˌɪd"),
            ("bio", "bˌaɪoʊ"),
            ("geo", "dʒˌiːoʊ"),
            ("un", "ˌʌn"),
            ("re", "ɹˌiː"),
            ("de", "dˌiː"),
            ("co", "kˌoʊ"),
        ];

        // 1. Possessives and common contractions (`computer's`, `model'll`).
        if let Some(stem) = word.strip_suffix("'s")
            && let Some(base) = self.lookup_direct(stem)
        {
            return Some(append_plural_ipa(&base));
        }
        if let Some(stem) = word.strip_suffix("'ll")
            && let Some(base) = self.lookup_direct(stem)
        {
            return Some(format!("{base}əl"));
        }
        if let Some(stem) = word.strip_suffix("'ve")
            && let Some(base) = self.lookup_direct(stem)
        {
            return Some(format!("{base}v"));
        }
        if let Some(stem) = word.strip_suffix("'d")
            && let Some(base) = self.lookup_direct(stem)
        {
            return Some(format!("{base}d"));
        }

        // 2. Plurals / 3rd-person singular (`-ies`, `-es`, `-s`).
        if let Some(stem) = word.strip_suffix("ies")
            && stem.len() >= 2
            && let Some(base) = self.lookup_direct(&format!("{stem}y"))
        {
            return Some(append_plural_ipa(&base));
        }
        if let Some(stem) = word.strip_suffix("es")
            && stem.len() >= 2
            && let Some(base) = self.lookup_direct(stem)
        {
            return Some(append_plural_ipa(&base));
        }
        if let Some(stem) = word.strip_suffix('s')
            && stem.len() >= 2
            && !stem.ends_with('s')
            && let Some(base) = self.lookup_direct(stem)
        {
            return Some(append_plural_ipa(&base));
        }

        // 3. Past tense / participle (`-ied`, `-ed`).
        if let Some(stem) = word.strip_suffix("ied")
            && stem.len() >= 2
            && let Some(base) = self.lookup_direct(&format!("{stem}y"))
        {
            return Some(append_past_ipa(&base));
        }
        if let Some(stem) = word.strip_suffix("ed")
            && stem.len() >= 2
        {
            for candidate in stem_candidates(stem) {
                if let Some(base) = self.lookup_direct(&candidate) {
                    return Some(append_past_ipa(&base));
                }
            }
        }

        // 4. Present participle (`-ing`).
        if let Some(stem) = word.strip_suffix("ing")
            && stem.len() >= 2
        {
            for candidate in stem_candidates(stem) {
                if let Some(base) = self.lookup_direct(&candidate) {
                    return Some(format!("{base}ɪŋ"));
                }
            }
        }

        // 5. Productive derivational suffixes.
        for &(suf, ipa_suf) in SUFFIXES {
            if let Some(stem) = word.strip_suffix(suf)
                && stem.len() >= 3
            {
                for candidate in stem_candidates(stem) {
                    if let Some(base) = self.lookup_direct(&candidate) {
                        return Some(format!("{base}{ipa_suf}"));
                    }
                }
            }
        }

        // 6. Productive prefixes (`un-`, `re-`, `pre-`, `auto-`, `multi-`, `sub-`, ...).
        for &(pref, ipa_pref) in PREFIXES {
            if let Some(rest) = word.strip_prefix(pref)
                && rest.len() >= 3
                && let Some(base) = self.lookup_direct(rest)
            {
                return Some(format!("{ipa_pref}{base}"));
            }
        }

        // 7. Two-word closed compounds (`logcat`, `binlog`, `darkmode`, `lockfile`).
        if word.len() >= 6 {
            for split in 3..=word.len() - 3 {
                if !word.is_char_boundary(split) {
                    continue;
                }
                let (left, right) = word.split_at(split);
                if let (Some(l_ipa), Some(r_ipa)) =
                    (self.lookup_direct(left), self.lookup_direct(right))
                {
                    let r_demoted = r_ipa.replacen('ˈ', "ˌ", 1);
                    return Some(format!("{l_ipa}{r_demoted}"));
                }
            }
        }

        None
    }

    fn starts_with_vowel_sound(&self, tok: &WordToken, all_caps_sentence: bool) -> bool {
        if self.is_spelled_initialism(tok, all_caps_sentence) {
            return tok
                .raw
                .chars()
                .next()
                .is_some_and(|c| starts_with_ipa_vowel(letter_ipa(c)));
        }
        let word = tok.lower.as_str();
        if let Some(forms) = self.function_words.get(word)
            && !forms[0].is_empty()
        {
            return starts_with_ipa_vowel(forms[0]);
        }
        if let Some(ipa) = espeak_lexical_exceptions(word) {
            return starts_with_ipa_vowel(ipa);
        }
        if let Some(phones) = self.lexicon.lookup(word) {
            return phones.first().is_some_and(|p| p.is_vowel());
        }
        matches!(word.chars().next(), Some('a' | 'e' | 'i' | 'o' | 'u'))
    }
}

/// Initialisms always spelled letter-by-letter, even in all-caps headings.
const ALWAYS_SPELLED_INITIALISMS: &[&str] = &[
    "PDF", "HTML", "XHTML", "CSS", "XML", "CSV", "SQL", "SSH", "SSL", "TLS", "TCP", "UDP", "DNS",
    "VPN", "HTTP", "HTTPS", "FTP", "SFTP", "API", "URL", "URI", "CPU", "GPU", "NPU", "TPU", "SSD",
    "HDD", "USB", "HDMI", "LED", "OLED", "LCD", "TTS", "STT", "APK", "SDK", "NDK", "JNI", "CLI",
    "GUI", "TUI", "IDE", "FPS", "DPI", "RGB", "PNG", "JPG", "SVG", "PCM", "LLM", "VLM", "RAG",
    "MCP", "AOT", "JIT", "FFI", "IPC", "RPC", "ORM", "DOM", "SSR", "SPA", "PWA", "JWT", "OIDC",
    "XSS", "CSRF", "FBI", "CIA", "NSA", "FDA", "CDC", "IRS", "FCC", "FTC", "FAA", "SEC", "DOJ",
    "DOD", "EPA", "IMF", "GDP", "CEO", "CTO", "CFO", "COO", "ETA", "FYI", "FAQ", "DIY", "TBA",
    "TBD", "ASAP", "BTW", "IMO", "TLDR", "NYC", "USA", "UK", "EU", "HVAC", "ICU", "MRI", "DNA",
    "RNA", "HIV", "GPS", "GSM", "LTE", "NFC", "BLE", "ADB", "OTG", "DVD", "CD", "MP", "GB", "MB",
    "KB", "TB", "GHZ", "MHZ", "KHZ", "HZ", "MS", "MPH", "KPH", "RPM", "AWQ", "GGUF",
];

/// Initialisms spelled letter-by-letter in mixed-case prose (where all-caps distinguishes
/// them from lowercase English words such as `us`, `id`, `it`, `ok`, `am`, `pm`).
const MIXED_CASE_SPELLED_INITIALISMS: &[&str] = &[
    "US", "UN", "DC", "LA", "SF", "AI", "ID", "IT", "OK", "TV", "PC", "OS", "UI", "UX", "IP", "IO",
    "PR", "CI", "DB", "VM", "QR", "VR", "AR", "ML", "HR", "VP", "AM", "PM", "QA", "QE", "GC", "BC",
    "AD", "MD", "RN", "DJ", "MC", "HP", "AC", "IQ", "EQ", "XL", "XXL", "XS", "DM", "TX", "CA",
    "NY", "FL", "IL", "PA", "GA", "NC", "NJ", "VA", "WA", "AZ", "MA", "TN",
];

/// All-caps acronyms pronounced as normal words rather than spelled letter-by-letter.
const PRONOUNCEABLE_ACRONYMS: &[&str] = &[
    "NASA", "LCARS", "RAM", "ROM", "WASM", "JSON", "YAML", "TOML", "NATO", "SCUBA", "LASER",
    "RADAR", "SONAR", "ASCII", "REGEX", "SIMD", "VITS", "PIPER", "CUDA", "ROCM", "SYCL", "LINUX",
    "UNIX", "ONNX", "WAV", "FLAC", "OGG", "OPUS", "GIF", "JPEG", "MPEG", "WEBP", "EXIF", "BIOS",
    "SATA", "GUID", "OAUTH", "CORS", "QWEN", "LLAMA", "MIME", "ACID", "REST", "CRUD", "RUST",
    "SWIFT", "JAVA", "PERL", "BASH", "FISH", "SNAP", "FLAT", "WARP", "SPEAK", "PAUSE", "STOP",
    "READY", "ERROR", "CLEAR", "SAMPLE", "RESUME", "SAVE", "SHARE",
];

#[derive(Debug, Clone)]
struct WordToken {
    raw: String,
    lower: String,
    dotted_initialism: bool,
}

impl WordToken {
    fn new(raw: String, dotted_initialism: bool) -> Self {
        let lower = raw.to_ascii_lowercase();
        Self {
            raw,
            lower,
            dotted_initialism,
        }
    }

    fn is_all_caps(&self) -> bool {
        self.raw.len() >= 2 && self.raw.bytes().all(|b| b.is_ascii_uppercase())
    }
}

enum Token {
    Word(WordToken),
    Punct(char),
}

fn split_initialism_plural(raw: &str) -> Option<(&str, bool)> {
    if raw.len() >= 2 && raw.bytes().all(|b| b.is_ascii_uppercase()) {
        return Some((raw, false));
    }
    if let Some(base) = raw.strip_suffix('s')
        && base.len() >= 2
        && base.bytes().all(|b| b.is_ascii_uppercase())
    {
        return Some((base, true));
    }
    None
}

fn letter_ipa(ch: char) -> &'static str {
    match ch.to_ascii_lowercase() {
        'a' => "ˈeɪ",
        'b' => "bˈiː",
        'c' => "sˈiː",
        'd' => "dˈiː",
        'e' => "ˈiː",
        'f' => "ˈɛf",
        'g' => "dʒˈiː",
        'h' => "ˈeɪtʃ",
        'i' => "ˈaɪ",
        'j' => "dʒˈeɪ",
        'k' => "kˈeɪ",
        'l' => "ˈɛl",
        'm' => "ˈɛm",
        'n' => "ˈɛn",
        'o' => "ˈoʊ",
        'p' => "pˈiː",
        'q' => "kjˈuː",
        'r' => "ˈɑːɹ",
        's' => "ˈɛs",
        't' => "tˈiː",
        'u' => "jˈuː",
        'v' => "vˈiː",
        'w' => "dˈʌbəljuː",
        'x' => "ˈɛks",
        'y' => "wˈaɪ",
        'z' => "zˈiː",
        _ => "",
    }
}

fn spell_letters(letters: &str, plural: bool) -> String {
    let mut parts: Vec<String> = letters
        .chars()
        .filter(char::is_ascii_alphabetic)
        .map(|c| letter_ipa(c).to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if plural && let Some(last) = parts.last_mut() {
        *last = append_plural_ipa(last);
    }
    parts.join(" ")
}

fn append_plural_ipa(base: &str) -> String {
    if base.ends_with('s')
        || base.ends_with('z')
        || base.ends_with('ʃ')
        || base.ends_with('ʒ')
        || base.ends_with("tʃ")
        || base.ends_with("dʒ")
    {
        format!("{base}ᵻz")
    } else if base.ends_with('p')
        || base.ends_with('t')
        || base.ends_with('k')
        || base.ends_with('f')
        || base.ends_with('θ')
    {
        format!("{base}s")
    } else {
        format!("{base}z")
    }
}

fn append_past_ipa(base: &str) -> String {
    if base.ends_with('t') || base.ends_with('d') || base.ends_with('ɾ') {
        format!("{base}ᵻd")
    } else if base.ends_with('p')
        || base.ends_with('k')
        || base.ends_with('f')
        || base.ends_with('s')
        || base.ends_with('ʃ')
        || base.ends_with("tʃ")
        || base.ends_with('θ')
    {
        format!("{base}t")
    } else {
        format!("{base}d")
    }
}

fn stem_candidates(stem: &str) -> Vec<String> {
    let mut cands = Vec::with_capacity(4);
    cands.push(stem.to_string());
    cands.push(format!("{stem}e"));
    // Doubled final consonant (`tapping` -> `tap`, `logged` -> `log`).
    let bytes = stem.as_bytes();
    if bytes.len() >= 3 && bytes[bytes.len() - 1] == bytes[bytes.len() - 2] {
        cands.push(stem[..stem.len() - 1].to_string());
    }
    if let Some(s) = stem.strip_suffix('i') {
        cands.push(format!("{s}y"));
    }
    cands
}

/// Tokenizes text while preserving case, collapsing dotted initialisms (`U.S.`, `U.S.A.`),
/// and splitting `camelCase` / `PascalCase` identifiers into speakable words.
fn tokenize(text: &str) -> Vec<Token> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < chars.len() {
        // 1. Detect dotted initialisms (`U.S.`, `U.S.A.`, `U.K.`, `A.M.`, `P.M.`, `e.g.`, `i.e.`).
        if chars[i].is_ascii_alphabetic()
            && chars.get(i + 1) == Some(&'.')
            && chars.get(i + 2).is_some_and(char::is_ascii_alphabetic)
            && !i
                .checked_sub(1)
                .is_some_and(|p| chars[p].is_ascii_alphabetic())
        {
            let mut j = i;
            let mut letters = String::new();
            while j + 1 < chars.len()
                && chars[j].is_ascii_alphabetic()
                && chars[j + 1] == '.'
                && !chars.get(j + 2).is_some_and(|c| {
                    c.is_ascii_alphabetic() && chars.get(j + 3) != Some(&'.') && j == i
                })
            {
                letters.push(chars[j]);
                j += 2;
            }
            // Handle trailing letter without final period (`U.S`, `e.g`).
            if j < chars.len()
                && chars[j].is_ascii_alphabetic()
                && !chars.get(j + 1).is_some_and(char::is_ascii_alphabetic)
            {
                letters.push(chars[j]);
                j += 1;
            }
            if letters.len() >= 2 && letters.len() <= 5 {
                out.push(Token::Word(WordToken::new(letters, true)));
                i = j;
                continue;
            }
        }

        // 2. Alphabetic word (keeping internal apostrophes).
        if chars[i].is_ascii_alphabetic() || chars[i] == '\'' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphabetic() || chars[i] == '\'') {
                i += 1;
            }
            let raw: String = chars[start..i].iter().collect();
            let trimmed = raw.trim_matches('\'');
            if !trimmed.is_empty() {
                push_word_or_camel_parts(trimmed, &mut out);
            }
            continue;
        }

        // 3. Punctuation.
        if matches!(chars[i], '.' | ',' | '?' | '!' | ';' | ':') {
            out.push(Token::Punct(chars[i]));
        }
        i += 1;
    }
    out
}

fn push_word_or_camel_parts(raw: &str, out: &mut Vec<Token>) {
    // Keep known mixed-case brand/tech names (`GitHub`, `iPhone`, `macOS`, `PyTorch`, `OpenAI`)
    // intact as a single lexical token before attempting camelCase splitting.
    let lower = raw.to_ascii_lowercase();
    if espeak_lexical_exceptions(&lower).is_some() || split_initialism_plural(raw).is_some() {
        out.push(Token::Word(WordToken::new(raw.to_string(), false)));
        return;
    }

    let bytes = raw.as_bytes();
    let has_internal_camel = bytes
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
    if !has_internal_camel {
        out.push(Token::Word(WordToken::new(raw.to_string(), false)));
        return;
    }

    // Split camelCase / PascalCase / ACRONYMWord (`DiffusionPipeline`, `HTTPServer`, `getUserId`).
    let mut seg_start = 0usize;
    for idx in 1..bytes.len() {
        let prev = bytes[idx - 1];
        let cur = bytes[idx];
        let next = bytes.get(idx + 1).copied();
        let boundary = (prev.is_ascii_lowercase() && cur.is_ascii_uppercase())
            || (prev.is_ascii_uppercase()
                && cur.is_ascii_uppercase()
                && next.is_some_and(|n| n.is_ascii_lowercase()));
        if boundary {
            let part = &raw[seg_start..idx];
            if !part.is_empty() {
                out.push(Token::Word(WordToken::new(part.to_string(), false)));
            }
            seg_start = idx;
        }
    }
    if seg_start < raw.len() {
        out.push(Token::Word(WordToken::new(
            raw[seg_start..].to_string(),
            false,
        )));
    }
}

fn starts_with_ipa_vowel(ipa: &str) -> bool {
    ipa.chars()
        .find(|c| !matches!(c, 'ˈ' | 'ˌ'))
        .is_some_and(|c| "aeiouæɐɑɒɔəɚɛɜɪʊʌᵻ".contains(c))
}

#[expect(
    clippy::too_many_lines,
    reason = "rule-based English letter-to-sound fallback for out-of-vocabulary words"
)]
fn letter_to_sound(word: &str) -> String {
    let chars: Vec<char> = word.chars().filter(char::is_ascii_alphabetic).collect();
    if chars.is_empty() {
        return String::new();
    }
    let mut out = String::from("ˈ");
    let mut i = 0usize;
    let n = chars.len();

    while i < n {
        let rest: String = chars[i..].iter().collect();

        // Multi-character suffix and cluster rules.
        if rest == "tion" || rest == "tious" {
            out.push_str(if rest == "tion" { "ʃən" } else { "ʃəs" });
            break;
        }
        if rest == "sion" {
            out.push_str("ʒən");
            break;
        }
        if rest == "cious" {
            out.push_str("ʃəs");
            break;
        }
        if rest.starts_with("igh") {
            out.push_str("aɪ");
            i += 3;
            continue;
        }
        if rest.starts_with("tch") {
            out.push_str("tʃ");
            i += 3;
            continue;
        }
        if rest.starts_with("dge") {
            out.push_str("dʒ");
            i += 3;
            continue;
        }
        if i == 0 && (rest.starts_with("kn") || rest.starts_with("gn")) {
            out.push('n');
            i += 2;
            continue;
        }
        if i == 0 && rest.starts_with("wr") {
            out.push('ɹ');
            i += 2;
            continue;
        }
        if i == 0 && rest.starts_with("ps") {
            out.push('s');
            i += 2;
            continue;
        }
        if rest == "mb" && n > 2 {
            out.push('m');
            break;
        }
        if rest == "e" && n >= 3 && chars[..i].iter().any(|c| is_ascii_vowel(*c)) {
            // Silent trailing 'e' already accounted for by magic-E check below.
            break;
        }

        // Collapse doubled consonants (`tt`, `ll`, `ss`, `nn`, ...).
        if i + 1 < n && chars[i] == chars[i + 1] && !is_ascii_vowel(chars[i]) {
            i += 1;
            continue;
        }

        let pair: String = chars[i..(i + 2).min(n)].iter().collect();
        let (ipa, used) = match pair.as_str() {
            "ch" => ("tʃ", 2),
            "sh" => ("ʃ", 2),
            "th" => ("θ", 2),
            "ph" => ("f", 2),
            "wh" => ("w", 2),
            "ck" => ("k", 2),
            "ng" => ("ŋ", 2),
            "qu" => ("kw", 2),
            "gh" if i > 0 => ("", 2),
            "gh" => ("ɡ", 2),
            "ee" | "ea" | "ie" => ("iː", 2),
            "oo" | "ue" | "ew" => ("uː", 2),
            "oa" => ("oʊ", 2),
            "ow" if i + 2 == n => ("oʊ", 2),
            "ou" | "ow" => ("aʊ", 2),
            "ai" | "ay" | "ei" | "ey" => ("eɪ", 2),
            "oi" | "oy" => ("ɔɪ", 2),
            "au" | "aw" => ("ɔː", 2),
            "ar" => ("ɑːɹ", 2),
            "or" => ("ɔːɹ", 2),
            "er" | "ir" | "ur" => ("ɚ", 2),
            _ => {
                let next = chars.get(i + 1).copied();
                let magic_e = i + 2 < n
                    && next.is_some_and(|c| !is_ascii_vowel(c))
                    && chars.get(i + 2) == Some(&'e')
                    && (i + 3 == n || chars.get(i + 3) == Some(&'s'));
                match chars[i] {
                    'a' => (if magic_e { "eɪ" } else { "æ" }, 1),
                    'e' => (if magic_e { "iː" } else { "ɛ" }, 1),
                    'i' => (if magic_e { "aɪ" } else { "ɪ" }, 1),
                    'o' => (if magic_e { "oʊ" } else { "ɑː" }, 1),
                    'u' => (if magic_e { "uː" } else { "ʌ" }, 1),
                    'y' if i == 0 => ("j", 1),
                    'y' if i + 1 == n => ("i", 1),
                    'y' => ("ɪ", 1),
                    'c' if matches!(next, Some('e' | 'i' | 'y')) => ("s", 1),
                    'c' | 'q' => ("k", 1),
                    'g' if matches!(next, Some('e' | 'i' | 'y')) => ("dʒ", 1),
                    'g' => ("ɡ", 1),
                    'j' => ("dʒ", 1),
                    'r' => ("ɹ", 1),
                    'x' => ("ks", 1),
                    c if c.is_ascii_alphabetic() => {
                        out.push(c);
                        i += 1;
                        continue;
                    }
                    _ => ("", 1),
                }
            }
        };
        out.push_str(ipa);
        i += used;
    }
    out
}

const fn is_ascii_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

#[expect(
    clippy::too_many_lines,
    reason = "single table-driven ARPABET to espeak-IPA mapping"
)]
fn arpa_to_espeak(word: &str, phones: &[Phone]) -> String {
    let primary_idx = phones.iter().position(|p| p.stress == 1);
    let mut out = String::new();
    let mut skip = 0usize;

    for (i, &p) in phones.iter().enumerate() {
        if skip > 0 {
            skip -= 1;
            continue;
        }
        let prev = i.checked_sub(1).map(|j| phones[j]);
        let next = phones.get(i + 1).copied();
        let next_sym = next.map(Phone::symbol);

        if p.is_vowel() && p.stress == 1 {
            out.push('ˈ');
        }

        match p.symbol() {
            "AA" => {
                if (next.is_none() && (word.ends_with("aw") || word.ends_with("aws")))
                    || word.contains("au")
                    || (next_sym == Some("L") && word.contains("al"))
                {
                    out.push_str("ɔː");
                } else if (prev.is_some_and(|q| q.symbol() == "W") && next_sym == Some("N"))
                    || matches!(next_sym, Some("S" | "F" | "TH"))
                {
                    out.push('ɔ');
                } else {
                    out.push_str("ɑː");
                }
            }
            "AE" => {
                if p.stress == 0 && i == 0 {
                    out.push('ɐ');
                } else {
                    out.push('æ');
                }
            }
            "AH" => {
                if p.stress > 0 {
                    out.push('ʌ');
                } else if i == 0 && next_sym == Some("R") {
                    out.push('ɚ');
                } else if i == 0 && word.starts_with("un") {
                    out.push('ʌ');
                } else if i == 0 {
                    out.push('ɐ');
                } else if is_suffix_vowel(word, phones, i, "es")
                    || (is_suffix_vowel(word, phones, i, "ed")
                        && next_sym == Some("D")
                        && matches!(prev.map(Phone::symbol), Some("T" | "D")))
                {
                    out.push('ᵻ');
                } else if (is_suffix_vowel(word, phones, i, "est") && next_sym == Some("S"))
                    || (phones[i + 1..].iter().all(|q| !q.is_vowel())
                        && ["et", "ets", "it", "its", "id", "ids", "ed"]
                            .iter()
                            .any(|s| word.ends_with(s)))
                {
                    out.push('ɪ');
                } else if phones[i + 1..].iter().all(|q| !q.is_vowel())
                    && ["uct", "ucts", "um", "ums", "umn"]
                        .iter()
                        .any(|s| word.ends_with(s))
                {
                    out.push('ʌ');
                } else {
                    out.push('ə');
                }
            }
            "AO" => match next_sym {
                Some("S" | "F" | "TH" | "G" | "NG") => out.push('ɔ'),
                _ => out.push_str("ɔː"),
            },
            "AW" => out.push_str("aʊ"),
            "AY" => out.push_str("aɪ"),
            "EH" => out.push('ɛ'),
            "ER" => {
                if p.stress == 0 && next.is_some_and(Phone::is_vowel) {
                    if i == 0 {
                        out.push_str("ɚɹ");
                    } else {
                        out.push('ɹ');
                    }
                } else if p.stress > 0 {
                    out.push_str("ɜː");
                    if next.is_none_or(Phone::is_vowel) {
                        out.push('ɹ');
                    }
                } else {
                    out.push('ɚ');
                }
            }
            "EY" => out.push_str("eɪ"),
            "IH" => {
                if p.stress == 0
                    && !(word.starts_with("dis") || word.starts_with("des"))
                    && ((i > 0 && primary_idx.is_some_and(|s| i < s))
                        || is_suffix_vowel(word, phones, i, "es")
                        || is_suffix_vowel(word, phones, i, "ed"))
                {
                    out.push('ᵻ');
                } else {
                    out.push('ɪ');
                }
            }
            "IY" => {
                if next_sym == Some("R") {
                    if phones.get(i + 2).copied().is_some_and(Phone::is_vowel) {
                        out.push_str("iə");
                    } else {
                        out.push('ɪ');
                    }
                } else if p.stress == 0 && i > 0 && primary_idx.is_some_and(|s| i < s) {
                    out.push('ᵻ');
                } else if p.stress == 1 || i + 1 < phones.len() {
                    out.push_str("iː");
                } else {
                    out.push('i');
                }
            }
            "OW" => out.push_str("oʊ"),
            "OY" => out.push_str("ɔɪ"),
            "UH" => out.push('ʊ'),
            "UW" => {
                if next_sym == Some("R") {
                    out.push('ʊ');
                } else {
                    out.push_str("uː");
                }
            }
            "T" => {
                let glottal = prev.is_some_and(|q| q.is_vowel() && q.symbol() != "ER")
                    && next_sym == Some("AH")
                    && next.is_some_and(|n| n.stress == 0)
                    && phones.get(i + 2).is_some_and(|n| n.symbol() == "N")
                    && phones
                        .get(i + 3)
                        .is_none_or(|n| matches!(n.symbol(), "S" | "Z"));
                if glottal {
                    out.push_str("ʔn̩");
                    skip = 2;
                    continue;
                }
                let into_schwa_n =
                    next_sym == Some("AH") && phones.get(i + 2).is_some_and(|n| n.symbol() == "N");
                let flanked = prev.is_some_and(|q| q.is_vowel() || q.symbol() == "R")
                    && next.is_some_and(|n| n.is_vowel() && n.stress == 0)
                    && !into_schwa_n;
                out.push(if flanked { 'ɾ' } else { 't' });
            }
            "CH" => out.push_str("tʃ"),
            "JH" => out.push_str("dʒ"),
            "SH" => out.push('ʃ'),
            "ZH" => out.push('ʒ'),
            "TH" => out.push('θ'),
            "DH" => out.push('ð'),
            "NG" => out.push('ŋ'),
            "HH" => out.push('h'),
            "R" => {
                if prev.is_some_and(|q| q.symbol() == "AY") && next.is_none_or(|n| !n.is_vowel()) {
                    out.push('ɚ');
                } else {
                    out.push('ɹ');
                }
            }
            "Y" => out.push('j'),
            "G" => out.push('ɡ'),
            other => out.push_str(&other.to_ascii_lowercase()),
        }
    }
    out
}

fn is_suffix_vowel(word: &str, phones: &[Phone], i: usize, suffix: &str) -> bool {
    i + 2 == phones.len() && word.ends_with(suffix)
}

#[expect(
    clippy::too_many_lines,
    reason = "curated lexical exception and modern vocabulary table"
)]
fn espeak_lexical_exceptions(word: &str) -> Option<&'static str> {
    Some(match word {
        "read" => "ɹˈiːd",
        "faced" => "fˈeɪsd",
        "perfect" => "pˈɜːfɛkt",
        "column" => "kˈɑːlʌm",
        "sixteen" => "sˈɪkstiːn",
        "thirty" => "θˈɜːɾi",
        "simplest" => "sˈɪmpəlɪst",
        "lives" => "lˈaɪvz",
        "woodland" => "wˈʊdlənd",
        "across" => "əkɹˌɑːs",
        "salt" => "sˈɔlt",
        "outside" => "aʊtsˈaɪd",
        "period" => "pˈiəɹɪʲəd",
        "record" => "ɹˈɛkɚd",
        "records" => "ɹˈɛkɚdz",
        "lead" => "lˈiːd",
        "shone" => "ʃˈɑːn",
        "fury" => "fjˈʊɹɹi",
        "cannot" => "kænˈɑːt",
        "wind" => "wˈɪnd",
        "women" => "wˈɪmɪn",
        "even" => "ˈiːvən",
        "houses" => "hˈaʊzᵻz",
        "hostess" => "hˈoʊstɛs",
        "ruins" => "ɹˈuːɪnz",
        "minutes" => "mˈɪnɪts",
        "secrets" => "sˈiːkɹᵻts",
        "workmen's" => "wˈɜːkmɛnz",
        "profit" => "pɹˈɑːfɪt",
        "sometimes" => "sˈʌmtaɪmz",
        "monday" => "mˈʌndeɪ",
        "mondays" => "mˈʌndeɪz",
        "tuesday" => "tˈuːzdeɪ",
        "tuesdays" => "tˈuːzdeɪz",
        "wednesday" => "wˈɛnzdeɪ",
        "wednesdays" => "wˈɛnzdeɪz",
        "thursday" => "θˈɜːzdeɪ",
        "thursdays" => "θˈɜːzdeɪz",
        "friday" => "fɹˈaɪdeɪ",
        "fridays" => "fɹˈaɪdeɪz",
        "saturday" => "sˈæɾɚdeɪ",
        "saturdays" => "sˈæɾɚdeɪz",
        "sunday" => "sˈʌndeɪ",
        "sundays" => "sˈʌndeɪz",
        "dog" => "dˈɑːɡ",
        "dogs" => "dˈɑːɡz",
        // Star Trek / LCARS vocabulary
        "lcars" => "ˈɛlkɑːɹz",
        "stardate" => "stˈɑːɹdeɪt",
        "holodeck" => "hˈɑːloʊdɛk",
        "tricorder" => "tɹˈaɪkɔːɹdɚ",
        "replicator" => "ɹˈɛplᵻkeɪɾɚ",
        "phaser" => "fˈeɪzɚ",
        "phasers" => "fˈeɪzɚz",
        "klingon" => "klˈɪŋɑːn",
        "romulan" => "ɹˈɑːmjʊlən",
        "vulcan" => "vˈʌlkən",
        "borg" => "bˈɔːɹɡ",
        "starfleet" => "stˈɑːɹfliːt",
        "starship" => "stˈɑːɹʃɪp",
        "dilithium" => "daɪlˈɪθiəm",
        "turbolift" => "tˈɜːboʊlɪft",
        "subspace" => "sˈʌbspeɪs",
        "transporter" => "tɹænspˈɔːɹɾɚ",
        "chronometer" => "kɹənˈɑːmᵻɾɚ",
        // Common abbreviations
        "mr" => "mˈɪstɚ",
        "mrs" => "mˈɪsᵻz",
        "ms" => "mˈɪz",
        "dr" => "dˈɑːktɚ",
        "prof" => "pɹəfˈɛsɚ",
        "jr" => "dʒˈuːnjɚ",
        "sr" => "sˈiːnjɚ",
        "lt" => "luːtˈɛnənt",
        "cmdr" => "kəmˈændɚ",
        "capt" => "kˈæptᵻn",
        "sgt" => "sˈɑːɹdʒənt",
        "vs" => "vˈɜːsəs",
        "etc" => "ɛtsˈɛɾɚɹə",
        "ok" | "okay" => "oʊkˈeɪ",
        // Modern software / AI / platform terms absent from 1990s CMUdict
        "github" => "ɡˈɪthʌb",
        "gitlab" => "ɡˈɪtlæb",
        "android" => "ˈændɹɔɪd",
        "kotlin" => "kˈɑːtlɪn",
        "gradle" => "ɡɹˈeɪdəl",
        "wasm" => "wˈæzəm",
        "webassembly" => "wˈɛbəsɛmbli",
        "json" => "dʒˈeɪsən",
        "yaml" => "jˈæməl",
        "toml" => "tˈɑːməl",
        "regex" => "ɹˈɛdʒɛks",
        "async" => "ˈeɪsɪŋk",
        "tokio" => "tˈoʊkioʊ",
        "serde" => "sˈɜːdi",
        "piper" => "pˈaɪpɚ",
        "onnx" => "ˈɑːnɪks",
        "pytorch" => "pˈaɪtɔːɹtʃ",
        "ollama" => "oʊlˈɑːmə",
        "claude" => "klˈɔːd",
        "gemini" => "dʒˈɛmᵻnaɪ",
        "openai" => "ˌoʊpən ˈeɪ ˈaɪ",
        "chatgpt" => "tʃˈæt dʒˈiː pˈiː tˈiː",
        "qwen" => "kwˈɛn",
        "llama" => "lˈɑːmə",
        "cuda" => "kˈuːdə",
        "rocm" => "ɹˈɑːkəm",
        "sycl" => "sˈɪkəl",
        "nvidia" => "ɛnvˈɪdiə",
        "ryzen" => "ɹˈaɪzən",
        "radeon" => "ɹˈeɪdiɑːn",
        "wifi" => "wˈaɪfaɪ",
        "bluetooth" => "blˈuːtuːθ",
        "macos" => "mˈæk ˈoʊ ˈɛs",
        "ios" => "ˈaɪ ˈoʊ ˈɛs",
        "iphone" => "ˈaɪfoʊn",
        "ipad" => "ˈaɪpæd",
        "youtube" => "jˈuːtuːb",
        "tiktok" => "tˈɪktɑːk",
        "reddit" => "ɹˈɛdɪt",
        "discord" => "dˈɪskɔːɹd",
        "spotify" => "spˈɑːɾᵻfaɪ",
        "netflix" => "nˈɛtflɪks",
        "whatsapp" => "wˈʌtsæp",
        "linux" => "lˈɪnʌks",
        "ubuntu" => "uːbˈʊntuː",
        "fedora" => "fᵻdˈɔːɹə",
        "debian" => "dˈɛbiən",
        "nginx" => "ˈɛndʒɪnɛks",
        "docker" => "dˈɑːkɚ",
        "kubernetes" => "kˌuːbɚnˈɛɾiz",
        "sqlite" => "ˌɛs kjˈuː ˈɛl lˈaɪt",
        "postgres" => "pˈoʊstɡɹɛs",
        "postgresql" => "pˈoʊstɡɹɛs kjˈuː ˈɛl",
        "redis" => "ɹˈɛdɪs",
        "graphql" => "ɡɹˈæf kjˈuː ˈɛl",
        "oauth" => "ˈoʊ ˈɔːθ",
        "ffmpeg" => "ˈɛf ˈɛf ˈɛm pˈɛɡ",
        "markdown" => "mˈɑːɹkdaʊn",
        "obtainium" => "ɑːbtˈeɪniəm",
        "emoji" => "ᵻmˈoʊdʒi",
        "podcast" => "pˈɑːdkæst",
        "bitcoin" => "bˈɪtkɔɪn",
        "crypto" => "kɹˈɪptoʊ",
        "cyber" => "sˈaɪbɚ",
        "webhook" => "wˈɛbhʊk",
        "repo" => "ɹˈiːpoʊ",
        "repos" => "ɹˈiːpoʊz",
        "config" => "kənfˈɪɡ",
        "configs" => "kənfˈɪɡz",
        "sudo" => "sˈuːduː",
        "localhost" => "lˈoʊkəlhoʊst",
        "keystore" => "kˈiːstɔːɹ",
        "codec" => "kˈoʊdɛk",
        "codecs" => "kˈoʊdɛks",
        "wav" => "wˈeɪv",
        "flac" => "flˈæk",
        "ogg" => "ˈɑːɡ",
        "webp" => "wˈɛb pˈiː",
        "jpeg" => "dʒˈeɪpɛɡ",
        "mpeg" => "ˈɛmpɛɡ",
        "gif" => "ɡˈɪf",
        "ascii" => "ˈæski",
        "utf" => "jˈuː tˈiː ˈɛf",
        "uuid" => "jˈuː jˈuː ˈaɪ dˈiː",
        "guid" => "ɡˈuːɪd",
        "exif" => "ˈɛksɪf",
        "simd" => "sˈɪmd",
        "vits" => "vˈɪts",
        "bios" => "bˈaɪoʊs",
        "uefi" => "jˈuː ˈiː ˈɛf ˈaɪ",
        "sata" => "sˈeɪɾə",
        "nvme" => "ˈɛn vˈiː ˈɛm ˈiː",
        _ => return None,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "closed-class English function word table"
)]
fn function_words() -> HashMap<&'static str, [&'static str; 2]> {
    let mut m = HashMap::new();
    let mut put = |w: &'static str, a: &'static str, b: &'static str| {
        m.insert(w, [a, if b.is_empty() { a } else { b }]);
    };
    put("the", "ðə", "ðɪʲ");
    put("a", "ɐ", "");
    put("an", "ɐn", "");
    put("to", "tə", "tʊ");
    put("of", "ʌv", "");
    put("in", "ɪn", "");
    put("on", "ˌɔn", "");
    put("at", "æt", "");
    put("for", "fɔːɹ", "");
    put("from", "fɹʌm", "");
    put("with", "wɪð", "");
    put("by", "baɪ", "");
    put("and", "ænd", "");
    put("or", "ɔːɹ", "");
    put("as", "æz", "");
    put("but", "bˌʌt", "");
    put("without", "wɪðˌaʊt", "");
    put("is", "ɪz", "");
    put("are", "ɑːɹ", "");
    put("was", "wʌz", "");
    put("were", "wɜː", "");
    put("be", "biː", "");
    put("been", "bˌɪn", "");
    put("am", "æm", "");
    put("do", "dˈuː", "");
    put("does", "dʌz", "");
    put("did", "dˈɪd", "");
    put("has", "hæz", "");
    put("have", "hæv", "");
    put("had", "hæd", "");
    put("will", "wɪl", "");
    put("would", "wʊd", "");
    put("can", "kæn", "");
    put("could", "kʊd", "");
    put("should", "ʃˌʊd", "");
    put("must", "mˈʌst", "");
    put("it", "ɪt", "");
    put("its", "ɪts", "");
    put("it's", "ɪts", "");
    put("he", "hiː", "");
    put("she", "ʃiː", "");
    put("we", "wiː", "");
    put("me", "miː", "");
    put("i", "ˈaɪ", "");
    put("you", "juː", "");
    put("they", "ðeɪ", "");
    put("them", "ðɛm", "");
    put("his", "hɪz", "");
    put("her", "hɜː", "");
    put("our", "ˌaʊɚ", "ˌaʊɚɹ");
    put("your", "jʊɹ", "");
    put("their", "ðɛɹ", "");
    put("my", "maɪ", "");
    put("this", "ðɪs", "");
    put("that", "ðæt", "");
    put("these", "ðiːz", "");
    put("those", "ðoʊz", "");
    put("there", "ðɛɹ", "");
    put("than", "ðɐn", "");
    put("if", "ɪf", "");
    put("so", "sˈoʊ", "");
    put("no", "nˈoʊ", "");
    put("not", "nˈɑːt", "");
    put("while", "wˌaɪl", "");
    put("when", "wɛn", "");
    put("where", "wˌɛɹ", "");
    put("what", "wˌʌt", "");
    put("which", "wˌɪtʃ", "");
    put("who", "hˌuː", "");
    put("made", "mˌeɪd", "");
    put("make", "mˌeɪk", "");
    put("went", "wɛnt", "");
    put("go", "ɡˌoʊ", "");
    put("goes", "ɡoʊz", "");
    put("down", "dˌaʊn", "");
    put("how", "hˌaʊ", "");
    put("all", "ˈɔːl", "");
    put("each", "ˈiːtʃ", "");
    put("into", "ˌɪntʊ", "ˌɪntʊ");
    put("over", "ˌoʊvɚ", "ˌoʊvɚɹ");
    put("under", "ˌʌndɚ", "ˌʌndɚɹ");
    put("out", "ˈaʊt", "");
    put("off", "ˈɔf", "");
    put("up", "ˌʌp", "");
    put("through", "θɹuː", "");
    put("before", "bᵻfˌɔːɹ", "");
    put("after", "ˈæftɚ", "ˈæftɚɹ");
    put("more", "mˈɔːɹ", "");
    put("most", "mˈoʊst", "");
    put("other", "ˈʌðɚ", "ˈʌðɚɹ");
    put("some", "sˌʌm", "");
    put("any", "ˌɛni", "");
    put("very", "vˈɛɹi", "");
    put("just", "dʒˈʌst", "");
    put("too", "tˈuː", "");
    put("here", "hˈɪɹ", "");
    put("then", "ðˈɛn", "");
    put("once", "wˈʌns", "");
    put("put", "pˌʊt", "");
    put("us", "ˌʌs", "");
    put("get", "ɡɛt", "");
    put("got", "ɡɑːt", "");
    put("him", "hˌɪm", "");
    put("makes", "mˌeɪks", "");
    m
}

fn collocations() -> HashMap<(&'static str, &'static str), [&'static str; 2]> {
    let mut m = HashMap::new();
    let mut put = |a: &'static str, b: &'static str, x: &'static str, y: &'static str| {
        m.insert((a, b), [x, if y.is_empty() { x } else { y }]);
    };
    put("in", "the", "ɪnðə", "ɪnðɪʲ");
    put("on", "the", "ɔnðə", "ɔnðɪʲ");
    put("of", "the", "ʌvðə", "ʌvðɪʲ");
    put("from", "the", "fɹʌmðə", "fɹʌmðɪʲ");
    put("for", "the", "fɚðə", "fɚðɪʲ");
    put("with", "the", "wɪððə", "wɪððɪʲ");
    put("of", "a", "əvə", "");
    put("was", "a", "wʌzɐ", "");
    put("at", "a", "æɾə", "");
    put("does", "not", "dʌznˌɑːt", "");
    put("there", "was", "ðɛɹwˌʌz", "");
    put("out", "of", "ˌaʊɾəv", "");
    put("for", "a", "fɚɹə", "");
    put("at", "once", "ɐtwˈʌns", "");
    put("that", "one", "ðˈætwˌʌn", "");
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_numbers_and_percent() {
        assert_eq!(
            normalize("reduced by 37%"),
            "reduced by thirty seven percent"
        );
        assert_eq!(normalize("deck 11"), "deck eleven");
        assert_eq!(normalize("arm64 MP3 4K"), "arm sixty four MP three four K");
        assert_eq!(
            normalize("21st century in 2026"),
            "twenty first century in twenty twenty six"
        );
    }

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
    fn distinguishes_us_initialism_from_pronoun() {
        let lex = Lexicon::from_packed_bytes(include_bytes!("../assets/cmudict.bin"))
            .expect("embedded cmudict");
        let g2p = Phonemizer::new(lex);

        let us_country = g2p.phonemize("The US and U.S. Navy");
        assert!(
            us_country.contains("jˈuː ˈɛs"),
            "expected spelled U S in {us_country}"
        );
        let us_pronoun = g2p.phonemize("Come with us now.");
        assert!(
            us_pronoun.contains("ˌʌs"),
            "expected pronoun us in {us_pronoun}"
        );
        let heading = g2p.phonemize("SPEAK TO US NOW");
        assert!(
            heading.contains("ˌʌs"),
            "expected all-caps heading to keep pronoun us in {heading}"
        );
    }

    #[test]
    fn handles_acronyms_camel_case_and_morphology() {
        let lex = Lexicon::from_packed_bytes(include_bytes!("../assets/cmudict.bin"))
            .expect("embedded cmudict");
        let g2p = Phonemizer::new(lex);

        let pdf = g2p.phonemize("Open PDFs via API and HTML");
        assert!(pdf.contains("pˈiː dˈiː ˈɛfs"), "PDFs: {pdf}");
        assert!(pdf.contains("ˈeɪ pˈiː ˈaɪ"), "API: {pdf}");
        assert!(pdf.contains("ˈeɪtʃ tˈiː ˈɛm ˈɛl"), "HTML: {pdf}");

        let camel = g2p.phonemize("DiffusionPipeline from_pretrained");
        assert!(camel.contains("pˈaɪplaɪn"), "camelCase: {camel}");
        assert!(camel.contains("pɹˌiːtɹˈeɪnd"), "prefix+stem: {camel}");

        let poss = g2p.phonemize("The computer's colorizable icon");
        assert!(poss.contains("kəmpjˈuːɾɚz"), "possessive: {poss}");
        assert!(poss.contains("kˈʌlɹaɪzəbəl"), "morphology: {poss}");
    }
}

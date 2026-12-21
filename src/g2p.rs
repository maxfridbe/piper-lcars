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

/// Splits long-form text into synthesizable sentences while preserving abbreviations.
#[must_use]
pub(crate) fn sentences(text: &str) -> Vec<String> {
    const ABBREV: &[&str] = &[
        "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc", "g", "e", "no", "lt",
        "cmdr", "capt",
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
                ABBREV.contains(&word.as_str())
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

/// Expands digit runs and `%` signs into speakable English words.
#[must_use]
pub(crate) fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '%' {
            if !out.ends_with(' ') && !out.is_empty() {
                out.push(' ');
            }
            out.push_str("percent");
        } else if c.is_ascii_digit() {
            let mut run = String::new();
            run.push(c);
            while let Some(&d) = chars.peek() {
                if !d.is_ascii_digit() {
                    break;
                }
                run.push(d);
                chars.next();
            }
            if run.len() <= 4 {
                let n: u64 = run.parse().unwrap_or(0);
                out.push_str(&number_to_words(n));
            } else {
                for d in run.chars() {
                    let v = u64::from(d.to_digit(10).unwrap_or(0));
                    out.push_str(&number_to_words(v));
                    out.push(' ');
                }
                out.pop();
            }
        } else {
            out.push(c);
        }
    }
    out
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

        let mut pieces = Vec::with_capacity(tokens.len());
        let mut i = 0usize;
        while i < tokens.len() {
            match &tokens[i] {
                Token::Punct(c) => {
                    pieces.push(Piece::Punct(*c));
                    i += 1;
                }
                Token::Word(w) => {
                    let next_word = |from: usize| -> Option<&str> {
                        tokens[from..].iter().find_map(|t| match t {
                            Token::Word(word) => Some(word.as_str()),
                            Token::Punct(_) => None,
                        })
                    };

                    if let Some(Token::Word(w2)) = tokens.get(i + 1)
                        && let Some(forms) = self.collocations.get(&(w.as_str(), w2.as_str()))
                    {
                        let vowel_next =
                            next_word(i + 2).is_some_and(|nw| self.starts_with_vowel_sound(nw));
                        pieces.push(Piece::Word(forms[usize::from(vowel_next)].to_string()));
                        i += 2;
                        continue;
                    }

                    let is_last_word = next_word(i + 1).is_none();
                    let vowel_next =
                        next_word(i + 1).is_some_and(|nw| self.starts_with_vowel_sound(nw));
                    let mut ipa = self.word_ipa(w, vowel_next);

                    if vowel_next && ipa.ends_with('ɚ') {
                        ipa.push('ɹ');
                    }
                    if vowel_next
                        && (ipa.ends_with('i') || ipa.ends_with("iː"))
                        && next_word(i + 1) != Some("and")
                    {
                        ipa.push('ʲ');
                    }

                    if is_last_word && FINAL_PROMOTED.contains(&w.as_str()) {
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

                    if vowel_next && w == "it" && ipa.ends_with('t') {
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

    fn word_ipa(&self, word: &str, vowel_next: bool) -> String {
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
        letter_to_sound(word)
    }

    fn starts_with_vowel_sound(&self, word: &str) -> bool {
        if let Some(forms) = self.function_words.get(word)
            && !forms[0].is_empty()
        {
            return starts_with_ipa_vowel(forms[0]);
        }
        if let Some(phones) = self.lexicon.lookup(word) {
            return phones.first().is_some_and(|p| p.is_vowel());
        }
        matches!(word.chars().next(), Some('a' | 'e' | 'i' | 'o' | 'u'))
    }
}

enum Token {
    Word(String),
    Punct(char),
}

fn tokenize(text: &str) -> Vec<Token> {
    let mut out = Vec::new();
    let mut word = String::new();
    for c in text.chars() {
        if c.is_ascii_alphabetic() || c == '\'' {
            word.extend(c.to_lowercase());
        } else {
            if !word.is_empty() {
                let w = std::mem::take(&mut word);
                let trimmed = w.trim_matches('\'');
                if !trimmed.is_empty() {
                    out.push(Token::Word(trimmed.to_string()));
                }
            }
            if matches!(c, '.' | ',' | '?' | '!' | ';' | ':') {
                out.push(Token::Punct(c));
            }
        }
    }
    if !word.is_empty() {
        let trimmed = word.trim_matches('\'');
        if !trimmed.is_empty() {
            out.push(Token::Word(trimmed.to_string()));
        }
    }
    out
}

fn starts_with_ipa_vowel(ipa: &str) -> bool {
    ipa.chars()
        .find(|c| !matches!(c, 'ˈ' | 'ˌ'))
        .is_some_and(|c| "aeiouæɐɑɒɔəɚɛɜɪʊʌᵻ".contains(c))
}

fn letter_to_sound(word: &str) -> String {
    let mut out = String::from("ˈ");
    let chars: Vec<char> = word.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let pair: String = chars[i..(i + 2).min(chars.len())].iter().collect();
        let (ipa, used) = match pair.as_str() {
            "ch" => ("tʃ", 2),
            "sh" => ("ʃ", 2),
            "th" => ("θ", 2),
            "ph" => ("f", 2),
            "ng" => ("ŋ", 2),
            "qu" => ("kw", 2),
            "ee" => ("iː", 2),
            "oo" => ("uː", 2),
            "ou" => ("aʊ", 2),
            "ai" | "ay" => ("eɪ", 2),
            "oi" | "oy" => ("ɔɪ", 2),
            _ => match chars[i] {
                'a' => ("æ", 1),
                'e' => ("ɛ", 1),
                'i' => ("ɪ", 1),
                'o' => ("ɑː", 1),
                'u' => ("ʌ", 1),
                'y' => ("i", 1),
                'c' | 'q' => ("k", 1),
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
            },
        };
        out.push_str(ipa);
        i += used;
    }
    out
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
        "lcars" => "ˈɛlkɑːɹz",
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
    }

    #[test]
    fn splits_sentences_preserving_abbreviations() {
        assert_eq!(
            sentences("Warning. Dr. Crusher to deck 11! Working."),
            vec!["Warning.", "Dr. Crusher to deck 11!", "Working."]
        );
    }
}

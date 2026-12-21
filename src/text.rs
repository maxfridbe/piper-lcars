// Rust guideline compliant 2026-02-21

//! Text preprocessing utilities for speech-friendly LCARS synthesis.
//!
//! Provides two opt-in transforms:
//! - [`collapse_complex_text`]: replaces noisy machine tokens (GUIDs, hex
//!   hashes, URLs, file paths, IPv6 addresses, base64/JWT tokens, fenced code
//!   blocks) with brief spoken placeholders.
//! - [`expand_text`]: expands ISO/slash dates, 12/24-hour times, currency,
//!   ordinals, decimals, negatives, percentages, versions, and large integers
//!   into natural spoken English.

use std::fmt::Write as _;

/// Month names indexed 1..=12.
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// Minimum length for an opaque alphanumeric/symbol token to be collapsed as an encoded token.
const OPAQUE_TOKEN_MIN_LEN: usize = 24;

/// Minimum hex digit count for an unprefixed hex string to be collapsed as a hash/checksum.
const HEX_HASH_MIN_LEN: usize = 12;

/// Replaces noisy machine tokens (GUIDs, hashes, URLs, paths, code blocks) with
/// short spoken placeholders.
///
/// Intended to run before [`expand_text`] so identifiers and URLs are not
/// partially expanded as numbers.
///
/// # Examples
///
/// ```
/// use piper_lcars::collapse_complex_text;
///
/// let s = collapse_complex_text("Session 686c7a8a-942b-48ee-b95f-2af69633fea0 ready.");
/// assert_eq!(s, "Session identifier ready.");
/// ```
#[must_use]
pub fn collapse_complex_text(input: &str) -> String {
    let without_code = collapse_fenced_code_blocks(input);
    let without_md_links = simplify_markdown_links(&without_code);

    let mut out = String::with_capacity(without_md_links.len());
    for (line_idx, line) in without_md_links.lines().enumerate() {
        if line_idx > 0 {
            out.push('\n');
        }
        let mut first = true;
        for raw_tok in line.split_whitespace() {
            if !first {
                out.push(' ');
            }
            first = false;
            out.push_str(&collapse_token(raw_tok));
        }
    }
    out
}

/// Expands dates, times, currency, ordinals, decimals, and large numbers into
/// speakable English words.
///
/// # Examples
///
/// ```
/// use piper_lcars::expand_text;
///
/// assert_eq!(
///     expand_text("Log 2026-12-21 at 14:30: shield 99.5%."),
///     "Log December twenty first, twenty twenty six at fourteen thirty: shield ninety nine point five percent."
/// );
/// ```
#[must_use]
pub fn expand_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + input.len() / 4);
    for (line_idx, line) in input.lines().enumerate() {
        if line_idx > 0 {
            out.push('\n');
        }
        let mut first = true;
        for raw_tok in line.split_whitespace() {
            if !first {
                out.push(' ');
            }
            first = false;
            out.push_str(&expand_token(raw_tok));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Complex text collapsing
// ---------------------------------------------------------------------------

fn collapse_fenced_code_blocks(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("```") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 3..];
        if let Some(end) = after_open.find("```") {
            out.push_str(" code block ");
            rest = &after_open[end + 3..];
        } else {
            out.push_str(" code block ");
            return out;
        }
    }
    out.push_str(rest);
    out
}

/// Converts markdown links `[label](url)` into `label` and strips inline backticks.
fn simplify_markdown_links(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'['
            && let Some(rel_close) = input[i + 1..].find("](")
        {
            let label_end = i + 1 + rel_close;
            let url_start = label_end + 2;
            if let Some(rel_paren) = input[url_start..].find(')') {
                let label = &input[i + 1..label_end];
                if !label.contains('\n') && !label.is_empty() {
                    out.push_str(label);
                    i = url_start + rel_paren + 1;
                    continue;
                }
            }
        }
        if bytes[i] == b'`' {
            i += 1;
            continue;
        }
        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn split_edge_punct(tok: &str) -> (&str, &str, &str) {
    let lead_end = tok
        .char_indices()
        .find(|(_, c)| !matches!(c, '(' | '[' | '{' | '"' | '\'' | '<'))
        .map_or(tok.len(), |(idx, _)| idx);
    let trimmed_lead = &tok[lead_end..];
    let trail_start = trimmed_lead
        .char_indices()
        .rev()
        .find(|(_, c)| {
            !matches!(
                c,
                '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '"' | '\'' | '>'
            )
        })
        .map_or(0, |(idx, c)| idx + c.len_utf8());
    (
        &tok[..lead_end],
        &trimmed_lead[..trail_start],
        &trimmed_lead[trail_start..],
    )
}

fn collapse_token(raw: &str) -> String {
    let (lead, core, trail) = split_edge_punct(raw);
    if core.is_empty() {
        return raw.to_string();
    }

    let replacement = if is_uuid(core) {
        Some("identifier".to_string())
    } else if let Some(host) = extract_url_host(core) {
        Some(format!("link to {}", host.replace('.', " dot ")))
    } else if is_email(core) {
        Some("email address".to_string())
    } else if is_hex_address(core) {
        Some("hex address".to_string())
    } else if is_hex_hash(core) {
        Some("checksum".to_string())
    } else if is_ipv4(core) || is_ipv6(core) {
        Some("I P address".to_string())
    } else if let Some(base) = collapse_file_path(core) {
        Some(base)
    } else if is_opaque_token(core) {
        Some("encoded token".to_string())
    } else {
        None
    };

    match replacement {
        Some(rep) => {
            // Preserve sentence-ending punctuation; drop noisy brackets around collapsed tokens.
            let kept_trail: String = trail
                .chars()
                .filter(|c| matches!(c, '.' | ',' | ';' | ':' | '!' | '?'))
                .collect();
            let _ = lead;
            format!("{rep}{kept_trail}")
        }
        None => raw.to_string(),
    }
}

fn is_uuid(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 36 {
        return false;
    }
    b[8] == b'-'
        && b[13] == b'-'
        && b[18] == b'-'
        && b[23] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, &c)| matches!(i, 8 | 13 | 18 | 23) || c.is_ascii_hexdigit())
}

fn extract_url_host(s: &str) -> Option<&str> {
    let rest = s
        .strip_prefix("https://")
        .or_else(|| s.strip_prefix("http://"))
        .or_else(|| s.strip_prefix("ftp://"))?;
    let host_port = rest.split(['/', '?', '#']).next()?;
    let host = host_port.split(':').next()?;
    let host = host.strip_prefix("www.").unwrap_or(host);
    if host.is_empty() || !host.contains('.') {
        return None;
    }
    Some(host)
}

fn is_email(s: &str) -> bool {
    let Some((user, domain)) = s.split_once('@') else {
        return false;
    };
    !user.is_empty()
        && !domain.is_empty()
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && !s.contains('/')
}

fn is_hex_address(s: &str) -> bool {
    let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) else {
        return false;
    };
    hex.len() >= 4 && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_hex_hash(s: &str) -> bool {
    let core = s
        .strip_prefix("sha256:")
        .or_else(|| s.strip_prefix("sha1:"))
        .or_else(|| s.strip_prefix("md5:"))
        .unwrap_or(s);
    if core.len() < HEX_HASH_MIN_LEN || !core.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    let has_digit = core.bytes().any(|b| b.is_ascii_digit());
    let has_alpha = core.bytes().any(|b| b.is_ascii_alphabetic());
    has_digit && has_alpha
}

fn is_ipv4(s: &str) -> bool {
    let mut parts = s.split('.');
    let mut count = 0usize;
    for part in &mut parts {
        if part.is_empty() || part.len() > 3 || part.parse::<u8>().is_err() {
            return false;
        }
        count += 1;
    }
    count == 4
}

fn is_ipv6(s: &str) -> bool {
    s.matches(':').count() >= 2
        && s.len() >= 4
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
        && (s.contains("::") || s.matches(':').count() >= 4)
}

fn collapse_file_path(s: &str) -> Option<String> {
    let is_unix =
        s.starts_with('/') || s.starts_with("~/") || s.starts_with("./") || s.starts_with("../");
    let is_win = s.len() >= 3
        && s.as_bytes()[0].is_ascii_alphabetic()
        && s.as_bytes()[1] == b':'
        && s.as_bytes()[2] == b'\\';
    let has_deep_slashes = s.matches('/').count() >= 2;
    if !(is_unix || is_win || has_deep_slashes) {
        return None;
    }
    // Avoid mistaking short slash dates like `12/21/2026` for file paths.
    if s.split('/')
        .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    let sep = if is_win { '\\' } else { '/' };
    let basename = s.rsplit(sep).find(|seg| !seg.is_empty());
    match basename {
        Some(name) if name.len() <= 24 && !is_opaque_token(name) => Some(format!(
            "file {}",
            name.replace('_', " ").replace('.', " dot ")
        )),
        _ => Some("file path".to_string()),
    }
}

fn is_opaque_token(s: &str) -> bool {
    if s.len() < OPAQUE_TOKEN_MIN_LEN {
        return false;
    }
    let has_digit = s.bytes().any(|b| b.is_ascii_digit());
    let has_upper = s.bytes().any(|b| b.is_ascii_uppercase());
    let has_lower = s.bytes().any(|b| b.is_ascii_lowercase());
    let has_symbol = s
        .bytes()
        .any(|b| matches!(b, b'_' | b'-' | b'+' | b'/' | b'=' | b'.'));
    // Natural hyphenated words have no digits and no mixed-case entropy.
    (has_digit && (has_upper || has_lower)) || (has_upper && has_lower && has_symbol)
}

// ---------------------------------------------------------------------------
// Text expansion (dates, times, currency, ordinals, numbers, units)
// ---------------------------------------------------------------------------

fn expand_token(raw: &str) -> String {
    let (lead, core, trail) = split_edge_punct(raw);
    if core.is_empty() {
        return raw.to_string();
    }

    let expanded = expand_core(core);
    format!("{lead}{expanded}{trail}")
}

fn expand_core(core: &str) -> String {
    if core == "&" {
        return "and".to_string();
    }
    if let Some(res) = try_expand_iso_date(core) {
        return res;
    }
    if let Some(res) = try_expand_slash_date(core) {
        return res;
    }
    if let Some(res) = try_expand_time(core) {
        return res;
    }
    if let Some(res) = try_expand_currency(core) {
        return res;
    }
    if let Some(res) = try_expand_temperature(core) {
        return res;
    }
    if let Some(res) = try_expand_version(core) {
        return res;
    }
    if let Some(res) = try_expand_percent(core) {
        return res;
    }
    if let Some(res) = try_expand_ordinal(core) {
        return res;
    }
    if let Some(res) = try_expand_number(core) {
        return res;
    }
    core.to_string()
}

fn try_expand_iso_date(s: &str) -> Option<String> {
    let mut parts = s.split('-');
    let y_str = parts.next()?;
    let m_str = parts.next()?;
    let d_str = parts.next()?;
    if parts.next().is_some() || y_str.len() != 4 || m_str.len() != 2 || d_str.len() != 2 {
        return None;
    }
    let year: u64 = y_str.parse().ok()?;
    let month: usize = m_str.parse().ok()?;
    let day: u64 = d_str.parse().ok()?;
    format_date(month, day, Some(year))
}

fn try_expand_slash_date(s: &str) -> Option<String> {
    let parts: Vec<&str> = s.split('/').collect();
    if parts.len() != 2 && parts.len() != 3 {
        return None;
    }
    let month: usize = parts[0].parse().ok()?;
    let day: u64 = parts[1].parse().ok()?;
    let year = if parts.len() == 3 {
        if parts[2].len() != 4 {
            return None;
        }
        Some(parts[2].parse::<u64>().ok()?)
    } else {
        None
    };
    format_date(month, day, year)
}

fn format_date(month: usize, day: u64, year: Option<u64>) -> Option<String> {
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let month_name = MONTHS[month - 1];
    let day_ord = ordinal_to_words(day);
    match year {
        Some(y) => Some(format!("{month_name} {day_ord}, {}", year_to_words(y))),
        None => Some(format!("{month_name} {day_ord}")),
    }
}

fn year_to_words(year: u64) -> String {
    if (1000..=2999).contains(&year) {
        let hi = year / 100;
        let lo = year % 100;
        if lo == 0 {
            if hi.is_multiple_of(10) {
                return cardinal_to_words(year);
            }
            return format!("{} hundred", cardinal_to_words(hi));
        }
        if hi == 20 && lo < 10 {
            return format!("two thousand {}", cardinal_to_words(lo));
        }
        if lo < 10 {
            return format!("{} oh {}", cardinal_to_words(hi), cardinal_to_words(lo));
        }
        return format!("{} {}", cardinal_to_words(hi), cardinal_to_words(lo));
    }
    cardinal_to_words(year)
}

fn try_expand_time(s: &str) -> Option<String> {
    let lower = s.to_ascii_lowercase();
    let (core, suffix) = if let Some(c) = lower.strip_suffix("am") {
        (c, Some("A M"))
    } else if let Some(c) = lower.strip_suffix("pm") {
        (c, Some("P M"))
    } else {
        (s, None)
    };

    let parts: Vec<&str> = core.split(':').collect();
    if parts.len() != 2 && parts.len() != 3 {
        return None;
    }
    if parts[1].len() != 2 || (parts.len() == 3 && parts[2].len() != 2) {
        return None;
    }
    let hour: u64 = parts[0].parse().ok()?;
    let min: u64 = parts[1].parse().ok()?;
    let sec: Option<u64> = if parts.len() == 3 {
        Some(parts[2].parse().ok()?)
    } else {
        None
    };
    if hour > 23 || min > 59 || sec.is_some_and(|v| v > 59) {
        return None;
    }

    let leading_zero_hour = parts[0].len() == 2 && parts[0].starts_with('0');
    let hour_str = if leading_zero_hour && suffix.is_none() {
        format!("oh {}", cardinal_to_words(hour))
    } else {
        cardinal_to_words(hour)
    };

    let mut out = if min == 0 {
        if suffix.is_some() {
            hour_str
        } else if hour == 0 {
            "zero hundred hours".to_string()
        } else {
            format!("{hour_str} hundred")
        }
    } else if min < 10 {
        format!("{hour_str} oh {}", cardinal_to_words(min))
    } else {
        format!("{hour_str} {}", cardinal_to_words(min))
    };

    if let Some(sc) = sec
        && sc > 0
    {
        let unit = if sc == 1 { "second" } else { "seconds" };
        let _ = write!(out, " and {} {unit}", cardinal_to_words(sc));
    }
    if let Some(suf) = suffix {
        out.push(' ');
        out.push_str(suf);
    }
    Some(out)
}

fn try_expand_currency(s: &str) -> Option<String> {
    let rest = s.strip_prefix('$')?;
    let clean = rest.replace(',', "");
    if let Some((dollars_s, cents_s)) = clean.split_once('.') {
        if cents_s.len() != 2 {
            return None;
        }
        let dollars: u64 = dollars_s.parse().ok()?;
        let cents: u64 = cents_s.parse().ok()?;
        let d_unit = if dollars == 1 { "dollar" } else { "dollars" };
        if cents == 0 {
            return Some(format!("{} {d_unit}", cardinal_to_words(dollars)));
        }
        let c_unit = if cents == 1 { "cent" } else { "cents" };
        return Some(format!(
            "{} {d_unit} and {} {c_unit}",
            cardinal_to_words(dollars),
            cardinal_to_words(cents)
        ));
    }
    let dollars: u64 = clean.parse().ok()?;
    let d_unit = if dollars == 1 { "dollar" } else { "dollars" };
    Some(format!("{} {d_unit}", cardinal_to_words(dollars)))
}

fn try_expand_temperature(s: &str) -> Option<String> {
    if let Some(num) = s.strip_suffix("°C").or_else(|| s.strip_suffix("°c")) {
        return Some(format!("{} degrees Celsius", try_expand_number(num)?));
    }
    if let Some(num) = s.strip_suffix("°F").or_else(|| s.strip_suffix("°f")) {
        return Some(format!("{} degrees Fahrenheit", try_expand_number(num)?));
    }
    if let Some(num) = s.strip_suffix('°') {
        return Some(format!("{} degrees", try_expand_number(num)?));
    }
    None
}

fn try_expand_version(s: &str) -> Option<String> {
    let rest = s.strip_prefix('v').or_else(|| s.strip_prefix('V'))?;
    let parts: Vec<&str> = rest.split('.').collect();
    if parts.len() < 2
        || !parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    let spoken: Vec<String> = parts
        .iter()
        .filter_map(|p| p.parse::<u64>().ok().map(cardinal_to_words))
        .collect();
    if spoken.len() != parts.len() {
        return None;
    }
    Some(format!("version {}", spoken.join(" point ")))
}

fn try_expand_percent(s: &str) -> Option<String> {
    let num = s.strip_suffix('%')?;
    Some(format!("{} percent", try_expand_number(num)?))
}

fn try_expand_ordinal(s: &str) -> Option<String> {
    let lower = s.to_ascii_lowercase();
    let digits = lower
        .strip_suffix("st")
        .or_else(|| lower.strip_suffix("nd"))
        .or_else(|| lower.strip_suffix("rd"))
        .or_else(|| lower.strip_suffix("th"))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: u64 = digits.parse().ok()?;
    Some(ordinal_to_words(n))
}

fn try_expand_number(s: &str) -> Option<String> {
    let (negative, rest) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    if rest.is_empty() {
        return None;
    }

    let clean = rest.replace(',', "");
    if let Some((int_s, frac_s)) = clean.split_once('.') {
        if int_s.is_empty()
            || frac_s.is_empty()
            || !int_s.bytes().all(|b| b.is_ascii_digit())
            || !frac_s.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let int_val: u64 = int_s.parse().ok()?;
        let frac_words: Vec<String> = frac_s
            .bytes()
            .map(|b| cardinal_to_words(u64::from(b - b'0')))
            .collect();
        let body = format!(
            "{} point {}",
            cardinal_to_words(int_val),
            frac_words.join(" ")
        );
        return Some(if negative {
            format!("minus {body}")
        } else {
            body
        });
    }

    if !clean.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // Preserve leading zeros on code-like numbers (e.g. `007`).
    if clean.len() > 1 && clean.starts_with('0') && !rest.contains(',') {
        let digits: Vec<String> = clean
            .bytes()
            .map(|b| cardinal_to_words(u64::from(b - b'0')))
            .collect();
        return Some(digits.join(" "));
    }
    let val: u64 = clean.parse().ok()?;
    if val > 999_999_999_999 {
        return None;
    }
    let body = cardinal_to_words(val);
    Some(if negative {
        format!("minus {body}")
    } else {
        body
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "every array index is bounded by its enclosing match range"
)]
fn cardinal_to_words(n: u64) -> String {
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
    const SCALES: [(u64, &str); 3] = [
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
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
                format!("{h} {}", cardinal_to_words(n % 100))
            }
        }
        _ => {
            for (unit, label) in SCALES {
                if n >= unit {
                    let hi = cardinal_to_words(n / unit);
                    let rem = n % unit;
                    return if rem == 0 {
                        format!("{hi} {label}")
                    } else {
                        format!("{hi} {label} {}", cardinal_to_words(rem))
                    };
                }
            }
            n.to_string()
        }
    }
}

fn ordinal_to_words(n: u64) -> String {
    let words = cardinal_to_words(n);
    let (prefix, last) = match words.rsplit_once(' ') {
        Some((p, l)) => (Some(p), l),
        None => (None, words.as_str()),
    };
    let ord_last = match last {
        "one" => "first".to_string(),
        "two" => "second".to_string(),
        "three" => "third".to_string(),
        "five" => "fifth".to_string(),
        "eight" => "eighth".to_string(),
        "nine" => "ninth".to_string(),
        "twelve" => "twelfth".to_string(),
        other => other
            .strip_suffix('y')
            .map_or_else(|| format!("{other}th"), |stem| format!("{stem}ieth")),
    };
    match prefix {
        Some(p) => format!("{p} {ord_last}"),
        None => ord_last,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapses_guids_hashes_urls_paths_and_code() {
        assert_eq!(
            collapse_complex_text("ID 686c7a8a-942b-48ee-b95f-2af69633fea0 verified."),
            "ID identifier verified."
        );
        assert_eq!(
            collapse_complex_text("Commit 48a229cea9f12bc0 at 0x7f17bc0047c0."),
            "Commit checksum at hex address."
        );
        assert_eq!(
            collapse_complex_text("See https://github.com/OHF-Voice/piper1-gpl now."),
            "See link to github dot com now."
        );
        assert_eq!(
            collapse_complex_text("Loaded /var/home/user/report.txt from disk."),
            "Loaded file report dot txt from disk."
        );
        assert_eq!(
            collapse_complex_text("Check ```let x = 1;``` done."),
            "Check code block done."
        );
    }

    #[test]
    fn expands_dates_times_numbers_currency_and_ordinals() {
        assert_eq!(
            expand_text("2026-12-21"),
            "December twenty first, twenty twenty six"
        );
        assert_eq!(
            expand_text("12/21/2026"),
            "December twenty first, twenty twenty six"
        );
        assert_eq!(expand_text("14:30"), "fourteen thirty");
        assert_eq!(expand_text("08:05"), "oh eight oh five");
        assert_eq!(expand_text("9:05am"), "nine oh five A M");
        assert_eq!(
            expand_text("$42.50 on the 21st deck at -4.5°C"),
            "forty two dollars and fifty cents on the twenty first deck at minus four point five degrees Celsius"
        );
        assert_eq!(expand_text("v1.2.3"), "version one point two point three");
        assert_eq!(expand_text("1,024"), "one thousand twenty four");
    }

    #[test]
    fn collapse_then_expand_keeps_guids_clean_while_expanding_dates() {
        let raw = "Job 686c7a8a-942b-48ee-b95f-2af69633fea0 ran on 2026-12-21 at 14:30 (99.5%).";
        let collapsed = collapse_complex_text(raw);
        let expanded = expand_text(&collapsed);
        assert_eq!(
            expanded,
            "Job identifier ran on December twenty first, twenty twenty six at fourteen thirty (ninety nine point five percent)."
        );
    }
}

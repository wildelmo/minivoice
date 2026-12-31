//! Write out titles, dates, amounts, symbols and initials before the voice reads a text.
//!
//! This follows src/tts/voice2/everyday.py step by step. native_v2_check compares the two.
use crate::normalize::{cardinal as spell, ordinal as rank, SMALL};
use crate::tables::*;
use fancy_regex::{Regex, RegexBuilder};
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;

type Captures<'t> = fancy_regex::Captures<'t, str>;

/// Compile a pattern once. Later arguments fill in {} as in format!.
macro_rules! re {
    ($p:expr $(,)?) => {{
        static RE: LazyLock<Regex> = LazyLock::new(|| build($p));
        &*RE
    }};
    ($p:expr, $($x:tt)+) => {{
        static RE: LazyLock<Regex> = LazyLock::new(|| build(&format!($p, $($x)+)));
        &*RE
    }};
}

/// Like re!, with the word tables named in braces filled in.
macro_rules! rf {
    ($p:literal $(,)?) => {{
        static RE: LazyLock<Regex> = LazyLock::new(|| build(&format!($p)));
        &*RE
    }};
}

fn build(pattern: &str) -> Regex {
    RegexBuilder::new(pattern)
        .backtrack_limit(20_000_000)
        .build()
        .expect("valid pattern")
}

fn find<'t>(re: &Regex, text: &'t str) -> Option<Captures<'t>> {
    re.captures(text).ok().flatten()
}

fn has(re: &Regex, text: &str) -> bool {
    re.is_match(text).unwrap_or(false)
}

/// The text of a group, or nothing.
fn g<'t>(m: &Captures<'t>, i: usize) -> &'t str {
    m.get(i).map_or("", |x| x.as_str())
}

/// No rule looks back further than this. Scanning a whole script at every match would be slow.
fn recent(before: &str) -> &str {
    let mut at = before.len().saturating_sub(600);
    while !before.is_char_boundary(at) {
        at += 1;
    }
    &before[at..]
}

/// Replace each match. The callback also sees the unchanged text on both sides.
fn sub(re: &Regex, text: &str, mut f: impl FnMut(&Captures, &str, &str) -> String) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut last = 0;
    for m in re.captures_iter(text) {
        let Ok(m) = m else { break };
        let whole = m.get(0).unwrap();
        out.push_str(&text[last..whole.start()]);
        out.push_str(&f(&m, recent(&text[..whole.start()]), &text[whole.end()..]));
        last = whole.end();
    }
    out.push_str(&text[last..]);
    out
}

fn put(re: &Regex, text: &str, with: &str) -> String {
    sub(re, text, |_, _, _| with.to_owned())
}

fn all<'t>(re: &Regex, text: &'t str) -> Vec<&'t str> {
    re.find_iter(text).map_while(Result::ok).map(|m| m.as_str()).collect()
}

fn get(table: &[(&str, &'static str)], key: &str) -> Option<&'static str> {
    table.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

fn int(s: &str) -> u128 {
    s.parse().unwrap_or(0)
}

fn is_upper(s: &str) -> bool {
    s.bytes().any(|c| c.is_ascii_uppercase()) && !s.bytes().any(|c| c.is_ascii_lowercase())
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit())
}

// Numbers

fn cardinal(n: u128) -> String {
    spell(n)
}

fn digits(text: &str, zero: &str) -> String {
    text.bytes()
        .filter(u8::is_ascii_digit)
        .map(|c| if c == b'0' { zero } else { SMALL[(c - b'0') as usize] })
        .collect::<Vec<_>>()
        .join(" ")
}

fn whole(text: &str) -> String {
    let text = text.replace(',', "");
    if text.len() <= 12 && (text == "0" || !text.is_empty() && !text.starts_with('0')) {
        cardinal(int(&text))
    } else {
        digits(&text, "oh")
    }
}

fn number(text: &str) -> String {
    let (left, right) = text.split_once('.').unwrap_or((text, ""));
    let mut said = if left.is_empty() {
        "zero".to_owned()
    } else {
        whole(left)
    };
    if !right.is_empty() {
        said += " point ";
        said += &digits(right, "zero");
    }
    said
}

fn ordinal(n: u128) -> String {
    rank(n)
}

/// 1905 as nineteen oh five. 2005 as two thousand five. 1900 as nineteen hundred.
fn year(value: u128) -> String {
    let (high, low) = (value / 100, value % 100);
    if high % 10 == 0 && low < 10 || high == 0 {
        return cardinal(value);
    }
    cardinal(high)
        + &match low {
            0 => " hundred".to_owned(),
            1..=9 => format!(" oh {}", cardinal(low)),
            _ => format!(" {}", cardinal(low)),
        }
}

/// Four digits from 1000 to 2099 are said in pairs, as in years and rooms.
fn count(text: &str) -> String {
    if text.len() == 4 && is_digits(text) && (text.starts_with('1') || text.starts_with("20")) {
        year(int(text))
    } else {
        number(text)
    }
}

/// A road, room or flight. 329 as three twenty nine.
fn label(text: &str) -> String {
    if text.len() != 3 || !is_digits(text) || text.starts_with('0') || text.ends_with("00") {
        return count(text);
    }
    let link = if text.as_bytes()[1] == b'0' { " oh " } else { " " };
    format!("{}{link}{}", cardinal(int(&text[..1])), cardinal(int(&text[1..])))
}

fn decade(value: u128) -> String {
    let mut said = if value > 99 { year(value) } else { cardinal(value) };
    if said.ends_with('y') {
        said.pop();
        said + "ies"
    } else {
        said + "s"
    }
}

fn fraction(top: u128, bottom: u128) -> String {
    if bottom == 2 {
        return if top == 1 {
            "one half".into()
        } else {
            cardinal(top) + " halves"
        };
    }
    let name = if bottom == 4 {
        "quarter".to_owned()
    } else {
        ordinal(bottom)
    };
    format!("{} {name}{}", cardinal(top), if top == 1 { "" } else { "s" })
}

fn date(month: u128, day: u128, when: Option<u128>) -> String {
    let mut said = format!("{} {}", MONTHS[month as usize - 1], ordinal(day));
    if let Some(when) = when {
        said += ", ";
        said += &year(match when {
            0..=49 => when + 2000,
            50..=99 => when + 1900,
            _ => when,
        });
    }
    said
}

fn clock(hour: u128, minute: u128, marked: bool) -> String {
    let end = match minute {
        0 if marked => String::new(),
        0 if hour > 12 => " hundred".into(),
        0 => " o'clock".into(),
        1..=9 => format!(" oh {}", cardinal(minute)),
        _ => format!(" {}", cardinal(minute)),
    };
    cardinal(hour) + &end
}

fn initials(text: &str) -> String {
    text.chars().map(String::from).collect::<Vec<_>>().join(" ")
}

// Characters and layout

fn characters(text: &str) -> String {
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut text = put(re!("[™®©℠]"), &text, "");
    for (a, b) in [
        ("№", "No. "),
        ("\u{2044}", "/"),
        ("℃", "°C"),
        ("℉", "°F"),
        ("²", "2"),
        ("³", "3"),
    ] {
        text = text.replace(a, b);
    }
    let keys: String = FRACTIONS.iter().map(|(k, _)| *k).collect();
    text = sub(re!("(\\d?)([{}])", keys_of(FRACTIONS)), &text, |m, _, _| {
        debug_assert!(keys.contains(g(m, 2)));
        let space = if g(m, 1).is_empty() { "" } else { " " };
        format!("{}{space}{}", g(m, 1), get(FRACTIONS, g(m, 2)).unwrap())
    });
    let mut result = String::with_capacity(text.len());
    let mut buffer = [0; 4];
    for c in text.chars() {
        if let Some(plain) = get(LATIN, c.encode_utf8(&mut buffer)) {
            result.push_str(plain);
        } else if ('\u{1c}'..='\u{1f}').contains(&c) {
            result.push(' '); // Python counts these separators as spaces.
        } else if c.is_ascii() || "’‘“”—–…°£€¥₹×÷±≥≤≠≈§→•·−¢′″".contains(c)
        {
            result.push(c);
        } else {
            let before = result.len();
            result.extend(c.nfkd().filter(char::is_ascii));
            if result.len() > before {
                continue;
            }
            if c.is_whitespace() {
                result.push(' ');
            } else if !("\u{200b}\u{200c}\u{200d}\u{feff}\u{ad}".contains(c)
                || has(re!(r"\A\p{Mn}"), c.encode_utf8(&mut buffer)))
            {
                result.push('\0'); // A picture, or a letter this English voice cannot say.
            }
        }
    }
    // Drop phonetic brackets and labels such as "Russian:" when their text cannot be said.
    let text = put(re!(r"[\[/][^\[\]/\n]*\x00[^\[\]/\n]*[\]/]"), &result, "\0");
    let text = put(re!(r"\b[A-Z][A-Za-z]+:\s*[^\w\s]?\x00[^A-Za-z,;)\n]*"), &text, "\0");
    let text = text.replace('−', "-").replace('′', "'").replace('″', "\"");
    let text = put(re!(r"[ \t]*\x00[\x00 \t]*(?=[.,!?;:)\n]|\z)"), &text, "");
    put(re!(r"\x00+"), &text, " ")
}

fn keys_of(table: &[(&str, &str)]) -> String {
    table.iter().map(|(k, _)| *k).collect()
}

/// Remove list marks and heading marks. Give each marked line its own paragraph.
fn layout(text: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    for line in text.split('\n') {
        let plain = put(re!(r"^\s*(?:>\s?)+"), line, "");
        if has(re!(r"\A\s*[\-*_=~|:\s]{3,}\z"), &plain) {
            lines.push(String::new());
            continue;
        }
        let item = find(re!(r"\A\s*(?:[\-*+•]\s+(?:\[[ xX]?\]\s*)?|\#{1,6}\s+)(?=\S)"), &plain);
        let point = find(re!(r#"\A\s*(\d{1,2})[.)]\s+(?=[A-Za-z"“(*])"#), &plain);
        let marked = if let Some(m) = item {
            plain[m.get(0).unwrap().end()..].to_owned()
        } else if let Some(m) = point {
            format!("{}, {}", cardinal(int(g(&m, 1))), &plain[m.get(0).unwrap().end()..])
        } else {
            lines.push(plain);
            continue;
        };
        lines.extend([String::new(), marked, String::new()]);
    }
    let text = lines.join("\n");
    let text = sub(
        re!(r"!?\[([^\]\n]+)\]\((?:[^()\s]|\([^()\s]*\))+\)"),
        &text,
        |m, _, _| g(m, 1).into(),
    );
    let text = sub(
        re!(r"(?<![\w*])(\*{1,3})(?=\S)([^*\n]+?)(?<=\S)\1(?![\w*])"),
        &text,
        |m, _, _| g(m, 2).into(),
    );
    let text = sub(
        re!(r"(?<!\w)(_{1,3})(?=\S)([^\n]+?)(?<=\S)\1(?!\w)"),
        &text,
        |m, _, _| g(m, 2).into(),
    );
    let text = put(re!(r"\[\d+\]"), &text, "");
    let text = put(re!(r"(?<!\S)(?:[:;=]['’]?-?[)(DPpO/|]|<3)(?=\s|\z|[.,!?])"), &text, "");
    text.replace('`', "")
}

// Web addresses, names and tags

/// Words inside an address, with its separators named.
fn pieces(text: &str) -> String {
    all(re!(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+|[._\-/]"), text)
        .into_iter()
        .map(|p| match p {
            "." => "dot".into(),
            "_" => "underscore".into(),
            "-" => "dash".into(),
            "/" => "slash".into(),
            p if is_digits(p) => count(p),
            p if p.len() < 4 && is_upper(p) => initials(p),
            p if p.len() == 1 => p.to_ascii_uppercase(),
            p => p.to_ascii_lowercase(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn host(text: &str) -> String {
    let text = text.to_ascii_lowercase();
    let names: Vec<_> = text.split('.').collect();
    let (last, rest) = names.split_last().unwrap();
    let mut said: Vec<_> = rest
        .iter()
        .map(|n| if *n == "www" { "W W W".into() } else { pieces(n) })
        .collect();
    said.push(get(ENDINGS, last).map_or_else(|| pieces(last), str::to_owned));
    said.join(" dot ")
}

const HOST: &str = r"(?:[A-Za-z0-9-]{1,63}+\.){1,8}[A-Za-z]{2,24}";
const PATH: &str = r#"(/[^\s<>"“”)]*?)?(?=[.,;:!?)"”']*(?:\s|\z))"#;

fn web(text: &str) -> String {
    fn link(m: &Captures, _: &str, _: &str) -> String {
        let path = g(m, 2).trim_end_matches('/');
        let mut said = host(g(m, 1));
        if !path.is_empty() && path.chars().count() <= 24 && !path.contains(['?', '=', '&', '%', '#']) {
            said += " ";
            said += &pieces(path);
        }
        said
    }
    let text = sub(rf!(r"(?<![\w.+\-])([\w.+\-]{{1,64}}+)@({HOST})"), text, |m, _, _| {
        format!("{} at {}", pieces(g(m, 1)), host(g(m, 2)))
    });
    let text = sub(rf!(r"\b(?:https?|ftp)://({HOST})(?::\d+)?{PATH}"), &text, link);
    let text = sub(rf!(r"\b(www\.{HOST}){PATH}"), &text, link);
    let text = sub(
        re!(
            r"(?<![\w.\-])((?:[A-Za-z0-9-]{1,63}+\.){1,8}(?:com|org|net|gov|edu|io|ai|dev|app|info|tv|co\.uk))\b(/[\w./\-]*[\w/])?"
        ),
        &text,
        link,
    );
    let text = sub(
        rf!(r"(?<![\w\-])([\w\-]{{1,80}}+)\.({FILE_NAMES})\b"),
        &text,
        |m, _, _| {
            if g(m, 1).bytes().any(|c| c.is_ascii_alphabetic()) {
                format!("{} dot {}", pieces(g(m, 1)), get(FILES, g(m, 2)).unwrap())
            } else {
                g(m, 0).into()
            }
        },
    );
    let text = sub(re!(r"(?<![\w\&])@(\w+)"), &text, |m, _, _| {
        format!("at {}", pieces(g(m, 1)))
    });
    let text = sub(re!(r"(?<![\w\&])\#(\d+)\b"), &text, |m, _, _| {
        format!("number {}", g(m, 1))
    });
    sub(re!(r"(?<![\w\&])\#([A-Za-z]\w*)"), &text, |m, _, _| {
        format!("hashtag {}", pieces(g(m, 1)))
    })
}

// Shortened words

/// Keep the sentence end that an abbreviation's own period was hiding.
fn stop(rest: &str) -> &'static str {
    let following = find(re!(r#"\A["”’')]*\s+["“‘'(]*([A-Za-z]+)"#), rest);
    let open = rest.trim_matches(|c| "\"”’') \t".contains(c)).is_empty();
    if open || rest.starts_with('\n') || following.is_some_and(|m| STARTERS.contains(&g(&m, 1))) {
        "."
    } else {
        ""
    }
}

/// After a unit or a time, a capital starts a new sentence unless it is a day, month or time zone.
fn capital_stop(rest: &str) -> &'static str {
    const ZONES: &str = "Eastern Central Mountain Pacific EST EDT ET CST CDT CT MST MDT MT PST PDT PT GMT UTC";
    if let Some(m) = find(re!(r#"\A\s+["“‘'(]*([A-Z][A-Za-z]*)"#), rest) {
        let word = g(&m, 1);
        if !(DAYS.iter().any(|(_, d)| *d == word) || MONTHS.contains(&word) || ZONES.split(' ').any(|z| z == word)) {
            return ".";
        }
    }
    stop(rest)
}

/// Divide anything with no space for 80 characters.
fn runs(text: &str) -> String {
    sub(re!(r"\S{80,}"), text, |m, _, _| {
        let chars: Vec<_> = g(m, 0).chars().collect();
        chars.chunks(40).map(String::from_iter).collect::<Vec<_>>().join(" ")
    })
}

/// Austin, TX as Austin, Texas.
fn states(text: &str) -> String {
    let text = sub(
        rf!(r"(?<=[a-z],\s)({STATE_NAMES})\s+(\d{{5}})(?:-(\d{{4}}))?\b"),
        text,
        |m, _, _| {
            let mut said = format!("{} {}", get(STATES, g(m, 1)).unwrap(), digits(g(m, 2), "oh"));
            if m.get(3).is_some() {
                said += ", ";
                said += &digits(g(m, 3), "oh");
            }
            said
        },
    );
    sub(
        rf!(r"(\b[A-Z][a-z]+,\s)({STATE_NAMES})(?=[.,;:!?)]|\s+[a-z]|\s*\z)"),
        &text,
        |m, _, _| format!("{}{}", g(m, 1), get(STATES, g(m, 2)).unwrap()),
    )
}

fn title(m: &Captures, before: &str, after: &str) -> String {
    let before = before.trim_end_matches(' ');
    let (name, dot) = (g(m, 1), !g(m, 2).is_empty());
    let capital = has(re!(r#"\A\s+["“]?[A-Z]"#), after);
    let previous = find(re!(r"([A-Za-z0-9.]+)\n?\z"), before).map(|m| g(&m, 1).to_owned());
    if let (true, Some(previous)) = (matches!(name, "St" | "Dr"), &previous) {
        let street =
            previous.as_bytes()[0].is_ascii_uppercase() && !has(re!(r"(?:^|[.!?\n]\s*)[A-Za-z]+\n?\z"), before);
        if street || has(re!(r"\A\d+(?:st|nd|rd|th)\z"), previous) {
            let following = find(re!(r#"\A\s+["“]?([A-Z][a-z]*)"#), after);
            let goes_on = following.is_some_and(|f| !STARTERS.contains(&g(&f, 1)));
            let saint =
                ["Mount", "Port", "Fort", "Lake", "North", "South", "East", "West", "Mt"].contains(&previous.as_str());
            if !(saint && goes_on) && !(name == "Dr" && goes_on) {
                return format!("{}{}", get(PLACES, name).unwrap(), if dot { stop(after) } else { "" });
            }
        }
    }
    if name == "St" {
        return if capital {
            "Saint".into()
        } else if dot {
            format!("Street{}", stop(after))
        } else {
            g(m, 0).into()
        };
    }
    if !capital && !(dot && matches!(name, "Mr" | "Mrs" | "Ms" | "Dr" | "Prof"))
        || name == "Ft" && has(re!(r"\d\s*\z"), before)
    {
        return g(m, 0).into();
    }
    get(TITLES, name).unwrap().into()
}

fn shortened(text: &str) -> String {
    let text = put(re!(r"(?i)\be\.\s?g\.(,?)"), text, "for example");
    let text = put(re!(r"(?i)\bi\.\s?e\.(,?)"), &text, "that is");
    let mut text = sub(re!(r"\bPh\.\s?D(s?)\b\.?"), &text, |m, _, after| {
        format!("PhD{}{}", g(m, 1), stop(after))
    });
    static NAMES: LazyLock<Vec<(Regex, &str)>> = LazyLock::new(|| {
        NAMED
            .iter()
            .map(|(k, v)| (build(&format!(r"(?<![\w.]){}(?![\w+\#])", fancy_regex::escape(k))), *v))
            .collect()
    });
    for ((name, said), (key, _)) in NAMES.iter().zip(NAMED) {
        if text.contains(key) {
            text = put(name, &text, said);
        }
    }
    let text = put(re!(r"\bPhDs\b"), &text, "P H D's");
    let text = put(re!(r"\bw/o\b"), &text, "without");
    let text = put(re!(r"\bw/(?=\s|\w)"), &text, "with ").replace("with  ", "with ");
    let text = put(re!(r"\b[Aa]\.?/[Cc]\b"), &text, "A C");
    let text = sub(
        re!(
            r"\b(No|Nos|Vol|Fig|Ch|Sec|Pg|Apt|Ste|Ext|no|vol|fig|ch|sec|pg|p|pp|apt|ste|ext|ca|c|b|d|ver|op|Op)\.\s?(?=\d)"
        ),
        &text,
        |m, _, _| format!("{} ", get(NUMBERED, &g(m, 1).to_ascii_lowercase()).unwrap()),
    );
    let text = put(re!(r"\bv\.?(?=\d+(?:\.\d+)*\b)"), &text, "version ");

    let month = |m: &Captures, _: &str, _: &str| get(SHORT_MONTHS, g(m, 1)).unwrap().to_owned();
    let text = sub(rf!(r"\b({SHORT_MONTH_NAMES})\.(?=\s*[\da-z,;)\-])"), &text, month);
    let text = sub(rf!(r"\b({SHORT_MONTH_NAMES})(?=\s+\d)"), &text, month);
    let text = sub(rf!(r"(?<=\d )({SHORT_MONTH_NAMES})\b\.?(?=,?\s+\d{{4}})"), &text, month);
    let day = |m: &Captures, _: &str, _: &str| get(DAYS, g(m, 1)).unwrap().to_owned();
    let text = sub(rf!(r"\b({DAY_NAMES})\.(?=,|\s+[a-z\d]|\s*[\-–])"), &text, day);
    let text = sub(
        rf!(r"\b(Mon|Tue|Tues|Wed|Thu|Thurs|Fri)(?=,?\s+(?:{MONTH}|\d))"),
        &text,
        day,
    );

    let text = sub(rf!(r"\b({TITLE_NAMES})\b(\.?)(?!\w)"), &text, title);
    let text = sub(
        re!(r"\b([A-Z][a-z]+|\d+(?:st|nd|rd|th))\s+(Ave|Blvd|Rd|Ln|Ct|Pl|Hwy|Pkwy|Sq)\b(\.?)"),
        &text,
        |m, _, after| {
            let end = if g(m, 3).is_empty() { "" } else { stop(after) };
            format!("{} {}{end}", g(m, 1), get(PLACES, g(m, 2)).unwrap())
        },
    );
    let text = sub(
        rf!(r"(?<=[A-Za-z,\&])(\s+)({TAIL_NAMES})\b(\.?)(?!\w)"),
        &text,
        |m, _, after| {
            let dot = !g(m, 3).is_empty();
            if !dot && !matches!(g(m, 2), "Jr" | "Sr" | "Inc" | "Ltd" | "Corp") {
                return g(m, 0).into();
            }
            format!(
                "{}{}{}",
                g(m, 1),
                get(TAILS, g(m, 2)).unwrap(),
                if dot { stop(after) } else { "" }
            )
        },
    );
    let text = sub(rf!(r"(?<![\w.])({SHORT_NAMES})\.(?!\w)"), &text, |m, before, after| {
        if has(re!(r"\d\s*\z"), before) {
            return g(m, 0).into(); // "45 min." is a unit.
        }
        let ends = g(m, 1) == "etc" && has(re!(r"\A\s+[A-Z]"), after);
        format!(
            "{}{}",
            get(SHORT, g(m, 1)).unwrap(),
            if ends { "." } else { stop(after) }
        )
    });
    let text = put(re!(r"\bvs\b"), &text, "versus");
    put(re!(r"\betc\b"), &text, "et cetera")
}

// Dates, times, money, amounts

fn iso_dates(text: &str) -> String {
    sub(re!(r"\b(\d{4})-(\d{2})-(\d{2})\b"), text, |m, _, _| {
        let (y, a, b) = (int(g(m, 1)), int(g(m, 2)), int(g(m, 3)));
        if (1..=12).contains(&a) && (1..=31).contains(&b) {
            date(a, b, Some(y))
        } else {
            g(m, 0).into()
        }
    })
}

const DAY: &str = r"(\d{1,2})(?:st|nd|rd|th)?";
const YEAR: &str = r"(?:,?\s+(1\d{3}|20\d\d)\b(?!\s*(?:people|men|women)))?";

fn dates(text: &str) -> String {
    let when = |m: &Captures, i| {
        m.get(i)
            .map_or(String::new(), |y| format!(", {}", year(int(y.as_str()))))
    };
    let named = |m: &Captures, month: &str, d: &str, y: usize| {
        if (1..=31).contains(&int(d)) {
            format!("{month} {}{}", ordinal(int(d)), when(m, y))
        } else {
            g(m, 0).into()
        }
    };
    let text = sub(
        re!(r"(?<![\d/.])(\d{1,2})[/](\d{1,2})[/](\d{4}|\d{2})(?![\d/])"),
        text,
        |m, _, _| {
            let (mut a, mut b, y) = (int(g(m, 1)), int(g(m, 2)), int(g(m, 3)));
            if a > 12 && 12 >= b {
                (a, b) = (b, a);
            }
            if (1..=12).contains(&a) && (1..=31).contains(&b) {
                date(a, b, Some(y))
            } else {
                g(m, 0).into()
            }
        },
    );
    let text = sub(
        rf!(r"\b({MONTH})\s+{DAY}\s*[\-–]\s*{DAY}(?![\d:/.]\d|\d){YEAR}"),
        &text,
        |m, _, _| {
            let (a, b) = (int(g(m, 2)), int(g(m, 3)));
            if (1..=31).contains(&a) && (1..=31).contains(&b) {
                format!("{} {} to {}{}", g(m, 1), ordinal(a), ordinal(b), when(m, 4))
            } else {
                g(m, 0).into()
            }
        },
    );
    let text = sub(rf!(r"\b{DAY}\s+(?:of\s+)?({MONTH})\b{YEAR}"), &text, |m, _, _| {
        named(m, g(m, 2), g(m, 1), 3)
    });
    sub(
        rf!(r"\b({MONTH})\s+{DAY}(?![\d:/%]|[.,]\d|\s*(?:people|percent|{UNIT}\b)){YEAR}"),
        &text,
        |m, _, _| named(m, g(m, 1), g(m, 2), 3),
    )
}

const HALF: &str = r"\s?([AaPp])(?:\.\s?[Mm]\.?|[Mm]\b\.?(?!\w))";
const TIME: &str = r"(\d{1,2})(?::(\d{2}))?";

fn times(text: &str) -> String {
    let one = |h: &str, m: &str, marked| clock(int(h), int(m), marked);
    let good = |h: &str, m: &str| int(h) <= 23 && int(m) <= 59;
    let ending = |m: &Captures, letter: &str, after: &str| {
        let end = if g(m, 0).ends_with('.') {
            capital_stop(after)
        } else {
            ""
        };
        format!(" {} M{end}", letter.to_ascii_uppercase())
    };
    let text = sub(
        rf!(r"(?<![\d:.\$]){TIME}\s*[\-–]\s*{TIME}{HALF}"),
        text,
        |m, _, after| {
            if good(g(m, 1), g(m, 2)) && good(g(m, 3), g(m, 4)) {
                format!(
                    "{} to {}{}",
                    one(g(m, 1), g(m, 2), true),
                    one(g(m, 3), g(m, 4), true),
                    ending(m, g(m, 5), after)
                )
            } else {
                g(m, 0).into()
            }
        },
    );
    let text = sub(rf!(r"(?<![\d:.\$]){TIME}{HALF}"), &text, |m, _, after| {
        if good(g(m, 1), g(m, 2)) {
            one(g(m, 1), g(m, 2), true) + &ending(m, g(m, 3), after)
        } else {
            g(m, 0).into()
        }
    });
    let text = sub(
        re!(r"(?<![\d:])(\d{1,2}):(\d{2})\s*[\-–]\s*(\d{1,2}):(\d{2})(?![\d:])"),
        &text,
        |m, _, _| {
            if good(g(m, 1), g(m, 2)) && good(g(m, 3), g(m, 4)) {
                format!("{} to {}", one(g(m, 1), g(m, 2), false), one(g(m, 3), g(m, 4), false))
            } else {
                g(m, 0).into()
            }
        },
    );
    let text = sub(
        re!(r"(?<![\d:])(\d{1,2}):(\d{2}):(\d{2})(?![\d:])"),
        &text,
        |m, _, _| [1, 2, 3].map(|i| cardinal(int(g(m, i)))).join(" "),
    );
    let text = sub(re!(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])"), &text, |m, _, _| {
        if good(g(m, 1), g(m, 2)) {
            one(g(m, 1), g(m, 2), false)
        } else {
            format!("{} {}", cardinal(int(g(m, 1))), cardinal(int(g(m, 2))))
        }
    });
    let text = sub(re!(r"(?<![\d:])(\d+):(\d+)(?![\d:])"), &text, |m, _, _| {
        format!("{} to {}", g(m, 1), g(m, 2))
    });
    sub(re!(r"\b([ap])\.\s?m\."), &text, |m, _, after| {
        ending(m, g(m, 1), after).trim().into()
    })
}

const LARGE: &str = r"(?:[\s\-]?(thousand|million|billion|trillion)\b|(MM|mm|bn|[KkMmBbT])\b)?";
const AMOUNT: &str = r"(\d[\d,]*(?:\.\d+)?|\.\d+)";

fn cash(symbol: &str, value: &str, large: &str, single: bool) -> String {
    let [one, many, cent, cents] = MONEY.iter().find(|(k, _)| *k == symbol).unwrap().1;
    let value = value.trim_end_matches(',');
    if !large.is_empty() {
        return format!("{} {large} {}", number(value), if single { one } else { many });
    }
    let plain = value.replace(',', "");
    let (left, right) = plain.split_once('.').unwrap_or((&plain, ""));
    if right.len() > 2 {
        return format!("{} {many}", number(value));
    }
    let small = if right.is_empty() {
        0
    } else {
        int(&format!("{right:0<2}"))
    };
    if single && small == 0 {
        return format!("{} {one}", whole(left));
    }
    let big = match left.trim_start_matches('0') {
        "" => "0",
        big => big,
    };
    let part = format!("{} {}", cardinal(small), if small == 1 { cent } else { cents });
    let whole_part = format!("{} {}", whole(big), if big == "1" { one } else { many });
    match (small, big) {
        (0, _) => whole_part,
        (_, "0") => part,
        _ => format!("{whole_part} and {part}"),
    }
}

/// "A $20 bill", but "a total of $20" and "costs $20".
fn describes(before: &str, after: &str) -> bool {
    has(re!(r"\b(?:[Aa]n?|[Aa]nother|[Tt]he|[Oo]ne)\s\n?\z"), before)
        && has(re!(r"\A[\s\-][a-z]+"), after)
        && !has(
            re!(r"\A\s(?:in|on|for|to|per|and|or|of|at|from|is|was|a|an|each|that|which|it|he|she|they|we|i)\b"),
            after,
        )
}

fn money(text: &str) -> String {
    let scale = |m: &Captures| {
        let word = if g(m, 4).is_empty() { g(m, 5) } else { g(m, 4) };
        get(SCALE, word).unwrap_or("")
    };
    let text = put(re!(r"\b(?:US|U\.S\.|CA|AU|C|A|NZ|HK)(?=\$)"), text, "");
    let text = sub(
        rf!(r"([\$£€¥₹])(\d[\d,]*)\s*[\-–]\s*[\$£€¥₹]?(\d[\d,]*){LARGE}(?!\.?\d)"),
        &text,
        |m, _, _| {
            let many = MONEY.iter().find(|(k, _)| *k == g(m, 1)).unwrap().1[1];
            let large = scale(m);
            let space = if large.is_empty() { "" } else { " " };
            let [a, b] = [2, 3].map(|i| number(g(m, i).trim_end_matches(',')));
            format!("{a} to {b} {large}{space}{many}")
        },
    );
    let text = sub(
        rf!(r"([\$£€¥₹])\s?{AMOUNT}{LARGE}(?!\d)"),
        &text,
        |m, before, after| {
            let word = if g(m, 3).is_empty() { g(m, 4) } else { g(m, 3) };
            let large = get(SCALE, word).unwrap_or("");
            let comma = if g(m, 2).ends_with(',') { "," } else { "" };
            cash(g(m, 1), g(m, 2), large, describes(before, after)) + comma
        },
    );
    sub(re!(r"\b(\d+)\s?¢"), &text, |m, _, _| {
        format!(
            "{} cent{}",
            cardinal(int(g(m, 1))),
            if g(m, 1) == "1" { "" } else { "s" }
        )
    })
}

fn phones(text: &str) -> String {
    fn groups<'a>(parts: impl IntoIterator<Item = &'a str>) -> String {
        let said: Vec<_> = parts
            .into_iter()
            .filter(|p| !p.is_empty())
            .map(|p| digits(p, "oh"))
            .collect();
        said.join(", ")
    }
    fn plain(m: &Captures, _: &str, _: &str) -> String {
        let mut said = String::new();
        if g(m, 0).starts_with('+') {
            said += "plus ";
        }
        if !g(m, 1).is_empty() {
            said += &(digits(g(m, 1), "oh") + ", ");
        }
        match g(m, 2) {
            "" => {}
            "800" => said += "eight hundred, ",
            area => said += &(digits(area, "oh") + ", "),
        }
        said + &groups([g(m, 3), g(m, 4)])
    }
    let text = sub(
        re!(r"(?<![\w.\-])\+?(?:(\d{1,3})[\-. ])?\(?\b(\d{3})\)?[\-. ]\s?(\d{3})[\-.](\d{4})\b(?![\-\d])"),
        text,
        plain,
    );
    let text = sub(
        re!(r"(?<![\w.])\+(\d{1,3})[\-. ]\(?(\d{3})\)?[\-. ](\d{3})[\-. ](\d{4})\b"),
        &text,
        plain,
    );
    let text = sub(re!(r"\((\d{3})\)\s?(\d{3})[\-. ](\d{4})\b"), &text, |m, _, _| {
        groups([g(m, 1), g(m, 2), g(m, 3)])
    });
    let text = sub(re!(r"(?<![\w.\-])(\d{3})-(\d{4})\b(?!-)"), &text, |m, _, _| {
        groups([g(m, 1), g(m, 2)])
    });
    sub(re!(r"(?<![\w.\-])\d+(?:-\d+){2,}\b"), &text, |m, _, _| {
        if g(m, 0).bytes().filter(u8::is_ascii_digit).count() > 6 {
            groups(g(m, 0).split('-'))
        } else {
            g(m, 0).split('-').map(whole).collect::<Vec<_>>().join(" ")
        }
    })
}

fn gcd(a: u128, b: u128) -> u128 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// A date, an amount or a ratio. Say both numbers when it could be either.
fn slash(m: &Captures, before: &str, after: &str) -> String {
    let (a, b) = (int(g(m, 1)), int(g(m, 2)));
    let said = format!("{} {}", cardinal(a), cardinal(b));
    if a == 0 || b == 0 || matches!((a, b), (9, 11) | (24, 7)) {
        return said;
    }
    if a < b && b <= 100 && has(rf!(r"\A\s?-?(?:{AMOUNT_WORDS}|{UNIT}(?!\w))"), after) {
        return fraction(a, b);
    }
    let simple = matches!(b, 2..=4) && a < b && gcd(a, b) == 1;
    let amount = simple && has(re!(r"\b(?:by|from|after|before)\s+\z"), before) && !has(re!(r"\bdue by\s+\z"), before);
    let rest =
        || has(re!(r"\b(?:to|and|or|-|–)\s*\z"), before) && has(rf!(r"{MONTH} [a-z ]+(?:to|and|or|-|–)\s*\z"), before);
    let cue = || {
        has(
            rf!(
                r"(?i)\b(?:on|until|till|since|before|after|due|dated|born|starting|starts|begins|ends|ending|through|by|from|deadline(?: is|:)?|date(?: is|:)?|{DAY_CUES})[,.]?\s+(?:the\s+)?\z"
            ),
            before,
        )
    };
    if a <= 12 && b <= 31 && !amount && (cue() || rest()) {
        return date(a, b, None);
    }
    if simple {
        return fraction(a, b);
    }
    if matches!(b, 5 | 10 | 100)
        && a <= b
        && has(
            re!(r"\b(?:a|an|solid|rated|scored?|got|give|gave|rate)(?: it)?(?: an?)?\s+\z"),
            before,
        )
    {
        return format!("{} out of {}", cardinal(a), cardinal(b));
    }
    if (80..=220).contains(&a) && (40..=140).contains(&b) {
        return format!("{} over {}", cardinal(a), cardinal(b));
    }
    said
}

fn slashes(text: &str) -> String {
    let text = sub(re!(r"\b(1[89]\d\d|20\d\d)/(\d\d)\b(?!/)"), text, |m, _, _| {
        format!("{} {}", year(int(g(m, 1))), cardinal(int(g(m, 2))))
    });
    let mut text = sub(re!(r"\b(\d+)[\s+\-](\d{1,2})/(\d{1,2})\b(?!/)"), &text, |m, _, _| {
        let (a, b) = (int(g(m, 2)), int(g(m, 3)));
        if a == 0 || a >= b {
            return g(m, 0).into();
        }
        let part = if g(m, 2) == "1" && g(m, 3) == "2" {
            "a half".into()
        } else {
            fraction(a, b)
        };
        format!("{} and {part}", number(g(m, 1)))
    });
    // Work forward so that a second date can see the first one written out.
    let mut at = 0;
    loop {
        let pattern = re!(r"(?<![\w/.])(\d{1,3})/(\d{1,3})(?![\w/]|\.\d)");
        let Some(m) = pattern.captures_from_pos(text.as_str(), at).ok().flatten() else {
            return text;
        };
        let whole = m.get(0).unwrap();
        let said = slash(&m, recent(&text[..whole.start()]), &text[whole.end()..]);
        at = whole.start() + said.len();
        text = format!("{}{said}{}", &text[..whole.start()], &text[whole.end()..]);
    }
}

fn amounts(text: &str) -> String {
    let text = sub(
        re!(r#"(?<![\w.])(\d)\s?'\s?(\d{1,2})\s?(?:"|''|”)"#),
        text,
        |m, _, _| format!("{} foot {}", cardinal(int(g(m, 1))), cardinal(int(g(m, 2)))),
    );
    let text = put(re!(r"(?<=\d)\s?[x×]\s?(?=\d)"), &text, " by ");
    let text = put(re!(r"(?<=\d)[x×](?!\w)"), &text, " times");
    let text = sub(re!(r"(\d)\s*°\s?([CF])\b"), &text, |m, _, _| {
        format!(
            "{} degrees {}",
            g(m, 1),
            if g(m, 2) == "C" { "Celsius" } else { "Fahrenheit" }
        )
    });
    let text = put(re!(r"(?<!\d)1\s*°"), &text, "one degree ");
    let text = sub(re!(r"(\d)\s*°"), &text, |m, _, _| format!("{} degrees ", g(m, 1)));
    let text = put(re!(r"\~\s?(?=[\d\$])"), &text, "about ");
    let text = sub(re!(r"(\d)\s?%"), &text, |m, _, _| format!("{} percent", g(m, 1)));
    let text = sub(re!(r"\b\d+(?:–\d+){2,}\b"), &text, |m, _, _| {
        g(m, 0).split('–').map(whole).collect::<Vec<_>>().join(" ")
    });
    let text = put(re!(r"(?<![\w)])\s*>\s?(?=\d)"), &text, " more than ");
    let text = put(re!(r"(?<![\w)])\s*<\s?(?=\d)"), &text, " less than ");
    let text = sub(
        rf!(r"(?<![\w.,/\-]){AMOUNT}\s*(?:-|–|—)\s*{AMOUNT}(?![\w/\-]*-\d)(?![A-Za-z]*\d)"),
        &text,
        |m, _, _| {
            if g(m, 1).ends_with(',') {
                g(m, 0).into()
            } else {
                format!("{} to {}", g(m, 1), g(m, 2))
            }
        },
    );
    let text = sub(
        rf!(r"{AMOUNT}([\s\-]?)({UNIT})(?![\w/])(\.?)(?!\w)"),
        &text,
        |m, _, after| {
            let (value, name) = (g(m, 1), g(m, 3));
            let (one, many) = get(UNITS, name).unwrap().split_once('|').unwrap();
            let said = if g(m, 2) == "-" || value == "1" { one } else { many };
            let dot = !g(m, 4).is_empty() || name.ends_with('.');
            format!("{value} {said}{}", if dot { capital_stop(after) } else { "" })
        },
    );
    let text = sub(
        rf!(r"((?:half|quarters?|thirds?|eighths?|sixteenths?)) ({UNIT})(?![\w/])\.?"),
        &text,
        |m, _, _| {
            format!(
                "{} {}",
                g(m, 1),
                get(UNITS, g(m, 2)).unwrap().split('|').next().unwrap()
            )
        },
    );
    sub(rf!(r"\b{AMOUNT}([KMB])\b"), &text, |m, _, _| {
        if matches!(g(m, 1), "4" | "8" | "48") && g(m, 2) == "K" {
            g(m, 0).into()
        } else {
            format!("{} {}", number(g(m, 1)), get(SCALE, g(m, 2)).unwrap())
        }
    })
}

fn romans(text: &str) -> String {
    fn value(s: &str) -> u128 {
        let points: Vec<i32> = s
            .bytes()
            .map(|c| {
                if c == b'I' {
                    1
                } else if c == b'V' {
                    5
                } else {
                    10
                }
            })
            .collect();
        let signed = points.iter().enumerate().map(|(i, &p)| {
            if points.get(i + 1).is_some_and(|&q| q > p) {
                -p
            } else {
                p
            }
        });
        signed.sum::<i32>() as u128
    }
    sub(
        rf!(r"\b([A-Z][a-z]+)\s({ROMAN})\b(?!['’.]?\w)"),
        text,
        |m, earlier, _| {
            let (before, s) = (g(m, 1), g(m, 2));
            if s.len() == 1
                && ![
                    "War", "Chapter", "Volume", "Phase", "Type", "Act", "Class", "Title", "Stage",
                ]
                .contains(&before)
            {
                return g(m, 0).into();
            }
            let earlier = find(re!(r"([A-Z][a-z]+|[A-Z])\s\n?\z"), earlier).map_or("", |m| g(&m, 1));
            let first = FIRST.contains(&earlier);
            let person = matches!(s, "III" | "IV")
                && !CLASSES.contains(&before)
                && (earlier.len() == 1 || first || RULERS.contains(&earlier))
                || s == "II" && first;
            if person || RULERS.contains(&before) {
                format!("{before} the {}", ordinal(value(s)))
            } else {
                format!("{before} {}", cardinal(value(s)))
            }
        },
    )
}

/// Everything else with a digit in it.
fn numbers(text: &str) -> String {
    let text = sub(re!(r"(?<![\w.])['’](\d0)s\b"), text, |m, _, _| decade(int(g(m, 1))));
    let text = sub(re!(r"\b(1\d\d0|20\d0|[2-9]0)['’]?s\b"), &text, |m, _, _| {
        decade(int(g(m, 1)))
    });
    let text = sub(re!(r"(?<![\w.])['’](\d\d)\b"), &text, |m, _, _| {
        format!(
            "{}{}",
            if g(m, 1).starts_with('0') { "oh " } else { "" },
            cardinal(int(g(m, 1)))
        )
    });
    let text = sub(re!(r"\b(\d[\d,]*)(?:st|nd|rd|th)\b"), &text, |m, _, _| {
        let plain = g(m, 1).replace(',', "");
        ordinal(int(&plain[..plain.len().min(12)]))
    });
    let text = sub(
        re!(
            r"\b(\d{1,2})(\d\d)(?=\s+(?:[NSEW]\.?\s+)?(?:[A-Z][a-z]+\s+){1,2}(?:Street|Avenue|Boulevard|Road|Lane|Drive|Court|Highway)\b)"
        ),
        &text,
        |m, _, _| year(int(g(m, 0))),
    );
    let text = sub(
        re!(
            r"\b((?:Route|Highway|Interstate|Room|Flight|Suite|Apartment|Bus|Gate|route|highway|room|flight|suite|apartment|gate)\s)(\d{3})\b"
        ),
        &text,
        |m, _, _| format!("{}{}", g(m, 1), label(g(m, 2))),
    );
    let text = sub(re!(r"\b\d+(?:\.\d+){2,}\b"), &text, |m, _, _| {
        g(m, 0).split('.').map(whole).collect::<Vec<_>>().join(" point ")
    });
    let text = put(re!(r"(?:(?<=\s)|\A|(?<=\())-(?=\.?\d)"), &text, "minus ");
    let text = put(re!(r"(?<=[A-Za-z])-(?=\d)|(?<=\d)-(?=[A-Za-z])"), &text, " ");
    let text = sub(re!(r"(?<=[0-9)])\s*([+*=<>/])\s*(?=[(\d\-])"), &text, |m, _, _| {
        match g(m, 1) {
            "+" => " plus ",
            "*" => " times ",
            "=" => " equals ",
            "<" => " is less than ",
            ">" => " is greater than ",
            _ => " divided by ",
        }
        .into()
    });
    let text = sub(
        re!(r"\b(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]+\b"),
        &text,
        |m, _, _| {
            let opens = g(m, 0).as_bytes()[0].is_ascii_alphabetic();
            all(re!(r"[A-Za-z]+|\d+"), g(m, 0))
                .into_iter()
                .map(|p| match (is_digits(p), opens) {
                    (true, true) => label(p),
                    (true, false) => count(p),
                    _ if p.len() <= 3 && (opens || is_upper(p)) => initials(&p.to_ascii_uppercase()),
                    _ => p.to_owned(),
                })
                .collect::<Vec<_>>()
                .join(" ")
        },
    );
    let text = sub(re!(r"(?<!\d)\.\d+\b"), &text, |m, _, _| number(g(m, 0)));
    let text = sub(
        re!(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+\.\d+\b"),
        &text,
        |m, _, _| number(g(m, 0)),
    );
    sub(re!(r"\d+"), &text, |m, _, _| count(g(m, 0)))
}

// Capitals and leftover symbols

fn loud_row(row: &str) -> String {
    let words = all(re!(r"[A-Za-z]{2,}"), row);
    let loud = words.len() > 1 && words.iter().all(|w| is_upper(w));
    let row = if loud {
        row.to_owned()
    } else {
        put(re!(r"\bA(?= [A-Z]{2,}\b)"), row, "a")
    };
    sub(
        re!(r"(?<![A-Za-z'’])([A-Z]{2,})((?:['’]?s)?)(?![A-Za-z])"),
        &row,
        |m, before, after| {
            let (word, tail) = (g(m, 1), g(m, 2));
            let team = || {
                has(
                    re!(r"\A\s(?:department|team|support|staff|guy|manager|job|work|company|services?)\b"),
                    after,
                ) || has(re!(r"\b(?:in|of)\s\n?\z"), before)
            };
            let spelled = SPELLED.contains(&word);
            let spell = match word {
                "IT" if !team() => false,
                "WHO" => has(re!(r"\b[Tt]he\s\n?\z"), before),
                "US" => !loud,
                _ if loud => spelled,
                _ => spelled || word.len() < 4 && !WORDS.contains(&word) || !sayable(word),
            };
            if spell {
                return initials(word) + if tail.is_empty() { "" } else { "'s" };
            }
            if loud {
                return g(m, 0).into();
            }
            if NAMES.contains(&word) {
                return format!("{word}{tail}");
            }
            word.to_ascii_lowercase() + tail
        },
    )
}

/// Spell initials. Words written in capitals for emphasis stay words.
fn capitals(text: &str) -> String {
    let text = sub(
        re!(r"\b(?:[A-Z]\.\s?){1,}[A-Z]\.(?!\w)|\b(?:[A-Z]\.)+[A-Z]\b"),
        text,
        |m, _, after| {
            let letters: String = g(m, 0).chars().filter(char::is_ascii_uppercase).collect();
            initials(&letters) + if g(m, 0).ends_with('.') { stop(after) } else { "" }
        },
    );
    let text = sub(
        re!(r"(?<![A-Z] )\b([A-HJ-Z])\.(?=\s([A-Z][a-z]+))"),
        &text,
        |m, _, _| g(m, if STARTERS.contains(&g(m, 2)) { 0 } else { 1 }).into(),
    );
    let text = sub(re!(r"\b[A-Z]+['’](?:T|RE|VE|LL|M|D)\b"), &text, |m, _, _| {
        let lower = g(m, 0).to_ascii_lowercase();
        if g(m, 0).starts_with('I') {
            format!("I{}", &lower[1..])
        } else {
            lower
        }
    });
    text.split('\n').map(loud_row).collect::<Vec<_>>().join("\n")
}

/// Whether capitals can be read as a word. NATO can, USSR cannot.
fn sayable(word: &str) -> bool {
    let vowel = |r: &str| "AEIOUY".contains(&r[..1]);
    let runs = all(re!("[AEIOUY]+|[^AEIOUY]+"), word);
    let vowels: Vec<_> = runs.iter().copied().filter(|r| vowel(r)).collect();
    if vowels.is_empty() || vowels.iter().any(|r| has(re!("AA|II|UU|IA[AEIOU]|AO"), r)) {
        return false;
    }
    let edge = |r: &str| {
        if vowels.contains(&r) {
            String::new()
        } else {
            r.to_owned()
        }
    };
    let (mut first, last) = (edge(runs[0]), edge(runs[runs.len() - 1]));
    if !vowels[0].contains('Y') && first.ends_with('Q') {
        first.push('U');
    }
    ONSETS.contains(&first.as_str()) && CODAS.contains(&last.as_str()) && runs.iter().all(|r| r.len() < 5)
}

fn leftovers(text: &str) -> String {
    let text = sub(
        re!(r"(?i)\b(he|she|him|her|his|hers|yes|no)/(he|she|him|her|his|hers|yes|no)\b"),
        text,
        |m, _, _| format!("{} or {}", g(m, 1), g(m, 2)),
    );
    let text = put(re!(r"(?<=\w)\s/\s(?=\w)"), &text, ", ");
    let text = sub(
        re!(r"(?m)[ \t]*\(\s*([^()\n]*?)\s*\)(?=[ \t]*([.,!?;:]|$)?)"),
        &text,
        |m, _, after| {
            if !g(m, 1).bytes().any(|c| c.is_ascii_alphabetic()) {
                return String::new();
            }
            format!(
                ", {}{}",
                g(m, 1),
                if m.get(2).is_some() || after.is_empty() {
                    ""
                } else {
                    ","
                }
            )
        },
    );
    let text = put(re!(r"[()]"), &text, " ");
    let text = put(re!(r"(?<=[A-Za-z])\.(?=[a-z])"), &text, " dot ");
    // Leave dashes, quotes and underscores between words for the next step.
    let mut plain = String::with_capacity(text.len());
    let mut buffer = [0; 4];
    for c in text.chars() {
        match get(SYMBOLS, c.encode_utf8(&mut buffer)) {
            Some(said) if c != '_' => plain.push_str(said),
            _ => plain.push(c),
        }
    }
    let text = put(re!(r"[\$£€¥₹¢]"), &plain, " ");
    put(re!(r"(?<!-)-(?!-)(?=[A-Za-z])(?<![A-Za-z]-)"), &text, " ")
}

/// Return the text as it should be spoken. Text with nothing to change is returned as given.
pub(crate) fn prepare(original: &str) -> String {
    let mut text = original.to_owned();
    for step in [
        characters, layout, web, runs, states, shortened, iso_dates, phones, dates, times, money, slashes, amounts,
        romans, numbers, capitals, leftovers,
    ] {
        text = step(&text);
    }
    if text == original.replace("\r\n", "\n").replace('\r', "\n") {
        return original.to_owned();
    }
    let text = put(re!(r"[ \t]+"), &text, " ");
    let text = sub(re!(r"\s+([.,!?;:])"), &text, |m, _, _| {
        g(m, usize::from(!g(m, 0).contains('\n'))).into()
    });
    let text = put(re!(r",(?:\s*,)+"), &text, ",");
    let text = put(re!(r"(?m)^[ ,;:]+"), &text, "");
    sub(re!(r",\s*([.!?;:])"), &text, |m, _, _| g(m, 1).into())
}

/// Undo hard-wrapped lines and book typography that is not spoken.
pub(crate) fn tidy(text: &str) -> Vec<String> {
    let text = put(re!(r"\s*(?:—|--+|–(?=\D))\s*"), &text.replace('\r', ""), ", ");
    let text = text.replace('_', "").replace('…', ".");
    let text = sub(re!(r",\s*([,.!?;:])"), &text, |m, _, _| g(m, 1).into());
    let mut blocks = Vec::new();
    let mut last = 0;
    let breaks: Vec<_> = re!(r"\n\s*\n")
        .find_iter(&text)
        .map_while(Result::ok)
        .map(|m| (m.start(), m.end()))
        .collect();
    for (start, end) in breaks.into_iter().chain([(text.len(), text.len())]) {
        let lines: Vec<_> = text[last..start]
            .split('\n')
            .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
            .filter(|s| !s.is_empty())
            .collect();
        last = end;
        let long = lines.iter().rev().skip(1).filter(|s| s.chars().count() > 45).count();
        if lines.len() > 1 && long * 2 > lines.len() - 1 {
            blocks.push(lines.join(" "));
        } else {
            blocks.extend(lines);
        }
    }
    blocks.retain(|b| b.bytes().any(|c| c.is_ascii_alphanumeric()));
    blocks
}

/// Give text that runs on without a sentence end a place to stop.
pub(crate) fn blocks(block: &str) -> Vec<String> {
    let size = |s: &str| s.chars().count();
    let mut found = Vec::new();
    let mut parts = Vec::new();
    if size(block) > 1000 {
        let mut last = 0;
        for m in re!(r"(?<=[.!?])\s+").find_iter(block).map_while(Result::ok) {
            parts.push(&block[last..m.start()]);
            last = m.end();
        }
        parts.push(&block[last..]);
    } else {
        parts.push(block);
    }
    for part in parts {
        let mut chars: Vec<char> = part.chars().collect();
        while chars.len() > 1000 {
            let comma = (300..=898)
                .rev()
                .find(|&i| chars[i] == ',' && chars[i + 1] == ' ')
                .map(|i| i + 1);
            let cut = comma
                .or_else(|| (300..900).rev().find(|&i| chars[i] == ' '))
                .unwrap_or(900);
            found.push(chars[..cut].iter().collect());
            let rest: String = chars[cut..].iter().collect();
            chars = rest.trim().chars().collect();
        }
        let rest: String = chars.into_iter().collect();
        if rest.bytes().any(|c| c.is_ascii_alphabetic()) {
            found.push(rest);
        }
    }
    found
}

/// Keep the words and drop whatever could not be read.
pub(crate) fn words_only(text: &str) -> String {
    let text = put(re!(r"[^A-Za-z,.!?' ]+|\b'|'\b"), text, " ");
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A single capital other than A or I is always a letter name, as in "John F Kennedy".
pub(crate) fn is_letter_name(word: &str, previous: Option<&str>, after: &str) -> bool {
    match word {
        "A" => {
            has(re!(r"\A(?:[.,!?;:]|\s*\z|\s(?:plus|minus)\b)"), after)
                || previous.is_some_and(|p| LETTERED.contains(&p.to_ascii_lowercase().as_str()))
        }
        "I" => false,
        w => w.len() == 1 && w.as_bytes()[0].is_ascii_uppercase(),
    }
}

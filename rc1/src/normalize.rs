//! Shared English number, symbol and abbreviation expansion.
pub(crate) const SMALL: [&str; 20] = [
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
pub(crate) const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
pub(crate) const INITIALS: &str = "AI API AWS CA CD CI CLI CPU CSV DNS GPU HTTP HTTPS IAM IDE IP SDK SQL SSH URL US USB UTF VPC VS XML HTML CSS UI UX IO OS PDF PC TCP UDP TLS SSL CDN ID JS TS ML TTS JSONL RSA";
pub(crate) const MONTHS: &str =
    "january february march april may june july august september october november december";

pub(crate) fn cardinal(n: u128) -> String {
    if n < 20 {
        return SMALL[n as usize].to_owned();
    }
    if n < 100 {
        let mut words = TENS[(n / 10) as usize].to_owned();
        if n % 10 != 0 {
            words.push(' ');
            words.push_str(SMALL[(n % 10) as usize]);
        }
        return words;
    }
    for (scale, unit) in [
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
        (100, "hundred"),
    ] {
        if n >= scale {
            let mut words = format!("{} {unit}", cardinal(n / scale));
            if n % scale != 0 {
                words.push(' ');
                words.push_str(&cardinal(n % scale));
            }
            return words;
        }
    }
    unreachable!()
}

pub(crate) fn ordinal(n: u128) -> String {
    let mut words = cardinal(n);
    let last = words.rfind(' ').map_or(0, |i| i + 1);
    let ending = match &words[last..] {
        "one" => "first",
        "two" => "second",
        "three" => "third",
        "five" => "fifth",
        "eight" => "eighth",
        "nine" => "ninth",
        "twelve" => "twelfth",
        word if word.ends_with('y') => {
            words.pop();
            words.push_str("ieth");
            return words;
        }
        _ => {
            words.push_str("th");
            return words;
        }
    };
    words.replace_range(last.., ending);
    words
}

pub(crate) fn parse_int(s: &str) -> Result<u128, String> {
    s.parse().map_err(|_| format!("invalid number {s:?}"))
}

pub(crate) fn digits(s: &str) -> Result<String, String> {
    if !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid decimal".into());
    }
    Ok(s.bytes()
        .map(|b| SMALL[(b - b'0') as usize])
        .collect::<Vec<_>>()
        .join(" "))
}

pub(crate) fn number(value: &str, previous: &str) -> Result<String, String> {
    if value.len() > 32 {
        return Err("split unusually long numbers".into());
    }
    if let Some((hour, minute)) = value.split_once(':') {
        let (h, m) = (parse_int(hour)?, parse_int(minute)?);
        if h > 23 || m > 59 {
            return Err("invalid time".into());
        }
        let suffix = match m {
            0 => "o'clock".into(),
            1..=9 => format!("oh {}", cardinal(m)),
            _ => cardinal(m),
        };
        return Ok(format!("{} {suffix}", cardinal(h)));
    }
    if let Some(amount) = value.strip_prefix('$') {
        let (whole, cents) = amount.split_once('.').unwrap_or((amount, ""));
        if cents.len() > 2 {
            return Err("invalid dollar amount".into());
        }
        let (d, c) = (parse_int(whole)?, parse_int(&format!("{cents:0<2}"))?);
        let mut words = format!("{} dollar{}", cardinal(d), if d == 1 { "" } else { "s" });
        if c > 0 {
            words.push_str(&format!(
                " and {} cent{}",
                cardinal(c),
                if c == 1 { "" } else { "s" }
            ));
        }
        return Ok(words);
    }
    if let Some((a, b)) = value.split_once('.') {
        return Ok(format!("{} point {}", cardinal(parse_int(a)?), digits(b)?));
    }
    let integer = value.trim_end_matches(|c: char| c.is_ascii_lowercase());
    if integer != value
        || MONTHS
            .split_whitespace()
            .any(|m| previous.eq_ignore_ascii_case(m))
    {
        return Ok(ordinal(parse_int(integer)?));
    }
    match value {
        "404" => Ok("four oh four".into()),
        "8080" => Ok("eighty eighty".into()),
        s if s.len() > 12 || (s.len() > 1 && s.starts_with('0')) => digits(s),
        s => Ok(cardinal(parse_int(s)?)),
    }
}

// Fold common English compatibility forms before scanning ASCII tokens.
pub(crate) fn clean(text: &str) -> Result<String, String> {
    let mut folded = String::new();
    for c in text.chars() {
        match c {
            '’' | '‘' => folded.push('\''),
            '“' | '”' => folded.push('"'),
            '—' => folded.push(','),
            '–' | '−' => folded.push('-'),
            '…' => folded.push_str("..."),
            'ﬀ' => folded.push_str("ff"),
            'ﬁ' => folded.push_str("fi"),
            'ﬂ' => folded.push_str("fl"),
            'ﬃ' => folded.push_str("ffi"),
            'ﬄ' => folded.push_str("ffl"),
            'ﬅ' | 'ﬆ' => folded.push_str("st"),
            '！'..='～' => folded.push((c as u32 - 0xfee0) as u8 as char),
            '²' => folded.push('2'),
            '³' => folded.push('3'),
            '¹' => folded.push('1'),
            '⁰'..='⁹' if c.is_numeric() => folded.push((c as u32 - 0x2070) as u8 as char),
            '₀'..='₉' => folded.push((c as u32 - 0x2080) as u8 as char),
            c if c.is_ascii() => folded.push(c),
            c if c.is_whitespace() => folded.push(' '),
            _ => return Err(format!("unsupported symbol {c:?}")),
        }
    }
    let mut cleaned = String::new();
    for (i, c) in folded.bytes().enumerate() {
        if c == b','
            && i > 0
            && folded.as_bytes()[i - 1].is_ascii_digit()
            && folded.as_bytes()[i + 1..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .count()
                == 3
        {
            continue;
        }
        cleaned.push(c as char);
    }
    let text = cleaned.replace("UTF-8", "U T F eight");
    if text.trim().is_empty() || text.len() > 1200 {
        return Err("expected a short English sentence".into());
    }
    let bytes = text.as_bytes();
    Ok(bytes
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            if c == b'-'
                && i > 0
                && bytes[i - 1].is_ascii_alphabetic()
                && bytes.get(i + 1).is_some_and(u8::is_ascii_alphabetic)
            {
                ' '
            } else {
                c as char
            }
        })
        .collect())
}

// Consume one token with the same precedence as the ordered alternatives in TOKEN.
pub(crate) fn token_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    for special in ["C++", "C#", "CI/CD", ".NET", "--", "!=", "==", "<=", ">="] {
        if text.starts_with(special) {
            return special.len();
        }
    }
    let digit = |i: usize| bytes.get(i).is_some_and(u8::is_ascii_digit);
    let letter = |i: usize| bytes.get(i).is_some_and(u8::is_ascii_alphabetic);
    if digit(0) || (bytes[0] == b'$' && digit(1)) {
        let mut i = usize::from(bytes[0] == b'$');
        while digit(i) {
            i += 1;
        }
        if digit(0) && i <= 2 && bytes.get(i) == Some(&b':') && digit(i + 1) && digit(i + 2) {
            return i + 3;
        }
        if bytes.get(i) == Some(&b'.') && digit(i + 1) {
            i += 1;
            while digit(i) {
                i += 1;
            }
        }
        if ["st", "nd", "rd", "th"]
            .iter()
            .any(|suffix| text[i..].starts_with(suffix))
        {
            i += 2;
        }
        return i;
    }
    if letter(0) {
        let mut i = 1;
        while letter(i) || (bytes.get(i) == Some(&b'\'') && letter(i + 1)) {
            i += 1;
        }
        while digit(i) {
            i += 1;
        }
        return i;
    }
    1
}

pub(crate) fn initials(word: &str) -> String {
    word.chars()
        .map(|c| c.to_ascii_uppercase().to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

pub(crate) fn term(word: &str) -> Option<&'static str> {
    Some(match word {
        "C++" => "C plus plus",
        "C#" => "C sharp",
        ".NET" => "dot net",
        "S3" => "S three",
        "EC2" => "E C two",
        "GB" => "gigabytes",
        "MB" => "megabytes",
        "KB" => "kilobytes",
        "CI/CD" => "C I C D",
        "isReady" => "is ready",
        "kubectl" => "kube control",
        "oneline" => "one line",
        "OAuth" => "oh auth",
        "README" => "read me",
        "GovCloud" => "gov cloud",
        "PNG" => "P N G",
        "JSON" => "json",
        "SAML" => "saml",
        "YAML" => "yaml",
        "PIN" => "pin",
        "UTF-8" => "U T F eight",
        "SQL" => "S Q L",
        _ => return None,
    })
}

pub(crate) fn normalize(input: &str) -> Result<Vec<String>, String> {
    let text = clean(input)?;
    let mut tail = text.as_str();
    let mut out: Vec<String> = Vec::new();
    loop {
        tail = tail.trim_start();
        if tail.is_empty() {
            break;
        }
        let (word, after) = tail.split_at(token_len(tail));
        let previous = out.last().map_or("", String::as_str);
        if let Some(expansion) = term(word) {
            out.extend(expansion.split_whitespace().map(str::to_owned));
            tail = after;
            continue;
        }
        let expansion = match word {
            "." if after
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_alphanumeric) =>
            {
                "dot"
            }
            "." | "," | "?" | "!" => word,
            ";" => ",",
            "\"" | "'" | "(" | ")" | "[" | "]" | "\x60" => "",
            "/" if text[..text.len() - tail.len()].ends_with(' ') && after.starts_with(' ') => {
                "divided by"
            }
            "-" if after.as_bytes().first().is_some_and(u8::is_ascii_digit) => "minus",
            "--" => "dash dash",
            "-" => "dash",
            "!=" => "is not equal to",
            "<" => "less than",
            ">" => "greater than",
            "==" | "=" => "equals",
            "/" => "slash",
            "\\" => "backslash",
            "_" => "underscore",
            "+" => "plus",
            "&" => "and",
            "%" => "percent",
            "@" => "at",
            "#" => "hash",
            ":" => "colon",
            "*" => "times",
            "<=" => "less than or equal to",
            ">=" => "greater than or equal to",
            "a" if ["!=", "==", "<", ">"]
                .iter()
                .any(|op| after.trim_start().starts_with(op)) =>
            {
                "A"
            }
            "A" if !matches!(
                previous.to_ascii_lowercase().as_str(),
                "press" | "letter" | "type" | "key" | "option"
            ) =>
            {
                "a"
            }
            _ => {
                let expanded = if word.as_bytes()[0].is_ascii_digit() || word.starts_with('$') {
                    number(word, previous)?
                } else if INITIALS.split_whitespace().any(|s| s == word) {
                    initials(word)
                } else if word.as_bytes()[0].is_ascii_alphabetic() {
                    let prefix = word.trim_end_matches(|c: char| c.is_ascii_digit());
                    if prefix != word {
                        if prefix.contains('\'') {
                            return Err("unsupported alphanumeric word".into());
                        }
                        let stem = if prefix.len() <= 3 {
                            initials(prefix)
                        } else {
                            prefix.to_ascii_lowercase()
                        };
                        format!("{} {}", stem, cardinal(parse_int(&word[prefix.len()..])?))
                    } else if word.len() == 1 {
                        word.into()
                    } else {
                        word.to_ascii_lowercase()
                    }
                } else {
                    return Err(format!("unsupported symbol {word:?}"));
                };
                out.extend(expanded.split_whitespace().map(str::to_owned));
                tail = after;
                continue;
            }
        };
        out.extend(expansion.split_whitespace().map(str::to_owned));
        tail = after;
    }
    if !out.iter().any(|w| w.as_bytes()[0].is_ascii_alphabetic()) {
        return Err("sentence has no speakable tokens".into());
    }
    Ok(out)
}

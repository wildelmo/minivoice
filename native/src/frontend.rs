//! Native counterpart of normalize.py, phonemes.py, expanded.py and english3.py.
use std::collections::HashMap;

const SMALL: [&str; 20] = [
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
const INITIALS: &str = "AI API AWS CA CD CI CLI CPU CSV DNS GPU HTTP HTTPS IAM IDE IP SDK SQL SSH URL US USB UTF VPC VS XML HTML CSS UI UX IO OS PDF PC TCP UDP TLS SSL CDN ID JS TS ML TTS JSONL RSA";
const MONTHS: &str =
    "january february march april may june july august september october november december";

fn cardinal(n: u128) -> String {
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

fn ordinal(n: u128) -> String {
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

fn parse_int(s: &str) -> Result<u128, String> {
    s.parse().map_err(|_| format!("invalid number {s:?}"))
}

fn digits(s: &str) -> Result<String, String> {
    if !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid decimal".into());
    }
    Ok(s.bytes()
        .map(|b| SMALL[(b - b'0') as usize])
        .collect::<Vec<_>>()
        .join(" "))
}

fn number(value: &str, previous: &str) -> Result<String, String> {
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
fn clean(text: &str) -> Result<String, String> {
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
fn token_len(text: &str) -> usize {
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

fn initials(word: &str) -> String {
    word.chars()
        .map(|c| c.to_ascii_uppercase().to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn normalize(input: &str) -> Result<Vec<String>, String> {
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
        let expansion = match word {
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

// Apply a rule to whole words before the original scanner loses punctuation and spacing.
// A comma can also introduce a year immediately after a day number.
fn rewrite_words(text: &str, rule: impl Fn(&str) -> Option<(usize, String)>) -> String {
    let word_char = |c: char| c.is_alphanumeric() || c == '_';
    let mut result = String::with_capacity(text.len());
    let mut copied = 0;
    for (start, c) in text.char_indices() {
        if start < copied || (c != ',' && text[..start].ends_with(word_char)) {
            continue;
        }
        if let Some((len, replacement)) = rule(&text[start..]) {
            let end = start + len;
            if !text[end..].starts_with(word_char) {
                result.push_str(&text[copied..start]);
                result.push_str(&replacement);
                copied = end;
            }
        }
    }
    result.push_str(&text[copied..]);
    result
}

fn normalize_expanded(input: &str) -> Result<Vec<String>, String> {
    let text = input
        .replace("&&", " double ampersand ")
        .replace("../", " dot dot slash ");
    // One digit after the colon denotes a ratio. Two digits still go to the clock rules.
    let text = rewrite_words(&text, |tail| {
        let bytes = tail.as_bytes();
        let n = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
        if n > 0 && bytes.get(n) == Some(&b':') && bytes.get(n + 1).is_some_and(u8::is_ascii_digit)
        {
            Some((n + 2, format!("{} to {}", &tail[..n], bytes[n + 1] as char)))
        } else {
            None
        }
    });
    let text = rewrite_words(&text, |tail| {
        for (phrase, spoken) in [
            ("Node.js", "Node J S"),
            ("port 443", "port four forty three"),
            ("port is 443", "port is four forty three"),
        ] {
            if tail
                .get(..phrase.len())
                .is_some_and(|s| s.eq_ignore_ascii_case(phrase))
            {
                return Some((phrase.len(), spoken.to_owned()));
            }
        }
        for prefix in ["in ", "since ", "until ", "during ", ", "] {
            let n = prefix.len();
            if tail
                .get(..n)
                .is_some_and(|s| s.eq_ignore_ascii_case(prefix))
                && matches!(
                    tail.as_bytes().get(n..n + 4),
                    Some([b'2', b'0', b'1'..=b'3', b'0'..=b'9'])
                )
            {
                return Some((
                    n + 4,
                    format!("{}twenty {}", &tail[..n], &tail[n + 2..n + 4]),
                ));
            }
        }
        None
    });
    normalize(&text)
}

fn phrase_len(text: &str, phrase: &str, exact_case: bool) -> Option<usize> {
    let mut tail = text;
    for (i, part) in phrase.split_ascii_whitespace().enumerate() {
        if i != 0 {
            let next = tail.trim_start();
            if next.len() == tail.len() {
                return None;
            }
            tail = next;
        }
        let prefix = tail.get(..part.len())?;
        if prefix != part && (exact_case || !prefix.eq_ignore_ascii_case(part)) {
            return None;
        }
        tail = &tail[part.len()..];
    }
    Some(text.len() - tail.len())
}

fn normalize_english3(input: &str) -> Result<Vec<String>, String> {
    let text = rewrite_words(input, |tail| {
        // Match uppercase spaced initialisms before the ordinary article rule for A.
        for (phrase, written) in [("A P I", "API"), ("A W S", "AWS"), ("A I", "AI")] {
            if let Some(n) = phrase_len(tail, phrase, true) {
                return Some((n, written.to_owned()));
            }
        }
        for (phrase, spoken) in [
            ("GraphQL", "graph Q L"),
            ("OpenID", "open I D"),
            ("Ctrl", "control"),
            ("post gress Q L", "PostgreSQL"),
            ("engine X", "Nginx"),
        ] {
            if let Some(n) = phrase_len(tail, phrase, false) {
                return Some((n, spoken.to_owned()));
            }
        }
        for term in ["ci/cd", "npm", "pwd", "utc", "csv", "md", "png", "cd", "ci"] {
            if tail
                .get(..term.len())
                .is_some_and(|s| s.eq_ignore_ascii_case(term))
                && !tail[term.len()..].starts_with(|c: char| c.is_alphanumeric() || c == '_')
            {
                return Some((term.len(), initials(&term.replace('/', ""))));
            }
        }
        None
    });
    normalize_expanded(&text)
}

// The first six IDs are padding, the word boundary, and . , ! ?
const CONSONANTS: [&str; 24] = [
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH", "T",
    "TH", "V", "W", "Y", "Z", "ZH",
];
const VOWELS: [&str; 15] = [
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
];
const VOWEL_START: usize = 6 + CONSONANTS.len();
const LETTERS: [&str; 26] = [
    "EY1",
    "B IY1",
    "S IY1",
    "D IY1",
    "IY1",
    "EH1 F",
    "JH IY1",
    "EY1 CH",
    "AY1",
    "JH EY1",
    "K EY1",
    "EH1 L",
    "EH1 M",
    "EH1 N",
    "OW1",
    "P IY1",
    "K Y UW1",
    "AA1 R",
    "EH1 S",
    "T IY1",
    "Y UW1",
    "V IY1",
    "D AH1 B AH0 L Y UW0",
    "EH1 K S",
    "W AY1",
    "Z IY1",
];
const SINGLE: [&str; 26] = [
    "AE", "B", "K", "D", "EH", "F", "G", "HH", "IH", "JH", "K", "L", "M", "N", "AA", "P", "K", "R",
    "S", "T", "AH", "V", "W", "K S", "Y", "Z",
];
const DIGRAPHS: &[(&str, &str)] = &[
    ("tion", "SH AH N"),
    ("sion", "ZH AH N"),
    ("tch", "CH"),
    ("igh", "AY"),
    ("dge", "JH"),
    ("ch", "CH"),
    ("sh", "SH"),
    ("th", "TH"),
    ("ng", "NG"),
    ("ph", "F"),
    ("ck", "K"),
    ("wh", "W"),
    ("qu", "K W"),
    ("ee", "IY"),
    ("ea", "IY"),
    ("oo", "UW"),
    ("ai", "EY"),
    ("ay", "EY"),
    ("oa", "OW"),
    ("ow", "AW"),
    ("ou", "AW"),
    ("oi", "OY"),
    ("oy", "OY"),
    ("au", "AO"),
    ("aw", "AO"),
    ("ar", "AA R"),
    ("or", "AO R"),
    ("er", "ER"),
    ("ir", "ER"),
    ("ur", "ER"),
];

fn phone_id(phone: &str) -> Option<usize> {
    if let Some(idx) = CONSONANTS.iter().position(|&s| s == phone) {
        return Some(6 + idx);
    }
    if !matches!(phone.as_bytes().last(), Some(b'0'..=b'2')) {
        return None;
    }
    let (vowel, stress) = phone.split_at(phone.len() - 1);
    VOWELS
        .iter()
        .position(|&s| s == vowel)
        .map(|i| VOWEL_START + 3 * i + (stress.as_bytes()[0] - b'0') as usize)
}

type Lexicon<'a> = HashMap<&'a str, Vec<usize>>;

fn parse_lexicon(text: &str) -> Result<Lexicon<'_>, String> {
    let mut dict = HashMap::new();
    for (i, line) in text.lines().enumerate() {
        let mut fields = line.split_whitespace();
        let word = fields.next().unwrap_or_default();
        let valid = word
            .split('\'')
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_lowercase()));
        let ids = fields
            .map(phone_id)
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default();
        if !valid || ids.is_empty() || dict.insert(word, ids).is_some() {
            return Err(format!(
                "invalid or duplicate pronunciation on line {} for {word:?}",
                i + 1
            ));
        }
    }
    if dict.is_empty() {
        return Err("missing English dictionary".into());
    }
    Ok(dict)
}

fn fixed(phones: &str) -> Vec<usize> {
    phones
        .split_whitespace()
        .map(|p| phone_id(p).expect("valid internal phone"))
        .collect()
}

fn letter(c: u8) -> Vec<usize> {
    fixed(LETTERS[(c.to_ascii_lowercase() - b'a') as usize])
}

fn inflect(base: &[usize], ending: &str) -> Vec<usize> {
    let last = CONSONANTS
        .get(base[base.len() - 1] - 6)
        .copied()
        .unwrap_or("");
    let syllable = match ending {
        "ed" => match last {
            "T" | "D" => "IH0 D",
            "P" | "K" | "F" | "S" | "SH" | "CH" | "TH" => "T",
            _ => "D",
        },
        "ing" => "IH0 NG",
        _ => match last {
            "S" | "Z" | "SH" | "CH" | "ZH" | "JH" => "IH0 Z",
            "P" | "T" | "K" | "F" | "TH" => "S",
            _ => "Z",
        },
    };
    let mut result = base.to_vec();
    result.extend(fixed(syllable));
    result
}

fn spell(token: &str) -> Vec<usize> {
    let letters = token.replace('\'', "");
    let mut word = letters.as_str();
    if word.starts_with("kn") || word.starts_with("wr") || word.starts_with("gn") {
        word = &word[1..];
    }
    word = word
        .strip_suffix("mb")
        .map_or(word, |_| &word[..word.len() - 1]);
    let mut stressed = false;
    let mut phones = Vec::new();
    let mut tail = word;
    while !tail.is_empty() {
        let value = if let Some(&(key, p)) = DIGRAPHS.iter().find(|(key, _)| tail.starts_with(key))
        {
            tail = &tail[key.len()..];
            p
        } else {
            let c = tail.as_bytes()[0];
            let next = tail.as_bytes().get(1).copied();
            if tail == "e" && stressed {
                break;
            }
            let mut p = SINGLE[(c - b'a') as usize];
            if c == b'c' && matches!(next, Some(b'e' | b'i' | b'y')) {
                p = "S";
            }
            if tail == "y" {
                p = "IY";
            }
            if tail.len() == 3 && tail.ends_with('e') && !b"aeiou".contains(&tail.as_bytes()[1]) {
                p = match c {
                    b'a' => "EY",
                    b'e' => "IY",
                    b'i' => "AY",
                    b'o' => "OW",
                    b'u' => "UW",
                    _ => p,
                };
            }
            let step = if next == Some(c) && !b"aeiou".contains(&c) {
                2
            } else {
                1
            };
            tail = &tail[step..];
            p
        };
        for phone in value.split_whitespace() {
            if let Some(index) = VOWELS.iter().position(|&v| v == phone) {
                phones.push(VOWEL_START + 3 * index + usize::from(!stressed));
                stressed = true;
            } else {
                phones.push(phone_id(phone).expect("valid spelling rule"));
            }
        }
    }
    if !stressed {
        return word.bytes().flat_map(letter).collect();
    }
    phones
}

fn context_english3(words: &[String], i: usize) -> Option<&'static str> {
    let left = words[..i].last().map_or("", String::as_str);
    let right = words.get(i + 1).map_or("", String::as_str);
    let determiner = |w: &str| {
        matches!(
            w,
            "a" | "an" | "the" | "my" | "our" | "your" | "its" | "this" | "that" | "their"
        )
    };
    let verb_left = matches!(
        left,
        "to" | "can"
            | "could"
            | "will"
            | "would"
            | "should"
            | "must"
            | "please"
            | "let's"
            | "I"
            | "we"
            | "you"
            | "they"
            | "we'll"
            | "i'll"
    );
    match words[i].as_str() {
        "record" if verb_left => Some("R IH0 K AO1 R D"),
        "read" if left.ends_with("'ve") => Some("R EH1 D"),
        "close"
            if matches!(right, "enough" | "view" | "look")
                || matches!(left, "get" | "stay" | "too")
                || (left == "that" && matches!(right, "" | "." | "?" | "!" | ","))
                || (right == "up" && determiner(left)) =>
        {
            Some("K L OW1 S")
        }
        "export" if determiner(left) || matches!(left, "current" | "last" | "next") => {
            Some("EH1 K S P AO2 R T")
        }
        "estimate" if verb_left || determiner(right) => Some("EH1 S T AH0 M EY2 T"),
        "separate"
            if verb_left
                || determiner(right)
                || (i >= 3
                    && matches!(words[i - 3].as_str(), "as" | "when")
                    && determiner(&words[i - 2])) =>
        {
            Some("S EH1 P ER0 EY2 T")
        }
        _ => None,
    }
}

fn pronounce(
    words: &[String],
    i: usize,
    dict: &Lexicon<'_>,
    extra: Option<&Lexicon<'_>>,
    additions: Option<&Lexicon<'_>>,
) -> Vec<usize> {
    let token = words[i].as_str();
    if additions.is_some() {
        if let Some(phones) = context_english3(words, i) {
            return fixed(phones);
        }
    }
    if token.len() == 1 && token != "a" {
        return letter(token.as_bytes()[0]);
    }
    let left = words[..i]
        .last()
        .map_or(String::new(), |s| s.to_ascii_lowercase());
    let right = words
        .get(i + 1)
        .map_or(String::new(), |s| s.to_ascii_lowercase());
    let (left, right) = (left.as_str(), right.as_str());
    match token {
        "read"
            if matches!(left, "have" | "had" | "has" | "already")
                || words[i + 1..].iter().take(5).any(|s| s == "yesterday") =>
        {
            return fixed("R EH1 D")
        }
        "project" if matches!(left, "to" | "can" | "will" | "we'll") => {
            return fixed("P R AH0 JH EH1 K T")
        }
        "record" => {
            return fixed(
                if matches!(left, "to" | "will" | "we'll" | "can" | "please" | "") {
                    "R IH0 K AO1 R D"
                } else {
                    "R EH1 K ER0 D"
                },
            )
        }
        "live" => {
            return fixed(
                if matches!(right, "demo" | "preview" | "stream" | "show" | "video")
                    || (extra.is_some()
                        && matches!(left, "went" | "go" | "goes" | "going" | "streaming"))
                {
                    "L AY1 V"
                } else {
                    "L IH1 V"
                },
            )
        }
        "close" => {
            return fixed(if matches!(right, "to" | "attention" | "call" | "friend") {
                "K L OW1 S"
            } else {
                "K L OW1 Z"
            })
        }
        "use" if matches!(left, "a" | "the" | "in" | "its") => return fixed("Y UW1 S"),
        "the" if dict.get(right).is_some_and(|p| p[0] >= VOWEL_START) => return fixed("DH IY0"),
        _ => {}
    }
    if let Some(base) = dict.get(token) {
        return base.clone();
    }
    for ending in ["'s", "ing", "ed", "s", "es"] {
        let Some(stem) = token.strip_suffix(ending) else {
            continue;
        };
        if let Some(base) = dict.get(stem) {
            return inflect(base, ending);
        }
        if matches!(ending, "ed" | "ing") {
            if let Some(base) = dict.get(format!("{stem}e").as_str()) {
                return inflect(base, ending);
            }
            let bytes = stem.as_bytes();
            if stem.len() > 1 && bytes[stem.len() - 1] == bytes[stem.len() - 2] {
                if let Some(base) = dict.get(&stem[..stem.len() - 1]) {
                    return inflect(base, ending);
                }
            }
        }
    }
    // Supplement only words that would have reached the spelling fallback. The original
    // dictionary alone drives neighbor context, stem lookup and suffix pronunciation.
    if let Some(phones) = extra.and_then(|d| d.get(token)) {
        return phones.clone();
    }
    if let Some(new) = additions {
        let alias = match token {
            "sammul" | "sammel" => dict.get("saml"),
            "jason" => dict.get("json"),
            "yammel" => dict.get("yaml"),
            _ => None,
        };
        if let Some(phones) = alias.or_else(|| new.get(token)) {
            return phones.clone();
        }
    }
    spell(token)
}

/// Convert an English utterance to the model's exact sequence of phone and boundary IDs.
pub fn tokenize(text: &str, lexicon: &str) -> Result<Vec<usize>, String> {
    let words = normalize(text)?;
    let dict = parse_lexicon(lexicon)?;
    Ok(phone_ids(&words, &dict, None, None))
}

fn parse_supplement<'a>(extra: &'a str, dict: &Lexicon<'_>) -> Result<Lexicon<'a>, String> {
    let supplement = if extra.is_empty() {
        Lexicon::new()
    } else {
        parse_lexicon(extra)?
    };
    if let Some(word) = supplement.keys().find(|word| dict.contains_key(**word)) {
        return Err(format!("supplementary pronunciation duplicates {word:?}"));
    }
    Ok(supplement)
}

/// Convert a script using the expanded English rules and supplemental pronunciations.
pub fn tokenize_expanded(text: &str, lexicon: &str, extra: &str) -> Result<Vec<usize>, String> {
    let words = normalize_expanded(text)?;
    let dict = parse_lexicon(lexicon)?;
    let supplement = parse_supplement(extra, &dict)?;
    Ok(phone_ids(&words, &dict, Some(&supplement), None))
}

/// Convert a script with phones3 contexts and its additional fallback dictionary.
pub fn tokenize_english3(
    text: &str,
    lexicon: &str,
    extra: &str,
    additions: &str,
) -> Result<Vec<usize>, String> {
    let words = normalize_english3(text)?;
    let dict = parse_lexicon(lexicon)?;
    let supplement = parse_supplement(extra, &dict)?;
    let new = parse_supplement(additions, &dict)?;
    if let Some(word) = new.keys().find(|word| supplement.contains_key(**word)) {
        return Err(format!("English pronunciation duplicates {word:?}"));
    }
    Ok(phone_ids(&words, &dict, Some(&supplement), Some(&new)))
}

fn phone_ids(
    words: &[String],
    dict: &Lexicon<'_>,
    extra: Option<&Lexicon<'_>>,
    additions: Option<&Lexicon<'_>>,
) -> Vec<usize> {
    let mut ids = Vec::new();
    let mut previous_word = false;
    for (index, word) in words.iter().enumerate() {
        if let Some(pos) = [".", ",", "!", "?"].iter().position(|&s| s == word) {
            ids.push(2 + pos);
            previous_word = false;
        } else {
            if previous_word {
                ids.push(1);
            }
            ids.extend(pronounce(words, index, dict, extra, additions));
            previous_word = true;
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_model_ids_and_boundaries() {
        let lex = "saml S AE1 M AH0 L\ngithub G IH1 T HH AH2 B";
        let ids = tokenize("SAML GitHub, SAML!?", lex).unwrap();
        assert_eq!(
            ids,
            [21, 34, 16, 36, 15, 1, 11, 58, 23, 12, 38, 6, 3, 21, 34, 16, 36, 15, 4, 5]
        );
        assert_eq!(phone_id("UW2"), Some(74));
        assert_eq!(
            tokenize("A key. Press A.", "a AH0\nkey K IY1\npress P R EH1 S").unwrap(),
            [36, 1, 14, 61, 2, 19, 20, 49, 21, 1, 55, 2]
        );
    }

    #[test]
    fn expands_numbers_and_software_terms() {
        for (raw, expected) in [
            (
                "January 21 at 8:05",
                "january twenty first at eight oh five",
            ),
            (
                "$1.05 or $1,204",
                "one dollar and five cents or one thousand two hundred four dollars",
            ),
            (
                "404 8080 007 3.12%",
                "four oh four eighty eighty zero zero seven three point one two percent",
            ),
            (
                "AWS SAML CLI --oneline",
                "A W S saml C L I dash dash one line",
            ),
            (
                "C++ C# .NET EC2 S3 CI/CD",
                "C plus plus C sharp dot net E C two S three C I C D",
            ),
            (
                "user.name UTF-8 a != b",
                "user dot name U T F eight A is not equal to b",
            ),
            ("We’ll try—then re-run.", "we'll try , then re run ."),
            (
                "2 / 3 <= -4",
                "two divided by three less than or equal to minus four",
            ),
        ] {
            assert_eq!(normalize(raw).unwrap().join(" "), expected, "{raw}");
        }
    }

    #[test]
    fn resolves_pronunciation_from_neighbors() {
        let dict = parse_lexicon("read R IY1 D\nedit EH1 D IH0 T").unwrap();
        for (raw, i, expected) in [
            ("I read the log yesterday.", 1, "R EH1 D"),
            ("Read the log.", 0, "R IY1 D"),
            ("Record a video.", 0, "R IH0 K AO1 R D"),
            ("the record", 1, "R EH1 K ER0 D"),
            ("we'll project", 1, "P R AH0 JH EH1 K T"),
            ("live preview", 0, "L AY1 V"),
            ("live in", 0, "L IH1 V"),
            ("close attention", 0, "K L OW1 S"),
            ("close it", 0, "K L OW1 Z"),
            ("in use", 1, "Y UW1 S"),
            ("the edit", 0, "DH IY0"),
        ] {
            assert_eq!(
                pronounce(&normalize(raw).unwrap(), i, &dict, None, None),
                fixed(expected),
                "{raw}"
            );
        }
    }

    #[test]
    fn inflects_known_stems_and_spells_new_words() {
        let lex = "code K OW1 D\nstop S T AA1 P\nbox B AA1 K S";
        for (raw, expected) in [
            ("coded", "K OW1 D IH0 D"),
            ("coding", "K OW1 D IH0 NG"),
            ("stopped", "S T AA1 P T"),
            ("stops", "S T AA1 P S"),
            ("boxes", "B AA1 K S IH0 Z"),
            ("code's", "K OW1 D Z"),
            ("knight", "N AY1 T"),
            ("write", "R AY1 T"),
            ("thumb", "TH AH1 M"),
            ("flurblink", "F L ER1 B L IH0 N K"),
            ("bcy", "B S IY1"),
            ("st", "EH1 S T IY1"),
        ] {
            assert_eq!(tokenize(raw, lex).unwrap(), fixed(expected), "{raw}");
        }
    }

    #[test]
    fn rejects_bad_text_and_malformed_lexicons() {
        for raw in ["", "...", "12:61", "$4.999", "λ", &"a".repeat(1300)] {
            assert!(tokenize(raw, "a AH0").is_err());
        }
        for lex in [
            "",
            "a",
            "UP AH1 P",
            "word W ER D",
            "a AH0\na AE1",
            "it's IH1 T S2",
            "a AH3",
            "a .",
        ] {
            assert!(tokenize("a", lex).is_err());
        }
    }

    #[test]
    fn expands_only_recognized_phrases_and_numbers() {
        for (raw, expected) in [
            ("16:9 at 9:04", "sixteen to nine at nine oh four"),
            (
                "12:3, 12:30, 21:0",
                "twelve to three , twelve thirty , twenty one to zero",
            ),
            (
                "Node.js && ../src",
                "node J S double ampersand dot dot slash src",
            ),
            (
                "PORT 443, Port is 443",
                "port four forty three , port is four forty three",
            ),
            ("May 14, 2024", "may fourteenth , twenty twenty four"),
            (
                "In 2024, $2024",
                "in twenty twenty four , two thousand twenty four dollars",
            ),
            (
                "Since 2010 until 2039",
                "since twenty ten until twenty thirty nine",
            ),
            ("DURING 2025", "during twenty twenty five"),
        ] {
            assert_eq!(
                normalize_expanded(raw).unwrap().join(" "),
                expected,
                "{raw}"
            );
        }
        for raw in [
            "2024",
            "$2024.56",
            "in 2009",
            "in 2040",
            "begin 2024",
            "port 4431",
            "airport 443",
            "node.jsx",
            "16:9x",
            "x16:9",
            "a & b",
        ] {
            assert_eq!(normalize_expanded(raw), normalize(raw), "{raw}");
        }
        assert!(normalize_expanded("24:00").is_err());
        assert_eq!(normalize("16:9").unwrap().join(" "), "sixteen colon nine");
    }

    #[test]
    fn expands_live_context_without_changing_the_first_frontend() {
        let base = "live L IH1 V";
        for left in ["went", "go", "goes", "going", "streaming"] {
            let text = format!("{left} live");
            assert!(tokenize(&text, base).unwrap().ends_with(&fixed("L IH1 V")));
            assert!(tokenize_expanded(&text, base, "")
                .unwrap()
                .ends_with(&fixed("L AY1 V")));
        }
        for text in ["I live here", "live demo", "my live stream", "go, live"] {
            assert_eq!(tokenize_expanded(text, base, ""), tokenize(text, base));
        }
    }

    #[test]
    fn supplement_only_replaces_spelling_guesses() {
        let base = "the DH AH0\nwalk W AO1 K";
        let extra = "eight EY1 T\nwalked D\nrecord R\nz T";
        assert_eq!(
            tokenize_expanded("eight", base, extra).unwrap(),
            fixed("EY1 T")
        );
        assert_ne!(tokenize("eight", base).unwrap(), fixed("EY1 T"));
        assert!(tokenize_expanded("the eight", base, extra)
            .unwrap()
            .starts_with(&fixed("DH AH0")));
        for raw in ["walked", "eights", "record", "z", "walk"] {
            assert_eq!(
                tokenize_expanded(raw, base, extra),
                tokenize(raw, base),
                "{raw}"
            );
        }
        for bad in ["walk L", "trial AH", "one W AH1 N\none W AH1 N"] {
            assert!(tokenize_expanded("one", base, bad).is_err());
        }
    }

    #[test]
    fn english3_recognizes_software_terms_and_spoken_variants() {
        for (text, expected) in [
            ("A GraphQL API.", "a graph Q L A P I ."),
            ("A  P\tI, A W S, A I", "A P I , A W S , A I"),
            ("OpenID and CTRL+P", "open I D and control plus P"),
            ("npm ci, CI/CD", "N P M C I , C I C D"),
            (
                "pwd, cd ../ at 8:05 UTC",
                "P W D , C D dot dot slash at eight oh five U T C",
            ),
            (
                "report.csv leaf.png README.md",
                "report dot C S V leaf dot P N G read me dot M D",
            ),
            ("post gress Q L and engine   X", "postgresql and nginx"),
        ] {
            assert_eq!(
                normalize_english3(text).unwrap().join(" "),
                expected,
                "{text}"
            );
        }
        for text in [
            "a P I",
            "A Ives",
            "engine XY",
            "CtrlX",
            "app_graphql",
            "npm2",
            "16:9",
            "Node.js",
        ] {
            assert_eq!(normalize_english3(text), normalize_expanded(text), "{text}");
        }
        assert_eq!(normalize_expanded("GraphQL").unwrap(), ["graphql"]);
    }

    #[test]
    fn english3_overrides_only_the_matching_context() {
        let base = "read R IY1 D\nexport IH0 K S P AO1 R T\nestimate EH1 S T AH0 M AH0 T\nseparate S EH1 P ER0 AH0 T";
        for (text, phones) in [
            ("Let's record", "R IH0 K AO1 R D"),
            ("We must've read", "R EH1 D"),
            ("A close view", "K L OW1 S"),
            ("That close?", "K L OW1 S"),
            ("A close-up", "K L OW1 S"),
            ("My export", "EH1 K S P AO2 R T"),
            ("We can estimate", "EH1 S T AH0 M EY2 T"),
            ("As the gears separate", "S EH1 P ER0 EY2 T"),
        ] {
            let ids = tokenize_english3(text, base, "", "").unwrap();
            let expected = fixed(phones);
            assert!(ids.windows(expected.len()).any(|p| p == expected), "{text}");
            assert_ne!(ids, tokenize_expanded(text, base, "").unwrap(), "{text}");
        }
        for text in [
            "a record",
            "read the file",
            "that close button",
            "export it",
            "an estimate",
            "separate files",
            "went live",
        ] {
            assert_eq!(
                tokenize_english3(text, base, "", ""),
                tokenize_expanded(text, base, ""),
                "{text}"
            );
        }
    }

    #[test]
    fn english3_aliases_and_additions_follow_earlier_readings() {
        let base = "walk W AO1 K\nsaml S AE1 M AH0 L\njson JH EY1 S AH0 N\nyaml Y AE1 M AH0 L";
        let extra = "cache K AE1 SH";
        let new = "lab L AE1 B\nwalked D\nsammul S";
        let tokens = |s| tokenize_english3(s, base, extra, new).unwrap();
        assert_eq!(
            tokens("Sammul Sammel Jason yammel"),
            tokens("SAML SAML JSON YAML")
        );
        assert_eq!(tokens("lab"), fixed("L AE1 B"));
        for text in ["cache", "walked", "labs", "flurblink"] {
            assert_eq!(tokens(text), tokenize_expanded(text, base, extra).unwrap());
        }
        for bad in ["walk W", "cache K", "lab L AE B", "lab L\nlab L"] {
            assert!(tokenize_english3("lab", base, extra, bad).is_err());
        }
    }
}

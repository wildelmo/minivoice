//! RC1 script preparation. Record explicit letter names before normalization,
//! then align them to the words in each acoustic passage.
use crate::normalize;

#[derive(Debug, PartialEq)]
pub(crate) struct Passage {
    pub segments: Vec<String>,
    pub letters: Vec<usize>,
    pub pause_ms: usize,
}

/// Byte offset and length of each word in a normalized ASCII segment.
pub(crate) fn words(text: &str) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let mut spans = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if !b[i].is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        let start = i;
        i += 1;
        while i < b.len()
            && (b[i].is_ascii_alphabetic()
                || b[i] == b'\'' && b.get(i + 1).is_some_and(u8::is_ascii_alphabetic))
        {
            i += 1;
        }
        spans.push((start, i - start));
    }
    spans
}

fn known(word: &str) -> bool {
    word.as_bytes().first().is_some_and(u8::is_ascii_uppercase)
        && normalize::INITIALS
            .split_ascii_whitespace()
            .any(|s| s == word)
}

fn boundary(byte: Option<&u8>) -> bool {
    !byte.is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
}

fn spaces(b: &[u8], mut i: usize) -> usize {
    while matches!(b.get(i), Some(b' ' | b'\t')) {
        i += 1;
    }
    i
}

/// At the first capital of a token, recognize both A.B. and A. B.
/// A spaced dot separator requires the following initial to have a dot too.
fn dotted(b: &[u8]) -> Option<usize> {
    if b.get(1) != Some(&b'.') {
        return None;
    }
    let mut end = 2;
    if b.get(end).is_some_and(u8::is_ascii_uppercase) {
        while b.get(end).is_some_and(u8::is_ascii_uppercase) && boundary(b.get(end + 1)) {
            end += 1;
            if b.get(end) != Some(&b'.') {
                break;
            }
            end += 1;
        }
    } else {
        loop {
            let next = spaces(b, end);
            if next == end
                || !b.get(next).is_some_and(u8::is_ascii_uppercase)
                || b.get(next + 1) != Some(&b'.')
            {
                break;
            }
            end = next + 2;
        }
    }
    (end > 2).then_some(end)
}

fn spaced(b: &[u8]) -> Option<usize> {
    let mut end = 1;
    loop {
        let next = spaces(b, end);
        if next == end
            || !b.get(next).is_some_and(u8::is_ascii_uppercase)
            || !boundary(b.get(next + 1))
            || matches!(b.get(next + 1), Some(b'\'' | b'+' | b'#'))
        {
            break;
        }
        if b.get(next + 1) == Some(&b'.') {
            let following = spaces(b, next + 2);
            if b.get(following).is_some_and(u8::is_ascii_uppercase)
                && (following == next + 2 || b.get(following + 1) == Some(&b'.'))
            {
                break;
            }
        }
        end = next + 1;
    }
    (end > 1).then_some(end)
}

type Letters = Vec<(u8, bool)>;

fn prepare(text: &str) -> Result<(String, Letters), String> {
    let mut input = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '’' => input.push('\''),
            '“' | '”' => input.push('"'),
            '—' | '–' | '−' | '‘' => input.push(c),
            c if c.is_ascii() => input.push(c),
            c if c.is_whitespace() => input.push(' '),
            c => input.push_str(&normalize::clean(&c.to_string())?),
        }
    }
    let mut prepared = String::with_capacity(input.len());
    let mut letters = Vec::new();
    let mut cursor = 0;
    while cursor < input.len() {
        let rest = &input[cursor..];
        let b = rest.as_bytes();
        if !b[0].is_ascii() {
            let c = rest.chars().next().unwrap();
            prepared.push(c);
            cursor += c.len_utf8();
            continue;
        }
        if b[0].is_ascii_uppercase() && boundary(input.as_bytes()[..cursor].last()) {
            let dots = dotted(b);
            if let Some(end) = dots.or_else(|| spaced(b)) {
                let group: String = rest[..end]
                    .chars()
                    .filter(char::is_ascii_uppercase)
                    .collect();
                let article = dots.is_none()
                    && group.starts_with('A')
                    && !known(&group)
                    && known(&group[1..])
                    && input[..cursor]
                        .trim_end_matches([' ', '\t', '"', '\'', '(', ')'])
                        .chars()
                        .next_back()
                        .is_none_or(|c| ".!?\r\n".contains(c));
                letters.extend(
                    group
                        .bytes()
                        .enumerate()
                        .map(|(i, c)| (c, i != 0 || !article)),
                );
                if dots.is_some() {
                    prepared.push_str(&normalize::initials(&group));
                    let after = spaces(b, end);
                    let continuation =
                        after > end && b.get(after).is_some_and(u8::is_ascii_lowercase);
                    if b[end - 1] == b'.'
                        && !continuation
                        && !matches!(b.get(end), Some(b',' | b'.' | b'?' | b'!' | b':' | b';'))
                    {
                        prepared.push('.');
                    }
                } else {
                    prepared.push_str(&rest[..end]);
                }
                cursor += end;
                continue;
            }
        }
        let end = if rest.starts_with("UTF-8") {
            5
        } else {
            normalize::token_len(rest)
        };
        let token = &rest[..end];
        let prefix = token.trim_end_matches(|c: char| c.is_ascii_digit());
        if let Some(expansion) = normalize::term(token) {
            letters.extend(
                expansion
                    .split_ascii_whitespace()
                    .filter(|s| s.len() == 1)
                    .map(|s| (s.as_bytes()[0], true)),
            );
        } else if known(token) {
            letters.extend(token.bytes().map(|c| (c, true)));
        } else if token.len() == 1 && b[0].is_ascii_alphabetic() {
            letters.push((b[0].to_ascii_uppercase(), false));
        } else if prefix != token
            && (1..=3).contains(&prefix.len())
            && prefix.bytes().all(|c| c.is_ascii_alphabetic())
        {
            letters.extend(prefix.bytes().map(|c| (c.to_ascii_uppercase(), false)));
        }
        prepared.push_str(token);
        cursor += end;
    }
    Ok((prepared, letters))
}

/// Only use the general written-text expander when needed. The encoder
/// normally receives case-preserving text with colons and semicolons.
fn spoken(raw: &str) -> Result<String, String> {
    let value = raw
        .replace('-', " ")
        .replace('"', "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if !value.is_empty()
        && value
            .bytes()
            .all(|c| c.is_ascii_alphabetic() || b" ,.!?':;".contains(&c))
        && !value
            .split(|c: char| !c.is_ascii_alphabetic())
            .any(|s| normalize::term(s).is_some() || known(s))
    {
        return Ok(value);
    }
    let mut s = String::new();
    for token in normalize::normalize(raw)? {
        if !s.is_empty() && !matches!(token.as_str(), "," | "." | "?" | "!") {
            s.push(' ');
        }
        s.push_str(&token);
    }
    Ok(s)
}

/// Split after terminal punctuation and an optional closing quote.
fn sentences(text: &str) -> impl Iterator<Item = &str> {
    let mut tail = text.trim();
    std::iter::from_fn(move || {
        if tail.is_empty() {
            return None;
        }
        let end = tail
            .match_indices(char::is_whitespace)
            .find_map(|(at, _)| {
                let before = &tail[..at];
                let head = before.strip_suffix(['"', '\'']).unwrap_or(before);
                head.ends_with(['.', '?', '!']).then_some(at)
            })
            .unwrap_or(tail.len());
        let sentence = &tail[..end];
        tail = tail[end..].trim_start();
        Some(sentence)
    })
}

fn segments(text: &str) -> Result<Vec<String>, String> {
    let mut chunks = Vec::new();
    for mut sentence in sentences(text) {
        while sentence.len() > 96 {
            let window = &sentence[..97];
            let clause = [", ", "; ", ": "]
                .iter()
                .filter_map(|p| window.rfind(p))
                .max();
            let end = clause
                .filter(|&pos| pos >= 40)
                .map(|pos| pos + 1)
                .or_else(|| window.rfind(' '))
                .ok_or("cannot split words longer than 96 characters")?;
            chunks.push(sentence[..end].to_owned());
            sentence = &sentence[end + 1..];
        }
        chunks.push(sentence.to_owned());
    }
    if chunks.is_empty()
        || chunks
            .iter()
            .any(|s| !s.bytes().any(|c| c.is_ascii_alphabetic()))
    {
        return Err("expected English text with speakable words".into());
    }
    Ok(chunks)
}

pub(crate) fn passages(text: &str) -> Result<Vec<Passage>, String> {
    let (prepared, letters) = prepare(text)?;
    let mut parts = Vec::new();
    for paragraph in prepared.split(['\r', '\n']) {
        for raw in sentences(paragraph) {
            let chunks = segments(&spoken(raw)?)?;
            for (i, group) in chunks.chunks(2).enumerate() {
                parts.push(Passage {
                    segments: group.to_vec(),
                    letters: vec![],
                    pause_ms: if i * 2 + 2 < chunks.len() { 110 } else { 180 },
                });
            }
        }
        if let Some(last) = parts.last_mut() {
            last.pause_ms = 420;
        }
    }
    if parts.is_empty() {
        return Err("expected English text".into());
    }
    if letters.iter().any(|&(_, named)| named) {
        let mut cursor = letters.into_iter();
        for part in &mut parts {
            let mut index = 0;
            for segment in &part.segments {
                for (start, len) in words(segment) {
                    if len == 1 {
                        let (letter, named) = cursor
                            .next()
                            .ok_or("unexpected initial after normalization")?;
                        if letter != segment.as_bytes()[start].to_ascii_uppercase() {
                            return Err("letter order changed during normalization".into());
                        }
                        if named {
                            part.letters.push(index);
                        }
                    }
                    index += 1;
                }
            }
        }
        if cursor.next().is_some() {
            return Err("unconsumed initials after normalization".into());
        }
    }
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_spans_exclude_quotes_and_keep_apostrophes() {
        let s = "'I'll' try John's, won't I?";
        let tokens: Vec<_> = words(s).into_iter().map(|(i, n)| &s[i..i + n]).collect();
        assert_eq!(tokens, ["I'll", "try", "John's", "won't", "I"]);
        assert_eq!(
            passages("She’ll say “Good-bye!”").unwrap()[0].segments,
            ["She'll say Good bye!"]
        );
    }

    #[test]
    fn dots_keep_lowercase_continuations_and_real_breaks() {
        let p = passages("A J.Q. note goes here. Mark R.V. Then W.L., too!\nD. Z. K. fits. Was it X.Q.? Try V.H.").unwrap();
        let texts: Vec<_> = p.iter().map(|s| s.segments[0].as_str()).collect();
        assert_eq!(
            texts,
            [
                "A J Q note goes here.",
                "Mark R V.",
                "Then W L, too!",
                "D Z K fits.",
                "Was it X Q?",
                "Try V H."
            ]
        );
        assert_eq!(p[0].letters, [1, 2]);
        assert_eq!(p[3].letters, [0, 1, 2]);
        assert_eq!(p[4].letters, [2, 3]);
        assert_eq!(p[1].pause_ms, 180);
        assert_eq!(p[2].pause_ms, 420);
    }

    #[test]
    fn separate_articles_and_pronouns_from_initials() {
        let p = passages(
            "A D N S entry changed. \"A U S B port?\"\nA Q Z label stayed. I left a note.",
        )
        .unwrap();
        assert_eq!(p[0].letters, [1, 2, 3]);
        assert_eq!(p[1].letters, [1, 2, 3]);
        assert_eq!(p[2].letters, [0, 1, 2]);
        assert!(p[3].letters.is_empty());
        for word in normalize::INITIALS.split_ascii_whitespace() {
            let p = passages(&format!("A {word} entry.")).unwrap();
            assert_eq!(p[0].letters, (1..=word.len()).collect::<Vec<_>>(), "{word}");
        }
    }

    #[test]
    fn mixed_expansions_keep_positions_across_segments() {
        assert_eq!(passages("--").unwrap()[0].segments, ["dash dash"]);
        let p = passages("At 7:30, pick Q7, then Y V, add 25% to a DNS fee, plus $1.50 for S3.")
            .unwrap();
        assert_eq!(p[0].letters, [7, 8, 15, 16, 17, 26]);
        assert_eq!(passages("A C++ entry.").unwrap()[0].letters, [1]);
        assert_eq!(passages("Use UTF-8.").unwrap()[0].letters, [1, 2, 3]);
        assert_eq!(
            passages("Print 12 copies.").unwrap()[0].segments,
            ["print twelve copies."]
        );
    }

    #[test]
    fn bound_encoder_windows_and_restart_indices() {
        let input = format!(
            "Here is {}on a card. One more.\n\nThat's it!",
            "Q V ".repeat(60)
        );
        let p = passages(&input).unwrap();
        assert_eq!(p.len(), 4);
        assert_eq!(p[0].pause_ms, 110);
        assert_eq!(p[1].pause_ms, 180);
        assert_eq!(p[2].pause_ms, 420);
        assert_eq!(p[0].segments.len(), 2);
        assert!(p.iter().flat_map(|s| &s.segments).all(|s| s.len() <= 96));
        assert_eq!(p[0].letters.len() + p[1].letters.len(), 120);
        assert_eq!(p[1].letters[0], 0);
    }

    #[test]
    fn reject_unsupported_or_unreadable_text() {
        for s in [
            "",
            "?",
            "🙂",
            &"x".repeat(97),
            &format!("A {}", "x".repeat(100)),
        ] {
            assert!(passages(s).is_err());
        }
    }
}

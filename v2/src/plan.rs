//! Divide a script into sentences, each spoken in one go. Follows rc2_text.py and everyday.plan.
use crate::everyday;
use crate::text::{self, words, Passage};

const INSIDE: usize = 110; // text::passages marks a break inside a sentence with this pause.
const LONGEST: usize = 300; // Characters, about 17 seconds.

fn count(text: &str) -> usize {
    words(text).len()
}

/// Divide an overlong sentence after the punctuation or word nearest its middle.
fn split(text: &str, letters: &[usize], out: &mut Vec<(String, Vec<usize>)>) {
    let n = text.len();
    let mut spaces: Vec<usize> = Vec::new();
    if n > LONGEST {
        spaces = text
            .match_indices(' ')
            .map(|(i, _)| i)
            .filter(|&i| count(&text[..i]) > 0 && count(&text[i..]) > 0)
            .collect();
    }
    let marks: Vec<_> = spaces
        .iter()
        .copied()
        .filter(|&i| b",;:".contains(&text.as_bytes()[i - 1]) && n < 5 * i && 5 * i < 4 * n)
        .collect();
    let options = if marks.is_empty() { &spaces } else { &marks };
    let Some(&cut) = options.iter().min_by_key(|&&i| (2 * i).abs_diff(n)) else {
        out.push((text.to_owned(), letters.to_vec()));
        return;
    };
    let before = count(&text[..cut]);
    let (left, right): (Vec<_>, Vec<_>) = letters.iter().partition(|&&k| k < before);
    split(&text[..cut], &left, out);
    split(
        &text[cut + 1..],
        &right.iter().map(|k| k - before).collect::<Vec<_>>(),
        out,
    );
}

fn sentences(input: &str) -> Result<Vec<Passage>, String> {
    let mut whole = Vec::new();
    let (mut parts, mut letters, mut before) = (Vec::new(), Vec::new(), 0);
    for part in text::passages(input)? {
        let spoken = part.segments.join(" ");
        letters.extend(part.letters.iter().map(|k| before + k));
        before += count(&spoken);
        parts.push(spoken);
        if part.pause_ms != INSIDE {
            whole.push((parts.join(" "), std::mem::take(&mut letters), part.pause_ms));
            (parts, before) = (Vec::new(), 0);
        }
    }
    let mut result: Vec<Passage> = Vec::new();
    for (sentence, letters, pause) in whole {
        let mut pieces = Vec::new();
        split(&sentence, &letters, &mut pieces);
        let last = pieces.len() - 1;
        for (i, (piece, letters)) in pieces.into_iter().enumerate() {
            let segments = text::segments(&piece)?;
            let pause_ms = if i == last { pause } else { INSIDE };
            // A lone word such as "oh!" is too short to speak by itself.
            if count(&piece) == 1 {
                if let Some(earlier) = result.last_mut().filter(|p| p.pause_ms != INSIDE && p.pause_ms != 420) {
                    let spoken = earlier.segments.join(" ");
                    if spoken.len() + piece.len() < LONGEST {
                        let n = count(&spoken);
                        earlier.letters.extend(letters.iter().map(|k| n + k));
                        earlier.segments.extend(segments);
                        earlier.pause_ms = pause_ms;
                        continue;
                    }
                }
            }
            result.push(Passage {
                segments,
                letters,
                pause_ms,
            });
        }
    }
    Ok(result)
}

/// Write out everyday text and skip whatever no English voice could say.
pub(crate) fn plan(input: &str) -> Result<Vec<Passage>, String> {
    let mut result: Vec<Passage> = Vec::new();
    for block in everyday::tidy(&everyday::prepare(input)) {
        let start = result.len();
        for piece in everyday::blocks(&block) {
            if let Ok(found) = sentences(&piece).or_else(|_| sentences(&everyday::words_only(&piece))) {
                result.extend(found);
            }
        }
        // Only the end of a paragraph gets the long pause.
        let last = result.len().saturating_sub(1);
        for part in result.iter_mut().take(last).skip(start) {
            if part.pause_ms == 420 {
                part.pause_ms = 180;
            }
        }
    }
    for part in &mut result {
        let spoken = part.segments.join(" ");
        let spans = words(&spoken);
        let word = |i: usize| &spoken[spans[i].0..spans[i].0 + spans[i].1];
        for i in 0..spans.len() {
            let after = &spoken[spans[i].0 + spans[i].1..];
            if everyday::is_letter_name(word(i), i.checked_sub(1).map(word), after) {
                part.letters.push(i);
            }
        }
        part.letters.sort_unstable();
        part.letters.dedup();
    }
    if result.is_empty() {
        return Err("No readable English text.".into());
    }
    Ok(result)
}

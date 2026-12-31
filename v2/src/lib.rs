//! Offline Mini Voice 2.0 speech synthesis from one verified model file.
//!
//! ```no_run
//! let voice = minivoice::Voice::load("minivoice.bin")?;
//! let samples = voice.synthesize("The glassblower opened the window.")?;
//! assert!(!samples.is_empty());
//! # Ok::<(), String>(())
//! ```
mod acoustic;
mod choices;
mod encoder;
mod everyday;
mod finisher;
mod math;
mod normalize;
mod phase;
mod plan;
mod symbols;
mod tables;
mod text;
mod waveform;
mod weights;
use std::io::{self, Write};
use std::path::Path;
use symbols::*;
use weights::Weights;
pub use weights::{MODEL_BYTES, MODEL_SHA256};

/// Mono signed 16-bit samples per second.
pub const SAMPLE_RATE: usize = 22_050;

/// One decoded passage. Audio excludes the following silence.
pub struct Passage {
    pub spoken: String,
    pub words: Vec<(String, String)>,
    pub durations: Vec<usize>,
    /// Frame-major log magnitudes, 513 bins per frame.
    pub features: Vec<f32>,
    pub pcm: Vec<i16>,
    pub pause_samples: usize,
}

/// Write the 44-byte header of a mono 16-bit WAV file.
pub fn wav_header(out: &mut impl Write, bytes: u32) -> io::Result<()> {
    out.write_all(b"RIFF")?;
    out.write_all(&(36 + bytes).to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    for v in [16u32, 0x10001, SAMPLE_RATE as u32, 2 * SAMPLE_RATE as u32, 0x100002] {
        out.write_all(&v.to_le_bytes())?;
    }
    out.write_all(b"data")?;
    out.write_all(&bytes.to_le_bytes())
}

/// The passages a script is divided into, with the positions of spelled letters and the pause after each.
pub fn passages(text: &str) -> Result<Vec<(String, Vec<usize>, usize)>, String> {
    let parts = plan::plan(text)?;
    Ok(parts
        .into_iter()
        .map(|p| (p.segments.join(" "), p.letters, p.pause_ms))
        .collect())
}

/// The text as it will be spoken, before it is divided.
#[doc(hidden)]
pub fn prepare(text: &str) -> String {
    everyday::prepare(text)
}

/// Immutable CPU voice. Load once and reuse across independent calls.
pub struct Voice(Weights);

const WINDOW: usize = 96;

/// Read each segment, then settle spellings such as "tears" from the whole sentence.
fn read(w: &Weights, part: &text::Passage) -> Result<(Vec<Vec<usize>>, Vec<f32>), String> {
    let mut readings = Vec::new();
    let mut contexts = Vec::new();
    for segment in &part.segments {
        let spans = text::words(segment);
        if spans.is_empty() || !segment.is_ascii() || segment.len() > WINDOW {
            return Err("expected a short normalized English segment".into());
        }
        let (mut found, near) = choices::predict(w, segment, &spans)?;
        let base = readings.len();
        let named: Vec<_> = (part.letters.iter().filter_map(|i| i.checked_sub(base)))
            .filter(|&i| i < spans.len())
            .collect();
        if named.iter().any(|&i| spans[i].1 != 1) {
            return Err("expected an isolated letter".into());
        }
        let initials: String = (named.iter())
            .map(|&i| segment.as_bytes()[spans[i].0].to_ascii_uppercase() as char)
            .collect();
        for (i, phones) in named.into_iter().zip(encoder::letters(w, &initials)) {
            found[i] = phones;
        }
        readings.extend(found);
        contexts.extend(near);
    }
    let whole = part.segments.join(" ");
    let mut first = 0;
    for sentence in text::sentences(&whole) {
        let spans = text::words(sentence);
        for (i, &(start, len)) in spans.iter().enumerate() {
            let word = sentence[start..start + len].to_ascii_lowercase();
            if let Some((_, forms)) = tables::FORMS.iter().find(|(k, _)| *k == word) {
                let (a, text) = around(sentence, &spans, i);
                let second = choices::second_form(w, text, &text::words(text), i - a);
                readings[first + i] = forms[usize::from(second)]
                    .split(' ')
                    .map(|p| PHONES.iter().position(|q| *q == p).unwrap())
                    .collect();
            }
        }
        first += spans.len();
    }
    Ok((readings, contexts))
}

/// Use as much of the sentence as the encoder accepts, centered on word i.
fn around<'a>(text: &'a str, spans: &[(usize, usize)], i: usize) -> (usize, &'a str) {
    let end = |k: usize| spans[k].0 + spans[k].1;
    let (mut a, mut b) = (i, i + 1);
    loop {
        let left = a > 0 && end(b - 1) - spans[a - 1].0 < WINDOW;
        let right = b < spans.len() && end(b) - spans[a].0 < WINDOW;
        if left && (!right || i - a < b - i) {
            a -= 1;
        } else if right {
            b += 1;
        } else {
            break;
        }
    }
    let start = spans[a].0;
    // Keep closing punctuation, as in practice.
    let stop = if b == spans.len() {
        text.len().min(start + WINDOW)
    } else {
        end(b - 1)
    };
    (a, &text[start..stop])
}

/// Give words beside a window edge the context on both sides of it.
fn smooth(w: &Weights, part: &text::Passage, contexts: &mut [f32]) {
    let whole = part.segments.join(" ");
    let spans = text::words(&whole);
    let end = |k: usize| spans[k].0 + spans[k].1;
    let mut edge = 0;
    for segment in &part.segments[..part.segments.len() - 1] {
        edge += text::words(segment).len();
        if segment.ends_with(['.', '!', '?']) {
            continue;
        }
        // Grow one window outward from the edge, keeping both sides about equal.
        let (mut a, mut b) = (edge, edge);
        loop {
            let left = a > 0 && end(if b > a { b - 1 } else { b }) - spans[a - 1].0 <= WINDOW - 2;
            let right = b < spans.len() && end(b) - spans[if b > a { a } else { b }].0 <= WINDOW - 2;
            if left && (!right || edge - a <= b - edge) {
                a -= 1;
            } else if right {
                b += 1;
            } else {
                break;
            }
        }
        if a == b {
            continue;
        }
        let text = &whole[spans[a].0..end(b - 1)];
        if text::sentences(text).count() > 1 {
            continue;
        }
        let near = encoder::forward(w, 0, text, &text::words(text));
        for i in (a + edge) / 2..(edge + b).div_ceil(2) {
            contexts[i * 192..(i + 1) * 192].copy_from_slice(&near[i - a].context);
        }
    }
}

#[derive(Default)]
struct Condition {
    ids: Vec<usize>,
    vectors: Vec<f32>,
    words: Vec<(String, String)>,
}

impl Condition {
    fn punctuation(&mut self, s: &str, context: &[f32]) -> Result<(), String> {
        for c in s.chars() {
            let id = match c {
                ' ' | '\'' => continue,
                '.' => 2,
                ',' | ':' | ';' => 3,
                '!' => 4,
                '?' => 5,
                _ => return Err(format!("unsupported punctuation {c:?}")),
            };
            self.ids.push(id);
            self.vectors.extend_from_slice(context);
        }
        Ok(())
    }

    fn new(w: &Weights, part: &text::Passage) -> Result<Self, String> {
        let (readings, mut contexts) = read(w, part)?;
        smooth(w, part, &mut contexts);
        let mut cond = Self::default();
        let mut index = 0;
        for segment in &part.segments {
            let spans = text::words(segment);
            for (i, &(start, len)) in spans.iter().enumerate() {
                let context = &contexts[index * 192..(index + 1) * 192];
                if i == 0 {
                    cond.space();
                    // Punctuation before the first word takes that word's context.
                    cond.punctuation(&segment[..start], context)?;
                }
                cond.space();
                let surface = &segment[start..start + len];
                let mut symbols = Vec::new();
                for &id in &readings[index] {
                    // Phone 0 is CTC blank. The acoustic inventory reserves six
                    // leading slots for padding, spacing and punctuation.
                    if id == 0 || id >= PHONES.len() {
                        return Err("invalid pronunciation".into());
                    }
                    debug_assert_eq!(PHONES[id], INVENTORY[id + 5]);
                    cond.ids.push(id + 5);
                    cond.vectors.extend_from_slice(context);
                    symbols.push(PHONES[id]);
                }
                if symbols.is_empty() {
                    return Err(format!("empty pronunciation for {surface}"));
                }
                cond.words.push((surface.to_owned(), symbols.join(" ")));
                let next = spans.get(i + 1).map_or(segment.len(), |s| s.0);
                cond.punctuation(&segment[start + len..next], context)?;
                index += 1;
            }
        }
        Ok(cond)
    }

    fn space(&mut self) {
        if self.ids.last().is_some_and(|&i| i > 5) {
            self.ids.push(1);
            self.vectors.extend_from_within(self.vectors.len() - 192..);
        }
    }
}

impl Voice {
    /// The words of a script and their sounds, without any speech.
    pub fn readings(&self, text: &str) -> Result<Vec<(String, String)>, String> {
        let mut words = Vec::new();
        for part in plan::plan(text)? {
            words.extend(Condition::new(&self.0, &part)?.words);
        }
        Ok(words)
    }

    /// Reject a damaged file or a model from any other checkpoint.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        Weights::load(path.as_ref()).map(Self)
    }

    /// Use a model that is already in memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        Weights::from_bytes(bytes).map(Self)
    }

    /// Render a passage at a time. The callback can stop synthesis by returning
    /// an error. Write pause_samples zeros after each block for script playback.
    pub fn stream(&self, text: &str, mut receive: impl FnMut(Passage) -> Result<(), String>) -> Result<(), String> {
        let parts = plan::plan(text)?;
        for (i, part) in parts.iter().enumerate() {
            let cond = Condition::new(&self.0, part)?;
            let mut sound = acoustic::predict(&self.0, &cond.ids, &cond.vectors)?;
            finisher::finish(
                &self.0,
                &mut sound.features,
                &sound.hidden,
                &sound.voiced,
                &sound.relative,
            );
            let (durations, features) = (sound.durations, sound.features);
            let pcm = waveform::synthesize(&features, features.len() / 513, &phase::angles(features.len()), 40)?;
            if pcm.iter().all(|&s| s == 0) {
                return Err("silent output".into());
            }
            let pause_samples = if i + 1 == parts.len() {
                0
            } else {
                part.pause_ms * SAMPLE_RATE / 1000
            };
            receive(Passage {
                spoken: part.segments.join(" "),
                words: cond.words,
                durations,
                features,
                pcm,
                pause_samples,
            })?;
        }
        Ok(())
    }

    /// Render a complete script including pauses. For long material use stream.
    pub fn synthesize(&self, text: &str) -> Result<Vec<i16>, String> {
        let mut result = Vec::new();
        self.stream(text, |mut p| {
            result.append(&mut p.pcm);
            result.resize(result.len() + p.pause_samples, 0);
            Ok(())
        })?;
        Ok(result)
    }
}

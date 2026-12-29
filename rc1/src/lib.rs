//! Offline Mini Voice RC1 speech synthesis from the verified compact export.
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
mod math;
mod normalize;
mod phase;
mod symbols;
mod text;
#[allow(dead_code)] // Shared legacy waveform code also supports sampled noise.
mod waveform;
mod weights;
use phase::uniform;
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

/// Immutable CPU voice. Load once and reuse across independent calls.
pub struct Voice(Weights);

#[derive(Default)]
struct Condition {
    ids: Vec<usize>,
    vectors: Vec<f32>,
    words: Vec<(String, String)>,
}

impl Condition {
    fn space(&mut self) {
        if self.ids.last().is_some_and(|&i| i > 5) {
            self.ids.push(1);
            self.vectors.extend_from_within(self.vectors.len() - 192..);
        }
    }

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

    fn segment(&mut self, w: &Weights, segment: &str, letters: &[usize]) -> Result<(), String> {
        let spans = text::words(segment);
        if spans.is_empty() || !segment.is_ascii() || segment.len() > 96 {
            return Err("expected a short normalized English segment".into());
        }
        let (mut readings, contexts) = choices::predict(w, segment, &spans)?;
        let base = self.words.len();
        let named: Vec<_> = letters
            .iter()
            .copied()
            .filter(|&i| (base..base + spans.len()).contains(&i))
            .map(|i| i - base)
            .collect();
        let mut initials = String::new();
        for &i in &named {
            let (s, len) = spans[i];
            if len != 1 {
                return Err("expected an isolated letter".into());
            }
            initials.push(segment.as_bytes()[s].to_ascii_uppercase() as char);
        }
        for (i, phones) in named.into_iter().zip(encoder::letters(w, &initials)) {
            readings[i] = phones;
        }
        self.space();
        self.punctuation(&segment[..spans[0].0], &contexts[..192])?;
        for (i, &(start, len)) in spans.iter().enumerate() {
            if i > 0 {
                self.space();
            }
            let surface = &segment[start..start + len];
            let context = &contexts[i * 192..(i + 1) * 192];
            let mut symbols = Vec::new();
            for &id in &readings[i] {
                // Phone 0 is CTC blank. The acoustic inventory reserves six
                // leading slots for padding, spacing and punctuation.
                if id == 0 || id >= PHONES.len() {
                    return Err("invalid pronunciation".into());
                }
                debug_assert_eq!(PHONES[id], INVENTORY[id + 5]);
                self.ids.push(id + 5);
                self.vectors.extend_from_slice(context);
                symbols.push(PHONES[id]);
            }
            if symbols.is_empty() {
                return Err(format!("empty pronunciation for {surface}"));
            }
            self.words.push((surface.to_owned(), symbols.join(" ")));
            let end = spans.get(i + 1).map_or(segment.len(), |s| s.0);
            self.punctuation(&segment[start + len..end], context)?;
        }
        Ok(())
    }
}

impl Voice {
    /// Reject a damaged file or a model from any other checkpoint.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        Weights::load(path.as_ref()).map(Self)
    }

    /// Render a passage at a time. The callback can stop synthesis by returning
    /// an error. Write pause_samples zeros after each block for script playback.
    pub fn stream(
        &self,
        text: &str,
        mut receive: impl FnMut(Passage) -> Result<(), String>,
    ) -> Result<(), String> {
        let parts = text::passages(text)?;
        for (i, part) in parts.iter().enumerate() {
            let mut cond = Condition::default();
            for segment in &part.segments {
                cond.segment(&self.0, segment, &part.letters)?;
            }
            let (durations, features) = acoustic::predict(&self.0, &cond.ids, &cond.vectors)?;
            let pcm = waveform::synthesize(
                &features,
                features.len() / 513,
                &phase::angles(features.len()),
                40,
            )?;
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

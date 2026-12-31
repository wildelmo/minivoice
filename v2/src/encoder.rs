//! The two switch readers. Evaluate each segment once and batch its isolated
//! spellings with it. Every convolution and attention window stays in its span.

use crate::math::{gelu, layer_norm, sigmoid, softmax};
use crate::weights::Weights;
use crate::{ALPHABET, PHONES};
use std::ops::Range;

const WIDTH: usize = 192;
const HEAD: usize = WIDTH / 4;
const BLOCKS: usize = 5;

pub(crate) struct Word {
    /// Two CTC steps per character, including a leading and a trailing slot.
    pub logits: Vec<f32>,
    /// The segment view with nearby letters, passed to the acoustic network.
    pub context: Vec<f32>,
    /// Mean isolated spelling, also used for the final ambiguity gates.
    pub spelling: Vec<f32>,
}

pub(crate) fn encode_char(c: char) -> usize {
    let canonical = match c {
        '‘' | '’' => '\'',
        '“' | '”' => '"',
        '–' | '—' => '-',
        c => c.to_ascii_lowercase(),
    };
    // The alphabet is ASCII. 0 is padding, 1 the training mask and 2 unknown.
    ALPHABET.find(canonical).map_or(2, |i| i + 3)
}

fn add(x: &mut [f32], y: &[f32]) {
    debug_assert_eq!(x.len(), y.len());
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

fn feed(w: &Weights, name: &str, first: usize, x: &[f32]) -> Vec<f32> {
    let mut hidden = w.linear(&format!("{name}.{first}"), x);
    for v in &mut hidden {
        *v = gelu(*v);
    }
    w.linear(&format!("{name}.{}", first + 2), &hidden)
}

fn attention(qkv: &[f32], spans: &[Range<usize>]) -> Vec<f32> {
    let mut output = vec![0.; qkv.len() / 3];
    let mut scores = Vec::new();
    let scale = (HEAD as f32).sqrt().recip();
    for span in spans {
        scores.resize(span.len(), 0.);
        for head in (0..WIDTH).step_by(HEAD) {
            for i in span.clone() {
                let q = i * WIDTH * 3 + head;
                for (score, j) in scores.iter_mut().zip(span.clone()) {
                    let k = j * WIDTH * 3 + WIDTH + head;
                    let mut sums = [0f32; 8];
                    for d in (0..HEAD).step_by(8) {
                        for lane in 0..8 {
                            sums[lane] += qkv[q + d + lane] * qkv[k + d + lane];
                        }
                    }
                    *score = sums.iter().sum::<f32>() * scale;
                }
                softmax(&mut scores);
                let start = i * WIDTH + head;
                let dst = &mut output[start..start + HEAD];
                for (&weight, j) in scores.iter().zip(span.clone()) {
                    let v = j * WIDTH * 3 + 2 * WIDTH + head;
                    let src = &qkv[v..v + HEAD];
                    for d in 0..HEAD {
                        dst[d] += weight * src[d];
                    }
                }
            }
        }
    }
    output
}

fn encode(w: &Weights, name: &str, chars: &[usize], spans: &[Range<usize>]) -> Vec<f32> {
    let mut x = w.embedding(&format!("{name}.characters"), chars);
    // Conv1d uses [output, channel, time] weights. Make one matrix of
    // neighborhoods so the packed weights can be reused across every word.
    let mut windows = vec![0.; x.len() * 5];
    let mut position = vec![0.; spans[0].len() * WIDTH];
    let frequencies = w.slice(&format!("{name}.frequencies"));
    for (i, pos) in position.chunks_exact_mut(WIDTH).enumerate() {
        for (d, &f) in frequencies.iter().enumerate() {
            let (sin, cos) = (i as f32 * f).sin_cos();
            pos[d] = sin;
            pos[d + WIDTH / 2] = cos;
        }
    }
    for span in spans {
        for i in span.clone() {
            let start = i * WIDTH * 5;
            let window = &mut windows[start..start + WIDTH * 5];
            for j in i.saturating_sub(2).max(span.start)..(i + 3).min(span.end) {
                for d in 0..WIDTH {
                    window[d * 5 + (j + 2 - i)] = x[j * WIDTH + d];
                }
            }
        }
    }
    add(&mut x, &w.linear(&format!("{name}.local"), &windows));
    drop(windows);
    for span in spans {
        add(
            &mut x[span.start * WIDTH..span.end * WIDTH],
            &position[..span.len() * WIDTH],
        );
    }
    for i in 0..BLOCKS {
        let block = format!("{name}.blocks.{i}");
        let normalized = w.norm(&format!("{block}.attention_norm"), &x);
        let qkv = w.linear(&format!("{block}.qkv"), &normalized);
        let attended = attention(&qkv, spans);
        add(&mut x, &w.linear(&format!("{block}.mix"), &attended));
        let ff = format!("{block}.feed_forward");
        let normalized = w.norm(&format!("{ff}.0"), &x);
        add(&mut x, &feed(w, &ff, 1, &normalized));
    }
    w.norm(&format!("{name}.norm"), &x)
}

fn mean(x: &[f32], start: usize, len: usize) -> Vec<f32> {
    let mut v = vec![0.; WIDTH];
    for row in x[start * WIDTH..(start + len) * WIDTH].chunks_exact(WIDTH) {
        add(&mut v, row);
    }
    for d in &mut v {
        *d /= len as f32;
    }
    v
}

/// Four pools of four adjacent characters each. Unavailable letters are zero
/// and still count toward the divisor at the edges of the sentence.
fn surrounding(segment: &[f32], start: usize, len: usize) -> Vec<f32> {
    let mut pools = vec![0.; 4 * WIDTH];
    for k in 0..16 {
        let index = if k < 8 {
            start.checked_sub(8 - k)
        } else {
            Some(start + len + k - 8)
        };
        if let Some(j) = index.filter(|&j| j < segment.len() / WIDTH) {
            let dst = k / 4 * WIDTH;
            add(&mut pools[dst..dst + WIDTH], &segment[j * WIDTH..(j + 1) * WIDTH]);
        }
    }
    for x in &mut pools {
        *x *= 0.25;
    }
    pools
}

/// One added block per reader holds the spellings learned after RC1. It sees only the word.
fn revise(
    w: &Weights,
    reader: usize,
    spans: &[(usize, usize)],
    offsets: &[(usize, usize)],
    inputs: &mut [Vec<f32>; 2],
) {
    let name = format!("words.{reader}");
    for (head, values) in inputs.iter_mut().enumerate() {
        let mut ids = Vec::new();
        let mut sequences = Vec::new();
        for (&(_, len), _) in spans.iter().zip(offsets).filter(|(_, o)| o.0 == head) {
            // Distance from the end tells apart endings such as -ate.
            sequences.push(ids.len()..ids.len() + len + 2);
            ids.extend((0..len + 2).map(|slot| (len + 1 - slot).min(25)));
        }
        if ids.is_empty() {
            continue;
        }
        let mut x = w.embedding(&format!("{name}.position"), &ids);
        add(&mut x, values);
        let block = format!("{name}.block");
        let normalized = w.norm(&format!("{block}.attention_norm"), &x);
        let qkv = w.linear(&format!("{block}.qkv"), &normalized);
        let change = w.linear(&format!("{block}.mix"), &attention(&qkv, &sequences));
        add(values, &change);
        add(&mut x, &change);
        let ff = format!("{block}.feed_forward");
        let normalized = w.norm(&format!("{ff}.0"), &x);
        add(values, &feed(w, &ff, 1, &normalized));
    }
}

/// Input spans are (start, length) in characters in a normalized segment.
pub(crate) fn forward(w: &Weights, reader: usize, text: &str, spans: &[(usize, usize)]) -> Vec<Word> {
    let name = format!("readers.{reader}");
    let mut ids: Vec<_> = text.chars().map(encode_char).collect();
    let n = ids.len();
    let mut sequences = vec![0..n];
    for &(start, len) in spans {
        let offset = ids.len();
        ids.extend_from_within(start..start + len);
        sequences.push(offset..ids.len());
    }
    let x = encode(w, &name, &ids, &sequences);
    let sentence = &x[..n * WIDTH];
    let mut contexts = Vec::new();
    let mut spellings = Vec::new();
    let mut windows = Vec::new();
    for (&(start, len), local) in spans.iter().zip(&sequences[1..]) {
        contexts.extend(mean(sentence, start, len));
        spellings.extend(mean(&x, local.start, len));
        windows.extend(surrounding(sentence, start, len));
    }
    add(&mut contexts, &feed(w, &format!("{name}.neighbors"), 0, &windows));
    let gates = feed(w, &format!("{name}.gate"), 0, &spellings);
    let switches = feed(w, &format!("{name}.selector"), 0, &spellings);
    let boundaries = w.embedding(&format!("{name}.boundary"), &[0, 1, 2]);

    // Compute a single correction per letter. The extra slots at each end
    // reuse those same features with a different boundary embedding.
    let mut joined = Vec::with_capacity((ids.len() - n) * 3 * WIDTH);
    for (i, &(start, len)) in spans.iter().enumerate() {
        let local = sequences[i + 1].start;
        for j in 0..len {
            let a = (local + j) * WIDTH;
            let b = (start + j) * WIDTH;
            joined.extend_from_slice(&x[a..a + WIDTH]);
            joined.extend_from_slice(&x[b..b + WIDTH]);
            joined.extend_from_slice(&contexts[i * WIDTH..(i + 1) * WIDTH]);
        }
    }
    let delta = feed(w, &format!("{name}.correction"), 0, &joined);
    let mut inputs = [Vec::new(), Vec::new()];
    let mut offsets = Vec::new();
    for (i, &(_, len)) in spans.iter().enumerate() {
        let gate = sigmoid(gates[i]);
        let head = usize::from(sigmoid(switches[i]) >= 0.5);
        let local = sequences[i + 1].start;
        let dst = &mut inputs[head];
        offsets.push((head, dst.len() / WIDTH));
        for slot in 0..len + 2 {
            let j = slot.clamp(1, len) - 1;
            let a = (local + j) * WIDTH;
            let b = (local + j - n) * WIDTH;
            for d in 0..WIDTH {
                dst.push(x[a + d] + gate * delta[b + d]);
            }
        }
    }
    revise(w, reader, spans, &offsets, &mut inputs);
    for (&(_, len), &(head, at)) in spans.iter().zip(&offsets) {
        for slot in 0..len + 2 {
            let role = usize::from(slot == 0) + 2 * usize::from(slot == len + 1);
            let row = (at + slot) * WIDTH;
            add(
                &mut inputs[head][row..row + WIDTH],
                &boundaries[role * WIDTH..(role + 1) * WIDTH],
            );
        }
    }
    let heads = ["phone_head", "sentence_head"];
    let outputs: [Vec<f32>; 2] = std::array::from_fn(|h| {
        if inputs[h].is_empty() {
            Vec::new()
        } else {
            feed(w, &format!("{name}.{}", heads[h]), 0, &inputs[h])
        }
    });
    spans
        .iter()
        .enumerate()
        .map(|(i, &(_, len))| {
            let (head, slot) = offsets[i];
            let width = 2 * PHONES.len();
            Word {
                logits: outputs[head][slot * width..(slot + len + 2) * width].to_vec(),
                context: contexts[i * WIDTH..(i + 1) * WIDTH].to_vec(),
                spelling: spellings[i * WIDTH..(i + 1) * WIDTH].to_vec(),
            }
        })
        .collect()
}

/// Explicit initialisms use the separately trained letter-name predictor.
pub(crate) fn letters(w: &Weights, text: &str) -> Vec<Vec<usize>> {
    let ids: Vec<_> = text.chars().map(encode_char).collect();
    if ids.is_empty() {
        return Vec::new();
    }
    let mut x = w.embedding("readers.0.characters", &ids);
    layer_norm(&mut x, WIDTH);
    let scores = feed(w, "letter_head", 1, &x);
    scores
        .chunks_exact(PHONES.len() * 7)
        .map(|row| {
            row.chunks_exact(PHONES.len())
                .map(|logits| {
                    (1..logits.len()).fold(0, |winner, i| if logits[i] > logits[winner] { i } else { winner })
                })
                .take_while(|&id| id != 0)
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn character_indices_preserve_training_conventions() {
        assert_eq!(encode_char('A'), 3);
        assert_eq!(encode_char('z'), 28);
        assert_eq!(encode_char('0'), 29);
        assert_eq!(encode_char('’'), encode_char('\''));
        assert_eq!(encode_char('—'), encode_char('-'));
        assert_eq!(encode_char('ø'), 2);
    }

    #[test]
    fn context_windows_skip_the_target_and_pad_the_edges() {
        let x: Vec<_> = [1., 2., 3., 4., 5., 600., 700., 8.]
            .into_iter()
            .flat_map(|v| [v; WIDTH])
            .collect();
        let pools = surrounding(&x, 5, 2);
        let values: Vec<_> = pools.chunks_exact(WIDTH).map(|row| row[0]).collect();
        assert_eq!(values, [0.25, 3.5, 2., 0.]);
    }

    #[test]
    fn isolated_words_never_attend_to_the_segment() {
        let mut qkv = vec![0.; 3 * 3 * WIDTH];
        for (i, row) in qkv.chunks_exact_mut(3 * WIDTH).enumerate() {
            row[2 * WIDTH..].fill((i + 1) as f32);
        }
        // The first head of the first query puts 75% of its mass on token 2.
        qkv[0] = (HEAD as f32).sqrt();
        qkv[3 * WIDTH + WIDTH] = 3f32.ln();
        let x = attention(&qkv, &[0..2, 2..3]);
        assert!((x[0] - 1.75).abs() < 1e-6);
        assert!(x[HEAD..2 * WIDTH].iter().all(|&v| v == 1.5));
        assert!(x[2 * WIDTH..].iter().all(|&v| v == 3.));
    }
}

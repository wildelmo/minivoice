//! Single-utterance inference for src/tts/network.py, in evaluation mode.
//! All activations are row-major, with a token or acoustic frame per row.

use std::collections::HashMap;

pub(crate) type Weights = HashMap<String, Vec<f32>>;
const WIDTH: usize = 192;
const ALPHABET: usize = 96;
const BINS: usize = 513;
const MAX_DURATION: usize = 96;
const MAX_TOKENS: usize = 300;
const ENCODER: [usize; 4] = [1, 2, 4, 1];
const DECODER: [usize; 5] = [1, 2, 4, 8, 1];

pub(crate) fn tensor<'a>(
    weights: &'a Weights,
    key: &str,
    size: usize,
) -> Result<&'a [f32], String> {
    let values = weights.get(key).ok_or_else(|| format!("missing {key}"))?;
    if values.len() != size {
        return Err(format!(
            "{key} has {} values, expected {size}",
            values.len()
        ));
    }
    if !values.iter().all(|x| x.is_finite()) {
        return Err(format!("nonfinite value in {key}"));
    }
    Ok(values)
}

pub(crate) struct Affine<'a> {
    weight: &'a [f32],
    bias: &'a [f32],
}

impl<'a> Affine<'a> {
    pub(crate) fn load(
        weights: &'a Weights,
        name: &str,
        inputs: usize,
        outputs: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            weight: tensor(weights, &format!("{name}.weight"), inputs * outputs)?,
            bias: tensor(weights, &format!("{name}.bias"), outputs)?,
        })
    }

    // LayerNorm uses population variance and its learned channel-wise affine transform.
    pub(crate) fn normalize(&self, x: &mut [f32]) {
        let width = self.bias.len();
        for row in x.chunks_exact_mut(width) {
            let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / width as f64;
            let variance = row
                .iter()
                .map(|&v| {
                    let diff = f64::from(v) - mean;
                    diff * diff
                })
                .sum::<f64>()
                / width as f64;
            let inv = ((variance + 1e-5).sqrt().recip()) as f32;
            for (i, value) in row.iter_mut().enumerate() {
                *value = (*value - mean as f32) * inv * self.weight[i] + self.bias[i];
            }
        }
    }

    pub(crate) fn linear(&self, x: &[f32]) -> Vec<f32> {
        let outputs = self.bias.len();
        let inputs = self.weight.len() / outputs;
        let mut y = vec![0.; (x.len() / inputs) * outputs];
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("fma") {
            // SAFETY: both features are available and the kernel checks slice sizes.
            unsafe { self.avx_linear(x, &mut y, inputs) };
            return y;
        }
        self.scalar_columns(x, &mut y, inputs, 0);
        y
    }

    // Also handles the final column in the 97- and 513-channel projections.
    fn scalar_columns(&self, x: &[f32], y: &mut [f32], inputs: usize, start: usize) {
        let outputs = self.bias.len();
        for (row, dest) in x.chunks_exact(inputs).zip(y.chunks_exact_mut(outputs)) {
            for (i, value) in dest.iter_mut().enumerate().skip(start) {
                let w = &self.weight[i * inputs..(i + 1) * inputs];
                *value = row.iter().zip(w).map(|(a, b)| a * b).sum::<f32>() + self.bias[i];
            }
        }
    }

    // A tile computes six frames and sixteen channels. Each weight vector serves
    // six frames, and the two lanes of eight never require horizontal reductions.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,fma")]
    unsafe fn avx_linear(&self, x: &[f32], y: &mut [f32], inputs: usize) {
        use std::arch::x86_64::*;
        const ROWS: usize = 6;
        const COLS: usize = 16;
        let outputs = self.bias.len();
        let frames = x.len() / inputs;
        assert_eq!(self.weight.len(), inputs * outputs);
        assert_eq!(x.len(), inputs * frames);
        assert_eq!(y.len(), outputs * frames);
        let full = outputs / COLS * COLS;
        let mut packed = vec![[0f32; COLS]; inputs];
        for col in (0..full).step_by(COLS) {
            for lane in 0..COLS {
                let offset = (col + lane) * inputs;
                for (slot, &w) in packed.iter_mut().zip(&self.weight[offset..offset + inputs]) {
                    slot[lane] = w;
                }
            }
            // SAFETY: col..col+16 is inside every output row and the bias.
            // Both unaligned loads per packed row read disjoint eight-element halves.
            // The final, partial tile repeats the last valid input row for unused
            // accumulators and only writes the rows that actually exist.
            unsafe {
                let bias_lo = _mm256_loadu_ps(self.bias.as_ptr().add(col));
                let bias_hi = _mm256_loadu_ps(self.bias.as_ptr().add(col + 8));
                for first in (0..frames).step_by(ROWS) {
                    let count = ROWS.min(frames - first);
                    let source: [_; ROWS] = std::array::from_fn(|r| {
                        x.as_ptr().add((first + r.min(count - 1)) * inputs)
                    });
                    let mut lo = [_mm256_setzero_ps(); ROWS];
                    let mut hi = [_mm256_setzero_ps(); ROWS];
                    for (k, w) in packed.iter().enumerate() {
                        let a = _mm256_loadu_ps(w.as_ptr());
                        let b = _mm256_loadu_ps(w.as_ptr().add(8));
                        for r in 0..ROWS {
                            let v = _mm256_set1_ps(*source[r].add(k));
                            lo[r] = _mm256_fmadd_ps(a, v, lo[r]);
                            hi[r] = _mm256_fmadd_ps(b, v, hi[r]);
                        }
                    }
                    for r in 0..count {
                        let dest = y.as_mut_ptr().add((first + r) * outputs + col);
                        _mm256_storeu_ps(dest, _mm256_add_ps(lo[r], bias_lo));
                        _mm256_storeu_ps(dest.add(8), _mm256_add_ps(hi[r], bias_hi));
                    }
                }
            }
        }
        if full != outputs {
            self.scalar_columns(x, y, inputs, full);
        }
    }
}

pub(crate) struct Block<'a> {
    dilation: usize,
    norm: Affine<'a>,
    context: Affine<'a>,
    mix: Affine<'a>,
}

pub(crate) fn blocks<'a>(
    weights: &'a Weights,
    name: &str,
    dilations: &[usize],
    width: usize,
) -> Result<Vec<Block<'a>>, String> {
    dilations
        .iter()
        .enumerate()
        .map(|(i, &dilation)| {
            let prefix = format!("{name}.{i}");
            Ok(Block {
                dilation,
                norm: Affine::load(weights, &format!("{prefix}.norm"), 1, width)?,
                context: Affine::load(weights, &format!("{prefix}.context"), width * 3, width * 2)?,
                mix: Affine::load(weights, &format!("{prefix}.mix"), width, width)?,
            })
        })
        .collect()
}

// Conv1d weights are contiguous in [output, input, kernel] order.
fn neighborhoods(x: &[f32], dilation: usize, width: usize) -> Vec<f32> {
    let mut triples = vec![0.; x.len() * 3];
    let shift = width * dilation;
    for (i, row) in triples.chunks_exact_mut(3).enumerate() {
        row[1] = x[i];
        if i >= shift {
            row[0] = x[i - shift];
        }
        if i + shift < x.len() {
            row[2] = x[i + shift];
        }
    }
    triples
}

impl Block<'_> {
    pub(crate) fn apply(&self, x: &mut [f32]) {
        let width = self.norm.bias.len();
        let mut z = x.to_vec();
        self.norm.normalize(&mut z);
        let context = self
            .context
            .linear(&neighborhoods(&z, self.dilation, width));
        for (gate, channels) in z
            .chunks_exact_mut(width)
            .zip(context.chunks_exact(width * 2))
        {
            let (a, b) = channels.split_at(width);
            for i in 0..width {
                gate[i] = a[i] * (1.0 + (-b[i]).exp()).recip();
            }
        }
        for (value, delta) in x.iter_mut().zip(self.mix.linear(&z)) {
            *value += delta;
        }
    }
}

pub(crate) fn silu(mut x: Vec<f32>) -> Vec<f32> {
    for v in &mut x {
        *v /= 1.0 + (-*v).exp();
    }
    x
}

fn durations(logits: &[f32]) -> Result<Vec<usize>, String> {
    if !logits.iter().all(|v| v.is_finite()) {
        return Err("nonfinite duration logits".into());
    }
    Ok(logits
        .chunks_exact(MAX_DURATION + 1)
        .map(|row| {
            // Skip padding class zero. Torch argmax takes the first tied maximum.
            let mut best = 1;
            for i in 2..=MAX_DURATION {
                if row[i] > row[best] {
                    best = i;
                }
            }
            best
        })
        .collect())
}

pub(crate) fn offsets(durations: &[usize]) -> Vec<f32> {
    let frames: usize = durations.iter().sum();
    let mut data = Vec::with_capacity(12 * frames);
    for &count in durations {
        let size = count as f32;
        for position in 0..count {
            let p = position as f32;
            let mut row = [0.; 12];
            row[0] = (p + 0.5) / size;
            row[1] = p / 8.;
            row[2] = (size - p) / 8.;
            row[3] = size.ln() / 3.;
            for i in 0..4 {
                // Match the rounded multiplier used to train the offset network.
                #[allow(clippy::approx_constant)]
                let angle = 6.283185_f32 * row[i];
                (row[i + 4], row[i + 8]) = angle.sin_cos();
            }
            data.extend_from_slice(&row);
        }
    }
    data
}

/// Predict log magnitude features [frames, 513] and durations in frames.
/// Accepts a single unpadded sequence, as in SpeechModel.predict.
pub fn predict(
    weights: &HashMap<String, Vec<f32>>,
    tokens: &[usize],
) -> Result<(Vec<f32>, Vec<usize>), String> {
    if tokens.is_empty() || tokens.len() > MAX_TOKENS {
        return Err("expected 1 to 300 tokens".into());
    }
    if tokens.iter().any(|&t| t == 0 || t >= ALPHABET) {
        return Err("invalid token ID in unpadded sequence".into());
    }
    let mean = tensor(weights, "mean", BINS)?;
    let scale = tensor(weights, "scale", BINS)?;
    if scale.iter().any(|&s| s <= 0.) {
        return Err("expected positive scale values".into());
    }
    let embedding = tensor(weights, "embedding.weight", ALPHABET * WIDTH)?;
    let encoder = blocks(weights, "encoder", &ENCODER, WIDTH)?;
    let norm = Affine::load(weights, "norm", 1, WIDTH)?;
    let timing0 = Affine::load(weights, "timing.0", WIDTH, WIDTH)?;
    let timing2 = Affine::load(weights, "timing.2", WIDTH, MAX_DURATION + 1)?;
    let offsets0 = Affine::load(weights, "offsets.0", 12, WIDTH)?;
    let offsets2 = Affine::load(weights, "offsets.2", WIDTH, WIDTH)?;
    let decoder = blocks(weights, "decoder", &DECODER, WIDTH)?;
    let output0 = Affine::load(weights, "output.0", 1, WIDTH)?;
    let output1 = Affine::load(weights, "output.1", WIDTH, WIDTH * 2)?;
    let output3 = Affine::load(weights, "output.3", WIDTH * 2, BINS)?;

    let mut x = Vec::with_capacity(tokens.len() * WIDTH);
    for &t in tokens {
        x.extend_from_slice(&embedding[t * WIDTH..(t + 1) * WIDTH]);
    }
    for layer in encoder {
        layer.apply(&mut x);
    }
    norm.normalize(&mut x);
    let counts = durations(&timing2.linear(&silu(timing0.linear(&x))))?;

    if !(2..=3000).contains(&counts.iter().sum::<usize>()) {
        return Err("predicted duration out of range, split the input".into());
    }
    let mut decoded = offsets2.linear(&silu(offsets0.linear(&offsets(&counts))));
    let mut frames = decoded.chunks_exact_mut(WIDTH);
    for (row, &count) in x.chunks_exact(WIDTH).zip(&counts) {
        for frame in frames.by_ref().take(count) {
            for j in 0..WIDTH {
                frame[j] += row[j];
            }
        }
    }
    for layer in decoder {
        layer.apply(&mut decoded);
    }
    output0.normalize(&mut decoded);
    let mut features = output3.linear(&silu(output1.linear(&decoded)));
    for frame in features.chunks_exact_mut(BINS) {
        for j in 0..BINS {
            frame[j] = frame[j] * scale[j] + mean[j];
        }
    }
    if features.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite acoustic features".into());
    }
    Ok((features, counts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projections_match_scalar_including_partial_tiles() {
        let samples = |n| {
            (0..n)
                .map(|i| ((i * 73 % 101) as f32 - 50.) * 0.0023)
                .collect::<Vec<_>>()
        };
        for (rows, inputs, outputs) in [
            (1, 12, 192),
            (6, 192, 97),
            (7, 576, 384),
            (13, 384, 513),
            (3, 4, 15),
        ] {
            let x = samples(rows * inputs);
            let layer = Affine {
                weight: &samples(inputs * outputs),
                bias: &samples(outputs),
            };
            let mut expected = vec![0.; rows * outputs];
            layer.scalar_columns(&x, &mut expected, inputs, 0);
            let actual = layer.linear(&x);
            assert_eq!(actual.len(), expected.len());
            for (&a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 1e-5 * (1. + b.abs()), "{a} != {b}");
            }
        }
    }

    #[test]
    fn dilated_kernel_order_and_zero_padding() {
        let x: Vec<_> = (1..=4 * WIDTH).map(|i| i as f32).collect();
        let triples = neighborhoods(&x, 2, WIDTH);
        for i in 0..2 * WIDTH {
            let j = i + 2 * WIDTH;
            assert_eq!(&triples[3 * i..3 * i + 3], &[0., x[i], x[j]]);
            assert_eq!(&triples[3 * j..3 * j + 3], &[x[i], x[j], 0.]);
        }
    }

    #[test]
    fn timing_ignores_padding_and_uses_first_maximum() {
        let mut logits = vec![0.; 2 * (MAX_DURATION + 1)];
        logits[0] = 100.;
        logits[1] = 1.;
        logits[4] = 1.;
        *logits.last_mut().unwrap() = 2.;
        assert_eq!(durations(&logits).unwrap(), [1, MAX_DURATION]);
        logits[1] = f32::NAN;
        assert!(durations(&logits).is_err());
    }

    #[test]
    fn offsets_restart_at_token_boundaries() {
        let x = offsets(&[2, 1]);
        assert_eq!(x.len(), 36);
        assert_eq!(&x[..4], &[0.25, 0., 0.25, 2f32.ln() / 3.]);
        assert!((x[4] - 1.).abs() < 1e-6);
        assert!(x[8].abs() < 1e-6);
        assert_eq!(&x[12..15], &[0.75, 0.125, 0.125]);
        assert_eq!(&x[24..28], &[0.5, 0., 0.125, 0.]);
    }

    // Identity residual blocks. Route one embedding channel through both
    // timing and output so a sign change is visible at a token boundary.
    fn fixture() -> Weights {
        let mut w = Weights::new();
        let mut add = |name: &str, inputs: usize, outputs: usize| {
            let value = if inputs == 1 { 1. } else { 0. };
            w.insert(format!("{name}.weight"), vec![value; inputs * outputs]);
            w.insert(format!("{name}.bias"), vec![0.; outputs]);
        };
        for (name, count) in [("encoder", 4), ("decoder", 5)] {
            for i in 0..count {
                add(&format!("{name}.{i}.norm"), 1, WIDTH);
                add(&format!("{name}.{i}.context"), 3 * WIDTH, 2 * WIDTH);
                add(&format!("{name}.{i}.mix"), WIDTH, WIDTH);
            }
        }
        add("norm", 1, WIDTH);
        add("timing.0", WIDTH, WIDTH);
        add("timing.2", WIDTH, 97);
        add("offsets.0", 12, WIDTH);
        add("offsets.2", WIDTH, WIDTH);
        add("output.0", 1, WIDTH);
        add("output.1", WIDTH, 2 * WIDTH);
        add("output.3", 2 * WIDTH, BINS);
        w.insert("mean".into(), vec![1.; BINS]);
        w.insert("scale".into(), vec![3.; BINS]);
        let mut embedding = vec![0.; ALPHABET * WIDTH];
        for j in 0..WIDTH {
            let sign = if j % 2 == 0 { 1. } else { -1. };
            embedding[WIDTH + j] = sign;
            embedding[95 * WIDTH + j] = -sign;
        }
        w.insert("embedding.weight".into(), embedding);
        w.get_mut("timing.0.weight").unwrap()[0] = 1.;
        w.get_mut("timing.2.weight").unwrap()[2 * WIDTH] = 1.;
        w.get_mut("timing.2.weight").unwrap()[3 * WIDTH] = -1.;
        w.get_mut("output.1.weight").unwrap()[0] = 1.;
        w.get_mut("output.3.weight").unwrap()[0] = 1.;
        w.get_mut("output.3.bias").unwrap()[BINS - 1] = 2.;
        w
    }

    #[test]
    fn expands_each_token_then_rescales_frame_major_output() {
        let (features, counts) = predict(&fixture(), &[1, 95]).unwrap();
        assert_eq!(counts, [2, 3]);
        assert_eq!(features.len(), 5 * BINS);
        for (i, frame) in features.chunks_exact(BINS).enumerate() {
            let v: f32 = if i < 2 { 1. } else { -1. };
            assert!((frame[0] - (1. + 3. * v / (1. + (-v).exp()))).abs() < 1e-4);
            assert_eq!(frame[BINS - 1], 7.);
        }
    }

    #[test]
    fn rejects_bad_ids_and_invalid_weights() {
        let mut w = fixture();
        for ids in [&[][..], &[0], &[96], &[1; 301]] {
            assert!(predict(&w, ids).is_err());
        }
        w.remove("output.3.bias");
        assert!(predict(&w, &[1]).unwrap_err().contains("output.3.bias"));
        w.get_mut("decoder.4.context.weight").unwrap().pop();
        assert!(predict(&w, &[1])
            .unwrap_err()
            .contains("decoder.4.context.weight"));
        w.get_mut("scale").unwrap()[0] = 0.;
        assert!(predict(&w, &[1]).unwrap_err().contains("scale"));
        w.get_mut("mean").unwrap()[0] = f32::INFINITY;
        assert!(predict(&w, &[1]).unwrap_err().contains("mean"));
    }
}

//! Put back the fine detail that the sound model averages away. Follows finisher.py.
//! Values are stored by frame, then frequency, then channel.
use crate::math::{fast_exp, Matrix};
use crate::waveform;
use crate::weights::Weights;
use std::sync::atomic::{AtomicUsize, Ordering};

const BINS: usize = 513;
const HOP: usize = 256;
const RATE: f64 = 22_050.;

fn sigmoid(x: f32) -> f32 {
    1. / (1. + fast_exp(-x))
}

fn silu(x: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    spread(&mut y, 1 << 16, |_, part| {
        for v in part {
            *v *= sigmoid(*v);
        }
    });
    y
}

/// Divide work on y between threads in fixed pieces. The result does not depend on their number.
fn spread(y: &mut [f32], size: usize, work: impl Fn(usize, &mut [f32]) + Sync) {
    static THREADS: AtomicUsize = AtomicUsize::new(0);
    if THREADS.load(Ordering::Relaxed) == 0 {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get());
        THREADS.store((n / 2).clamp(1, 8), Ordering::Relaxed);
    }
    let pieces = std::sync::Mutex::new(y.chunks_mut(size).enumerate());
    let run = || loop {
        let next = pieces.lock().unwrap().next();
        let Some((i, piece)) = next else { break };
        work(i, piece);
    };
    std::thread::scope(|s| {
        for _ in 1..THREADS.load(Ordering::Relaxed) {
            s.spawn(run);
        }
        run();
    });
}

fn mix(a: f32, b: f32, w: f32) -> f32 {
    if w < 0.5 {
        a + w * (b - a)
    } else {
        b - (b - a) * (1. - w)
    }
}

/// Pulses at the requested pitch and noise elsewhere, as a log spectrum per frame.
fn source(voiced: &[f32], relative: &[f32]) -> Vec<f32> {
    let count = (voiced.len() - 1) * HOP;
    let pitch: Vec<_> = relative.iter().map(|r| (r / 3. + 7.).exp2()).collect();
    let mut wave = waveform::noise(count);
    let mut cycles = 0_f64;
    for (i, sample) in wave.iter_mut().enumerate() {
        let (left, w) = (i / HOP, (i % HOP) as f32 / HOP as f32);
        let hz = mix(pitch[left], pitch[left + 1], w);
        let gain = mix(voiced[left], voiced[left + 1], w);
        cycles += hz as f64;
        let turns = cycles / RATE;
        let distance = (turns - turns.round_ties_even()) as f32 * RATE as f32 / hz;
        *sample = (-0.5 * distance * distance).exp() * gain + (0.15 - 0.143 * gain) * *sample;
    }
    let mut level = waveform::magnitudes(&wave);
    for row in level.chunks_exact_mut(BINS) {
        for v in row.iter_mut() {
            *v = (*v + 1e-3).ln();
        }
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / BINS as f64;
        for v in row {
            *v -= mean as f32;
        }
    }
    level
}

/// A 2-D convolution whose weights are stored by output, frame, frequency and input.
struct Conv {
    weight: Vec<f32>,
    bias: Vec<f32>,
    inputs: usize,
    outputs: usize,
    size: (usize, usize),
}

impl Conv {
    fn new(w: &Weights, name: &str) -> Self {
        let name = format!("finisher.{name}");
        let shape = w.shape(&format!("{name}.weight"));
        let (outputs, inputs, size) = (shape[0], shape[1], (shape[2], shape[3]));
        let stored = w.values(&format!("{name}.weight"));
        let taps = size.0 * size.1;
        let mut weight = vec![0.; stored.len()];
        for (to, from) in weight
            .chunks_exact_mut(inputs * taps)
            .zip(stored.chunks_exact(inputs * taps))
        {
            for c in 0..inputs {
                for k in 0..taps {
                    to[k * inputs + c] = from[c * taps + k];
                }
            }
        }
        Self {
            weight,
            bias: w.slice(&format!("{name}.bias")).to_vec(),
            inputs,
            outputs,
            size,
        }
    }

    /// Compute the outputs of whole frames `first..first + frames`, padded with zeros at the edges.
    fn part(&self, x: &[f32], bins: usize, stride: usize, dilation: usize, first: usize, frames: usize) -> Vec<f32> {
        let (kt, kf) = self.size;
        let (n, row) = (self.inputs, bins * self.inputs);
        let out = bins.div_ceil(stride);
        let total = x.len() / row;
        if (kt, kf) == (1, 1) {
            let x = &x[first * row..(first + frames) * row];
            return Matrix::Float(&self.weight).linear(x, self.outputs, Some(&self.bias));
        }
        let mut near = vec![0.; frames * out * n * kt * kf];
        for (i, cell) in near.chunks_exact_mut(n * kt * kf).enumerate() {
            let (t, f) = (first + i / out, i % out * stride);
            let low = (kf / 2).saturating_sub(f);
            let high = kf.min(bins + kf / 2 - f);
            for a in 0..kt {
                let Some(from) = (t + a * dilation).checked_sub(kt / 2 * dilation).filter(|&j| j < total) else {
                    continue;
                };
                let from = from * row + (f + low - kf / 2) * n;
                let to = (a * kf + low) * n;
                let size = (high - low) * n;
                cell[to..to + size].copy_from_slice(&x[from..from + size]);
            }
        }
        Matrix::Float(&self.weight).linear(&near, self.outputs, Some(&self.bias))
    }

    fn run(&self, x: &[f32], bins: usize, stride: usize) -> Vec<f32> {
        let out = bins.div_ceil(stride) * self.outputs;
        let mut y = vec![0.; x.len() / (bins * self.inputs) * out];
        let step = 528_usize.div_ceil(bins.div_ceil(stride)).min(8);
        spread(&mut y, step * out, |i, part| {
            part.copy_from_slice(&self.part(x, bins, stride, 1, i * step, part.len() / out));
        });
        y
    }
}

fn residual(w: &Weights, name: &str, dilation: usize, bins: usize, x: &mut [f32]) {
    let first = Conv::new(w, &format!("{name}.first"));
    let second = Conv::new(w, &format!("{name}.second"));
    let scale = w.slice(&format!("finisher.{name}.scale"));
    let width = scale.len();
    let active = silu(x);
    let row = bins * width;
    let step = 528_usize.div_ceil(bins).min(8);
    spread(x, step * row, |i, part| {
        let gates = first.part(&active, bins, 1, dilation, i * step, part.len() / row);
        let mut z = vec![0.; part.len()];
        for (to, pair) in z.chunks_exact_mut(width).zip(gates.chunks_exact(2 * width)) {
            let (a, b) = pair.split_at(width);
            for c in 0..width {
                to[c] = a[c] * sigmoid(b[c]);
            }
        }
        let change = second.part(&z, bins, 1, 1, 0, z.len() / row);
        for (to, from) in part.chunks_exact_mut(width).zip(change.chunks_exact(width)) {
            for c in 0..width {
                to[c] += scale[c] * from[c];
            }
        }
    });
}

/// Stretch by four along frequency with both ends aligned, and add to y.
fn widen(x: &[f32], bins: usize, width: usize, y: &mut [f32]) {
    let wide = (bins - 1) * 4 + 1;
    for (to, from) in y.chunks_exact_mut(wide * width).zip(x.chunks_exact(bins * width)) {
        for f in 0..wide {
            let left = f / 4;
            let right = (left + 1).min(bins - 1);
            let part = (f % 4) as f32 / 4.;
            for c in 0..width {
                to[f * width + c] += from[left * width + c] * (1. - part) + from[right * width + c] * part;
            }
        }
    }
}

/// Correct a [frames, 513] log spectrum from the sound model's final states, voicing and pitch.
pub(crate) fn finish(w: &Weights, features: &mut [f32], hidden: &[f32], voiced: &[f32], relative: &[f32]) {
    let frames = voiced.len();
    let (mean, scale) = (w.slice("finisher.mean"), w.slice("finisher.scale"));
    let level = source(voiced, relative);
    let mut planes = Vec::with_capacity(features.len() * 4);
    for (i, (&v, &s)) in features.iter().zip(&level).enumerate() {
        let k = i % BINS;
        planes.extend_from_slice(&[(v - mean[k]) / scale[k], k as f32 / 256. - 1., s, voiced[i / BINS]]);
    }
    let conv = |name: &str, x: &[f32], bins, stride| Conv::new(w, name).run(x, bins, stride);
    let mut top = conv("enter", &planes, 513, 1);
    drop(planes);
    residual(w, "top.0", 1, 513, &mut top);
    residual(w, "top.1", 2, 513, &mut top);
    let mut middle = conv("down1", &silu(&top), 513, 4);
    residual(w, "middle.0", 1, 129, &mut middle);
    residual(w, "middle.1", 3, 129, &mut middle);
    let low = conv("down2", &silu(&middle), 129, 4);
    let context = w.linear("finisher.context", hidden);
    let mut joined = Vec::with_capacity(frames * 33 * 104);
    for (i, row) in low.chunks_exact(96).enumerate() {
        let (t, f) = (i / 33, i % 33);
        joined.extend_from_slice(row);
        joined.extend((0..8).map(|c| context[t * 264 + c * 33 + f]));
    }
    let mut low = conv("join", &joined, 33, 1);
    for (i, dilation) in [1, 2, 4, 1].into_iter().enumerate() {
        residual(w, &format!("bottom.{i}"), dilation, 33, &mut low);
    }
    widen(&conv("up2", &low, 33, 1), 33, 48, &mut middle);
    residual(w, "middle_out.0", 1, 129, &mut middle);
    residual(w, "middle_out.1", 2, 129, &mut middle);
    widen(&conv("up1", &middle, 129, 1), 129, 24, &mut top);
    for (i, dilation) in [1, 2, 1].into_iter().enumerate() {
        residual(w, &format!("top_out.{i}"), dilation, 513, &mut top);
    }
    let change = conv("leave", &silu(&top), 513, 1);
    for (i, (v, d)) in features.iter_mut().zip(change).enumerate() {
        let k = i % BINS;
        // The sound model is already detailed below 800 Hz.
        let weight = ((k as f32 * 22_050. / 1024. - 800.) / 400.).clamp(0., 1.);
        *v += weight * d * scale[k];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_pads_strides_and_dilates() {
        // One output that sums its inputs, weighted by position in the window.
        let conv = Conv {
            weight: (1..=9).map(|v| v as f32).collect(),
            bias: vec![0.5],
            inputs: 1,
            outputs: 1,
            size: (3, 3),
        };
        let mut x = vec![0.; 5 * 4];
        x[2 * 5 + 1] = 1.;
        let y = conv.run(&x, 5, 1);
        assert_eq!(y[5..10], [9.5, 8.5, 7.5, 0.5, 0.5]);
        let far = conv.part(&x, 5, 1, 2, 0, 4);
        assert_eq!(far[1], 8.5);
        assert_eq!(far[6], 0.5);
    }

    #[test]
    fn widening_keeps_both_ends() {
        let mut y = vec![0.; 5];
        widen(&[1., 3.], 2, 1, &mut y);
        assert_eq!(y, [1., 1.5, 2., 2.5, 3.]);
    }
}

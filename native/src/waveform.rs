//! CPU noise texture and phase recovery from frame-major log magnitudes.

use std::ops::{Add, Mul, Sub};

const FFT: usize = 1024;
const HALF: usize = FFT / 2;
const BINS: usize = HALF + 1;
const HOP: usize = 256;

#[derive(Clone, Copy, Default)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    fn scale(self, factor: f32) -> Self {
        Self {
            re: self.re * factor,
            im: self.im * factor,
        }
    }
}

impl Add for Complex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for Complex {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Complex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

// Pack even and odd samples into one half-size complex FFT. The caller
// supplies bit-reversed input so the butterflies can write in natural order.
struct Plan {
    window: [f32; FFT],
    reverse: [usize; HALF],
    roots: [Complex; HALF],
    split: [Complex; HALF],
}

impl Plan {
    fn new() -> Self {
        use std::f64::consts::TAU;
        let mut roots = [Complex::default(); HALF];
        let mut half = 1;
        while half < HALF {
            for j in 0..half {
                let (sin, cos) = (-TAU * j as f64 / (half * 2) as f64).sin_cos();
                roots[half + j] = Complex {
                    re: cos as f32,
                    im: sin as f32,
                };
            }
            half *= 2;
        }
        Self {
            roots,
            reverse: std::array::from_fn(|j| j.reverse_bits() >> (usize::BITS - HALF.ilog2())),
            window: std::array::from_fn(|j| {
                let phase = std::f32::consts::TAU * j as f32 / FFT as f32;
                0.5 - 0.5 * phase.cos()
            }),
            // -i exp(-2 pi i k / FFT) converts the odd part to its real-FFT phase.
            split: std::array::from_fn(|k| {
                let (sin, cos) = (TAU * k as f64 / FFT as f64).sin_cos();
                Complex {
                    re: -sin as f32,
                    im: -cos as f32,
                }
            }),
        }
    }

    fn transform(&self, work: &mut [Complex; HALF]) {
        let mut half = 1;
        while half < HALF {
            let roots = &self.roots[half..half * 2];
            for chunk in work.chunks_exact_mut(half * 2) {
                let (a, b) = chunk.split_at_mut(half);
                for ((left, right), &root) in a.iter_mut().zip(b).zip(roots) {
                    let even = *left;
                    let odd = *right * root;
                    *left = even + odd;
                    *right = even - odd;
                }
            }
            half *= 2;
        }
    }

    fn forward(&self, frame: &[f32], out: &mut [Complex; BINS]) {
        let mut work = [Complex::default(); HALF];
        for (j, slot) in self.reverse.iter().copied().enumerate() {
            work[slot] = Complex {
                re: frame[2 * j] * self.window[2 * j],
                im: frame[2 * j + 1] * self.window[2 * j + 1],
            };
        }
        self.transform(&mut work);
        let dc = work[0];
        out[0] = Complex {
            re: dc.re + dc.im,
            im: 0.,
        };
        out[HALF] = Complex {
            re: dc.re - dc.im,
            im: 0.,
        };
        for k in 1..HALF {
            let a = work[k];
            let b = work[HALF - k].conj();
            out[k] = (a + b + self.split[k] * (a - b)).scale(0.5);
        }
    }

    fn add_inverse(&self, bins: &[Complex], frame: &mut [f32]) {
        // Inverse via conjugation. DC and Nyquist are real by definition.
        let mut work = [Complex::default(); HALF];
        work[0] = Complex {
            re: 0.5 * (bins[0].re + bins[HALF].re),
            im: 0.5 * (bins[HALF].re - bins[0].re),
        };
        for k in 1..HALF {
            let a = bins[k];
            let b = bins[HALF - k].conj();
            work[self.reverse[k]] = (a + b + self.split[k].conj() * (a - b)).conj().scale(0.5);
        }
        self.transform(&mut work);
        let scale = 1. / HALF as f32;
        for (j, x) in work.iter().enumerate() {
            frame[2 * j] += scale * x.re * self.window[2 * j];
            frame[2 * j + 1] -= scale * x.im * self.window[2 * j + 1];
        }
    }

    fn envelope(&self, frames: usize, length: usize) -> Vec<f32> {
        let mut gain = vec![0.; (frames - 1) * HOP + FFT];
        for start in (0..frames * HOP).step_by(HOP) {
            for (dst, &w) in gain[start..start + FFT].iter_mut().zip(&self.window) {
                *dst += w * w;
            }
        }
        for (i, g) in gain.iter_mut().enumerate() {
            *g = if (HALF..HALF + length).contains(&i) {
                g.recip()
            } else {
                0.
            };
        }
        gain
    }
}

/// Seed-17 CPU playback texture in frame-major order, matching harmonic.acoustic.
pub fn texture(frames: usize) -> Result<Vec<f32>, String> {
    if !(2..=3000).contains(&frames) {
        return Err("expected 2 to 3000 noise frames".into());
    }
    // Each hop is a multiple of 16. Pair the two halves of each uniform
    // block in the same order as CPU float32 randn, with no scalar tail.
    let length = (frames - 1) * HOP;
    let mut signal = vec![0.; length + FFT];
    let interior = &mut signal[HALF..HALF + length];
    for (block, out) in crate::uniform(length)
        .chunks_exact(16)
        .zip(interior.chunks_exact_mut(16))
    {
        for j in 0..8 {
            let radius = (-2. * (1. - block[j]).ln()).sqrt();
            let (sin, cos) = (std::f32::consts::TAU * block[j + 8]).sin_cos();
            out[j] = radius * cos;
            out[j + 8] = radius * sin;
        }
    }

    // Centered Hann transform with zero padding. The reference uses one
    // RMS magnitude across all frames and bins, including DC and Nyquist.
    let plan = Plan::new();
    let mut spectrum = [Complex::default(); BINS];
    let mut values = Vec::with_capacity(frames * BINS);
    let mut energy = 0.0_f64;
    for frame in signal.windows(FFT).step_by(HOP) {
        plan.forward(frame, &mut spectrum);
        for z in &spectrum {
            let power = z.re * z.re + z.im * z.im;
            energy += f64::from(power);
            values.push(power.sqrt());
        }
    }
    let log_rms = ((energy / values.len() as f64) as f32).sqrt().ln();
    for value in &mut values {
        *value = ((*value + 1e-3).ln() - log_rms + 0.2886) / 0.6413;
    }
    Ok(values)
}

fn pcm(signal: &[f32]) -> Result<Vec<i16>, String> {
    // Running form of convolution with the first 512 powers of 0.94.
    const EMPHASIS: f32 = 0.94;
    let tail = EMPHASIS.powi(512);
    let mut prev = 0.;
    let mut peak = 0.0_f32;
    let mut samples = Vec::with_capacity(signal.len());
    for (i, &x) in signal.iter().enumerate() {
        prev = x + EMPHASIS * prev;
        if i >= 512 {
            prev -= tail * signal[i - 512];
        }
        if !prev.is_finite() {
            return Err("nonfinite waveform".into());
        }
        peak = peak.max(prev.abs());
        samples.push(prev);
    }
    let divisor = (peak / 0.97).max(1.);
    Ok(samples
        .into_iter()
        .map(|s| (s / divisor * 32767.).round_ties_even() as i16)
        .collect())
}

/// `features` is [frames, 513]. Initial phase `angles` is [513, frames] in radians.
pub fn synthesize(
    features: &[f32],
    frames: usize,
    angles: &[f32],
    iterations: usize,
) -> Result<Vec<i16>, String> {
    if frames < 2
        || frames.checked_mul(BINS) != Some(features.len())
        || features.len() != angles.len()
    {
        return Err("expected at least two full spectral frames and matching angles".into());
    }
    if iterations == 0 || !features.iter().chain(angles).all(|v| v.is_finite()) {
        return Err("invalid acoustic prediction, phase or iteration count".into());
    }
    let plan = Plan::new();
    let length = (frames - 1) * HOP + HOP / 2;
    let gain = plan.envelope(frames, length);
    let mut signal = vec![0.; gain.len()];
    let mut magnitude = Vec::with_capacity(features.len());
    let mut estimate = Vec::with_capacity(features.len());
    let mut previous = vec![Complex::default(); features.len()];
    for (t, row) in features.chunks_exact(BINS).enumerate() {
        for (k, &x) in row.iter().enumerate() {
            let m = x.clamp(0., 10.).exp_m1() / 50.;
            let (im, re) = angles[k * frames + t].sin_cos();
            magnitude.push(m);
            estimate.push(Complex { re, im }.scale(m));
        }
    }
    let mut rebuilt = [Complex::default(); BINS];
    for step in 0..=iterations {
        signal.fill(0.);
        for (t, bins) in estimate.chunks_exact(BINS).enumerate() {
            let start = t * HOP;
            plan.add_inverse(bins, &mut signal[start..start + FFT]);
        }
        // The centered crop is re-padded with zeros on each forward pass.
        for (sample, &g) in signal.iter_mut().zip(&gain) {
            *sample *= g;
        }
        if step == iterations {
            break;
        }
        for t in 0..frames {
            let start = t * HOP;
            plan.forward(&signal[start..start + FFT], &mut rebuilt);
            for (k, &z) in rebuilt.iter().enumerate() {
                let i = t * BINS + k;
                let dir = z - previous[i].scale(0.48);
                previous[i] = z;
                let norm = (dir.re * dir.re + dir.im * dir.im).sqrt().max(1e-8);
                estimate[i] = dir.scale(magnitude[i] / norm);
            }
        }
    }
    pcm(&signal[HALF..HALF + length])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_matches_cpu_playback_at_edges_and_interior_bins() {
        // Selected entries from harmonic.acoustic.texture(1, frames, "cpu", False).
        for (frames, first, middle, last) in [
            (2, 0.6841978, -0.08559233, -0.33914247),
            (17, -0.07675304, 1.1739082, -1.4676892),
            (3000, -0.13636512, -0.3717355, -2.6411433),
        ] {
            let values = texture(frames).unwrap();
            assert_eq!(values.len(), frames * BINS);
            assert!(values.iter().all(|v| v.is_finite()));
            assert!((values[0] - first).abs() < 1e-5);
            assert!((values[(frames / 2) * BINS + 347] - middle).abs() < 1e-5);
            assert!((values[frames * BINS - 1] - last).abs() < 1e-5);
        }
        assert_eq!(texture(17).unwrap(), texture(17).unwrap());
    }

    #[test]
    fn texture_rejects_invalid_lengths_before_allocation() {
        for frames in [0, 1, 3001, usize::MAX] {
            assert!(texture(frames).is_err());
        }
    }

    #[test]
    fn real_fft_matches_direct_sums_and_inverts_to_windowed_samples() {
        let plan = Plan::new();
        let x: [f32; FFT] = std::array::from_fn(|j| (j * 317 % 101) as f32 / 50. - 1.);
        let mut freq = [Complex::default(); BINS];
        plan.forward(&x, &mut freq);
        for k in [0, 1, 47, 142, 256, 511, 512] {
            let (mut re, mut im) = (0., 0.);
            for (j, &sample) in x.iter().enumerate() {
                let phase = -std::f64::consts::TAU * (j * k) as f64 / FFT as f64;
                let value = (sample * plan.window[j]) as f64;
                re += value * phase.cos();
                im += value * phase.sin();
            }
            assert!((re - freq[k].re as f64).abs() < 0.00005);
            assert!((im - freq[k].im as f64).abs() < 0.00005);
        }
        let mut frame = [0.; FFT];
        plan.add_inverse(&freq, &mut frame);
        for j in 0..FFT {
            assert!((frame[j] - x[j] * plan.window[j].powi(2)).abs() < 0.000001);
        }
    }

    #[test]
    fn sparse_spectrum_matches_reference_across_overlapping_frames() {
        // src.tts.signal.synthesize, seed 17. Zero bins are independent of phase.
        let mut x = [0.; BINS * 3];
        let mut a = [0.; BINS * 3];
        x[5] = 3.;
        x[BINS + 11] = 4.;
        x[BINS * 2 + 7] = 5.;
        a[5 * 3] = 1.3694139;
        a[11 * 3 + 1] = 6.053174;
        a[7 * 3 + 2] = 0.16866562;
        let result = synthesize(&x, 3, &a, 3).unwrap();
        assert_eq!(result.len(), 640);
        let positions = [0, 1, 120, 127, 128, 129, 246, 355, 512, 639];
        let expected = [-14, -26, 673, 750, 752, 753, -734, -1383, -1731, -1358];
        for (pos, value) in positions.into_iter().zip(expected) {
            assert!(result[pos].abs_diff(value) <= 1, "sample {pos}");
        }
    }

    #[test]
    fn quiet_audio_stays_quiet_and_hot_audio_is_attenuated() {
        let quiet = pcm(&[0.25, 0., 0.]).unwrap();
        assert_eq!(quiet, [8192, 7700, 7238]);
        let hot = pcm(&[-2., 0.]).unwrap();
        assert_eq!(hot[0], -31784);
        let empty = [0.; BINS * 2];
        assert_eq!(synthesize(&empty, 2, &empty, 2).unwrap(), vec![0; 384]);
    }

    #[test]
    fn invalid_inputs_fail_before_reconstruction() {
        let data = [0.; BINS * 2];
        let mut invalid = data;
        invalid[0] = f32::NAN;
        assert!(synthesize(&data, 2, &data, 0).is_err());
        assert!(synthesize(&data, 2, &invalid, 1).is_err());
        assert!(synthesize(&invalid, 2, &data, 1).is_err());
        assert!(synthesize(&data, 2, &data[1..], 1).is_err());
        assert!(synthesize(&data, usize::MAX, &data, 1).is_err());
        assert!(synthesize(&data[..BINS], 1, &data[..BINS], 1).is_err());
    }
}

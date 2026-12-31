//! Small CPU operations used by the frozen voice. All matrices are row-major.
#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

/// exp in plain arithmetic, so that the compiler can handle several values at once.
#[inline]
pub(crate) fn fast_exp(x: f32) -> f32 {
    let x = x.clamp(-87., 88.);
    let shifted = x * std::f32::consts::LOG2_E + 12_582_912.;
    let n = shifted - 12_582_912.;
    let r = (x - n * 0.693_359_4) + n * 2.121_944_4e-4;
    let p = 1.987_569_1e-4 * r + 1.398_199_9e-3;
    let p = ((((p * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r + 0.166_666_66) * r + 0.5) * r * r + r + 1.;
    p * f32::from_bits(shifted.to_bits().wrapping_add(127) << 23)
}

// Approximate the normal CDF (Abramowitz & Stegun 26.2.17).
#[inline]
pub(crate) fn gelu(x: f32) -> f32 {
    let t = (1.0 + 0.2316419 * x.abs()).recip();
    let poly = ((((1.3302745 * t - 1.8212559) * t + 1.7814779) * t - 0.35656378) * t + 0.31938154) * t;
    let tail = 0.3989423 * (-0.5 * x * x).exp() * poly;
    x * if x < 0. { tail } else { 1. - tail }
}

pub(crate) fn softmax(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    for v in x {
        *v /= sum;
    }
}

pub(crate) fn layer_norm(x: &mut [f32], width: usize) {
    for row in x.chunks_exact_mut(width) {
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / width as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / width as f64;
        let inv = (var + 1e-5).sqrt().recip() as f32;
        for v in row {
            *v = (*v - mean as f32) * inv;
        }
    }
}

/// The two representations have identical row layouts. Signed bytes use
/// one f32 scale per output channel, exactly as in the training export.
#[derive(Clone, Copy)]
pub(crate) enum Matrix<'a> {
    Float(&'a [f32]),
    Packed(&'a [u8], &'a [f32]),
}
impl Matrix<'_> {
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Float(w) => w.len(),
            Self::Packed(w, _) => w.len(),
        }
    }

    #[inline]
    pub(crate) fn row(self, index: usize, out: &mut [f32]) {
        let len = out.len();
        let r = index * len..(index + 1) * len;
        match self {
            Self::Float(w) => out.copy_from_slice(&w[r]),
            Self::Packed(w, s) => {
                let scale = s[index];
                for (v, &q) in out.iter_mut().zip(&w[r]) {
                    *v = (q as i8 as f32) * scale;
                }
            }
        }
    }

    pub(crate) fn linear(self, x: &[f32], outputs: usize, bias: Option<&[f32]>) -> Vec<f32> {
        let inputs = self.len() / outputs;
        assert_eq!(self.len(), inputs * outputs);
        assert_eq!(x.len() % inputs, 0);
        if let Some(b) = bias {
            assert_eq!(b.len(), outputs)
        }
        let mut y = vec![0.; (x.len() / inputs) * outputs];
        if y.is_empty() {
            return y;
        }
        // The spelling scorer advances one recurrent step at a time. A direct
        // dot product avoids transposing the same FP32 matrices at every step.
        if let Self::Float(w) = self {
            if x.len() == inputs && inputs % 8 == 0 {
                for (i, row) in w.chunks_exact(inputs).enumerate() {
                    let mut acc = [0.; 8];
                    for (a, b) in row.chunks_exact(8).zip(x.chunks_exact(8)) {
                        for j in 0..8 {
                            acc[j] += a[j] * b[j];
                        }
                    }
                    y[i] = acc.into_iter().sum::<f32>() + bias.map_or(0., |b| b[i]);
                }
                return y;
            }
        }
        let mut start = 0;
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
            // SAFETY: AVX and FMA were detected, dimensions checked above.
            unsafe {
                start = self.avx(x, &mut y, inputs, outputs, bias);
            }
        }
        if start < outputs {
            let mut tmp = vec![0.; inputs];
            for j in start..outputs {
                self.row(j, &mut tmp);
                let b = bias.map_or(0., |v| v[j]);
                for (row, out) in x.chunks_exact(inputs).zip(y.chunks_exact_mut(outputs)) {
                    out[j] = row.iter().zip(&tmp).map(|(v, w)| v * w).sum::<f32>() + b;
                }
            }
        }
        y
    }

    /// Each tile expands only 16 output rows, reused for all input frames.
    /// The rest of the model stays in its original compressed representation.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,fma")]
    unsafe fn avx(self, x: &[f32], y: &mut [f32], inputs: usize, outputs: usize, bias: Option<&[f32]>) -> usize {
        use std::arch::x86_64::*;
        const ROWS: usize = 6;
        let frames = x.len() / inputs;
        let full = outputs / 16 * 16;
        let mut tile = vec![[0f32; 16]; inputs];
        let mut temp = vec![0.; inputs];
        let zeros = [0.; 16];
        for col in (0..full).step_by(16) {
            for lane in 0..16 {
                self.row(col + lane, &mut temp);
                for (slot, &v) in tile.iter_mut().zip(&temp) {
                    slot[lane] = v;
                }
            }
            let b = bias.map_or(&zeros[..], |v| &v[col..col + 16]);
            // SAFETY: each tile and bias has 16 values. The last group repeats
            // its final input row and only commits the rows present in y.
            unsafe {
                let b0 = _mm256_loadu_ps(b.as_ptr());
                let b1 = _mm256_loadu_ps(b.as_ptr().add(8));
                for first in (0..frames).step_by(ROWS) {
                    let n = ROWS.min(frames - first);
                    let src: [_; ROWS] = std::array::from_fn(|r| x.as_ptr().add((first + r.min(n - 1)) * inputs));
                    let mut a = [_mm256_setzero_ps(); ROWS];
                    let mut c = a;
                    for (k, w) in tile.iter().enumerate() {
                        let lo = _mm256_loadu_ps(w.as_ptr());
                        let hi = _mm256_loadu_ps(w.as_ptr().add(8));
                        for r in 0..ROWS {
                            let s = _mm256_set1_ps(*src[r].add(k));
                            a[r] = _mm256_fmadd_ps(s, lo, a[r]);
                            c[r] = _mm256_fmadd_ps(s, hi, c[r]);
                        }
                    }
                    for r in 0..n {
                        let ptr = y.as_mut_ptr().add((first + r) * outputs + col);
                        _mm256_storeu_ps(ptr, _mm256_add_ps(a[r], b0));
                        _mm256_storeu_ps(ptr.add(8), _mm256_add_ps(c[r], b1));
                    }
                }
            }
        }
        full
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_projection_handles_signed_bytes_and_partial_tiles() {
        let data: Vec<_> = (0..35 * 9).map(|i| (i % 255) as u8).collect();
        let x: Vec<_> = (0..9 * 7).map(|i| (i % 8) as f32 / 8.).collect();
        let scales: Vec<_> = (1..=35).map(|i| i as f32 / 256.).collect();
        let bias = vec![0.5; 35];
        let y = Matrix::Packed(&data, &scales).linear(&x, 35, Some(&bias));
        for (i, row) in x.chunks_exact(9).enumerate() {
            for j in 0..35 {
                let dot = (0..9).map(|k| row[k] * (data[9 * j + k] as i8 as f32)).sum::<f32>();
                assert_eq!(y[i * 35 + j], dot * scales[j] + 0.5);
            }
        }
    }
}

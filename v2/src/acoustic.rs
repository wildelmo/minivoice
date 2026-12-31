//! The context-conditioned harmonic decoder. All sequences here are unpadded.
use crate::math::{layer_norm, sigmoid};
use crate::weights::Weights;

const WIDTH: usize = 320;
const TEXT_WIDTH: usize = 192;
const BINS: usize = 513;
const KNOTS: usize = 65;
const FRAME_LIMIT: usize = 4096;

fn silu(mut x: Vec<f32>) -> Vec<f32> {
    for v in &mut x {
        *v *= sigmoid(*v);
    }
    x
}

fn blocks(w: &Weights, group: &str, dilations: &[usize], x: &mut [f32]) {
    for (index, &dilation) in dilations.iter().enumerate() {
        let base = format!("acoustic.{group}.{index}");
        let mut z = w.norm(&format!("{base}.norm"), x);
        let gates = w.conv(&format!("{base}.context"), &z, dilation);
        for (row, pair) in z.chunks_exact_mut(WIDTH).zip(gates.chunks_exact(WIDTH * 2)) {
            let (a, b) = pair.split_at(WIDTH);
            for i in 0..WIDTH {
                row[i] = a[i] * sigmoid(b[i]);
            }
        }
        for (value, delta) in x.iter_mut().zip(w.linear(&format!("{base}.mix"), &z)) {
            *value += delta;
        }
    }
}

fn durations(timing: &[f32]) -> Result<Vec<usize>, String> {
    if !timing.iter().all(|v| v.is_finite()) {
        return Err("invalid timing prediction".into());
    }
    let counts: Vec<_> = timing
        .iter()
        .map(|v| v.exp().round_ties_even().clamp(1., 96.) as usize)
        .collect();
    if !(2..=FRAME_LIMIT).contains(&counts.iter().sum::<usize>()) {
        return Err("invalid predicted length, split the text into shorter passages".into());
    }
    Ok(counts)
}

/// The four position features and their sine and cosine match network.expand.
fn offsets(counts: &[usize]) -> Vec<f32> {
    let mut rows = Vec::with_capacity(12 * counts.iter().sum::<usize>());
    for &count in counts {
        let size = count as f32;
        let log_size = size.ln() / 3.;
        for position in 0..count {
            let p = position as f32;
            let mut row = [0.; 12];
            row[..4].copy_from_slice(&[(p + 0.5) / size, p / 8., (size - p) / 8., log_size]);
            for i in 0..4 {
                // The training code uses this rounded literal.
                #[allow(clippy::approx_constant)]
                let angle = 6.283185_f32 * row[i];
                (row[4 + i], row[8 + i]) = angle.sin_cos();
            }
            rows.extend_from_slice(&row);
        }
    }
    rows
}

/// Smooth the relative pitch over five frames weighted by the predicted voicing.
/// Both averages include zero padding, including in the minimum divisor.
fn controls(raw: &[f32]) -> Vec<f32> {
    let voice: Vec<_> = raw.chunks_exact(3).map(|row| sigmoid(row[0])).collect();
    let mut pitch = Vec::with_capacity(raw.len());
    for (i, &prob) in voice.iter().enumerate() {
        let mut weighted = 0.;
        let mut total = 0.;
        for j in i.saturating_sub(2)..(i + 3).min(voice.len()) {
            weighted += voice[j] * raw[j * 3 + 1];
            total += voice[j];
        }
        let relative = ((weighted / 5.) / (total / 5.).max(1e-5)).clamp(-1.7, 4.2);
        pitch.extend_from_slice(&[prob, prob * relative, relative]);
    }
    pitch
}

fn condition_pitch(w: &Weights, x: &mut [f32]) -> Vec<f32> {
    let raw = {
        let mut z = x.to_vec();
        blocks(w, "pdec", &[1, 2, 4, 8, 1], &mut z);
        w.linear("acoustic.pout.1", &w.norm("acoustic.pout.0", &z))
    };
    let pitch = controls(&raw);
    let features = w.linear("acoustic.pin.2", &silu(w.linear("acoustic.pin.0", &pitch)));
    // The energy projection has one input and no bias.
    let energy = w.values("acoustic.energy.weight");
    for ((row, projected), control) in x
        .chunks_exact_mut(WIDTH)
        .zip(features.chunks_exact(WIDTH))
        .zip(raw.chunks_exact(3))
    {
        for i in 0..WIDTH {
            row[i] = (row[i] + projected[i]) + energy[i] * control[2];
        }
    }
    pitch
}

fn interpolate(knots: &[f32], bin: usize) -> f32 {
    // Linear interpolation with both endpoints aligned (65 samples to 513).
    let left = bin / 8;
    let right = (left + 1).min(KNOTS - 1);
    let part = (bin % 8) as f32 / 8.;
    knots[left] * (1. - part) + knots[right] * part
}

fn spectrum(w: &Weights, x: &[f32], pitch: &[f32]) -> Vec<f32> {
    let h = silu(w.linear("acoustic.head.1", &w.norm("acoustic.head.0", x)));
    let mut features = w.linear("acoustic.out", &h);
    let gains = w.linear("acoustic.gain", &h);
    let scale = w.slice("acoustic.scale");
    let mean = w.slice("acoustic.mean");
    let spacing = (std::f64::consts::TAU * 22_050. / 1024.) as f32;
    for ((bins, gain), p) in features
        .chunks_exact_mut(BINS)
        .zip(gains.chunks_exact(3 * KNOTS))
        .zip(pitch.chunks_exact(3))
    {
        let hz = (p[2] / 3. + 7.).exp2();
        for i in 0..BINS {
            let phase = i as f32 * spacing / hz;
            let mut comb = 0.;
            for k in 0..3 {
                comb += interpolate(&gain[k * KNOTS..], i) * ((k + 1) as f32 * phase).cos();
            }
            bins[i] = (bins[i] + comb * p[0]) * scale[i] + mean[i];
        }
    }
    features
}

pub(crate) struct Sound {
    pub durations: Vec<usize>,
    /// Row-major log spectrum [frames, 513].
    pub features: Vec<f32>,
    /// The decoder's final states [frames, 320].
    pub hidden: Vec<f32>,
    /// One when a frame is voiced, otherwise zero.
    pub voiced: Vec<f32>,
    /// Pitch relative to 128 Hz, in units of four semitones.
    pub relative: Vec<f32>,
}

pub(crate) fn predict(w: &Weights, ids: &[usize], context: &[f32]) -> Result<Sound, String> {
    if ids.is_empty()
        || ids.len() > FRAME_LIMIT
        || ids.iter().any(|id| !(1..75).contains(id))
        || context.len() != ids.len() * TEXT_WIDTH
        || !context.iter().all(|v| v.is_finite())
    {
        return Err("expected unpadded RC1 phonemes with one context vector per token".into());
    }
    let encoded = {
        let mut words = context.to_vec();
        layer_norm(&mut words, TEXT_WIDTH);
        let mut values = w.embedding("acoustic.embedding", ids);
        for (v, projected) in values.iter_mut().zip(w.linear("acoustic.word.1", &words)) {
            *v += projected;
        }
        blocks(w, "encoder", &[1, 2, 4, 1], &mut values);
        w.norm("acoustic.norm", &values)
    };
    let timing = w.linear("acoustic.timing.2", &silu(w.linear("acoustic.timing.0", &encoded)));
    let counts = durations(&timing)?;
    let mut x = w.linear(
        "acoustic.offsets.2",
        &silu(w.linear("acoustic.offsets.0", &offsets(&counts))),
    );
    let mut frames = x.chunks_exact_mut(WIDTH);
    for (unit, &count) in encoded.chunks_exact(WIDTH).zip(&counts) {
        for row in frames.by_ref().take(count) {
            for i in 0..WIDTH {
                row[i] += unit[i];
            }
        }
    }
    let pitch = condition_pitch(w, &mut x);
    blocks(w, "decoder", &[1, 2, 4, 8, 1], &mut x);
    let features = spectrum(w, &x, &pitch);
    if !features.iter().all(|v| v.is_finite()) {
        return Err("nonfinite acoustic prediction".into());
    }
    Ok(Sound {
        durations: counts,
        features,
        voiced: pitch.chunks_exact(3).map(|p| f32::from(p[0] >= 0.5)).collect(),
        relative: pitch.chunks_exact(3).map(|p| p[2]).collect(),
        hidden: x,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_bounds_and_token_positions() {
        assert_eq!(durations(&[-4., 1., 6.]).unwrap(), [1, 3, 96]);
        assert!(durations(&[0.]).is_err());
        assert!(durations(&[6.; 43]).is_err());
        assert!(durations(&[f32::NAN]).is_err());
        let rows = offsets(&[1, 2]);
        assert_eq!(&rows[..4], &[0.5, 0., 0.125, 0.]);
        assert_eq!(&rows[12..15], &[0.25, 0., 0.25]);
        assert_eq!(&rows[24..27], &[0.75, 0.125, 0.125]);
    }

    #[test]
    fn smoothed_pitch_respects_voicing_and_range() {
        let raw = [0., 9., 0., -200., 100., 0., 0., 1., 0., 0., -8., 0.];
        let pitch = controls(&raw);
        assert_eq!(&pitch[..3], &[0.5, 2.1, 4.2]);
        assert_eq!(&pitch[9..], &[0.5, -0.85, -1.7]);
        assert_eq!(controls(&[-200., 5., 0.]), [0., 0., 0.]);
    }

    #[test]
    fn interpolate_harmonic_gains_at_every_bin() {
        let knots: [f32; KNOTS] = std::array::from_fn(|i| i as f32);
        for i in 0..BINS {
            assert_eq!(interpolate(&knots, i), i as f32 / 8.);
        }
    }
}

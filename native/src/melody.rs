//! Three-seed pitch and timing inference for src/tts/harmonic/voice.py.

use crate::network::{blocks, tensor, Affine, Weights};

type Controls = (Vec<usize>, Vec<f32>, Vec<f32>);
const SEEDS: usize = 3;
const ALPHABET: usize = 96;
const BASE_ROWS: usize = 46; // 45 distinct unstressed symbols plus embedding row zero.
const DILATIONS: [usize; 6] = [1, 2, 4, 8, 16, 1];
const FRAME_LIMIT: usize = 3000;

// The punctuation mark belongs to the phrase it ends. When a sentence has
// punctuation followed by an open phrase, only the last actual mark is flagged.
fn context(ids: &[usize]) -> Vec<f32> {
    let mark = |id: &usize| (2..=5).contains(id);
    let last = ids.iter().rposition(mark).unwrap_or(ids.len() - 1);
    let mut x = Vec::with_capacity(8 * ids.len());
    let mut start = 0;
    while start < ids.len() {
        let end = ids[start..]
            .iter()
            .position(mark)
            .map_or(ids.len() - 1, |i| start + i);
        for i in start..=end {
            let offset = i + 1 - start;
            x.extend_from_slice(&[
                i as f32 / ids.len() as f32,
                offset as f32 / (end + 1 - start) as f32,
                (end - i).min(30) as f32 / 30.,
                offset.min(30) as f32 / 30.,
                (ids[end] == 5) as u8 as f32,
                (ids[end] == 3) as u8 as f32,
                (ids[end] == 4) as u8 as f32,
                (end == last) as u8 as f32,
            ]);
        }
        start = end + 1;
    }
    x
}

// Integer buffers are stored as float32 in the native package. Validate the
// whole map before casting any index, including entries absent from this text.
fn indices<'a>(weights: &'a Weights, key: &str, rows: usize) -> Result<&'a [f32], String> {
    let map = tensor(weights, key, ALPHABET)?;
    if map
        .iter()
        .any(|&v| !(0.0..rows as f32).contains(&v) || v.fract() != 0.)
    {
        return Err(format!("invalid embedding index in {key}"));
    }
    Ok(map)
}

fn predict(
    weights: &Weights,
    name: &str,
    ids: &[usize],
    positions: &[f32],
    width: usize,
) -> Result<Vec<f32>, String> {
    let b = indices(weights, &format!("{name}.b"), BASE_ROWS)?;
    let s = indices(weights, &format!("{name}.s"), 4)?;
    let base = tensor(weights, &format!("{name}.base.weight"), BASE_ROWS * width)?;
    let stress = tensor(weights, &format!("{name}.stress.weight"), 4 * width)?;
    let ctx = Affine::load(weights, &format!("{name}.ctx"), 8, width)?;
    let layers = blocks(weights, &format!("{name}.body"), &DILATIONS, width)?;
    let norm = Affine::load(weights, &format!("{name}.out.0"), 1, width)?;
    let out = Affine::load(weights, &format!("{name}.out.2"), width, 7)?;

    let mut x = ctx.linear(positions);
    for (&id, row) in ids.iter().zip(x.chunks_exact_mut(width)) {
        let start = b[id] as usize * width;
        let stress_start = s[id] as usize * width;
        for j in 0..width {
            row[j] += base[start + j] + stress[stress_start + j];
        }
    }
    for layer in layers {
        layer.apply(&mut x);
    }
    norm.normalize(&mut x);
    let y = out.linear(&x);
    if y.iter().any(|v| !v.is_finite()) {
        return Err(format!("nonfinite prediction from {name}"));
    }
    Ok(y)
}

// NumPy interpolates the three phone thirds in double precision. Keep the
// unclipped probability for voicing, but clip each knot before weighting pitch.
fn contour(counts: &[usize], prediction: &[[f32; 7]]) -> Result<(Vec<f32>, Vec<f32>), String> {
    let mut points = Vec::with_capacity(3 * counts.len());
    let mut frames = 0;
    for (&count, row) in counts.iter().zip(prediction) {
        for k in 0..3 {
            let t = frames as f64 + count as f64 * (k as f64 + 0.5) / 3. - 0.5;
            let pitch = 4. * row[k + 1];
            if !pitch.is_finite() {
                return Err("nonfinite pitch point".into());
            }
            let v = (1. + (-row[k + 4]).exp()).recip();
            points.push([t, f64::from(pitch), f64::from(v), f64::from(v.max(0.02))]);
        }
        frames += count;
    }
    let mut voiced = Vec::with_capacity(frames);
    let mut weighted = Vec::with_capacity(frames);
    let mut left = 0;
    for frame in 0..frames {
        let t = frame as f64;
        while left + 1 < points.len() && points[left + 1][0] <= t {
            left += 1;
        }
        let a = points[left];
        let interpolate = |k: usize| {
            if t <= a[0] || left + 1 == points.len() {
                return a[k];
            }
            let b = points[left + 1];
            a[k] + (b[k] - a[k]) / (b[0] - a[0]) * (t - a[0])
        };
        voiced.push(if interpolate(2) > 0.5 { 1. } else { 0. });
        let weight = interpolate(3);
        weighted.push((interpolate(1) * weight, weight));
    }

    // Interior of a nine-point Hann window, with edge padding on both ends.
    const KERNEL: [f64; 7] = [
        0.14644660940672627,
        0.5,
        0.8535533905932737,
        1.,
        0.8535533905932737,
        0.5,
        0.14644660940672627,
    ];
    let mut log_pitch = Vec::with_capacity(frames);
    for frame in 0..frames {
        let (mut sum, mut total) = (0., 0.);
        for (j, window) in KERNEL.iter().enumerate() {
            let index = (frame + j).saturating_sub(3).min(frames - 1);
            let (pitch, weight) = weighted[index];
            sum += window * pitch;
            total += window * weight;
        }
        let mut hz = (sum / total / 12. + 7.).exp2();
        if hz < 104. {
            hz = 88. + 16. * ((hz - 104.) / 16.).exp();
        }
        let log_hz = hz.log2() as f32;
        if !log_hz.is_finite() || !log_hz.exp2().is_finite() {
            return Err("nonfinite pitch".into());
        }
        log_pitch.push(log_hz);
    }
    Ok((voiced, log_pitch))
}

fn decode(prediction: &[[f32; 7]]) -> Result<Controls, String> {
    let mut counts = Vec::with_capacity(prediction.len());
    let mut total = 0;
    for row in prediction {
        if row.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite prosody".into());
        }
        let count = row[0].exp().round_ties_even().max(1.);
        if count > (FRAME_LIMIT - total) as f32 {
            return Err("predicted duration out of range, split the input".into());
        }
        total += count as usize;
        counts.push(count as usize);
    }
    if total < 2 {
        return Err("expected at least two frames".into());
    }
    let (voiced, log_pitch) = contour(&counts, prediction)?;
    Ok((counts, voiced, log_pitch))
}

/// Return token durations, binary frame voicing and frame log2 pitch in Hz.
pub fn controls(weights: &Weights, ids: &[usize], width: usize) -> Result<Controls, String> {
    if !matches!(width, 128 | 256) {
        return Err("unsupported melody width".into());
    }
    if !(1..=512).contains(&ids.len()) || ids.iter().any(|id| !(1..=74).contains(id)) {
        return Err("expected 1 to 512 unpadded phoneme IDs".into());
    }
    let positions = context(ids);
    let mut prediction = vec![[0.; 7]; ids.len()];
    // Average logits before exponentiating durations or applying the sigmoid.
    // The timing and pitch checkpoints were selected at different epochs.
    for (head, columns) in [("timing", 0..1), ("pitch", 1..7)] {
        for seed in 0..SEEDS {
            let y = predict(weights, &format!("{head}.{seed}"), ids, &positions, width)?;
            for (row, values) in prediction.iter_mut().zip(y.chunks_exact(7)) {
                for k in columns.clone() {
                    row[k] += values[k];
                }
            }
        }
    }
    for v in prediction.iter_mut().flatten() {
        *v /= SEEDS as f32;
    }
    decode(&prediction)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn punctuation_ends_the_current_phrase() {
        let x = context(&[6, 5, 2, 3, 7]);
        assert_eq!(&x[..8], &[0., 0.5, 1. / 30., 1. / 30., 1., 0., 0., 0.]);
        assert_eq!(&x[8..16], &[0.2, 1., 0., 2. / 30., 1., 0., 0., 0.]);
        assert_eq!(&x[24..32], &[0.6, 1., 0., 1. / 30., 0., 1., 0., 1.]);
        assert_eq!(&x[32..], &[0.8, 1., 0., 1. / 30., 0., 0., 0., 0.]);
        assert_eq!(&context(&[6; 35])[2..8], &[1., 1. / 30., 0., 0., 0., 1.]);
        assert_eq!(&context(&[4])[4..], &[0., 0., 1., 1.]);
    }

    #[test]
    fn interpolated_thirds_and_soft_floor_match_python() {
        let rows = [
            [0., 0.5, -1., 1.25, 2., 1., 0.4],
            [5f32.ln(), -3., -4., -2., -1., -5., 0.7],
            [2f32.ln(), 1., 0.2, -0.4, 1., 0., -1.],
            [7f32.ln(), 0.1, -0.1, -1., 2., 3., -2.],
        ];
        let (d, v, pitch) = decode(&rows).unwrap();
        assert_eq!(d, [1, 5, 2, 7]);
        assert_eq!(
            v,
            [1., 0., 0., 0., 0., 1., 1., 0., 1., 1., 1., 1., 1., 0., 0.]
        );
        // np.log2(controls(prediction)[2]) in src/tts/harmonic/prosody.py.
        let reference = [
            6.6241565, 6.58009, 6.534803, 6.5336003, 6.5994296, 6.7403593, 6.875773, 6.9701533,
            7.005478, 6.9930477, 6.972296, 6.9481893, 6.9090695, 6.85187, 6.774917,
        ];
        assert_eq!(pitch.len(), reference.len());
        for (a, b) in pitch.iter().zip(reference) {
            assert!((a - b).abs() < 1e-6, "{a} != {b}");
        }
    }

    #[test]
    fn durations_round_to_even_and_voicing_uses_a_strict_threshold() {
        let mut rows = [[0.; 7]; 3];
        for (row, value) in rows.iter_mut().zip([0.1f32, 2.5, 4.5]) {
            row[0] = value.ln();
        }
        let (d, v, pitch) = decode(&rows).unwrap();
        assert_eq!(d, [1, 2, 4]);
        assert_eq!(v, [0.; 7]);
        assert_eq!(pitch, [7.; 7]);
    }

    #[test]
    fn rejects_invalid_inputs_and_unbounded_predictions() {
        let mut weights = Weights::new();
        for ids in [&[][..], &[0], &[75], &[usize::MAX], &[1; 513]] {
            assert!(controls(&weights, ids, 128)
                .unwrap_err()
                .contains("phoneme"));
        }
        assert!(controls(&weights, &[6], usize::MAX)
            .unwrap_err()
            .contains("width"));
        for value in [f32::NAN, -1., 1.5, 46., f32::MAX] {
            weights.insert("timing.0.b".into(), vec![value; ALPHABET]);
            assert!(controls(&weights, &[6], 128)
                .unwrap_err()
                .contains("timing.0.b"));
        }
        weights.insert("timing.0.b".into(), vec![1.; ALPHABET]);
        weights.insert("timing.0.s".into(), vec![4.; ALPHABET]);
        assert!(controls(&weights, &[6], 256)
            .unwrap_err()
            .contains("timing.0.s"));
        assert!(decode(&[[0.; 7]]).is_err());
        for (index, value) in [(0, 100.), (0, 1501f32.ln()), (3, f32::MAX), (4, f32::NAN)] {
            let mut row = [0.; 7];
            row[index] = value;
            assert!(decode(&[row, row]).is_err());
        }
    }

    #[test]
    fn combines_separate_checkpoints_and_averages_logits_before_decoding() {
        const W: usize = 128;
        let mut weights = Weights::new();
        for head in ["pitch", "timing"] {
            for seed in 0..SEEDS {
                let name = format!("{head}.{seed}");
                let mut layer = |key: &str, n: usize, m: usize| {
                    let w = if n == 1 { 1. } else { 0. };
                    weights.insert(format!("{name}.{key}.weight"), vec![w; n * m]);
                    weights.insert(format!("{name}.{key}.bias"), vec![0.; m]);
                };
                layer("ctx", 8, W);
                for i in 0..DILATIONS.len() {
                    layer(&format!("body.{i}.norm"), 1, W);
                    layer(&format!("body.{i}.context"), 3 * W, 2 * W);
                    layer(&format!("body.{i}.mix"), W, W);
                }
                layer("out.0", 1, W);
                layer("out.2", W, 7);
                weights.insert(format!("{name}.b"), vec![1.; ALPHABET]);
                weights.insert(format!("{name}.s"), vec![0.; ALPHABET]);
                weights.insert(format!("{name}.base.weight"), vec![0.; BASE_ROWS * W]);
                weights.insert(format!("{name}.stress.weight"), vec![0.; 4 * W]);
                let bias = weights.get_mut(&format!("{name}.out.2.bias")).unwrap();
                if head == "pitch" {
                    bias[1..4].fill(seed as f32);
                    bias[4..].fill(if seed == 2 { 8. } else { -3. });
                } else {
                    bias[0] = [1f32, 2., 4.][seed].ln();
                }
            }
        }
        let (d, v, pitch) = controls(&weights, &[30, 74], W).unwrap();
        assert_eq!(d, [2, 2]);
        assert_eq!(v, [1.; 4]);
        assert!(pitch.iter().all(|&p| (p - (7. + 4. / 12.)).abs() < 1e-6));
    }
}

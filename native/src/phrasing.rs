//! Single-utterance pacing and question intonation from src/tts/runtime/phrasing.py.

const BINS: usize = 513;
const RATE: f64 = 22_050.;
const HOP: f64 = 256.;
const FRAME_LIMIT: usize = 3000;
const QUESTION: usize = 5;

// The duration fit uses an intercept, phone stream length (including punctuation),
// vowels, commas, spaces and sentence boundaries before the final symbol.
fn counts(ids: &[usize]) -> [usize; 6] {
    let mut result = [1, ids.len(), 0, 0, 0, 0];
    for (i, &id) in ids.iter().enumerate() {
        match id {
            30..=74 => result[2] += 1,
            3 => result[3] += 1,
            1 => result[4] += 1,
            2 | 4 | QUESTION if i + 1 < ids.len() => result[5] += 1,
            _ => {}
        }
    }
    result
}

fn frame_count(original: usize, ids: &[usize], coefficients: &[f32]) -> usize {
    // Python estimates seconds in double precision, then rounds ties to even.
    let seconds: f64 = counts(ids)
        .into_iter()
        .zip(coefficients)
        .map(|(n, &c)| n as f64 * f64::from(c))
        .sum();
    let target = (seconds * RATE / HOP).round_ties_even() as usize;
    let ceiling = (original as f64 * 1.2).round_ties_even() as usize;
    target.max(original).min(ceiling).min(FRAME_LIMIT)
}

fn stretch(features: &[f32], frames: usize) -> Vec<f32> {
    let original = features.len() / BINS;
    if original == frames {
        return features.to_vec();
    }
    // Linear interpolation with align_corners=True, using float32 coordinates.
    let scale = (original - 1) as f32 / (frames - 1) as f32;
    let mut result = vec![0.; frames * BINS];
    for (i, row) in result.chunks_exact_mut(BINS).enumerate() {
        let position = i as f32 * scale;
        let left = (position as usize).min(original - 1);
        let right = (left + 1).min(original - 1);
        let t = (position - left as f32).clamp(0., 1.);
        for k in 0..BINS {
            row[k] = (1. - t) * features[left * BINS + k] + t * features[right * BINS + k];
        }
    }
    result
}

fn raise_ending(features: &mut [f32], semitones: f32) {
    let low: Vec<_> = features
        .chunks_exact(BINS)
        .map(|row| row[4..16].iter().copied().fold(f32::NEG_INFINITY, f32::max))
        .collect();
    let peak = low.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if peak < 1. {
        return;
    }
    let Some(end) = low.iter().rposition(|&x| x > peak - 1.8) else {
        return;
    };
    // Taper from full shift at bin 48 to zero at bin 96. The allowed upward
    // pitch shift always samples a bin at or below the destination frequency.
    for (i, row) in features
        .chunks_exact_mut(BINS)
        .enumerate()
        .skip(end.saturating_sub(31))
    {
        let t = ((i + 32 - end) as f32 / 32.).min(1.);
        let rise = t * t * (3. - 2. * t);
        let shift = (-semitones / 12.) * rise;
        let mut source = [0.; 97];
        source.copy_from_slice(&row[..97]);
        for (k, bin) in row[..96].iter_mut().enumerate() {
            let weight = (2. - k as f32 / 48.).min(1.);
            let position = k as f32 * (shift * weight).exp2();
            let left = position as usize;
            let fraction = position - left as f32;
            let (a, b) = (source[left], source[left + 1]);
            // Like torch.lerp, compute the correction from the nearer endpoint.
            *bin = if fraction < 0.5 {
                a + fraction * (b - a)
            } else {
                b - (1. - fraction) * (b - a)
            };
        }
    }
}

/// Adjust frame-major log magnitudes using six duration coefficients and a
/// question rise in semitones. The caller supplies unpadded phoneme IDs.
pub fn adjust(features: &[f32], ids: &[usize], settings: &[f32]) -> Result<Vec<f32>, String> {
    let original = features.len() / BINS;
    if !(2..=FRAME_LIMIT).contains(&original) || features.len() != original * BINS {
        return Err("expected 2 to 3000 frames of 513 spectral bins".into());
    }
    if !(1..=300).contains(&ids.len()) || ids.iter().any(|id| !(1..=74).contains(id)) {
        return Err("invalid unpadded phone sequence".into());
    }
    // A single coefficient cannot reasonably exceed the full ten-second
    // training clip limit. The training fit explicitly caps the rise at four.
    if settings.len() != 7
        || settings[..6]
            .iter()
            .any(|c| !c.is_finite() || c.abs() > 10.)
        || !(0.0..=4.0).contains(&settings[6])
    {
        return Err("invalid duration coefficients or question rise".into());
    }
    if features.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite input features".into());
    }
    let frames = frame_count(original, ids, &settings[..6]);
    let mut output = stretch(features, frames);
    if ids.last() == Some(&QUESTION) && frames >= 25 && settings[6] > 0. {
        raise_ending(&mut output, settings[6]);
    }
    if output.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite adjusted features".into());
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_stressed_and_unstressed_vowels_and_internal_breaks() {
        assert_eq!(
            counts(&[29, 30, 31, 74, 1, 3, 2, 4, 5, 1, 5]),
            [1, 11, 3, 1, 2, 3]
        );
        assert_eq!(counts(&[5]), [1, 1, 0, 0, 0, 0]);
    }

    #[test]
    fn pacing_never_shortens_and_observes_both_caps() {
        let ids = [6, 30, 3, 1, 2];
        assert_eq!(frame_count(100, &ids, &[-0.5; 6]), 100);
        assert_eq!(frame_count(100, &ids, &[0., 0.25, 0., 0., 0., 0.]), 108);
        assert_eq!(frame_count(108, &ids, &[1.; 6]), 130);
        assert_eq!(frame_count(2900, &ids, &[10.; 6]), 3000);
    }

    #[test]
    fn time_interpolation_preserves_bin_order_and_aligns_corners() {
        let features: Vec<_> = [0., 3., 9.]
            .into_iter()
            .flat_map(|level| (0..BINS).map(move |k| level + k as f32))
            .collect();
        let y = adjust(&features, &[6], &[1.; 7]).unwrap();
        assert_eq!(y.len(), 4 * BINS);
        for (row, expected) in y.chunks_exact(BINS).zip([0., 2., 5., 9.]) {
            for (k, &v) in row.iter().enumerate() {
                assert!((v - (expected + k as f32)).abs() < 0.0001);
            }
        }
    }

    #[test]
    fn question_rise_matches_python_at_midpoint_and_taper() {
        // Linear bin ramps make each interpolated output equal its source coordinate.
        let mut x: Vec<_> = (0..55 * BINS).map(|i| (i % BINS) as f32).collect();
        for frame in x[42 * BINS..].chunks_exact_mut(BINS) {
            frame[4..16].fill(0.);
        }
        let settings = [0., 0., 0., 0., 0., 0., 3.5];
        let y = adjust(&x, &[31, 5], &settings).unwrap();
        assert_eq!(&y[..10 * BINS], &x[..10 * BINS]);
        for (i, k, reference) in [
            (10, 48, 47.97217),
            (25, 48, 43.38514),
            (41, 48, 39.21397),
            (41, 70, 62.739273),
            (54, 95, 94.600716),
        ] {
            assert!((y[i * BINS + k] - reference).abs() < 2e-5);
        }
        for (a, b) in x.chunks_exact(BINS).zip(y.chunks_exact(BINS)) {
            assert_eq!(&a[96..], &b[96..]);
        }
        assert_eq!(adjust(&x, &[5, 31, 2], &settings).unwrap(), x);
    }

    #[test]
    fn short_and_low_energy_questions_skip_pitch_shift() {
        let settings = [0., 0., 0., 0., 0., 0., 4.];
        let mut x = vec![0.; 25 * BINS];
        x[4] = 0.99;
        assert_eq!(adjust(&x, &[5], &settings).unwrap(), x);
        x[4] = 1.;
        assert_ne!(adjust(&x, &[5], &settings).unwrap(), x);
        x.truncate(24 * BINS);
        assert_eq!(adjust(&x, &[5], &settings).unwrap(), x);
    }

    #[test]
    fn rejects_invalid_shapes_settings_and_nonfinite_inputs() {
        let mut x = vec![0.; 2 * BINS];
        assert!(adjust(&x[1..], &[1], &[0.; 7]).is_err());
        assert!(adjust(&x, &[1], &[0.; 6]).is_err());
        for ids in [&[][..], &[0], &[75], &[1; 301]] {
            assert!(adjust(&x, ids, &[0.; 7]).is_err());
        }
        for (i, value) in [
            (0, f32::NAN),
            (5, 300.),
            (6, -1.),
            (6, 5.),
            (6, f32::INFINITY),
        ] {
            let mut settings = [0.; 7];
            settings[i] = value;
            assert!(adjust(&x, &[1], &settings).is_err());
        }
        x[20] = f32::NAN;
        assert!(adjust(&x, &[1], &[0.; 7]).is_err());
    }
}

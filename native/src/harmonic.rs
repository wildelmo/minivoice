//! Mini Voice v4 acoustic decoder, matching minivoice/acoustic.py.
use crate::network::{blocks, offsets, silu, tensor, Affine, Weights};
use crate::{melody, waveform};

const BINS: usize = 513;
const KNOTS: usize = 65;

fn interpolate(knots: &[f32], bin: usize) -> f32 {
    // 65 endpoints over 513 bins, equivalent to linear align_corners=true.
    let left = bin / 8;
    let right = (left + 1).min(KNOTS - 1);
    knots[left] + (knots[right] - knots[left]) * (bin % 8) as f32 / 8.
}

fn softplus(x: f32) -> f32 {
    if x > 20. {
        x
    } else {
        x.exp().ln_1p()
    }
}

pub fn predict(weights: &Weights, ids: &[usize]) -> Result<(Vec<f32>, Vec<usize>), String> {
    if ids.is_empty() || ids.len() > 512 || ids.iter().any(|&id| !(1..75).contains(&id)) {
        return Err("expected 1 to 512 valid speech tokens".into());
    }
    let width = weights.get("sound.norm.bias").map_or(0, Vec::len);
    let hidden = weights.get("pitch.0.ctx.bias").map_or(0, Vec::len);
    if !matches!(width, 192 | 384) || !matches!(hidden, 128 | 256) {
        return Err("unsupported sound or melody width".into());
    }
    let (counts, voiced, lf) = melody::controls(weights, ids, hidden)?;
    let frames: usize = counts.iter().sum();
    if counts.len() != ids.len()
        || !(2..=3000).contains(&frames)
        || voiced.len() != frames
        || lf.len() != frames
    {
        return Err("inconsistent timing or pitch".into());
    }
    let mean = tensor(weights, "sound.mean", BINS)?;
    let scale = tensor(weights, "sound.scale", BINS)?;
    if scale.iter().any(|&x| x <= 0.) {
        return Err("expected positive spectral scales".into());
    }
    let embedding = tensor(weights, "sound.embedding.weight", 96 * width)?;
    let encoder = blocks(weights, "sound.encoder", &[1, 2, 4, 1], width)?;
    let decoder = blocks(weights, "sound.decoder", &[1, 2, 4, 8, 1], width)?;
    let layer = |name: &str, n, m| Affine::load(weights, &format!("sound.{name}"), n, m);
    let norm = layer("norm", 1, width)?;
    let offset_in = layer("offsets.0", 12, width)?;
    let offset_out = layer("offsets.2", width, width)?;
    let pitch_in = layer("pin.0", 3, width)?;
    let pitch_out = layer("pin.2", width, width)?;
    let head_norm = layer("head.0", 1, width)?;
    let head = layer("head.1", width, width * 2)?;
    let output = layer("out", width * 2, BINS)?;
    let gain = layer("gain", width * 2, 3 * KNOTS)?;
    let breath = layer("breath", width * 2, KNOTS)?;

    let mut encoded = Vec::with_capacity(ids.len() * width);
    for &id in ids {
        encoded.extend_from_slice(&embedding[id * width..(id + 1) * width]);
    }
    for block in encoder {
        block.apply(&mut encoded);
    }
    norm.normalize(&mut encoded);
    let mut controls = Vec::with_capacity(3 * frames);
    for (&v, &pitch) in voiced.iter().zip(&lf) {
        let relative = (pitch - 7.) * 3.;
        controls.extend_from_slice(&[v, relative * v, relative]);
    }
    let mut decoded = offset_out.linear(&silu(offset_in.linear(&offsets(&counts))));
    let pitch_features = pitch_out.linear(&silu(pitch_in.linear(&controls)));
    let mut rows = decoded
        .chunks_exact_mut(width)
        .zip(pitch_features.chunks_exact(width));
    for (unit, &count) in encoded.chunks_exact(width).zip(&counts) {
        for (row, pitch) in rows.by_ref().take(count) {
            for i in 0..width {
                row[i] = (unit[i] + row[i]) + pitch[i];
            }
        }
    }
    for block in decoder {
        block.apply(&mut decoded);
    }
    head_norm.normalize(&mut decoded);
    let h = silu(head.linear(&decoded));
    let mut spectrum = output.linear(&h);
    let amplitudes = gain.linear(&h);
    let noise = waveform::texture(frames)?;
    let mut strength = breath.linear(&h);
    for x in &mut strength {
        *x = softplus(*x - 2.);
    }
    let spacing = (std::f64::consts::TAU * 22050. / 1024.) as f32;
    for t in 0..frames {
        let g = &amplitudes[t * 3 * KNOTS..(t + 1) * 3 * KNOTS];
        let b = &strength[t * KNOTS..(t + 1) * KNOTS];
        let hz = lf[t].exp2();
        for i in 0..BINS {
            let idx = t * BINS + i;
            if voiced[t] != 0. {
                let phase = (i as f32 * spacing) / hz;
                let mut comb = 0.;
                for k in 0..3 {
                    comb += interpolate(&g[k * KNOTS..], i) * ((k + 1) as f32 * phase).cos();
                }
                spectrum[idx] += comb * voiced[t];
            }
            spectrum[idx] += interpolate(b, i) * noise[idx];
            spectrum[idx] = spectrum[idx] * scale[i] + mean[i];
        }
    }
    if spectrum.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite acoustic prediction".into());
    }
    Ok((spectrum, counts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_linear_endpoints_and_substeps() {
        let k: [f32; 65] = std::array::from_fn(|i| i as f32);
        for i in 0..BINS {
            assert_eq!(interpolate(&k, i), i as f32 / 8.);
        }
    }

    #[test]
    fn missing_or_wrong_dimensions_return_errors() {
        let weights = Weights::new();
        assert!(predict(&weights, &[6, 7]).is_err());
        assert!(predict(&weights, &[0, 6]).is_err());
        assert!(predict(&weights, &[1; 513]).is_err());
    }
}

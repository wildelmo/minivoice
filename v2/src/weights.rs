//! Loader for one immutable 2.0 export. Verify the complete file before
//! interpreting dimensions or offsets. Keep quantized matrices as signed bytes.
use crate::math::{layer_norm, Matrix};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs::File, io::Read, ops::Range, path::Path};

pub const MODEL_BYTES: usize = 22_112_822;
pub const MODEL_SHA256: &str = "b4eda5ca9a7cb5228d30ebc1726ab5cd0df20b7acf12d655e6867dca352f9d8e";

struct Tensor {
    shape: Vec<usize>,
    data: Option<Range<usize>>,
    // Either the full precision values or the row scales.
    floats: Vec<f32>,
}

pub(crate) struct Weights {
    blob: Vec<u8>,
    tensors: HashMap<String, Tensor>,
}

impl Weights {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::parse(bytes.to_vec())
    }

    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        let mut blob = Vec::with_capacity(MODEL_BYTES);
        File::open(path)
            .and_then(|file| file.take(MODEL_BYTES as u64 + 1).read_to_end(&mut blob))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(blob)
    }
    fn parse(mut blob: Vec<u8>) -> Result<Self, String> {
        if blob.len() != MODEL_BYTES
            || !blob.starts_with(b"MV2.0\0\0\x02")
            || format!("{:x}", Sha256::digest(&blob)) != MODEL_SHA256
        {
            return Err("expected an intact Mini Voice 2.0 model".into());
        }
        // Only the single pinned byte sequence above reaches this point.
        let mut tensors = HashMap::new();
        let mut pos = 8;
        let mut used = 0;
        while pos < blob.len() {
            let name_len = u16::from_le_bytes([blob[pos], blob[pos + 1]]) as usize;
            let rank = blob[pos + 2] as usize;
            let packed = blob[pos + 3] == 1;
            pos += 4;
            let name = std::str::from_utf8(&blob[pos..pos + name_len]).unwrap().to_owned();
            pos += name_len;
            let shape: Vec<_> = blob[pos..pos + rank * 4]
                .chunks_exact(4)
                .map(|d| u32::from_le_bytes(d.try_into().unwrap()) as usize)
                .collect();
            pos += rank * 4;
            let n = shape.iter().product::<usize>();
            let size = if packed { shape[0] } else { n };
            let floats = blob[pos..pos + size * 4]
                .chunks_exact(4)
                .map(|d| f32::from_le_bytes(d.try_into().unwrap()))
                .collect();
            pos += size * 4;
            let data = packed.then(|| {
                // Compact the already-verified buffer in place. Only the INT8
                // rows need to remain after extracting FP32 values and scales.
                blob.copy_within(pos..pos + n, used);
                used += n;
                pos += n;
                used - n..used
            });
            tensors.insert(name, Tensor { shape, data, floats });
        }
        blob.truncate(used);
        blob.shrink_to_fit();
        Ok(Self { blob, tensors })
    }

    fn matrix(&self, name: &str) -> Matrix<'_> {
        let t = &self.tensors[name];
        match &t.data {
            Some(r) => Matrix::Packed(&self.blob[r.clone()], &t.floats),
            None => Matrix::Float(&t.floats),
        }
    }

    pub(crate) fn shape(&self, name: &str) -> &[usize] {
        &self.tensors[name].shape
    }

    pub(crate) fn slice(&self, name: &str) -> &[f32] {
        let t = &self.tensors[name];
        assert!(t.data.is_none(), "expected floating point values for {name}");
        &t.floats
    }
    pub(crate) fn values(&self, name: &str) -> Vec<f32> {
        let m = self.matrix(name);
        let width = m.len() / self.tensors[name].shape[0];
        let mut out = vec![0.; m.len()];
        for (i, row) in out.chunks_exact_mut(width).enumerate() {
            m.row(i, row);
        }
        out
    }
    pub(crate) fn embedding(&self, prefix: &str, ids: &[usize]) -> Vec<f32> {
        let name = format!("{prefix}.weight");
        let m = self.matrix(&name);
        let width = self.tensors[&name].shape[1];
        let mut y = vec![0.; ids.len() * width];
        for (row, &id) in y.chunks_exact_mut(width).zip(ids) {
            m.row(id, row);
        }
        y
    }
    pub(crate) fn dense(&self, name: &str, bias: Option<&str>, x: &[f32]) -> Vec<f32> {
        self.matrix(name)
            .linear(x, self.tensors[name].shape[0], bias.map(|n| self.slice(n)))
    }
    pub(crate) fn linear(&self, prefix: &str, x: &[f32]) -> Vec<f32> {
        let bias = format!("{prefix}.bias");
        self.dense(
            &format!("{prefix}.weight"),
            self.tensors.contains_key(&bias).then_some(&bias),
            x,
        )
    }
    pub(crate) fn norm(&self, prefix: &str, x: &[f32]) -> Vec<f32> {
        let a = self.slice(&format!("{prefix}.weight"));
        let b = self.slice(&format!("{prefix}.bias"));
        let mut y = x.to_vec();
        layer_norm(&mut y, a.len());
        for row in y.chunks_exact_mut(a.len()) {
            for ((v, &scale), &bias) in row.iter_mut().zip(a).zip(b) {
                *v = *v * scale + bias;
            }
        }
        y
    }
    pub(crate) fn conv(&self, prefix: &str, x: &[f32], dilation: usize) -> Vec<f32> {
        let shape = &self.tensors[&format!("{prefix}.weight")].shape;
        let (width, kernel) = (shape[1], shape[2]);
        let mut rows = vec![0.; x.len() * kernel];
        for (i, group) in rows.chunks_exact_mut(width * kernel).enumerate() {
            for j in 0..kernel {
                if let Some(t) = (i + j * dilation).checked_sub(kernel / 2 * dilation) {
                    if let Some(row) = x.get(t * width..(t + 1) * width) {
                        for (dst, &v) in group.chunks_exact_mut(kernel).zip(row) {
                            dst[j] = v;
                        }
                    }
                }
            }
        }
        self.linear(prefix, &rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_untrusted_models_before_decoding() {
        assert!(Weights::parse(vec![]).is_err());
        let mut corrupt = vec![0; MODEL_BYTES];
        corrupt[..8].copy_from_slice(b"MV2.0\0\0\x02");
        assert!(Weights::parse(corrupt).is_err());
    }
}

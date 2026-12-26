//! Offline CPU narrator. The only runtime input besides text is our local voice.
mod frontend;
mod harmonic;
mod melody;
mod network;
mod phrasing;
mod waveform;

use std::collections::HashMap;
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Cursor, Read, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const LEXICON: &str = include_str!("../../minivoice/lexicon.txt");
const EXTRA: &str = include_str!("../../minivoice/extended.txt");
const ADDITIONS: &str = include_str!("../../minivoice/english3.txt");
const USAGE: &str = "Usage: minivoice [--phrasing | --trace new.bin] \"An English sentence.\" new.wav";

type Voice = (u8, HashMap<String, Vec<f32>>);
fn weights<R: Read>(input: R) -> Result<Voice> {
    const LIMIT: usize = 100_000_000;
    let mut bytes = Vec::new();
    input.take((LIMIT + 1) as u64).read_to_end(&mut bytes)?;
    let len = bytes.len();
    if !(16..=LIMIT).contains(&len)
        || !matches!(
            &bytes[..8],
            b"MVOICE1\n" | b"MVOICE2\n" | b"MVOICE3\n" | b"MVOICE4\n"
        )
    {
        return Err("expected a Mini Voice model (format 1 through 4)".into());
    }
    let version = bytes[6] - b'0';
    // Catch accidental corruption before allocating any individual tensors.
    let (payload, tail) = bytes.split_at(len - 4);
    let mut checksum = 0x811c9dc5u32;
    for b in payload {
        checksum = (checksum ^ u32::from(*b)).wrapping_mul(0x01000193);
    }
    if checksum.to_le_bytes() != tail {
        return Err("damaged voice file".into());
    }
    let mut data = Cursor::new(&payload[8..]);
    let mut u32_buf = [0; 4];
    data.read_exact(&mut u32_buf)?;
    let count = match version {
        3 => 74,
        4 => 353,
        _ => 73,
    };
    if u32::from_le_bytes(u32_buf) != count {
        return Err("unexpected layer count".into());
    }
    let mut tensors = HashMap::new();
    for _ in 0..count {
        let mut size = [0; 2];
        data.read_exact(&mut size)?;
        let mut key = vec![0; u16::from_le_bytes(size) as usize];
        data.read_exact(&mut key)?;
        data.read_exact(&mut u32_buf)?;
        let n = u32::from_le_bytes(u32_buf) as usize;
        if n == 0 || n > if version == 4 { 1_600_000 } else { 250_000 } {
            return Err("invalid parameter count".into());
        }
        let mut raw = vec![0; n * 4];
        data.read_exact(&mut raw)?;
        let values = raw
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        if tensors.insert(String::from_utf8(key)?, values).is_some() {
            return Err("duplicate tensor".into());
        }
    }
    if data.position() as usize != payload.len() - 8 {
        return Err("trailing data".into());
    }
    if count == 74 && !tensors.contains_key("phrasing") {
        return Err("missing phrasing settings".into());
    }
    Ok((version, tensors))
}

// Reproduce the seed-17 float32 phase initialization used by our CPU training
// reference. This MT19937 stream is independent of the text network.
fn uniform(count: usize) -> Vec<f32> {
    let mut state = [0u32; 624];
    state[0] = 17;
    for i in 1..624 {
        let x = state[i - 1];
        state[i] = 1812433253u32
            .wrapping_mul(x ^ (x >> 30))
            .wrapping_add(i as u32);
    }
    let mut result = Vec::with_capacity(count);
    for i in 0..count {
        let k = i % 624;
        let y = (state[k] & 0x80000000) | (state[(k + 1) % 624] & 0x7fffffff);
        let mut x = state[(k + 397) % 624] ^ (y >> 1) ^ (if y & 1 != 0 { 0x9908b0df } else { 0 });
        state[k] = x;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680;
        x ^= (x << 15) & 0xefc60000;
        x ^= x >> 18;
        result.push((x & 0xffffff) as f32 / 16777216.);
    }
    result
}

fn angles(count: usize) -> Vec<f32> {
    let mut values = uniform(count);
    for x in &mut values {
        *x *= std::f32::consts::TAU;
    }
    values
}

fn new_file(name: &Path) -> Result<BufWriter<File>> {
    Ok(BufWriter::new(
        OpenOptions::new().write(true).create_new(true).open(name)?,
    ))
}

fn wav(mut out: impl Write, pcm: &[i16]) -> Result<()> {
    let bytes = (pcm.len() * 2) as u32;
    out.write_all(b"RIFF")?;
    out.write_all(&(bytes + 36).to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    for v in [16u32, 0x00010001, 22050, 44100, 0x00100002] {
        out.write_all(&v.to_le_bytes())?;
    }
    out.write_all(b"data")?;
    out.write_all(&bytes.to_le_bytes())?;
    for s in pcm {
        out.write_all(&s.to_le_bytes())?;
    }
    Ok(out.flush()?)
}

fn run() -> Result<()> {
    let mut args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() == 1 && args[0] == "--version" {
        println!(
            "Mini Voice {} (CPU)",
            env!("CARGO_PKG_VERSION")
        );
        return Ok(());
    }
    if args.len() == 1 && args[0] == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    let phrased = args.len() == 3 && args[0] == "--phrasing";
    if phrased {
        args.remove(0);
    }
    let trace = if args.len() == 4 && args[0] == "--trace" {
        Some(args.drain(..2).nth(1).unwrap())
    } else {
        None
    };
    if args.len() != 2 {
        return Err(USAGE.into());
    }
    let text = args[0].to_str().ok_or("invalid text encoding")?;
    if text.len() > 4096 {
        return Err("split the input into short sentences".into());
    }
    let voice = std::env::current_exe()?.with_file_name("minivoice.bin");
    let (version, params) =
        weights(File::open(&voice).map_err(|e| format!("{}: {e}", voice.display()))?)?;
    let ids = match version {
        1 => frontend::tokenize(text, LEXICON)?,
        4 => frontend::tokenize_english3(text, LEXICON, EXTRA, ADDITIONS)?,
        _ => frontend::tokenize_expanded(text, LEXICON, EXTRA)?,
    };
    let (features, counts) = if version == 4 {
        harmonic::predict(&params, &ids)?
    } else {
        network::predict(&params, &ids)?
    };
    let frames: usize = counts.iter().sum();
    if !(2..=3000).contains(&frames) {
        return Err("split the input into short sentences".into());
    }
    let features = if phrased {
        let settings = params
            .get("phrasing")
            .ok_or("this voice does not support --phrasing")?;
        phrasing::adjust(&features, &ids, settings)?
    } else {
        features
    };
    let pcm = waveform::synthesize(&features, features.len() / 513, &angles(features.len()), 40)?;
    if let Some(name) = trace {
        let mut out = new_file(Path::new(&name))?;
        out.write_all(&(ids.len() as u32).to_le_bytes())?;
        for value in ids.iter().chain(&counts) {
            out.write_all(&(*value as u32).to_le_bytes())?;
        }
        for value in features {
            out.write_all(&value.to_le_bytes())?;
        }
        out.flush()?;
    }
    wav(new_file(Path::new(&args[1]))?, &pcm)?;
    println!(
        "{:.2} seconds of speech at 22050 Hz",
        pcm.len() as f64 / 22050.
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("speak: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn phase_seed_matches_reference() {
        let a = angles(3);
        for (p, unit) in a.iter().zip([0.43424124, 0.5351096, 0.8302087]) {
            assert!((p / std::f32::consts::TAU - unit).abs() < 1e-6);
        }
    }
    #[test]
    fn header_and_payload() {
        let mut result = Vec::new();
        wav(&mut result, &[-32768, 0, 32767]).unwrap();
        assert_eq!(result.len(), 50);
        assert_eq!(&result[36..], b"data\x06\0\0\0\0\x80\0\0\xff\x7f");
    }
    #[test]
    fn reject_invalid_weights() {
        assert!(weights(&b"MVOICE1\n"[..]).is_err());
        assert!(weights(&b"MVOICE1\n1234567890"[..]).is_err());
    }
}

//! Portable offline Mini Voice. Runtime inputs are English text and one adjacent file.
use minivoice::{Voice, SAMPLE_RATE};
use std::{
    env,
    fs::{self, File},
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

const HELP: &str = "Mini Voice 2.0 RC1  |  Offline CPU synthesis

  minivoice \"A short sentence.\" --output speech.wav
  minivoice --file script.txt --output speech.wav
  minivoice --file - --output speech.wav

Use --text for explicit text, --file for UTF-8 input or - for stdin.
The default model is minivoice.bin beside the executable. Override with --model.
Output files must be new. Use --trace FILE and --features FILE for diagnostics.";

#[derive(Default)]
struct Args {
    text: Option<String>,
    file: Option<PathBuf>,
    model: Option<PathBuf>,
    output: Option<PathBuf>,
    trace: Option<PathBuf>,
    features: Option<PathBuf>,
}

fn set<T>(field: &mut Option<T>, value: T) -> Result<(), String> {
    if field.replace(value).is_some() {
        return Err("repeated argument".into());
    }
    Ok(())
}

fn parse(args: impl IntoIterator<Item = String>) -> Result<Args, String> {
    let mut args = args.into_iter();
    let mut parsed = Args::default();
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "--file" => set(&mut parsed.file, value()?.into())?,
            "--text" => set(&mut parsed.text, value()?)?,
            "--model" => set(&mut parsed.model, value()?.into())?,
            "--output" | "-o" => set(&mut parsed.output, value()?.into())?,
            "--trace" => set(&mut parsed.trace, value()?.into())?,
            "--features" => set(&mut parsed.features, value()?.into())?,
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
            _ if parsed.text.is_none() && parsed.file.is_none() => parsed.text = Some(arg),
            _ => set(&mut parsed.output, arg.into())?,
        }
    }
    if parsed.text.is_some() == parsed.file.is_some() {
        return Err("provide text or a single UTF-8 file".into());
    }
    if !parsed
        .output
        .as_ref()
        .and_then(|p| p.extension())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
    {
        return Err("specify a new .wav file with --output".into());
    }
    Ok(parsed)
}

// Guard only files we successfully created. An error must never truncate
// someone else's output or leave a partial script looking complete.
#[derive(Default)]
struct Outputs(Vec<PathBuf>);
impl Outputs {
    fn create(&mut self, path: &Path) -> Result<BufWriter<File>, String> {
        let f = File::create_new(path).map_err(|e| format!("{}: {e}", path.display()))?;
        self.0.push(path.to_owned());
        Ok(BufWriter::new(f))
    }
}
impl Drop for Outputs {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

fn header(out: &mut impl Write, bytes: u32) -> io::Result<()> {
    out.write_all(b"RIFF")?;
    out.write_all(&(36 + bytes).to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    for v in [
        16u32,
        0x10001,
        SAMPLE_RATE as u32,
        2 * SAMPLE_RATE as u32,
        0x100002,
    ] {
        out.write_all(&v.to_le_bytes())?;
    }
    out.write_all(b"data")?;
    out.write_all(&bytes.to_le_bytes())
}

fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let text = match (args.text, args.file) {
        (Some(t), None) => t,
        (None, Some(p)) if p == Path::new("-") => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            buf
        }
        (None, Some(p)) => fs::read_to_string(p)?,
        _ => return Err("invalid input".into()),
    };
    let start = Instant::now();
    let model = match args.model {
        Some(path) => path,
        None => env::current_exe()?.with_file_name("minivoice.bin"),
    };
    let voice = Voice::load(model)?;
    let loaded = start.elapsed();
    let path = args.output.as_deref().unwrap();
    let mut outputs = Outputs::default();
    let mut out = outputs.create(path)?;
    let mut trace = args
        .trace
        .as_deref()
        .map(|p| outputs.create(p))
        .transpose()?;
    let mut features = args
        .features
        .as_deref()
        .map(|p| outputs.create(p))
        .transpose()?;
    header(&mut out, 0)?;
    let mut bytes = 0u64;
    voice.stream(text.trim_start_matches('\u{feff}'), |p| {
        let write = || -> io::Result<()> {
            bytes += 2 * (p.pcm.len() + p.pause_samples) as u64;
            if bytes > u64::from(u32::MAX - 36) {
                return Err(io::Error::other("script exceeds WAV length limit"));
            }
            if let Some(log) = trace.as_mut() {
                writeln!(log, "P\t{}", p.spoken)?;
                for (word, phones) in p.words {
                    writeln!(log, "W\t{word}\t{phones}")?;
                }
                writeln!(
                    log,
                    "D\t{}",
                    p.durations
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(" ")
                )?;
                writeln!(log, "S\t{}\t{}", p.pcm.len(), p.pause_samples)?;
            }
            if let Some(file) = features.as_mut() {
                for x in p.features {
                    file.write_all(&x.to_le_bytes())?;
                }
            }
            for s in p.pcm {
                out.write_all(&s.to_le_bytes())?;
            }
            out.write_all(&vec![0; p.pause_samples * 2])
        };
        write().map_err(|e| e.to_string())
    })?;
    out.seek(SeekFrom::Start(0))?;
    header(&mut out, bytes as u32)?;
    out.flush()?;
    for mut f in [trace, features].into_iter().flatten() {
        f.flush()?;
    }
    outputs.0.clear();
    let seconds = bytes as f64 / (2 * SAMPLE_RATE) as f64;
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{} | {:.3} s of speech in {:.3} s ({:.2}x real time, {:.1} ms load)",
        path.display(),
        seconds,
        elapsed,
        seconds / elapsed,
        loaded.as_secs_f64() * 1000.
    );
    Ok(())
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1).peekable();
    match args.peek().map(String::as_str) {
        None | Some("--help" | "-h") => {
            println!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Some("--version" | "-V") => {
            println!("Mini Voice 2.0 RC1 (CPU)");
            return ExitCode::SUCCESS;
        }
        _ => {}
    }
    match parse(args).map_err(Into::into).and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Mini Voice: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conflicting_args_and_missing_destinations_fail() {
        for s in [
            "hello",
            "--text hello --file input out.wav",
            "hello a.wav b.wav",
            "hello a.txt",
            "--output test.wav",
        ] {
            assert!(parse(s.split_whitespace().map(String::from)).is_err());
        }
        assert!(parse(["hello".into(), "out.wav".into()]).is_ok());
    }

    #[test]
    fn mono_pcm_header_matches_payload() {
        let mut out = Vec::new();
        header(&mut out, 512).unwrap();
        assert_eq!(out.len(), 44);
        assert_eq!(&out[4..8], &548u32.to_le_bytes());
        assert_eq!(&out[40..], &512u32.to_le_bytes());
    }
}

# Mini Voice 2.0 RC1

This release candidate reads English scripts in Aiden's voice. It runs offline on
a Windows x64 CPU. Keep **minivoice.exe** and **minivoice.bin** together.
No Python, GPU, network connection or separate runtime installation is needed.

## Generate a WAV

Extract the ZIP before use. Open PowerShell in the extracted folder and try

```powershell
.\minivoice.exe "The last train leaves at sunset." --output hello.wav
.\minivoice.exe --file script.txt --output narration.wav
```

Use a new WAV filename each time. The output is mono 16-bit PCM at 22,050 Hz.
For long scripts, save a UTF-8 text file. Each nonempty line ends with a longer
pause. Use `--file -` to read UTF-8 text from standard input. Use `--help`
to see all options. The program reports generation time after saving.

The voice supports common English punctuation, numbers, times, amounts and
initials. Use spaces or periods to request individual letter names. Unsupported
characters may be rejected. Listen for names, stress, final consonants and
question inflection. Review generated audio before relying on it.

## Reuse the library

Developers with the source checkout can depend on the `native` crate by path.
Load the model once and keep the resulting voice for subsequent requests.

```toml
[dependencies]
minivoice = { path = "../minivoice/rc1" }
```

```rust
use minivoice::{Voice, SAMPLE_RATE};

fn main() -> Result<(), String> {
    let voice = Voice::load("minivoice.bin")?;
    let samples = voice.synthesize("The train arrives at noon.")?;
    println!("{} samples at {} Hz", samples.len(), SAMPLE_RATE);
    Ok(())
}
```

For incremental playback, call `voice.stream(text, callback)`. Each callback
receives a passage with `pcm` samples, `pause_samples` zeros to append,
pronunciation decisions, durations and acoustic features. Return `Ok(())`
to continue or `Err(message)` to cancel. The CLI uses this same path to write
one passage at a time. The ZIP contains the compiled program and weights.
The [Rust source](https://github.com/wildelmo/minivoice/tree/v2.0-rc1/rc1) is available on GitHub.

## Model format

This build verifies the complete model against the SHA-256 fingerprint of the
native RC1 export before parsing it. The file retains the frozen INT8 rows,
FP32 scales and higher precision components. The CPU evaluates small floating
point tiles and keeps the remaining weights compact. Machines with AVX and FMA
use a vectorized path. Other CPUs use the scalar implementation.

## Build from source

Run `cargo build --release --locked` in the rc1 folder. Copy `minivoice.bin` from the [Windows ZIP](https://github.com/wildelmo/minivoice/releases/download/v2.0-rc1/mini-voice-2.0-rc1-windows-x64.zip) beside the built program or specify its location with `--model`. To run integration tests, place the model in the rc1 folder and run `cargo test --release --test rc1 -- --ignored`.

See the [model card](MODEL_CARD.md) for training, benchmarks and limitations.

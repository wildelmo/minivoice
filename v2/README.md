# Mini Voice 2.0

Mini Voice reads English text aloud on your own Windows PC. It works offline and
needs no GPU, no Python and no installation.

## Paste text and listen

1. Extract the ZIP.
2. Double-click **mini-voice.exe**.
3. Paste your text and click **Read aloud**.

It usually starts speaking in under a second. **Save WAV** writes the speech to a
file. Ctrl+Enter reads and Esc stops. One paste can hold up to 50,000 characters,
about an hour of speech. The voice is inside the program, so
**mini-voice.exe** also works on its own. It runs no server, and nothing stays
open after you close the window.

Windows may warn you the first time, because the program is not signed. Choose
**More info**, then **Run anyway**, if you trust where you got it.

This is an AI voice. Say so when you share its recordings.

## Command line

Keep **mini-voice-cli.exe** and **minivoice.bin** together.

```powershell
.\mini-voice-cli.exe "The last train leaves at sunset." --output hello.wav
.\mini-voice-cli.exe --file script.txt --output narration.wav
```

Use a new WAV name each time. The output is mono, 16-bit PCM at 22,050 Hz. Text
files must be UTF-8. Use `--file -` to read from standard input and `--help` for
all options.

## Rust library

The source is in [v2 on GitHub](https://github.com/wildelmo/minivoice/tree/main/v2).

```toml
[dependencies]
minivoice = { path = "../minivoice/v2" }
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

`voice.stream(text, callback)` gives you one passage at a time, so playback can
start early. Add `pause_samples` zeros after each passage. Return `Err` to stop.
The library accepts only the released model file, which it checks by SHA-256.

## Build it

Install Rust, then run these in the source folder, where `minivoice.bin` is.

```powershell
cargo build --release
cargo test --release -- --include-ignored
```

The window program is for Windows. The library and command line have no
Windows-only code, but only Windows x64 has been tested.

See the [model card](MODEL_CARD.md) for results and known problems. The code and
weights use the Apache License 2.0. [THIRD-PARTY.txt](THIRD-PARTY.txt) lists the
other licenses.

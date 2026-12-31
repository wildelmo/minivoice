# Mini Voice

**The current version is 2.0.** It reads English text aloud on your own Windows PC, offline, without a GPU. Download the ZIP, double-click **mini-voice.exe** and paste your text. There is nothing to install.

**[Download Mini Voice 2.0 for Windows](https://github.com/wildelmo/minivoice/releases/download/v2.0/mini-voice-2.0-windows-x64.zip)** · [Guide](v2/README.md) · [Model card](v2/MODEL_CARD.md)

The whole voice is one 22 MB file. It has no pronunciation list beside it. This is an AI voice, so say so when you share its recordings.

| Earlier version | What you need | Get it |
|---|---|---|
| 2.0 RC2 | Python 3.12 | [Download](https://github.com/wildelmo/minivoice/releases/download/v2.0-rc2/mini-voice-2.0-rc2-python.zip) · [Setup guide](rc2/README.md) · [Model card](rc2/MODEL_CARD.md) |
| 2.0 RC1 | Windows x64 only | [Download](https://github.com/wildelmo/minivoice/releases/download/v2.0-rc1/mini-voice-2.0-rc1-windows-x64.zip) · [Rust library and CLI](rc1/README.md) · [Model card](rc1/MODEL_CARD.md) |
| 1.0 | Windows x64 or Python 3.12 | Instructions below |

See the [2.0 notes and design](docs/mini-voice-2.0.md) for how it developed.

## Mini Voice 1.0

Mini Voice turns English text into speech on a CPU. Paste a script into the local reader, compare six versions of the same voice, and save a WAV. The smallest Trial 3 variant uses **12 MB of model weights**. After installation, synthesis works offline without a GPU, a cloud account, or a separate speech service.

[Download the ZIP](https://github.com/wildelmo/minivoice/archive/refs/heads/main.zip) and extract it, or clone the repository. The weights are ordinary Git files. No Git LFS download is required.

## Try it on Windows without installing Python

Open PowerShell in the extracted folder. This command runs the standalone Harmonic 09 model and creates a new file called `hello.wav`.

```powershell
.\models\harmonic09\minivoice.exe "Welcome to Mini Voice. Let's check the build." hello.wav
```

For the smallest standalone model, replace `harmonic09` with `mixed02`. Each folder pairs an unsigned Windows x64 executable with its own `minivoice.bin`. Keep them together. Use short English sentences and a fresh output filename. The two native programs use earlier models. Trial 3 and the paragraph reader use Python.

## Read a script or compare models

Use 64-bit Python 3.12. The following commands run from the repository root in Windows PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m minivoice --open
```

After setup, double-click **Mini Voice.cmd** to reopen the reader. On Linux or macOS, use `python3.12 -m venv .venv` and `.venv/bin/python` for the remaining commands. The Python models are portable. The bundled native executables require Windows x64. Testing was performed on Windows.

The reader opens at [127.0.0.1:8766](http://127.0.0.1:8766/). Paste up to 12,000 characters, choose a model and click **Read aloud**. Each new line starts another paragraph. Use **Save WAV** before closing or reloading the page. Press Ctrl+C in the terminal to stop the server.

### Command line

```powershell
.\.venv\Scripts\python.exe -m minivoice --list
.\.venv\Scripts\python.exe -m minivoice --voice trial3_8 --text "Let's review the changes." --output demo.wav
.\.venv\Scripts\python.exe -m minivoice --voice pattern --file script.txt --output narration.wav
```

Use UTF-8 text files. The reader writes mono, 22,050 Hz, 16-bit PCM audio and refuses to overwrite existing WAV files.

## Choose a model

| Version | CLI ID | Weights | When to try it |
|---|---|---:|---|
| Trial 3 | `trial3` | 46.27 MB | Full-precision reference and default for narration |
| Trial 3 Detail | `pattern` | 46.29 MB | Adds a small adjustment to upper harmonics |
| Trial 3 INT8 | `trial3_8` | 12.00 MB | Recommended when size matters |
| Detail INT8 | `pattern_8` | 12.01 MB | Compact version of the Detail model |
| Harmonic 09 | `harmonic` | 28.03 MB | Earlier pitch-aware Windows model |
| Mixed 02 | `mixed` | 10.87 MB | Smallest standalone Windows model |

These sizes count weight files in decimal MB. The Python runtime and libraries require additional space. Detail shares the base weights of the same precision. All variants are included in a full download. For an INT8-only Python setup, keep `minivoice/`, `requirements.txt`, `models/manifest.json`, `models/trial3-int8/` and the license and notice files.

## How it was built

The networks were trained from random initialization on synthetic English narration generated with [Qwen3-TTS CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice). The final lower-frequency decoder trained on **2,543 clips totaling about five hours**. Earlier components used smaller snapshots. No Qwen weights are needed to run Mini Voice.

1. The English front end expands numbers and technical terms, then maps words to sounds and stress patterns.
2. Small neural networks predict timing, pitch and voicing. These predictions guide a decoder that draws the sound spectrum.
3. A second decoder specializes in frequencies below about 3 kHz. Trial 3 uses its 200,000-step checkpoint. The Detail variant also adjusts upper harmonics.
4. Griffin–Lim reconstructs the waveform. The INT8 variants store most weights as signed bytes and expand one layer at a time for floating-point CPU calculations.

[Model notes](MODEL_CARD.md) cover training, evaluation and limitations. This repository contains the inference code and released weights. Training recordings, training infrastructure and intermediate checkpoints remain outside this distribution.

## Development

Run `python -m unittest discover -s tests` in the configured environment. The optional Rust implementation has no external crate dependencies. Run `cargo test --manifest-path native/Cargo.toml` or `cargo build --release --locked --manifest-path native/Cargo.toml`. To test a rebuilt executable, put it beside the matching native model file in a separate folder. The published file sizes and SHA-256 digests are in [models/manifest.json](models/manifest.json).

## License

Mini Voice source code and released model weights are provided under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.

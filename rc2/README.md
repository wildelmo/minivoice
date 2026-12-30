# Mini Voice 2.0 RC2

RC2 reads English text in one synthetic voice, Aiden. It runs offline on a CPU
with Python. It keeps the RC1 voice and adds three things.

- **Clearer sound.** A small network restores fine detail that RC1 lost.
- **Whole sentences.** Long sentences no longer restart partway through.
- **Words that depend on context.** "Tears" can now mean crying or ripping. "Winds",
  "lives", "records" and similar words also use the rest of the sentence.

See the [model card](MODEL_CARD.md) for results and known problems. RC2 has no
standalone Windows program yet. For that, use
[RC1](https://github.com/wildelmo/minivoice/releases/tag/v2.0-rc1).

## Set up

Install 64-bit Python 3.12. Open PowerShell in this folder and run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The voice files are in `models`. Installing Python packages needs the internet.
Speaking does not.

## Paste text and listen

Double-click **rc2-studio.cmd**. Paste your text, then click **Read aloud**.
The page is served by a small program on your own computer. It stops a few
seconds after you close the tab.

## Save a WAV

```powershell
.\.venv\Scripts\python.exe -m minivoice2 "The last train leaves at sunset." --output hello.wav
.\.venv\Scripts\python.exe -m minivoice2 --file script.txt --output narration.wav
```

Use a new WAV name each time. The output is mono, 16-bit PCM at 22,050 Hz. One
request can hold up to 20,000 characters.

## Use it from Python

```python
from pathlib import Path
from minivoice2 import Speaker

voice = Speaker()
Path("hello.wav").write_bytes(voice.wav("The train arrives at noon."))
```

On Linux or macOS, use `python3.12 -m venv .venv` and `.venv/bin/python`. Start
the page with `-m minivoice2 --studio`. RC2 was tested on Windows.

## Check the files

`models/manifest.json` lists the SHA-256 of each voice file. The loader refuses
a file that does not match. Run the tests with

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

This is an AI voice. Say so when you share its recordings. The code and weights
use the Apache License 2.0. See [THIRD-PARTY.txt](THIRD-PARTY.txt) for the
pronunciation data used in training.

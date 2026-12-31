# Mini Voice 2.0 model card

**Aiden · American English · Release · December 31, 2026**

| At a glance | 2.0 |
| --- | --- |
| Type | Text to speech, one synthetic voice |
| Parameters | 21,648,236, of which 99.6% are stored as INT8 |
| Model file | 22.11 MB, one file with no pronunciation list beside it |
| Runs on | A Windows x64 CPU, offline |
| Speed | About 7.5× real time on the development PC |
| Memory | Up to 320 MB for the command line, 560 MB for an hour of speech in the window |
| Output | Mono, 22,050 Hz, 16-bit PCM |

Every weight matrix is INT8 with one scale per row. Biases, normalization values
and scales stay in 32-bit floating point.

It is meant for narration and explanations. It has one speaker. It does no voice
cloning and speaks no other language.

## What is new since RC2

- **A Windows program.** RC2 needed Python.
- **Everyday text.** Titles, dates, prices, phone numbers, units, web addresses
  and emoji are written out as words, by rules in the program.
- **Better pronunciation.** The readers learned words that earlier versions had
  skipped in training, including nearly all words with an apostrophe.
- **RC2's sound network, now in INT8.** On 74 held-out recordings its fine detail
  scores match RC2's: 101% at 1–3 kHz and 98% at 3–6 kHz, before and after.

## Results

| Test | RC2 | 2.0 |
| --- | ---: | ---: |
| Everyday sentences set aside before any fixes | 21 of 113 | 111 of 113 |
| Wikipedia passages it refused to read | 60 of 228 | 0 of 228 |
| Words in Wikipedia passages that match no known pronunciation | 570 of 20,687 | 45 of 20,687 |
| Common contractions, such as "couldn't" | 44 of 71 | 70 of 71 |
| Sentences with a context-dependent word | 138 of 154 | 137 of 154 |
| Unfamiliar spellings, exact reading | 379 of 558 | 380 of 558 |

- These tests check the chosen words and sounds, not the audio.
- The project wrote the everyday, contraction and context sentences. Expect lower
  accuracy on other writing.
- Most Wikipedia words and contractions were practiced in training. The gain there
  is coverage, not skill at new words.
- The last row was measured on a test version trained without those words, with the
  same settings. The released version has practiced them.
- The context row missed the project's own target of 138 by one sentence. The
  project owner chose to release it.
- **Listening.** One listener chose RC2's sound over RC1 in eight of eight blind
  pairs. There has been no formal listening test of 2.0, and no wider test.

## Known problems

- **Questions and expression** can sound flat. The melody has not changed since
  RC1, which matched the recorded direction on 5 of 12 questions.
- **Unusual names and new words** are no better than in RC2.
- **Some words that depend on the sentence** are still wrong. Examples are
  "every minute", "sat close to me", some uses of "tears", and "The pilot
  estimates an early arrival."
- **"Danish"** is read "DAN-ish".
- **3/14** is read as a date when date words are nearby, as an amount when a unit
  follows, and otherwise as "three fourteen".

Listen before you rely on a recording.

## How it was trained

All networks started from random weights. The speech networks learned from
synthetic recordings made with
[Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice).
The finisher, which restores fine detail, used 2,111 clips, 3 hours 53 minutes in
total. No Qwen weights or recordings are included.

The pronunciation practice for 2.0 was text only, with about 124,000 words. Labels
came from the recordings' own transcripts first, then the project's reviewed
guide, then the [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict).
The dictionary was study material. The program does not look words up in it.

See the [RC1](https://github.com/wildelmo/minivoice/blob/main/rc1/MODEL_CARD.md) and
[RC2](https://github.com/wildelmo/minivoice/blob/main/rc2/MODEL_CARD.md) model cards
for the earlier stages.

## Files

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `minivoice.bin` | 22,112,822 | `b4eda5ca9a7cb5228d30ebc1726ab5cd0df20b7acf12d655e6867dca352f9d8e` |

**mini-voice.exe** holds the same model inside it.

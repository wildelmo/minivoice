# Mini Voice 2.0 RC2 model card

**Aiden · American English · Release candidate · December 30, 2026**

| At a glance | RC2 |
| --- | --- |
| Base | The unchanged [RC1 voice](../rc1/MODEL_CARD.md), 19,108,084 parameters |
| Added | A finisher with 1,121,329 parameters and a word chooser with 369,027 |
| Voice files | 27.83 MB in three files |
| Runs on | A CPU, with Python 3.12, PyTorch and NumPy |
| Speed | About 6.8× real time with four threads on the development PC |
| Output | Mono, 22,050 Hz, 16-bit PCM |

RC2 is a synthetic voice for narration and explanations. It has one speaker. It
does no voice cloning and speaks no other language.

## What changed from RC1

**Clearer sound.** RC1's spectrum was missing fine detail, which listeners hear
as fuzz. The finisher compares RC1's output with the reviewed recordings during
training and learns to add realistic detail. It leaves everything below 800 Hz
alone and takes full effect from 1,200 Hz.

**Whole sentences.** RC1 spoke long sentences in separate pieces, and the pitch
restarted at each one. RC2 speaks sentences of up to 300 characters in one pass.
Longer ones are divided near the middle, at punctuation where possible.

**Words that depend on context.** The chooser picks one of two readings for 23
spellings, such as "tears", "winds", "lives" and "records". "Says", "wounds" and
"houses" now have one corrected reading.

## Results

| Measurement | RC1 | RC2 |
| --- | ---: | ---: |
| Fine detail compared with the recordings, 1–3 kHz | 74% | 101% |
| Fine detail compared with the recordings, 3–6 kHz | 51% | 98% |
| Average pitch jump where RC1 restarted a sentence | 7.8 semitones | 1.2 semitones |
| Test sentences with a context-dependent word read correctly | 79 of 154 | 138 of 154 |

- The detail figures come from 74 recordings kept out of finisher training. The
  added detail is realistic but not an exact copy. Its match to the recordings
  fell slightly, from 0.720 to 0.669.
- The pitch figure comes from five new sentences.
- The project wrote both the practice and the test sentences for the word
  chooser. One spelling, "estimates", went back to RC1's reading after the test
  showed it was better. Expect lower accuracy on other writing.
- **Listening.** One listener compared RC1 and the finisher on eight new
  sentences without knowing which was which, and chose the finisher all eight
  times. The same listener heard no clear difference in clarity between it and
  Mini Voice 1.0. There has been no wider listening test.

RC2 uses RC1's readers, so [RC1's pronunciation results](../rc1/MODEL_CARD.md)
still describe it, apart from the words listed above.

## Known problems

- **Questions and expression.** Melody still comes from RC1, which matched the
  recorded direction on 5 of 12 questions. Delivery can sound flat.
- **"Tears."** RC2 read 9 of 12 test sentences correctly. It tends to miss "tears"
  as a noun for rips, as in "tears in the tent". "Tear" alone can also be wrong.
- **Abbreviations and dates.** "Dr." can be followed by a pause. Dates such as
  3/14 are read with the word "slash".
- **Names and unfamiliar words** can be mispronounced. Listen before relying on a
  recording.

## Training

The finisher learned from 2,111 reviewed clips, 3 hours 53 minutes in total. It
started from random weights, and was graded on its distance from the recordings
and by a second network trained to tell real spectra from generated ones. The
released weights are from step 2,000. The word chooser learned from 367 written
sentences and uses the average of three small networks. RC1's weights did not
change.

The recordings were synthesized with
[Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice).
No Qwen weights are included. Pronunciation labels came from the
[CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict). See
[THIRD-PARTY.txt](THIRD-PARTY.txt).

## Files

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `voice.bin` | 21,832,014 | `a1b2c5a028989590fe75f691acbe57e1cb3e289d346802def8565c29501fcd4e` |
| `finisher.pt` | 4,512,952 | `6c3f6072ea7705c75c184eb95cac29111305f76716e9b30d62c848b94a7c00ae` |
| `forms.pt` | 1,482,047 | `da1ac6efe728b40a0433d864a8e1806ffec1aebe9eceb5d86b928770c9cc917d` |

`voice.bin` is RC1's original Python file. The Windows RC1 download holds the
same weights in a different layout, so its fingerprint differs.

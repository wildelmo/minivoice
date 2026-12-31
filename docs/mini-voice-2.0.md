# Mini Voice 2.0

## 2.0 · December 31, 2026

The release keeps RC2's sound and adds a Windows program, everyday text such as
"Dr.", "$20" and phone numbers, and thousands of words that earlier versions had
skipped in training. Every weight matrix is now stored as INT8, in one 22 MB file.
Read the [model card](../v2/MODEL_CARD.md) and [guide](../v2/README.md).

## RC2 · December 30, 2026

RC2 keeps RC1's voice unchanged and adds a small network that restores fine
detail, speaks whole sentences in one pass and uses context for words such as
"tears". It runs in Python. The native runtime still uses RC1.
Read the [model card](../rc2/MODEL_CARD.md) and [setup guide](../rc2/README.md).

## RC1 · December 29, 2026

We chose **Voice 1** as the first release candidate for evaluation.
Its native 21.71 MB file combines two pronunciation readers with one speech
network and runs offline on a CPU. Mini Voice 1.0 remains the stable release.

### What changed

We tested 768 words that the V2 readers had practiced in writing but that
never appeared in their speech training transcripts. We placed each word
in the middle and at the end of a sentence. A word counted only if the
reader predicted every sound and stress correctly in both positions.

| Test | 1.0 Trial 3 | 2.0 RC1 |
| --- | ---: | ---: |
| Correct in both positions | 91 of 768 | 707 of 768 |
| Error rate for individual sounds, ignoring stress | 27.59% | 0.89% |

These results measure pronunciation choices before synthesis. Completely
unfamiliar spellings and audible clarity require separate tests.

On 74 validation scripts, RC1 matched 1,051 of 1,060 familiar word labels.
The generated speech followed the recorded pitch direction on 51 of 66
measurable endings, including 5 of 12 questions. Question inflection and
overall naturalness still need work. We plan to use RC1 as the reference
for future voice fidelity comparisons.

The original Python export contains 21,832,014 bytes. Its SHA-256 digest is
`a1b2c5a028989590fe75f691acbe57e1cb3e289d346802def8565c29501fcd4e`.
Get the [native RC1 ZIP](https://github.com/wildelmo/minivoice/releases/download/v2.0-rc1/mini-voice-2.0-rc1-windows-x64.zip) and read the [model card](../rc1/MODEL_CARD.md) for its fingerprint.

---

## Original design proposal · December 27, 2026

The sections below describe the initial plan. RC1 combines two readers in
one file, a change from the single shared encoder proposed here.

Build one compact model that reads English sentences aloud in a single voice. It
should learn pronunciation from written words paired with speech sounds, then
learn how context changes the reading. A speaker should never have to record
every word the model can say.

**The first milestone is a text-only test.** Check whether the model predicts
the right sounds and stress for unfamiliar words and changes its reading of
the same spelling in different sentences. Keep [Mini Voice 1.0](../MODEL_CARD.md)
available as the reference throughout development.

## What changes from 1.0

The current reader chooses sounds in [English preprocessing](../minivoice/english5.py)
before the speech network sees the sentence. A mistaken choice there can survive
every improvement to audio quality.

In a review of six reported problem words, five relied on spelling guesses.
The existing 40 scoring lines never exercised that fallback. The sixth word,
*reasonable*, had a dictionary entry and still sounded wrong to the listener.
We need to check both the predicted sounds and how the voice delivers them.

| Input | Expected behavior |
|---|---|
| “Consider the result.” | Put the main stress on the second syllable of *consider*. |
| “The test produced a file.” | End *produced* with an S followed by a T, without an extra syllable. |
| “Play the record.” / “Record my voice.” | Stress **RE**-cord for the noun and re-**CORD** for the verb. |
| “I read it yesterday.” / “I read it every morning.” | Use the sound of *red* for the past and *reed* for the habit. |

## One model and one weights file

Train our own network from random initialization. No imported language model,
pretrained embeddings, TTS checkpoints, external phonemizer or pretrained
vocoder. Reuse the project's code and reviewed speech data. The published
1.0 weights are comparison controls only.

```text
English text and punctuation
           ↓
Character embeddings and shared sentence encoder
           ├──→ Phoneme sequence, syllable stress and word boundaries
           │                         ↓
           └──────────→ Context aligned to each predicted sound
                                     ↓
                        Duration, pitch, voicing and energy
                                     ↓
                        Acoustic decoder and waveform synthesis
                                     ↓
                                Spoken English
```

Start with a small bidirectional Transformer so a word can use clues on either
side. Predict a variable number of sounds per word. Carry the encoder's word
representation alongside each predicted sound into the timing and acoustic
layers. This preserves sentence context even when two readings have identical
phonemes. Keep punctuation and paragraph boundaries available throughout.

At inference, the CPU application loads **one learned weights file**. It still
provides basic text normalization, a fixed character and sound inventory, tensor
operations, and WAV output. No word-to-pronunciation table ships separately or
inside the file. No service, second model or reference recording is required.

## Training sequence

Each stage continues the same network. Save intermediate training checkpoints
privately. Keep the final release independent of those checkpoints.

During joint training, use pronunciation labels to teach the network which
sounds to choose. Let speech errors update the shared encoder through the
continuous context vectors it sends to the speech layers. That path stays
open even when the network chooses a discrete phoneme sequence.

| Stage | Training signal | Evidence needed before moving on |
|---|---|---|
| 0. Establish baselines | Freeze evaluation splits and run 1.0 on each. | Record errors separately for dictionary words, guessed words and ambiguous words. |
| 1. Learn pronunciation | Train on spelling, phoneme sequences and vowel stress. Start with unambiguous entries. | Beat 1.0 on unseen word families and check for regressions on common words. |
| 2. Learn written context | Mask words in modern English prose, software demos and technical explanations. Train the shared encoder to recover them while retaining pronunciation practice. | Compare against an equal-budget run without masked-text training. Keep this stage only if it improves downstream reading. |
| 3. Resolve ambiguous spellings | Train on sentence pairs with the intended pronunciation marked. Include grammar, tense and meaning clues. | Beat both the most frequent reading and the word-only predictor on fresh sentences. Check rare readings separately. |
| 4. Read complete sentences | Supervise sound sequences, stress and boundaries across full sentences. | Pass independent tests for omissions, repetitions, stress and technical terms before adding speech. |
| 5. Learn the voice | Select reviewed training clips from the existing roughly five hours of speech. Train speech layers with verified sound targets, then introduce the network's own predicted sounds. | Compare predicted and corrected phonemes through the same decoder to locate remaining errors. |
| 6. Optimize together | Update shared layers using speech and text losses. Retain text-only batches to prevent forgetting. | Repeat the pronunciation tests and compare matched audio against Trial 3 on new scripts. |
| 7. Export | Quantize eligible weights to INT8 and ship one CPU checkpoint. | Measure actual bytes, CPU speed, peak memory and listening quality against the unquantized model. |

## Training data and evaluation

- **Words.** Evaluate [CMUdict](https://github.com/cmusphinx/cmudict) as a
  training-only source. Record the exact revision, license, attribution, data
  hashes and mapping to our stress symbols. Review exceptions and technical terms.
  Multiple valid accent variants do not automatically imply different meanings.
- **Sentences.** Use project-authored or appropriately licensed modern text.
  Label the intended reading in context. Keep ambiguous sentences such as
  “I read the report” out of single-answer tests unless surrounding text settles
  the tense. Ordinary prose alone does not supply pronunciation labels.
- **Splits.** Reserve word families before training, including related inflections.
  For a strictly unseen test, exclude those families from text and speech training
  too. Separately test familiar ambiguous words in unseen sentence templates.
  Preserve the original speech evaluation splits and retire any overlapping
  examples from claims of novelty.
- **Scoring.** Report whole-word accuracy including stress, phoneme error rate,
  stress accuracy and accuracy per ambiguous word and reading. Accept reviewed
  variants. Report sample counts and paired differences. Choose checkpoints on
  validation data and keep a separate final test untouched.

## Size, quality and release goals

Aim for **40–50 million parameters** and **under 50 MB of deployed weights**.
These are design targets. Scales, biases and higher-precision layers take space,
so measure an early export before settling on the network width. Train on the
available 10 GB GPU and benchmark offline inference on CPU. Require faster than
real-time playback on the reference CPU, including long scripts.

Use a blind, level-matched HTML comparison with a tie option. Include unseen
paragraphs, lists, questions, technical vocabulary and the known “we check”
and “candles” transitions. Score pronunciation, phrasing, speaker consistency
and audible artifacts separately. Better spelling-to-sound accuracy cannot
establish that the voice sounds cleaner.

## First experiment

1. Build a text-only benchmark with the six known failures (*consider*,
   *reasonable*, *engineering*, *distillation*, *substantially*, *produced*)
   as visible regression cases. Add independently selected words and paired
   sentences for *record*, *read*, *produce*, *lead*, *wind* and *bass*.
2. Train the pronunciation portion of the shared network. Compare the same
   target word with and without surrounding context. Check whether switching
   only the relevant clue changes the predicted pronunciation.
3. Record an error breakdown and representative mistakes in the experiment
   log. If the model mostly memorizes words or always picks the common reading,
   fix the labels, coverage or architecture before starting speech training.

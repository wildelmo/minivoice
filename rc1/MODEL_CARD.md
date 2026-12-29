# Mini Voice 2.0 RC1 model card

**Aiden · American English · Release candidate · December 29, 2026**

| At a glance | RC1 |
| --- | --- |
| Unique speech used in training | 2,111 reviewed clips · 3 h 53 min 38 s |
| Speech seen by the selected checkpoint | 16,347 clip presentations · 30.18 h with repeats |
| Written pronunciation practice | 107,350 dictionary entries · 1,536,000 draws per reader including familiar words |
| Contributing fits, grouped by stage and seed | 15 text fits, one speech fit and one projection fit |
| Parameters | 19,108,084 total · 18,303,872 stored as INT8 |
| Native Windows files | 21.71 MB voice · 0.64 MB program · [Windows ZIP](https://github.com/wildelmo/minivoice/releases/download/v2.0-rc1/mini-voice-2.0-rc1-windows-x64.zip) |
| Native synthesis | 11.66× real time across 74 scripts on the development PC |

RC1 converts English text to speech on a local CPU. It targets clear, calm
narration for walkthroughs, technical explanations and ordinary prose. It
produces a mono, 22,050 Hz, 16-bit PCM WAV. The model has one synthetic
voice. It has no voice cloning, speaker selection or multilingual mode.

Voice 1 is the frozen RC1 reference. Mini Voice 1.0 remains the stable release.
RC1 has yet to establish an overall listening advantage.

## What it learned

The readers learned how spelling and nearby words affect sounds and stress.
The speech network learned when to produce each sound and how Aiden delivers
it. This separation lets RC1 read a word it practiced in writing even if
the speech recordings never contained it.

| Evaluation | Result | Interpretation |
| --- | ---: | --- |
| Unfamiliar spellings | 379/558 | Exact sounds and stress in isolation. Ignoring stress, 407 matched. |
| Stricter subset | 365/540 | Also absent from surrounding practice text. |
| Dictionary words absent from speech | 707/768 | Exact in both sentence positions. Trial 3 matched 91 on the same items. |
| Ambiguous spellings | 28/32 | Both meanings correct in the first context check. Across three additional writing styles, only 10/32 were correct in all six sentences. |
| Explicit letter groups | 68/68 | Known codes and explicit forms. Only 24/64 unfamiliar joined groups matched even ignoring stress. |
| Familiar narration | 1,051/1,060 | Exact word labels, with every word correct in 65 of 74 scripts. |

These scores compare predicted pronunciations to labels before synthesis.
The unfamiliar and ambiguous word results come from RC1's combined reader
before the letter-name addition.
The 558 words were development data, including for scorer selection.
The 768 dictionary entries were practiced in writing 12 or 13 times each.
Neither result estimates accuracy for arbitrary English. The
older independent 500-word test
covered earlier voices. Its scores do not describe RC1.

### Speech and listening

On the screened validation panel
of 74 recordings in 72 prompt families, generated speech followed the
reference pitch direction on 51 of 66 measurable endings. Only 5 of 12
questions matched. Mean absolute duration error was 7.77%, spectral error
was 2.1485 dB and no samples clipped. These errors weight families equally.
The panel was held out of V2 acoustic fitting. Some text was familiar to
the readers, and V1 had trained on the recordings.

Listen for softened final consonants, misplaced stress, incorrect vowel
sounds and unnatural question endings. A correct predicted sound can
still be hard to hear. Capitalization alone may fail to distinguish an
ordinary word from initials. Review names, abbreviations and important
instructions by ear before using generated audio. No representative blind
preference score is available for this candidate.

## How the voice works

1. Normalization expands supported
   numbers, terms and initials while preserving explicit letter positions.
   The readers use windows of up to 96 characters.
2. Two independently initialized Transformer readers
   use 192 dimensions, five blocks and four attention heads each. They read
   both the isolated spelling and the sentence. Each can choose between
   two pronunciation outputs. Connectionist temporal classification (CTC)
   maps their predictions to variable-length sound sequences.
3. Candidate selection pools the two
   readers' scores. For alphabetic words of 6–22 letters, it considers up
   to eight options per reader and applies a shared LSTM spelling scorer.
   When both ambiguity gates agree, a small network can use two neighboring
   words on each side to resolve a close disagreement. A separate predictor
   supplies letter names at the marked positions.
4. The 320-dimensional acoustic network
   uses the chosen sounds and the first reader's word vectors. It predicts
   duration, pitch, voicing, energy and a harmonic spectrum. The reference
   renderer uses 40 Griffin–Lim iterations to reconstruct the waveform.

## Data and provenance

- **Text.** The [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict/tree/74790861f652b15e4ac49015a90074ad62a27690)
  supplied spelling and stress labels. The input loader
  pins the dictionary, README and [license](https://github.com/cmusphinx/cmudict/blob/74790861f652b15e4ac49015a90074ad62a27690/LICENSE).
  The project supplied lexical choices, running text and contrastive examples
  for 32 ambiguous spellings. Inference requires no CMU dictionary lookup.
- **Speech.** An isolated generation process used
  [Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice/tree/0c0e3051f131929182e2c023b9537f8b1c68adfe) with the
  Aiden delivery. The project trained its own
  networks from random initialization using reviewed recordings and text.
  No Qwen weights, pretrained embeddings or imported alignments enter RC1.
- **Selection.** The coverage audit
  starts with 2,663 reviewed Aiden clips. Original reservations left 2,543.
  Additional exclusions removed 222 clips for family or context overlap,
  96 for word selection, three for reserved sentences and three for audio
  flags. The split contains
  2,111 training clips (3 h 53 min 38 s) and 108 validation clips (12 min 11 s).
- **Reservations.** The project reserves the “research” word family and personal listening
  prompts for evaluation. The original
  spelling bank excluded that family but included the separate word
  “search” in six weighted slots. The later spelling screen
  widened exclusions. New experiments also screened the original 654
  meaning exercises down to 652
  and the speech pool down to 1,524 training and 74 validation clips.
  Those later filters did not change the frozen model's training history.

## Training and checkpoint selection

**How we count runs.** Count one fit per training stage and seed contributing
to the file. Each of the two readers contributes six fits (spelling, context
including the sentence phase, two gates, sentence pronunciation and output
selection). Three more fits trained the shared scorer, neighbor preference
and letter names. Including the speech network and projection gives **17
contributing fits** under this convention. This excludes controls, rejected
alternatives and evaluations. It counts neither GPU launches nor full retrains.

Each reader's retained stages account for 15,476 text updates. The three
shared or auxiliary fits add 9,104, 400 and 120 updates respectively, for
40,576 text updates across components. A spelling update processes hundreds
of words, while a speech update processes full recordings.

| Stage retained in RC1 | Training coverage |
| --- | --- |
| Spelling | Seeds 20261228 and 20261231, each with 4,000 updates × 384 draws. The shuffled bank included 107,350 dictionary entries and five extra copies of 3,418 familiar entries, totaling 124,440 slots. Each reader saw 1,536,000 draws. |
| Context | 700 context updates and 200 sentence updates per reader with original spelling weights frozen. |
| Sentence gate and ambiguity gate | Two separate fits of 840 updates each per reader. |
| Sentence pronunciation | 4,000 balanced updates per reader drawing from 107,350 dictionary rows, 36,417 sentence rows and 654 meaning exercises. |
| Choice of pronunciation output | 4,896 updates over 12 passes per reader, with the training class bias retained. |
| Shared spelling scorer | Trained for 10,242 updates. Retained step 9,104 for lowest validation loss and selected a scoring weight of 0.5. |
| Neighbor preference | Seed 20261228, 400 updates × 64 draws from 654 exercises. |
| Letter names | 120 updates on 26 letter labels. |

The acoustic fit
used a frozen earlier reader and completed 44,800 updates in about 30
minutes on the RTX 3080. RC1 retains the **step 2,000** speech checkpoint.
It had the lowest validation loss, 0.488 versus 0.680 at the end. At that
point the model had seen all 2,111 clips seven or eight times, totaling
16,347 clip visits and 30.18 hours including repeats. The final checkpoint
had seen 676.09 hours counting repeats. See the checkpoint comparison.

To connect the newer reader to the speech network, the project
refit a single 192-to-320 projection
by ridge regression using 45,155 words at 195,584 sound and boundary
positions from the training transcripts. RC1 keeps the first projection.
The later final-consonant experiments remain outside this candidate.

## Size and deployment

| Component | Parameters | Stored as INT8 |
| --- | ---: | ---: |
| Two readers, excluding the shared scorer | 7,237,962 | 7,204,992 |
| Shared spelling scorer | 233,670 | 0 |
| Two ambiguity gates | 74,498 | 0 |
| Neighbor preference | 413,456 | 0 |
| Letter names | 22,346 | 0 |
| Acoustic network | 11,126,152 | 11,098,880 |
| **Total** | **19,108,084** | **18,303,872** |

About 95.8% of parameters use signed 8-bit storage. The remainder, along
with per-channel scales, uses FP32. The 21,832,014-byte Python export
expands to 76,432,336 bytes of FP32 parameters at load time, excluding
buffers, scratch space and runtime overhead. A 105-script replay
produced 673.43 seconds of audio in 60.84 seconds on three CPU threads
with the Python model loaded. This is a separate speed check.

The Rust export repacks the same
integers, scales and FP32 values without further quantization. Its
`minivoice.bin` occupies **21,706,085 bytes**. The native runtime keeps
the packed weights and computes with floating-point values. File size
excludes the executable and working memory. Verify the native file against
SHA-256 `bac3fbfc81ef48614aeb53bc604f92d806177befdf80024194f4b29d16e1b43f`.

### Native CPU comparison

The Windows build uses a 637,440-byte unsigned executable.
It runs without Python, a GPU or a network service. The test record
pins the package and both panels. Timings include a fresh process, model load,
diagnostics and WAV output for each script on the development PC. These are
local measurements. Other CPUs, especially those without AVX and FMA, can differ.

| Comparison against the frozen Python voice | 12 examples | 74 screened scripts |
| --- | ---: | ---: |
| Pronunciation decisions reproduced | 109/109 | 1,060/1,060 |
| Scripts matching durations, pauses and WAV length | 12/12 | 74/74 |
| Largest relative spectral distance (limit 0.05) | 0.000452 | 0.001384 |
| Clipped samples | 0 | 0 |
| Output duration / processing time | 34.13 s / 3.28 s | 327.32 s / 28.08 s |
| Throughput | 10.42× real time | 11.66× real time |
| Peak working set | 37.29 MB | 36.50 MB |

The two implementations agree on the words, including existing mistakes.
The PCM samples differ slightly because floating-point operations differ.
This check addresses implementation fidelity. It leaves the listening
assessment of the voice itself open.

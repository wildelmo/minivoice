# Mini Voice model notes

Mini Voice is a single-speaker English text-to-speech experiment for local narration, software walkthroughs and demos. It cannot clone a voice from an uploaded recording. Inference uses text alone.

## Training data and architecture

The author created English prompt families for conversational, technical and longer narration. A single preset in Qwen3-TTS-12Hz-1.7B-CustomVoice supplied synthetic recordings. Reviewed takes were prepared as mono 22,050 Hz PCM. The project used its own pronunciation, alignment, pitch estimation, neural network and training code. Training started from random weights. The released models contain no third-party TTS checkpoint or pretrained vocoder.

The text model combines estimated phoneme durations with three pitch and voicing predictions per phoneme. The acoustic model predicts spectral magnitudes using those controls. The lower decoder blends into the upper spectrum between 2,750 and 3,250 Hz. The runtime uses its deterministic mean estimate. Sampling the residual introduced a noticeable vibration in earlier experiments.

Trial 3 has 11,529,830 learned parameters. Its lower decoder used waveform feedback during training on an RTX 3080. The selected checkpoint was saved at 200,000 updates. Detail adds 3,171 parameters and applies a learned adjustment on voiced frames between 3 and 8.4 kHz.

## Compression and evaluation

INT8 conversion happened after training. For each convolution output channel, linear output row or embedding row, a scale maps the largest absolute weight to 127. Rounded values are stored as signed bytes. Biases and normalization remain in floating point. This reduces file size while retaining floating-point CPU operations.

In a local four-thread test on 40 held-back lines, all four Trial 3 variants generated non-silent audio. Median warm generation ranged from 23 to 26 times real time on the development machine. These measurements exclude startup and browser overhead. The average absolute difference in utterance length between original and quantized versions was about 6 ms. Duration alone cannot measure naturalness.

## Limitations

- The pronunciation dictionary is small. Spelling rules can misplace stress or guess the wrong sounds, particularly for new vocabulary, names and jargon. The 40-line test did not exercise the current reader's spelling fallback.
- Some speech still sounds synthetic. Listen for brief clicks, weak consonant transitions, and flat emphasis. Check important words before publishing a narration.
- The reader renders a long script in pieces, so intonation may reset across sentences. For privacy, remember that the two standalone Windows readers take each passage as a local command-line argument.
- The models are intended for English. The six options vary in size and sound quality. They do not represent six different speakers.

The source and released weights are licensed under Apache-2.0. See [NOTICE](NOTICE) for the synthetic speech source.

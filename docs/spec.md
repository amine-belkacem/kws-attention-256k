# Specification

## Question

Which attention variants keep keyword-spotting accuracy at the level of a small
CNN when the whole inference has to fit in **256 KiB of RAM**, and how does
their RAM grow when the listening window goes from 1 s to 8 s?

Plain softmax attention builds an N x N score matrix. At 1 s of audio (49
frames) that is fine. At 8 s it is not: one head of int8 scores for 392
frames is 392 x 392 = 153,664 bytes, so 150 KiB, before anything else is
stored. That one tensor would take 60 % of the budget.

## What already exists, and what I add

I am not the first to put attention on a microcontroller, and I don't claim to be:

| Work | What it does |
|---|---|
| Burrello et al., COINS 2021 | First transformers on a PULP MCU (GAP8, 512 kB L2) |
| Jung et al., arXiv 2404.02945 (IEEE TC 2025) | End-to-end deployment flow for tiny encoder transformers on MCUs, with tiled attention |
| WaveFormer, DATE 2024 | Linear-attention keyword spotting in int8 on a Cortex-M4F |
| MambaLite-Micro, arXiv 2509.05488 | Hand-written C engine for Mamba on ESP32-S3 and STM32H7 |

Each of these looks at one family. What I could not find is all of them side by
side: **one runtime, one dataset, one RAM budget, the peak RAM measured (not
estimated) as a function of the sequence length.** That comparison is this project.

## Models compared (similar parameter counts, about 30-80 k)

1. DS-CNN-S, the usual baseline (Zhang et al., "Hello Edge", 2017)
2. Small KWT-style transformer, full softmax attention (N x N matrix)
3. The same weights as 2, with a tiled kernel (online softmax, one query row at a time)
4. Local attention, window w in {8, 16}
5. Linear attention, causal recurrent form
6. Diagonal state-space model (S4D-style), recurrent form

Model 3 matters: same weights, same accuracy, only the kernel changes. It
isolates what the kernel alone does to memory.

## Requirements

| Id | Requirement | How it is measured |
|---|---|---|
| E1 | Peak RAM = arena + stack, measured. Weights live in flash, budget 512 KiB | Arena painting with two patterns (see `runtime/include/ta/arena.h`), stack painting |
| E2 | Accuracy on Speech Commands v2, 12 classes, official test set | Mean +/- std over 3 seeds |
| E3 | The C int8 runtime agrees with the PyTorch int8 reference | Top-1 agreement on the full test set, max logit error in LSB |
| E4 | Peak RAM for N in {49, 98, 196, 392} frames | Measured per variant, slope on a log-log plot |
| E5 | Latency on the Raspberry Pi 5 | One pinned core, 50 warm-up + 1000 timed runs, median and IQR |
| E6 | The memory planner predicts the arena peak exactly | Predicted minus measured, in bytes |
| E7 | Streaming cost for the recurrent variants | State size in bytes, MACs and time per new frame |
| E8 | The deployment-tool risk is documented | Try exporting each model to TFLite Micro, record what breaks |

## Success criteria

Engineering (I commit to these):

* DS-CNN float >= 93 % on the 12-class test set (validates the training pipeline)
* int8 (QAT) loses <= 1 point for every model
* C vs PyTorch int8 top-1 agreement >= 99.5 %
* tiled vs full attention output: <= 1 LSB apart
* planner prediction = measured arena peak, 0 byte difference
* no heap allocation anywhere in the runtime

Research (these are questions, not promises): which variants fit under
256 KiB, at what accuracy, and what RAM slope each one really has. Whatever the
measurements say gets published, including if it contradicts the expected
slopes (about 2 for full attention, 1 for tiled, 0 for linear and SSM in
streaming mode).

## Data protocol

* Google Speech Commands v2 (Warden 2018, CC BY 4.0), downloaded by
  `scripts/prepare_data.py`, checked against the TensorFlow Datasets SHA-256.
* Train / validation from the speaker-hashed lists shipped in the archive;
  test is the separate official 12-class test archive.
* Silence for train / validation is cut from `_background_noise_`: first 80 %
  of each file for train, last 20 % for validation, so no noise sample is shared.
* Front end: 40 log-mel bands, 40 ms frames, 20 ms hop -> 49 x 40 per second.
* **Accuracy is measured on 1 s clips**, where results can be compared with
  papers. **RAM versus N is measured with arbitrary inputs** of 1 to 8 s: the
  memory used depends on tensor sizes, not on the audio content. For the
  streaming demo I build 8 s synthetic streams from test clips and background
  noise, and they are labelled as derived data.

## Known limits

* Without a board, latency is measured on a Cortex-A76 (Pi 5), not on a
  microcontroller. Only the optional ESP32-S3 milestone gives MCU latency.
* One dataset, one task, small models by construction.

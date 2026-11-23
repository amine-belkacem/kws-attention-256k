# kws-attention-256k

Which kind of attention still works when the whole keyword-spotting model has
to run in **256 KiB of RAM**? I compare full softmax attention, a tiled version
of it, local attention, linear attention and a small state-space model against
a DS-CNN, all in the same hand-written int8 C runtime, and I measure the peak
RAM instead of estimating it.

> **Status: milestone 0.** The repository skeleton, the data pipeline and the
> memory-measurement primitive are done and tested. No model and no result yet.
> The plan and the success criteria are in [docs/spec.md](docs/spec.md).

## Why

Softmax attention stores an N x N score matrix. For one second of audio (49
frames) that's small. For 8 s (392 frames) a single int8 head needs
392 x 392 = 153,664 bytes, which is 60 % of a 256 KiB budget by itself. Tiled
kernels, local windows, linear attention and state-space models all avoid that
matrix in different ways. Each has been shown on a microcontroller on its own
(see the spec for references). I want them side by side, under one budget,
with the RAM measured.

## How peak RAM is measured

The runtime never calls `malloc`. Every tensor lives at an offset inside one
static arena, surrounded by guard bytes. To measure the peak, I fill the arena
with a byte pattern, run the model, then look for the highest byte that
changed. A kernel can happen to write the pattern value itself, which would
hide that byte, so the run is repeated with a second pattern (`0xA5` then
`0x5A`) and the larger result is kept. One deterministic write can't equal
both values. The memory planner's prediction is then checked against this
measurement, byte for byte.

## Layout

```
runtime/      C99 runtime (no heap): arena + painting today, kernels next
tools/kwsatt/ Python: WAV reading, log-mel front end, dataset splits
scripts/      prepare_data.py (download, SHA-256 check, extraction, features)
tests/        ctest (C) and pytest (Python)
splits/       split summary: counts and manifest hashes, for reproducibility
docs/         specification
```

## Reproduce

```bash
py -3.12 -m venv .venv            # Linux: python3.12 -m venv .venv
.venv/Scripts/pip install -r requirements-dev.txt && .venv/Scripts/pip install -e . --no-deps
.venv/Scripts/python -m pytest
cmake -S . -B build && cmake --build build && ctest --test-dir build -V
.venv/Scripts/python scripts/prepare_data.py --download   # about 2.5 GB
```

## Data

Google Speech Commands v2, P. Warden, arXiv:1804.03209, licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The audio is not in
this repository; the script downloads it and checks it against the SHA-256 published
by TensorFlow Datasets.

## Licence

MIT for the code (see [LICENSE](LICENSE)).

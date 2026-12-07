# Milestone 1 results: DS-CNN baseline

| DS-CNN (23,180 params, 10.62 M MACs) | test accuracy, 3 seeds |
|---|---|
| float | 94.64 % ± 0.22 |
| int8 QAT | 94.58 % ± 0.20 |
| drop float → int8 | 0.06 ± 0.17 points |

Mean ± sample standard deviation over seeds 0, 1, 2, on the official 12-class
Speech Commands v2 test set (4,890 clips). Per seed:

| seed | float | int8 QAT |
|---|---|---|
| 0 | 94.46 % | 94.36 % |
| 1 | 94.89 % | 94.68 % |
| 2 | 94.58 % | 94.70 % |

For seed 2 the int8 model scores higher than the float one. That is not
quantization helping: QAT runs 8 more epochs at a low learning rate, and the
best epoch is picked on validation, so a few clips either way are noise at this
scale (one clip = 0.02 points).

## Where these numbers come from

* Run on Kaggle (Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130, NumPy 2.1.3),
  notebook version "J1 DS-CNN, code b397f24", built by
  `scripts/build_kaggle_notebook.py` from commit `b397f24`.
* The notebook printed the SHA-256 of the code archive it unpacked
  (`a55e70aa…07`, the value computed locally), ran the 37 Python tests, rebuilt
  the dataset splits and checked them against `splits/summary.json`: the three
  manifest hashes were identical.
* About 4 minutes per seed on the GPU (5 s per float epoch, 8 s per QAT epoch).
* The three `dscnn_seed*.json` files were read from the notebook output through
  Kaggle's file viewer and checked by SHA-256 against the copy in the browser.
  `summary.json`, `summary.md` and the figures were regenerated here with
  `scripts/report_j1.py`; the summary matches the one written on Kaggle to the
  last digit.
* The trained weights (`*.pt`) stayed on Kaggle. Milestone 2 retrains and
  exports in the same Kaggle run, so they are not needed here.

## What the confusion matrix shows

`figures/j1_confusion_int8.png` (int8, 3 seeds summed). The weakest classes are
`_unknown_` (89 %), `_silence_` (92 %) and `go` (92 %). The largest single
confusion is silence predicted as "up" (6 % of silence clips), then "go"
predicted as "no" (4 %), two words that differ mostly by their first consonant.

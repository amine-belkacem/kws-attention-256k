| DS-CNN (23180 params, 10.62 M MACs) | test accuracy |
|---|---|
| float | 94.64 % +/- 0.22 |
| int8 QAT | 94.58 % +/- 0.20 |
| drop float -> int8 | 0.06 +/- 0.17 points |

Seeds [0, 1, 2], mean +/- sample std, official 12-class test set (4890 clips).

Learning curves: test nRMSE median [min, max] over 10 seeds (arm desn / gru) by number of training sequences (length 1000 each)

| Task | arm | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 |
|---|---|---|---|---|---|---|---|
| mackey_glass | desn | 0.0101 [0.0047, 0.03] | 0.0036 [0.0031, 0.0075] | 0.00588 [0.0042, 0.01] | 0.00267 [0.002, 0.0031] | 0.00498 [0.004, 0.0056] | 0.00415 [0.0026, 0.011] |
| mackey_glass | gru | 0.0114 [0.0076, 0.025] | 0.0104 [0.0082, 0.022] | 0.0109 [0.009, 0.015] | 0.00852 [0.0071, 0.011] | 0.00652 [0.0059, 0.0076] | 0.00788 [0.007, 0.0086] |
| lorenz | desn | 0.504 [0.48, 0.65] | 0.528 [0.43, 0.66] | 0.385 [0.34, 0.47] | 0.412 [0.37, 0.43] | 0.36 [0.34, 0.39] | 0.392 [0.37, 0.41] |
| lorenz | gru | 0.244 [0.11, 0.36] | 0.17 [0.053, 0.24] | 0.107 [0.073, 0.21] | 0.0466 [0.027, 0.14] | 0.0327 [0.02, 0.16] | 0.0266 [0.02, 0.11] |
| narma10 | desn | 0.503 [0.48, 0.66] | 0.574 [0.54, 0.65] | 0.515 [0.48, 0.57] | 0.534 [0.49, 0.56] | 0.473 [0.44, 0.51] | 0.485 [0.39, 0.67] |
| narma10 | gru | 0.502 [0.42, 0.51] | 0.412 [0.37, 0.47] | 0.258 [0.068, 0.38] | 0.078 [0.043, 0.16] | 0.0485 [0.029, 0.15] | 0.0381 [0.027, 0.12] |

Confirmatory (Holm over 6): ratio desn / gru; C1 = non-inferiority within 15% at 1 sequence (H0: ratio >= 1.15, one-sided), C2 and C3 = the GRU overtakes at 16 and 32 sequences (two-sided)

| Task | size | test | ratio (95% CI) | Cohen's d | p (raw) | p (Holm) | result |
|---|---|---|---|---|---|---|---|
| mackey_glass | 1 | C1 non-inferiority | 0.845 [0.541, 1.32] | -0.36 | 0.0810 | 0.1621 | non-inferiority not shown |
| mackey_glass | 16 | C2 two-sided | 0.745 [0.682, 0.815] | -3.13 | 0.0000 | 0.0000 | reservoir better |
| mackey_glass | 32 | C3 two-sided | 0.584 [0.432, 0.79] | -1.79 | 0.0028 | 0.0083 | reservoir better |
| lorenz | 1 | C1 non-inferiority | 2.48 [1.83, 3.36] | +2.98 | 0.9999 | 0.9999 | non-inferiority not shown |
| lorenz | 16 | C2 two-sided | 8.78 [5.66, 13.6] | +5.00 | 0.0000 | 0.0000 | GRU overtakes (reservoir worse) |
| lorenz | 32 | C3 two-sided | 11.5 [7.66, 17.3] | +6.07 | 0.0000 | 0.0000 | GRU overtakes (reservoir worse) |

Task verdicts (rule fixed in advance)

- mackey_glass: **not supported** (size 1: non-inferiority not shown; size 16: reservoir better; size 32: reservoir better)
- lorenz: **not supported** (size 1: non-inferiority not shown; size 16: GRU overtakes (reservoir worse); size 32: GRU overtakes (reservoir worse))

H1: **not supported** (0 of 2 tasks supported)

Exploratory (uncorrected): ratio desn / gru at every size and task (ratio < 1: the reservoir is better); crossing = smallest size at which the GRU median is below the reservoir median

| Task | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | crossing |
|---|---|---|---|---|---|---|---|
| mackey_glass | 0.845 [0.541, 1.32] | 0.355 [0.276, 0.455] | 0.553 [0.455, 0.672] | 0.301 [0.266, 0.342] | 0.745 [0.682, 0.815] | 0.584 [0.432, 0.79] | none |
| lorenz | 2.48 [1.83, 3.36] | 3.53 [2.53, 4.91] | 3.5 [2.82, 4.36] | 7.2 [4.89, 10.6] | 8.78 [5.66, 13.6] | 11.5 [7.66, 17.3] | 1 |
| narma10 | 1.07 [0.99, 1.15] | 1.42 [1.33, 1.52] | 2.52 [1.71, 3.72] | 6.7 [4.83, 9.3] | 8.6 [5.91, 12.5] | 11.4 [8.18, 16] | 1 |

# Root-cause experiments (frozen model, one 16-column window, fast mode)

## E1  Data vs model: objects per window for the same caption

| caption | real windows: mean (n) | real distribution | model: mean (n) | model distribution |
|---|---|---|---|---|
| full floor. one enemy. | 1.0 (600) | {1: 1.0} | 0.78 (60) | {0: 0.45, 1: 0.4, 2: 0.083, 3: 0.05, 4: 0.017} |
| full floor. two enemies. | 2.0 (600) | {2: 1.0} | 3.05 (60) | {0: 0.017, 1: 0.1, 2: 0.183, 3: 0.4, 4: 0.133, 5: 0.15, 6: 0.017} |
| full floor. a few enemies. | 3.44 (600) | {3: 0.557, 4: 0.443} | 7.3 (60) | {4: 0.017, 5: 0.067, 6: 0.283, 7: 0.15, 8: 0.3, 9: 0.117, 10: 0.033, 11: 0.033} |
| full floor. several enemies. | 5.12 (154) | {5: 0.883, 6: 0.117} | 9.45 (60) | {6: 0.017, 7: 0.083, 8: 0.15, 9: 0.267, 10: 0.267, 11: 0.15, 12: 0.017} |
| full floor. one pipe. | 1.0 (600) | {1: 1.0} | 1.37 (60) | {1: 0.633, 2: 0.367} |
| full floor. two pipes. | 2.05 (402) | {2: 0.953, 3: 0.047} | 2.6 (60) | {1: 0.017, 2: 0.4, 3: 0.55, 4: 0.033} |
| full floor. a few pipes. | 3.36 (196) | {3: 0.643, 4: 0.357} | 5.08 (60) | {3: 0.033, 4: 0.233, 5: 0.417, 6: 0.25, 7: 0.067} |

## E2  Exact-count rate vs guidance scale w (n per cell = 60)

| caption | w=1.0 | w=2.0 | w=3.0 | w=5.0 | w=7.5 | w=10.0 |
|---|---|---|---|---|---|---|
| full floor. one pipe. | 80% (mean 1.08) | 73% (mean 1.2) | 72% (mean 1.28) | 72% (mean 1.28) | 63% (mean 1.37) | 65% (mean 1.37) |
| full floor. two pipes. | 55% (mean 2.05) | 63% (mean 2.15) | 68% (mean 2.23) | 57% (mean 2.43) | 43% (mean 2.6) | 48% (mean 2.62) |
| full floor. a few pipes. | 47% (mean 2.88) | 45% (mean 3.52) | 28% (mean 3.97) | 8% (mean 4.63) | 5% (mean 5.12) | 2% (mean 5.38) |
| full floor. a few pipes. | 15% (mean 2.77) | 35% (mean 3.4) | 42% (mean 3.98) | 35% (mean 4.42) | 25% (mean 4.85) | 22% (mean 5.02) |
| full floor. one enemy. | 28% (mean 1.28) | 33% (mean 0.95) | 42% (mean 0.75) | 33% (mean 0.7) | 37% (mean 0.73) | 38% (mean 0.65) |
| full floor. two enemies. | 27% (mean 2.15) | 27% (mean 2.23) | 25% (mean 2.18) | 35% (mean 2.52) | 32% (mean 2.87) | 30% (mean 2.93) |
| full floor. a few enemies. | 30% (mean 3.55) | 18% (mean 4.67) | 7% (mean 5.35) | 2% (mean 6.23) | 0% (mean 7.02) | 0% (mean 7.57) |
| full floor. a few enemies. | 22% (mean 3.6) | 15% (mean 4.97) | 12% (mean 5.58) | 7% (mean 6.48) | 3% (mean 7.12) | 0% (mean 7.75) |

## E3  Structure: generated vs real windows

```
{
 "real_train_windows": {
  "windows": 229,
  "enemies": 359,
  "floating_enemy_share": 0.192,
  "windows_with_stacked_lips": 0.0,
  "windows_with_orphan_halves": 0.044
 },
 "generated_windows": {
  "windows": 60,
  "enemies": 216,
  "floating_enemy_share": 0.074,
  "windows_with_stacked_lips": 0.067,
  "windows_with_orphan_halves": 0.25
 }
}
```

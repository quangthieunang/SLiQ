# Benchmark results ledger

Every full-length run (5 to 20 tasks) whose logs were kept, plus the 4-task
CUB-200 screening runs. Runs marked **RTX 4090** (commit `5464133`) were done on
one RTX 4090; the others come from the Kaggle T4 sessions.

Values are read from the run files (`metrics_seed*.json`, `train.log`,
`eval_5modes*.json`, `benchmark.txt`, `run_meta.json`); nothing is estimated.
**`N/A`** means the value is not in the files that were kept.

The 3-task QuanTA study and the released-code baseline are in
[EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md). The README holds the short version.

## How to read the tables

| Name | Meaning |
|---|---|
| Baseline-TA | QKD baseline (bottleneck adapter, paper router) + classifier alignment (CA) with `ca_feature_source="trained_adapter"`. **This is the fair baseline**: C3a uses the same CA source. |
| Baseline-legacy | Same baseline with `ca_feature_source="legacy"`. Kept for the record; do not use it to measure the gain of C3a. |
| C3a soft | Stiefel-Taylor adapter, 71-parameter router, inference by soft Lie fusion (`weighted_fusion`). |
| C3a argmax | C3a with `inference_routing="argmax"`. |
| C3a rf-soft | C3a argmax + router frozen while adapters train; soft KD teacher. |
| **C3a rf-hard** | C3a argmax + frozen router + `teacher_routing="argmax"`. **Best C3a variant so far.** |

- **A_B**: top-1 accuracy (%) on all classes after the last task. **Ā**: mean of
  the top-1 curve over tasks. **F**: forgetting (lower is better).
- **Routing**: share of test images whose top routing weight is on the true
  task, after the last task. Chance is 20% for 5 tasks, 10% for 10 and 5% for 20.
- `±` is the sample standard deviation over seeds (`ddof = 1`).
- `oracle` uses the true task identity, so it is an upper bound for routing and
  not a valid CIL result.
- Latency comes from `benchmark.txt`, measured after training with one job on the
  GPU (`argmax_fast_path` on for C3a). ImageNet-R and CIFAR-100 ran with AMP, the
  other datasets in FP32. Compare latency only within one GPU model and one
  precision: T4 and RTX 4090 values must not share a table.
- Our ImageNet-R and ImageNet-A splits are 80/20 random splits (split seed
  1993), so paper numbers on these two datasets are only indicative.

## Summary: fair comparison, seeds 1993/1994/1995

| Benchmark | Method | A_B | Ā | F | `oracle` | Routing |
|---|---|---:|---:|---:|---:|---:|
| CUB-200 B0-Inc20 (10 tasks) | Baseline-TA | 89.16 ± 0.20 | 92.68 ± 0.61 | 4.42 ± 0.23 | 90.38 ± 0.21 | 9.93 ± 1.08 |
|  | C3a rf-hard | 89.38 ± 0.13 | 92.64 ± 0.59 | 4.15 ± 0.37 | 90.89 ± 0.23 | 88.40 ± 0.79 |
|  | QKD paper (reported) | 90.12 | 93.54 | N/A | N/A | N/A |
| ImageNet-R B0-Inc20 (10 tasks) | Baseline-TA | 77.28 ± 0.36 | 82.31 ± 0.22 | 4.85 ± 0.58 | 81.64 ± 0.44 | 10.24 ± 0.75 |
|  | C3a rf-hard | 78.28 ± 0.82 | 83.04 ± 0.73 | 4.16 ± 0.50 | 84.32 ± 0.70 | 77.31 ± 0.65 |
|  | QKD paper (reported) | 77.67 | 81.79 | N/A | N/A | N/A |
| ImageNet-A B0-Inc10 (20 tasks) | Baseline-TA | 56.38 ± 0.62 | 66.08 ± 2.64 | 10.46 ± 0.20 | 58.07 ± 1.01 | 4.44 ± 1.10 |
|  | C3a rf-hard | 58.38 ± 0.73 | 67.66 ± 2.70 | 10.13 ± 0.39 | 61.69 ± 1.49 | 55.20 ± 1.80 |
|  | QKD paper (reported) | 55.56 | 65.77 | N/A | N/A | N/A |
| VTAB B0-Inc10 (5 tasks), RTX 4090 | Baseline-TA | 92.53 ± 0.14 | 95.82 ± 0.33 | 3.86 ± 0.89 | 92.78 ± 0.17 | 20.31 ± 4.39 |
|  | C3a rf-hard | 92.68 ± 0.35 | 95.82 ± 0.46 | 3.70 ± 0.71 | 94.65 ± 0.17 | 87.77 ± 1.10 |
|  | QKD paper (reported) | 92.20 | 95.81 | N/A | N/A | N/A |
| CIFAR-100 B0-Inc10 (10 tasks), RTX 4090 | Baseline-TA | 91.56 ± 0.09 | 94.50 ± 0.09 | 3.36 ± 0.12 | 93.88 ± 0.37 | 9.72 ± 0.27 |
|  | C3a rf-hard | 91.34 ± 0.12 | 94.35 ± 0.10 | 3.34 ± 0.16 | 94.14 ± 0.26 | 89.93 ± 0.34 |
|  | QKD paper (reported) | 90.20 | 94.08 | N/A | N/A | N/A |
| CIFAR-100 B0-Inc5 (20 tasks), RTX 4090 | Baseline-TA | 90.16 ± 0.58 | 93.56 ± 0.24 | 3.83 ± 0.27 | 92.47 ± 0.57 | 5.23 ± 0.31 |
|  | C3a rf-hard | 90.33 ± 0.55 | 93.78 ± 0.29 | 3.70 ± 0.12 | 93.85 ± 0.17 | 88.07 ± 0.92 |

Paired difference, C3a rf-hard − Baseline-TA (same seed, same split):

| Benchmark | ΔA_B s1993 | ΔA_B s1994 | ΔA_B s1995 | ΔA_B mean | p (paired t) | ΔĀ mean | ΔF mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| CUB-200 B0-Inc20 (10 tasks) | +0.28 | +0.13 | +0.25 | +0.22 ± 0.08 | 0.041 | -0.05 ± 0.04 | -0.27 ± 0.17 |
| ImageNet-R B0-Inc20 (10 tasks) | +1.89 | +0.46 | +0.67 | +1.01 ± 0.77 | 0.152 | +0.74 ± 0.79 | -0.69 ± 0.14 |
| ImageNet-A B0-Inc10 (20 tasks) | +1.46 | +2.40 | +2.13 | +2.00 ± 0.48 | 0.019 | +1.59 ± 0.90 | -0.33 ± 0.42 |
| VTAB B0-Inc10 (5 tasks), RTX 4090 | -0.18 | +0.24 | +0.38 | +0.15 ± 0.29 | 0.475 | +0.00 ± 0.19 | -0.16 ± 0.27 |
| CIFAR-100 B0-Inc10 (10 tasks), RTX 4090 | -0.32 | -0.15 | -0.21 | -0.23 ± 0.09 | 0.045 | -0.15 ± 0.03 | -0.02 ± 0.20 |
| CIFAR-100 B0-Inc5 (20 tasks), RTX 4090 | -0.03 | +0.03 | +0.51 | +0.17 ± 0.30 | 0.425 | +0.22 ± 0.20 | -0.13 ± 0.16 |

C3a rf-hard is ahead on ImageNet-A and, less certainly, on ImageNet-R. CUB-200 and
VTAB are within 0.25 points. On CIFAR-100 with 10 tasks it is behind in all three seeds,
by 0.23 on average; with 20 tasks the two methods are level (two of the three seeds are
within 0.03 points).

Cost after the last task on a Kaggle T4 (mean over the three seeds):

| Benchmark | Item | Baseline-TA | C3a rf-hard | Baseline / C3a |
|---|---|---:|---:|---:|
| CUB-200 B0-Inc20 (10 tasks) | Adapter parameters, all tasks | 11,896,320 | 738,240 | 16.11× |
|  | Router parameters | 4,632 | 71 | 65.24× |
|  | Latency, batch 1 (ms/img) | 181.8 | 39.7 | 4.58× |
|  | Latency, batch 32 (ms/batch) | 4,429 | 854 | 5.19× |
|  | Training time, all tasks (h) | 2.90 | 1.77 | 1.63× |
|  | Peak training VRAM (GB) | 3.27 | 3.11 | 1.05× |
| ImageNet-R B0-Inc20 (10 tasks) | Adapter parameters, all tasks | 11,896,320 | 738,240 | 16.11× |
|  | Router parameters | 4,632 | 71 | 65.24× |
|  | Latency, batch 1 (ms/img) | 146.9 | 35.2 | 4.18× |
|  | Latency, batch 32 (ms/batch) | 1,255 | 259 | 4.85× |
|  | Training time, all tasks (h) | 3.65 | 2.56 | 1.43× |
|  | Peak training VRAM (GB) | 1.80 | 1.67 | 1.08× |
| ImageNet-A B0-Inc10 (20 tasks) | Adapter parameters, all tasks | 23,792,640 | 1,476,480 | 16.11× |
|  | Router parameters | 4,632 | 71 | 65.24× |
|  | Latency, batch 1 (ms/img) | 375.3 | 38.3 | 9.80× |
|  | Latency, batch 32 (ms/batch) | 8,846 | 832 | 10.63× |
|  | Training time, all tasks (h) | 5.21 | 1.87 | 2.79× |
|  | Peak training VRAM (GB) | 3.49 | 3.14 | 1.11× |

Training time is the sum of `Total Training Time` over tasks in `train.log`. It
leaves out evaluation, and most sessions ran two jobs on one machine, so treat it
as approximate.

Cost after the last task on one RTX 4090. Cells give Baseline-TA / C3a rf-hard, with
the ratio in brackets:

| Benchmark | Tasks | Precision | Seeds | Adapter parameters, all tasks | Latency, batch 1 (ms/img) | Latency, batch 32 (ms/batch) | C3a, fast path off: batch 1 / batch 32 | Peak training VRAM (GB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| VTAB B0-Inc10 | 5 | FP32 | 3 | 1,521,600 / 369,120 (4.12×) | 18.0 / 8.3 (2.17×) | 240.5 / 82.6 (2.91×) | 21.6 / 127.6 | 1.71 / 1.76 |
| CUB-200 B40-Inc40 | 5 | FP32 | 1 | 5,948,160 / 369,120 (16.11×) | 18.1 / 8.3 (2.17×) | 243.1 / 82.5 (2.95×) | 21.6 / 127.7 | 3.14 / 3.08 |
| CUB-200 B0-Inc20 | 10 | FP32 | 1 | 11,896,320 / 738,240 (16.11×) | 32.0 / 8.3 (3.85×) | 445.3 / 82.4 (5.40×) | 21.6 / 127.5 | 3.25 / 3.10 |
| CIFAR-100 B50-Inc10 | 6 | AMP | 1 | 7,137,792 / 442,944 (16.11×) | 23.4 / 9.7 (2.42×) | 108.2 / 35.3 (3.07×) | 23.7 / 78.9 | 4.18 / 3.96 |
| CIFAR-100 B0-Inc10 | 10 | AMP | 3 | 11,896,320 / 738,240 (16.11×) | 36.3 / 9.7 (3.75×) | 169.4 / 35.3 (4.80×) | 23.7 / 78.7 | 4.31 / 3.97 |
| CIFAR-100 B0-Inc5 | 20 | AMP | 3 | 23,792,640 / 1,476,480 (16.11×) | 66.3 / 9.7 (6.84×) | 323.2 / 35.4 (9.12×) | 24.2 / 78.9 | 4.62 / 4.00 |

- C3a rf-hard takes the same time with 5, 6, 10 or 20 tasks at a given precision; the
  baseline slows down with every task.
- This needs the fast path. Without it, C3a rf-hard is slower than Baseline-TA at
  batch 1 with 5 tasks (21.6 against 18.0 ms/img).
- On VTAB the baseline adapter is smaller (`ffn_num` 16 instead of 64), so the
  adapter saving there is 4.12×, not 16.11×.
- On ImageNet-A (20 tasks, FP32) only C3a rf-hard has been timed on the RTX 4090: 8.5 ms/img
  and 82.8 ms/batch. Its baseline has been timed on the T4 only.

## Per-run results

### CUB-200 B0-Inc20 (10 tasks), FP32

Accuracy, and the 5 inference modes on the final checkpoint:

| Method | Seed | Commit | A_B | Ā | F | `as_trained` | `argmax` | `uniform` | `oracle` | `backbone_only` | Routing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | `f57efe3` | 89.07 | 92.95 | 4.29 | 89.07 | 88.87 | 89.07 | 90.27 | 87.94 | 9.25 |
| Baseline-TA | 1994 | `f57efe3` | 89.39 | 93.11 | 4.69 | 89.39 | 89.35 | 89.39 | 90.63 | 88.32 | 11.18 |
| Baseline-TA | 1995 | `f57efe3` | 89.01 | 91.99 | 4.29 | 89.01 | 88.97 | 89.02 | 90.25 | 87.68 | 9.37 |
| C3a rf-hard | 1993 | `f57efe3` | 89.35 | 92.94 | 3.83 | 89.35 | 89.35 | 87.68 | 90.63 | 87.19 | 87.61 |
| C3a rf-hard | 1994 | `f57efe3` | 89.52 | 93.01 | 4.55 | 89.52 | 89.52 | 87.47 | 91.01 | 87.11 | 88.40 |
| C3a rf-hard | 1995 | `f57efe3` | 89.26 | 91.96 | 4.07 | 89.26 | 89.26 | 87.54 | 91.04 | 86.97 | 89.18 |
| Baseline-legacy | 1993 | N/A | 89.18 | 92.91 | 3.57 | N/A | N/A | N/A | N/A | N/A | 10.70 |
| C3a soft | 1993 | N/A | 89.01 | 92.90 | 4.28 | N/A | N/A | N/A | N/A | N/A | 88.68 |
| C3a argmax | 1993 | `034ef65` | 89.35 | 93.06 | 4.29 | 89.35 | 89.35 | 88.16 | 90.46 | 87.66 | 88.68 |
| C3a argmax | 1994 | `034ef65` | 89.45 | 92.97 | 4.53 | 89.45 | 89.45 | 88.04 | 90.87 | 87.75 | 88.02 |
| C3a argmax | 1995 | `034ef65` | 89.25 | 91.84 | 3.90 | 89.25 | 89.25 | 87.49 | 91.22 | 86.95 | 88.54 |

Speed and memory:

| Method | Seed | ms/img (b=1) | ms/batch (b=32) | Training (h) | Peak training VRAM (GB) |
|---|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | 183.02 | 4419.0 | 2.86 | 3.27 |
| Baseline-TA | 1994 | 180.54 | 4431.9 | 2.86 | 3.27 |
| Baseline-TA | 1995 | 181.94 | 4437.4 | 2.97 | 3.27 |
| C3a rf-hard | 1993 | 37.87 | 804.2 | 1.83 | 3.11 |
| C3a rf-hard | 1994 | 40.54 | 879.1 | 1.90 | 3.11 |
| C3a rf-hard | 1995 | 40.62 | 878.4 | 1.58 | 3.11 |
| Baseline-legacy | 1993 | N/A | N/A | 2.94 | 3.66 |
| C3a soft | 1993 | N/A | N/A | 1.79 | 3.86 |
| C3a argmax | 1993 | 40.45 | 970.2 | 2.08 | 3.12 |
| C3a argmax | 1994 | 40.59 | 977.1 | 2.03 | 3.12 |
| C3a argmax | 1995 | 39.96 | 986.7 | 2.07 | 3.12 |

Top-1 accuracy after each task:

| Method | Seed | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | 96.96 | 97.12 | 95.31 | 94.30 | 93.38 | 92.24 | 90.90 | 90.34 | 89.93 | 89.07 |
| Baseline-TA | 1994 | 98.13 | 97.89 | 95.95 | 93.69 | 93.01 | 92.66 | 91.02 | 89.59 | 89.76 | 89.39 |
| Baseline-TA | 1995 | 97.75 | 95.57 | 93.87 | 93.24 | 92.05 | 90.28 | 90.11 | 89.09 | 88.91 | 89.01 |
| C3a rf-hard | 1993 | 96.80 | 97.12 | 95.49 | 94.35 | 93.28 | 91.95 | 90.73 | 90.23 | 90.08 | 89.35 |
| C3a rf-hard | 1994 | 97.96 | 98.22 | 95.55 | 93.44 | 92.60 | 92.35 | 90.85 | 89.74 | 89.91 | 89.52 |
| C3a rf-hard | 1995 | 97.06 | 95.57 | 93.42 | 93.42 | 92.16 | 90.33 | 90.38 | 89.15 | 88.85 | 89.26 |
| Baseline-legacy | 1993 | 96.96 | 96.95 | 95.43 | 94.26 | 93.24 | 92.06 | 90.90 | 90.34 | 89.79 | 89.18 |
| C3a soft | 1993 | 96.80 | 97.12 | 95.61 | 94.39 | 93.07 | 92.01 | 90.75 | 90.21 | 89.98 | 89.01 |
| C3a argmax | 1993 | 96.80 | 97.03 | 95.72 | 94.70 | 93.41 | 92.06 | 90.93 | 90.42 | 90.17 | 89.35 |
| C3a argmax | 1994 | 97.96 | 98.22 | 95.66 | 93.57 | 92.57 | 92.38 | 90.97 | 89.37 | 89.55 | 89.45 |
| C3a argmax | 1995 | 97.06 | 95.40 | 93.08 | 92.73 | 91.95 | 90.36 | 90.18 | 89.33 | 89.02 | 89.25 |

### ImageNet-R B0-Inc20 (10 tasks), AMP

Accuracy, and the 5 inference modes on the final checkpoint:

| Method | Seed | Commit | A_B | Ā | F | `as_trained` | `argmax` | `uniform` | `oracle` | `backbone_only` | Routing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | `9d21778` | 77.29 | 82.20 | 4.22 | 77.29 | 77.13 | 77.31 | 81.69 | 64.89 | 9.50 |
| Baseline-TA | 1994 | `9d21778` | 77.63 | 82.56 | 4.98 | 77.63 | 77.11 | 77.66 | 82.06 | 65.26 | 11.00 |
| Baseline-TA | 1995 | `9d21778` | 76.91 | 82.16 | 5.34 | 76.91 | 76.76 | 76.91 | 81.18 | 65.24 | 10.22 |
| C3a rf-hard | 1993 | `d6d176b` | 79.18 | 83.85 | 3.58 | 79.18 | 79.18 | 72.27 | 84.71 | 62.84 | 78.06 |
| C3a rf-hard | 1994 | `d6d176b` | 78.09 | 82.85 | 4.40 | 78.09 | 78.09 | 70.29 | 84.74 | 63.54 | 76.84 |
| C3a rf-hard | 1995 | `d6d176b` | 77.58 | 82.43 | 4.49 | 77.58 | 77.58 | 69.12 | 83.51 | 64.00 | 77.04 |
| Baseline-legacy | 1993 | `08092c1` | 75.94 | 81.02 | 4.86 | 75.94 | 75.81 | 75.91 | 76.83 | 68.64 | 11.09 |
| Baseline-legacy | 1994 | `08092c1` | 76.01 | 81.03 | 5.80 | 76.01 | 75.89 | 75.96 | 76.93 | 68.46 | 9.55 |
| Baseline-legacy | 1995 | `08092c1` | 75.78 | 80.59 | 5.62 | 75.78 | 75.64 | 75.76 | 76.74 | 68.54 | 10.87 |
| C3a soft | 1993 | N/A | 76.63 | 81.62 | 5.30 | 76.63 | 78.46 | 72.51 | 84.91 | 63.22 | 76.21 |
| C3a argmax | 1993 | `08092c1` | 78.49 | 83.63 | 4.60 | 78.49 | 78.49 | 72.51 | 84.91 | 63.22 | 76.21 |
| C3a argmax | 1994 | `08092c1` | 77.11 | 82.25 | 5.30 | 77.11 | 77.11 | 69.51 | 84.49 | 63.50 | 64.44 |
| C3a argmax | 1995 | `08092c1` | 77.58 | 82.15 | 4.18 | 77.58 | 77.58 | 72.56 | 83.79 | 63.89 | 76.69 |
| C3a rf-soft | 1993 | `f4cdace` | 77.26 | 82.80 | 4.19 | 77.26 | 77.26 | 67.62 | 83.43 | 60.35 | 78.13 |
| C3a rf-soft | 1994 | `f4cdace` | 76.34 | 81.63 | 5.02 | 76.34 | 76.34 | 65.54 | 82.94 | 60.12 | 76.78 |

Speed and memory:

| Method | Seed | ms/img (b=1) | ms/batch (b=32) | Training (h) | Peak training VRAM (GB) |
|---|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | 145.88 | 1184.8 | 3.42 | 1.80 |
| Baseline-TA | 1994 | 146.07 | 1185.3 | 3.72 | 1.80 |
| Baseline-TA | 1995 | 148.75 | 1396.1 | 3.82 | 1.80 |
| C3a rf-hard | 1993 | 35.68 | 243.4 | 2.47 | 1.67 |
| C3a rf-hard | 1994 | 34.88 | 274.1 | 2.49 | 1.67 |
| C3a rf-hard | 1995 | 34.92 | 258.5 | 2.71 | 1.67 |
| Baseline-legacy | 1993 | 150.94 | 1330.0 | 3.71 | 1.80 |
| Baseline-legacy | 1994 | 147.68 | 1262.2 | 3.74 | 1.80 |
| Baseline-legacy | 1995 | 149.45 | 1330.2 | 3.57 | 1.80 |
| C3a soft | 1993 | N/A | N/A | 2.99 | 2.41 |
| C3a argmax | 1993 | 36.60 | 246.5 | 2.74 | 1.67 |
| C3a argmax | 1994 | 35.26 | 253.3 | 2.78 | 1.67 |
| C3a argmax | 1995 | 34.15 | 261.9 | 2.80 | 1.67 |
| C3a rf-soft | 1993 | 35.39 | 250.7 | 2.73 | 1.67 |
| C3a rf-soft | 1994 | 35.82 | 261.5 | 2.64 | 1.67 |

Top-1 accuracy after each task:

| Method | Seed | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | 91.55 | 87.20 | 84.85 | 82.73 | 80.92 | 80.27 | 80.04 | 79.05 | 78.14 | 77.29 |
| Baseline-TA | 1994 | 92.17 | 86.94 | 84.95 | 83.81 | 82.75 | 80.27 | 79.77 | 79.11 | 78.22 | 77.63 |
| Baseline-TA | 1995 | 91.11 | 87.60 | 85.35 | 82.45 | 82.22 | 81.31 | 79.09 | 78.95 | 76.58 | 76.91 |
| C3a rf-hard | 1993 | 92.84 | 88.77 | 86.56 | 85.01 | 82.99 | 81.54 | 81.41 | 80.47 | 79.72 | 79.18 |
| C3a rf-hard | 1994 | 91.01 | 87.40 | 85.68 | 83.65 | 83.29 | 80.80 | 80.28 | 79.65 | 78.65 | 78.09 |
| C3a rf-hard | 1995 | 91.11 | 87.67 | 84.94 | 83.14 | 81.89 | 81.36 | 79.78 | 79.24 | 77.63 | 77.58 |
| Baseline-legacy | 1993 | 91.55 | 86.75 | 83.24 | 81.33 | 79.89 | 78.92 | 78.46 | 77.74 | 76.33 | 75.94 |
| Baseline-legacy | 1994 | 92.17 | 85.63 | 83.80 | 81.02 | 81.19 | 78.47 | 78.39 | 77.48 | 76.09 | 76.01 |
| Baseline-legacy | 1995 | 91.11 | 85.62 | 83.21 | 80.67 | 79.78 | 79.67 | 77.66 | 77.03 | 75.36 | 75.78 |
| C3a soft | 1993 | 92.84 | 87.28 | 84.59 | 82.41 | 81.31 | 80.22 | 77.92 | 75.01 | 78.04 | 76.63 |
| C3a argmax | 1993 | 92.84 | 88.32 | 86.61 | 84.65 | 82.63 | 81.68 | 81.17 | 80.24 | 79.70 | 78.49 |
| C3a argmax | 1994 | 91.01 | 87.48 | 85.37 | 83.02 | 82.68 | 79.99 | 79.70 | 78.44 | 77.67 | 77.11 |
| C3a argmax | 1995 | 91.11 | 86.99 | 85.25 | 82.61 | 81.56 | 81.17 | 79.28 | 78.80 | 77.16 | 77.58 |
| C3a rf-soft | 1993 | 92.84 | 88.32 | 86.09 | 84.17 | 81.54 | 80.14 | 80.00 | 79.03 | 78.61 | 77.26 |
| C3a rf-soft | 1994 | 91.01 | 87.48 | 85.26 | 83.31 | 81.63 | 78.86 | 78.17 | 77.48 | 76.72 | 76.34 |

### ImageNet-A B0-Inc10 (20 tasks), FP32

Accuracy, and the 5 inference modes on the final checkpoint:

| Method | Seed | Commit | A_B | Ā | F | `as_trained` | `argmax` | `uniform` | `oracle` | `backbone_only` | Routing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | `53277ae` | 56.67 | 67.88 | 10.70 | 56.67 | 56.20 | 56.67 | 58.20 | 52.87 | 4.13 |
| Baseline-TA | 1994 | `53277ae` | 56.80 | 67.30 | 10.33 | 56.80 | 56.93 | 56.80 | 59.00 | 53.33 | 5.67 |
| Baseline-TA | 1995 | `53277ae` | 55.67 | 63.04 | 10.36 | 55.67 | 55.47 | 55.67 | 57.00 | 54.20 | 3.53 |
| C3a rf-hard | 1993 | `53277ae` | 58.13 | 68.57 | 10.19 | 58.13 | 58.13 | 54.40 | 60.67 | 52.40 | 55.20 |
| C3a rf-hard | 1994 | `53277ae` | 59.20 | 69.79 | 10.49 | 59.20 | 59.20 | 56.40 | 63.40 | 53.27 | 57.00 |
| C3a rf-hard | 1995 | `53277ae` | 57.80 | 64.63 | 9.72 | 57.80 | 57.80 | 55.53 | 61.00 | 53.40 | 53.40 |
| Baseline-legacy | 1993 | `034ef65` | 55.80 | 67.25 | 10.51 | 55.80 | 56.27 | 55.80 | 55.93 | 54.73 | 4.20 |
| C3a argmax | 1993 | `034ef65` | 57.73 | 68.45 | 10.95 | 57.73 | 57.73 | 53.93 | 60.13 | 51.87 | 54.87 |

Speed and memory:

| Method | Seed | ms/img (b=1) | ms/batch (b=32) | Training (h) | Peak training VRAM (GB) |
|---|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | 373.84 | 8749.0 | 4.97 | 3.49 |
| Baseline-TA | 1994 | 374.80 | 8891.2 | 5.34 | 3.49 |
| Baseline-TA | 1995 | 377.14 | 8897.1 | 5.34 | 3.49 |
| C3a rf-hard | 1993 | 37.67 | 843.3 | 1.95 | 3.14 |
| C3a rf-hard | 1994 | 38.83 | 828.0 | 1.88 | 3.14 |
| C3a rf-hard | 1995 | 38.40 | 824.6 | 1.77 | 3.14 |
| Baseline-legacy | 1993 | 386.02 | 9051.9 | 5.41 | 3.49 |
| C3a argmax | 1993 | 39.18 | 887.4 | 1.89 | 3.14 |

Top-1 accuracy after each task:

| Method | Seed | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | 88.31 | 86.59 | 79.34 | 77.17 | 75.23 | 74.70 | 70.68 | 67.39 | 66.36 | 65.06 |
| Baseline-TA | 1994 | 90.00 | 84.17 | 82.07 | 77.86 | 73.50 | 72.73 | 67.64 | 67.50 | 65.84 | 64.92 |
| Baseline-TA | 1995 | 78.43 | 80.38 | 71.78 | 66.56 | 65.75 | 63.95 | 66.80 | 63.15 | 61.24 | 61.79 |
| C3a rf-hard | 1993 | 90.91 | 81.56 | 77.49 | 76.36 | 75.69 | 74.09 | 71.66 | 69.68 | 68.44 | 66.39 |
| C3a rf-hard | 1994 | 91.11 | 85.61 | 82.61 | 80.07 | 76.64 | 75.91 | 72.90 | 70.67 | 69.10 | 68.82 |
| C3a rf-hard | 1995 | 74.51 | 80.38 | 74.69 | 71.10 | 69.50 | 67.57 | 68.16 | 64.36 | 63.26 | 63.21 |
| Baseline-legacy | 1993 | 88.31 | 85.47 | 78.97 | 76.36 | 73.39 | 72.67 | 70.02 | 67.53 | 65.97 | 65.54 |
| C3a argmax | 1993 | 90.91 | 82.12 | 78.23 | 76.09 | 73.85 | 73.68 | 71.00 | 68.68 | 68.31 | 66.27 |

| Method | Seed | T10 | T11 | T12 | T13 | T14 | T15 | T16 | T17 | T18 | T19 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | 64.61 | 64.45 | 62.51 | 62.02 | 61.24 | 60.70 | 59.10 | 57.94 | 57.56 | 56.67 |
| Baseline-TA | 1994 | 63.20 | 61.93 | 61.11 | 61.14 | 59.46 | 60.63 | 60.33 | 58.13 | 57.14 | 56.80 |
| Baseline-TA | 1995 | 60.90 | 60.53 | 59.78 | 58.83 | 57.93 | 57.86 | 56.95 | 56.26 | 56.25 | 55.67 |
| C3a rf-hard | 1993 | 66.63 | 65.80 | 63.79 | 62.20 | 62.43 | 61.43 | 60.47 | 59.40 | 58.83 | 58.13 |
| C3a rf-hard | 1994 | 65.55 | 64.33 | 63.09 | 63.31 | 62.59 | 63.04 | 61.08 | 60.72 | 59.36 | 59.20 |
| C3a rf-hard | 1995 | 62.53 | 63.32 | 60.58 | 60.59 | 59.26 | 58.69 | 58.21 | 57.32 | 57.53 | 57.80 |
| Baseline-legacy | 1993 | 64.27 | 63.41 | 61.53 | 61.02 | 60.31 | 60.13 | 59.18 | 57.65 | 57.49 | 55.80 |
| C3a argmax | 1993 | 65.28 | 65.28 | 64.57 | 62.93 | 62.68 | 62.00 | 60.62 | 59.77 | 58.90 | 57.73 |

Notes on these runs:

- Three seed-1993 runs do not record a commit: `Baseline-legacy` and `C3a soft` on
  CUB-200 (the README attributes them to `4c57270`), and `C3a soft` on ImageNet-R.
- No evaluation or benchmark files were kept for the two CUB-200 runs above.
- `C3a rf-soft` was run on seeds 1993 and 1994 only.

## Runs on one RTX 4090 (commit `5464133`)

63 runs, 28-30 December 2026, torch 2.16.0+cu132, `--save-ca-stats none`. CUB-200, VTAB
and ImageNet-A ran in FP32, ImageNet-R and CIFAR-100 with AMP, unless a table says
otherwise. The `p2_*` configs and the ImageNet-A `ablation_rf_hard_router_proto_cosine` are
not in that commit: `scripts/make_p2_configs.py` makes each one from a committed config by
changing only the listed setting. Latency was measured one run at a
time while no other program used the GPU. Training times are not listed, because two runs
and at times another program shared the GPU.

Main results:

- **Router:** over three seeds, the parameter-free `proto_cosine` router matches the
  71-parameter quantum router on ImageNet-R (+0.02 ± 0.02) and shows no clear difference on
  ImageNet-A (-0.27 ± 0.59). A 70-parameter MLP, tested on ImageNet-R only, also matches it.
  These runs do not support a claim that the quantum circuit improves accuracy.
- **20 tasks on CIFAR-100:** C3a rf-hard and Baseline-TA are level in accuracy
  (+0.17 ± 0.30), and C3a rf-hard is 6.8× faster at batch 1 and 9.1× faster at batch 32.
- **2-bit QAT** keeps the accuracy (89.35 against 89.25 on CUB-200, one seed) with 13.6× less
  adapter storage than C3a rf-hard in FP32, and 220× less than Baseline-TA.
- **CA is essential**, and more so for C3a rf-hard: without it, A_B on CUB-200 falls to
  35.86, against 58.42 for the baseline (one seed).
- **Hard routing at inference** is better than soft fusion of the same checkpoint: by 1.40
  to 1.98 points on ImageNet-R and 0.38 on CUB-200.

Tables with seed 1993 only cannot settle small differences. The same config and seed
moved by up to 0.19 points on CUB-200, 0.50 on ImageNet-R and 0.60 on ImageNet-A between
the T4 and the RTX 4090 (next table).

### Controls: same config and seed on both GPUs

| Dataset | Method | Seed | A_B, 4090 | A_B, T4 | ΔA_B | Ā, 4090 | Ā, T4 | ΔĀ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CUB-200 | Baseline-TA | 1993 | 89.13 | 89.07 | +0.06 | 92.95 | 92.95 | +0.00 |
| CUB-200 | C3a argmax | 1993 | 89.16 | 89.35 | -0.19 | 92.84 | 93.06 | -0.22 |
| CUB-200 | C3a rf-hard | 1993 | 89.25 | 89.35 | -0.10 | 92.87 | 92.94 | -0.07 |
| ImageNet-R | C3a argmax | 1993 | 78.81 | 78.49 | +0.32 | 83.41 | 83.63 | -0.22 |
| ImageNet-R | C3a rf-hard | 1993 | 78.68 | 79.18 | -0.50 | 83.48 | 83.85 | -0.37 |
| ImageNet-R | C3a rf-hard | 1994 | 78.49 | 78.09 | +0.40 | 83.34 | 82.85 | +0.49 |
| ImageNet-R | C3a rf-hard | 1995 | 77.74 | 77.58 | +0.16 | 82.71 | 82.43 | +0.28 |
| ImageNet-A | C3a rf-hard | 1993 | 58.73 | 58.13 | +0.60 | 68.80 | 68.57 | +0.23 |
| ImageNet-A | C3a rf-hard | 1994 | 59.40 | 59.20 | +0.20 | 69.63 | 69.79 | -0.16 |
| ImageNet-A | C3a rf-hard | 1995 | 57.87 | 57.80 | +0.07 | 64.60 | 64.63 | -0.03 |

The mean ΔA_B is +0.10, so the two machines agree on average. C3a rf-hard gives
78.30 ± 0.50 here and 78.28 ± 0.82 on the T4 for ImageNet-R, and 58.67 ± 0.77 against
58.38 ± 0.73 for ImageNet-A. The ablations below are compared with the RTX 4090 runs.

### VTAB B0-Inc10 (5 tasks), FP32

Accuracy, and the 5 inference modes on the final checkpoint:

| Method | Seed | Commit | A_B | Ā | F | `as_trained` | `argmax` | `uniform` | `oracle` | `backbone_only` | Routing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | `5464133` | 92.46 | 96.09 | 3.99 | 92.46 | 92.38 | 92.46 | 92.59 | 92.24 | 24.30 |
| Baseline-TA | 1994 | `5464133` | 92.69 | 95.46 | 4.68 | 92.69 | 92.75 | 92.69 | 92.90 | 92.73 | 21.01 |
| Baseline-TA | 1995 | `5464133` | 92.45 | 95.93 | 2.91 | 92.45 | 92.38 | 92.45 | 92.85 | 92.08 | 15.61 |
| C3a rf-hard | 1993 | `5464133` | 92.28 | 96.04 | 3.59 | 92.28 | 92.28 | 91.77 | 94.45 | 91.83 | 86.69 |
| C3a rf-hard | 1994 | `5464133` | 92.93 | 95.29 | 4.46 | 92.93 | 92.93 | 91.90 | 94.76 | 91.46 | 87.74 |
| C3a rf-hard | 1995 | `5464133` | 92.83 | 96.13 | 3.04 | 92.83 | 92.83 | 91.40 | 94.73 | 91.08 | 88.89 |

Speed and memory:

| Method | Seed | ms/img (b=1) | ms/batch (b=32) | Peak training VRAM (GB) |
|---|---:|---:|---:|---:|
| Baseline-TA | 1993 | 18.14 | 240.3 | 1.71 |
| Baseline-TA | 1994 | 18.11 | 239.4 | 1.71 |
| Baseline-TA | 1995 | 17.87 | 241.8 | 1.71 |
| C3a rf-hard | 1993 | 8.30 | 82.5 | 1.76 |
| C3a rf-hard | 1994 | 8.35 | 82.7 | 1.76 |
| C3a rf-hard | 1995 | 8.32 | 82.7 | 1.76 |

Top-1 accuracy after each task:

| Method | Seed | T0 | T1 | T2 | T3 | T4 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | 99.39 | 98.63 | 95.45 | 94.52 | 92.46 |
| Baseline-TA | 1994 | 98.57 | 95.54 | 95.90 | 94.59 | 92.69 |
| Baseline-TA | 1995 | 97.14 | 98.33 | 96.82 | 94.89 | 92.45 |
| C3a rf-hard | 1993 | 98.55 | 98.70 | 95.92 | 94.73 | 92.28 |
| C3a rf-hard | 1994 | 98.57 | 94.61 | 95.80 | 94.54 | 92.93 |
| C3a rf-hard | 1995 | 97.27 | 98.40 | 96.91 | 95.26 | 92.83 |

### CIFAR-100 B0-Inc10 (10 tasks), AMP

Accuracy, and the 5 inference modes on the final checkpoint:

| Method | Seed | Commit | A_B | Ā | F | `as_trained` | `argmax` | `uniform` | `oracle` | `backbone_only` | Routing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | `5464133` | 91.61 | 94.57 | 3.24 | 91.61 | 91.32 | 91.61 | 94.00 | 83.07 | 10.00 |
| Baseline-TA | 1994 | `5464133` | 91.62 | 94.53 | 3.48 | 91.62 | 91.43 | 91.63 | 94.18 | 82.72 | 9.46 |
| Baseline-TA | 1995 | `5464133` | 91.46 | 94.40 | 3.37 | 91.46 | 91.30 | 91.45 | 93.47 | 82.53 | 9.71 |
| C3a rf-hard | 1993 | `5464133` | 91.29 | 94.45 | 3.26 | 91.29 | 91.29 | 89.59 | 94.29 | 81.76 | 89.54 |
| C3a rf-hard | 1994 | `5464133` | 91.47 | 94.36 | 3.24 | 91.47 | 91.47 | 88.53 | 94.29 | 81.42 | 90.18 |
| C3a rf-hard | 1995 | `5464133` | 91.25 | 94.25 | 3.52 | 91.25 | 91.25 | 88.71 | 93.84 | 82.08 | 90.06 |

Speed and memory:

| Method | Seed | ms/img (b=1) | ms/batch (b=32) | Peak training VRAM (GB) |
|---|---:|---:|---:|---:|
| Baseline-TA | 1993 | 35.98 | 169.5 | 4.31 |
| Baseline-TA | 1994 | 37.29 | 169.3 | 4.31 |
| Baseline-TA | 1995 | 35.66 | 169.4 | 4.31 |
| C3a rf-hard | 1993 | 9.78 | 35.3 | 3.97 |
| C3a rf-hard | 1994 | 9.48 | 35.3 | 3.97 |
| C3a rf-hard | 1995 | 9.80 | 35.2 | 3.97 |

Top-1 accuracy after each task:

| Method | Seed | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | 98.80 | 97.45 | 96.70 | 95.60 | 94.36 | 93.82 | 93.61 | 92.10 | 91.62 | 91.61 |
| Baseline-TA | 1994 | 97.40 | 97.25 | 96.57 | 95.52 | 94.92 | 94.48 | 93.33 | 92.52 | 91.71 | 91.62 |
| Baseline-TA | 1995 | 98.80 | 97.10 | 95.43 | 94.78 | 94.10 | 93.82 | 93.36 | 92.99 | 92.12 | 91.46 |
| C3a rf-hard | 1993 | 98.80 | 97.50 | 96.87 | 95.68 | 94.06 | 93.27 | 93.34 | 91.98 | 91.69 | 91.29 |
| C3a rf-hard | 1994 | 97.20 | 97.35 | 96.50 | 95.18 | 94.50 | 94.18 | 93.23 | 92.35 | 91.60 | 91.47 |
| C3a rf-hard | 1995 | 99.00 | 97.00 | 95.87 | 94.62 | 93.90 | 93.35 | 93.09 | 92.49 | 91.89 | 91.25 |

### CIFAR-100 B0-Inc5 (20 tasks), AMP

Accuracy, and the 5 inference modes on the final checkpoint:

| Method | Seed | Commit | A_B | Ā | F | `as_trained` | `argmax` | `uniform` | `oracle` | `backbone_only` | Routing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | `5464133` | 89.79 | 93.50 | 3.75 | 89.79 | 89.59 | 89.80 | 92.14 | 84.67 | 4.97 |
| Baseline-TA | 1994 | `5464133` | 90.83 | 93.82 | 3.61 | 90.83 | 90.49 | 90.84 | 93.13 | 83.58 | 5.57 |
| Baseline-TA | 1995 | `5464133` | 89.87 | 93.35 | 4.14 | 89.87 | 89.93 | 89.88 | 92.15 | 84.27 | 5.15 |
| C3a rf-hard | 1993 | `5464133` | 89.76 | 93.50 | 3.68 | 89.76 | 89.76 | 87.72 | 93.69 | 83.45 | 87.12 |
| C3a rf-hard | 1994 | `5464133` | 90.86 | 94.09 | 3.59 | 90.86 | 90.86 | 88.68 | 94.03 | 82.59 | 88.95 |
| C3a rf-hard | 1995 | `5464133` | 90.38 | 93.75 | 3.82 | 90.38 | 90.38 | 88.40 | 93.83 | 82.18 | 88.13 |

Speed and memory:

| Method | Seed | ms/img (b=1) | ms/batch (b=32) | Peak training VRAM (GB) |
|---|---:|---:|---:|---:|
| Baseline-TA | 1993 | 66.17 | 323.2 | 4.62 |
| Baseline-TA | 1994 | 66.81 | 323.2 | 4.62 |
| Baseline-TA | 1995 | 66.05 | 323.2 | 4.62 |
| C3a rf-hard | 1993 | 9.53 | 35.4 | 4.00 |
| C3a rf-hard | 1994 | 9.62 | 35.4 | 4.00 |
| C3a rf-hard | 1995 | 9.96 | 35.5 | 4.00 |

Top-1 accuracy after each task:

| Method | Seed | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | 99.60 | 97.90 | 97.40 | 96.00 | 96.20 | 95.60 | 94.69 | 94.35 | 93.56 | 93.20 |
| Baseline-TA | 1994 | 95.80 | 96.50 | 96.53 | 96.40 | 96.32 | 96.13 | 95.43 | 94.80 | 94.87 | 94.08 |
| Baseline-TA | 1995 | 99.40 | 98.10 | 96.73 | 96.05 | 95.32 | 94.47 | 93.89 | 93.92 | 93.20 | 92.84 |
| C3a rf-hard | 1993 | 99.80 | 98.10 | 98.13 | 96.50 | 96.44 | 95.60 | 94.49 | 94.22 | 93.47 | 93.12 |
| C3a rf-hard | 1994 | 96.20 | 97.00 | 97.40 | 96.75 | 96.76 | 96.57 | 95.94 | 94.92 | 94.93 | 94.14 |
| C3a rf-hard | 1995 | 99.40 | 98.40 | 96.80 | 96.40 | 95.68 | 94.73 | 94.23 | 94.15 | 93.84 | 93.60 |

| Method | Seed | T10 | T11 | T12 | T13 | T14 | T15 | T16 | T17 | T18 | T19 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | 1993 | 92.36 | 92.28 | 92.06 | 92.13 | 91.60 | 90.70 | 90.40 | 90.14 | 90.07 | 89.79 |
| Baseline-TA | 1994 | 93.38 | 93.37 | 93.26 | 92.57 | 92.04 | 91.79 | 90.87 | 90.80 | 90.72 | 90.83 |
| Baseline-TA | 1995 | 92.29 | 92.25 | 92.48 | 91.86 | 91.53 | 91.28 | 91.06 | 90.62 | 89.78 | 89.87 |
| C3a rf-hard | 1993 | 92.35 | 92.32 | 91.97 | 92.00 | 91.23 | 90.30 | 90.29 | 89.92 | 89.99 | 89.76 |
| C3a rf-hard | 1994 | 93.78 | 93.62 | 93.31 | 92.69 | 92.07 | 91.82 | 91.19 | 90.97 | 90.78 | 90.86 |
| C3a rf-hard | 1995 | 93.05 | 92.72 | 93.12 | 92.30 | 91.84 | 91.74 | 91.33 | 91.01 | 90.27 | 90.38 |

### Router comparison on ImageNet-R, three seeds

| Router | Parameters | A_B s1993 | A_B s1994 | A_B s1995 | A_B mean | Paired ΔA_B | Routing | ms/img (b=1) | ms/batch (b=32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Quantum (C3a rf-hard) | 71 | 78.68 | 78.49 | 77.74 | 78.30 ± 0.50 | reference | 77.27 ± 0.79 | 9.91 | 35.3 |
| `mlp` | 70 | 78.78 | 78.61 | 77.83 | 78.41 ± 0.51 | +0.10 ± 0.02 | 77.62 ± 0.59 | 8.13 | 33.6 |
| `proto_cosine` | 0 | 78.71 | 78.49 | 77.78 | 78.33 ± 0.49 | +0.02 ± 0.02 | 77.55 ± 0.56 | 8.11 | 33.4 |

- The MLP is ahead in every seed (paired t, p = 0.007), but 0.10 points is about 6 of
  the 5,998 test images.
- The quantum router adds about 1.8 ms per image at batch 1.

### Router comparison on ImageNet-A, three seeds

| Router | Parameters | A_B s1993 | A_B s1994 | A_B s1995 | A_B mean | Paired ΔA_B | Routing | ms/img (b=1) | ms/batch (b=32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Quantum (C3a rf-hard) | 71 | 58.73 | 59.40 | 57.87 | 58.67 ± 0.77 | reference | 54.87 ± 1.17 | 8.45 | 82.8 |
| `proto_cosine` | 0 | 57.80 | 59.33 | 58.07 | 58.40 ± 0.82 | -0.27 ± 0.59 | 54.58 ± 1.63 | 6.54 | 81.3 |

- The difference is not significant (paired t, p = 0.52). It comes from seed 1993, where
  `proto_cosine` loses 0.93 points, or 14 of the 1,500 test images; seed 1995 goes the other
  way by 0.20. Three seeds on such a small test set cannot rule out a small gap.
- The quantum router adds about 1.9 ms per image at batch 1.

### Ablations, seed 1993

ImageNet-R B0-Inc20 (10 tasks), AMP:

| Run | What changes | Reference | Router parameters | A_B | ΔA_B | Ā | ΔĀ | F | `oracle` | Routing |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ablation_rf_hard_no_qr` | no QR re-orthonormalisation | C3a rf-hard | 71 | 78.83 | +0.15 | 83.60 | +0.13 | 3.82 | 84.46 | 77.91 |
| `ablation_c3a_no_detach` | `lie_detach_alpha` off | C3a argmax | 71 | 75.98 | -2.83 | 81.72 | -1.69 | 4.58 | 83.24 | 77.93 |
| `ablation_rf_hard_router_quantum_proto_only` | quantum router, prototype affinity only | C3a rf-hard | 35 | 78.54 | -0.14 | 83.39 | -0.09 | 3.94 | 84.56 | 78.31 |
| `ablation_rf_hard_router_quantum_spectral_only` | quantum router, spectral energies only | C3a rf-hard | 62 | 77.56 | -1.12 | 82.61 | -0.87 | 4.52 | 84.86 | 12.04 |
| `ablation_rf_hard_router_proto_cosine` | cosine to the class prototypes | C3a rf-hard | 0 | 78.71 | +0.03 | 83.54 | +0.06 | 3.88 | 84.39 | 78.04 |
| `ablation_rf_hard_router_linear` | linear router | C3a rf-hard | 17 | 78.68 | +0.00 | 83.57 | +0.09 | 4.01 | 84.34 | 78.16 |
| `ablation_rf_hard_router_mlp` | MLP router | C3a rf-hard | 70 | 78.78 | +0.10 | 83.51 | +0.03 | 3.85 | 84.46 | 78.26 |
| `ablation_rf_hard_router_attention` | attention router | C3a rf-hard | 370 | 78.59 | -0.09 | 83.49 | +0.02 | 4.14 | 84.76 | 78.19 |

CUB-200 B0-Inc20 (10 tasks), FP32:

| Run | What changes | Reference | Router parameters | A_B | ΔA_B | Ā | ΔĀ | F | `oracle` | Routing |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ablation_rf_hard_no_qr` | no QR re-orthonormalisation | C3a rf-hard | 71 | 89.04 | -0.21 | 92.91 | +0.04 | 4.27 | 90.42 | 88.21 |
| `ablation_c3a_no_detach` | `lie_detach_alpha` off | C3a argmax | 71 | 89.09 | -0.07 | 92.94 | +0.10 | 4.43 | 90.90 | 88.57 |
| `ablation_rf_hard_spectral_only` | quantum router, spectral energies only | C3a rf-hard | 62 | 88.75 | -0.50 | 92.61 | -0.27 | 4.25 | 90.70 | 18.59 |
| `ablation_rf_soft` | soft KD teacher (= C3a rf-soft) | C3a rf-hard | 71 | 89.09 | -0.16 | 92.91 | +0.04 | 4.54 | 91.47 | 88.56 |

- With spectral energies only, routing falls to 12% on ImageNet-R and 19% on CUB-200
  (chance is 10%). The prototype affinity does the routing.
- `ablation_c3a_no_detach` on ImageNet-R had NaN/Inf router gradients in 7 epochs (tasks
  2, 3, 4, 6, 7 and 9). The loss stayed finite, and training accuracy was already
  behind in the first epoch of task 2, before the first NaN. Report this run with that
  note.

### Sensitivity and compression, CUB-200 B0-Inc20, seed 1993, FP32

| Run | Setting | A_B | ΔA_B | Ā | F | Routing | Adapter parameters, all tasks | Adapter storage (KB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C3a rf-hard | reference: K'=4, P=4, 3 qubits | 89.25 | - | 92.87 | 3.89 | 88.44 | 738,240 | 2,884 |
| `p2_rf_hard_rank2` | K'=2 | 89.06 | -0.19 | 92.77 | 4.14 | 88.47 | 369,600 | 1,444 |
| `p2_rf_hard_rank8` | K'=8 | 88.95 | -0.30 | 92.72 | 4.21 | 88.80 | 1,475,520 | 5,764 |
| `p2_rf_hard_taylor2` | P=2 | 89.06 | -0.19 | 92.79 | 4.30 | 88.45 | 738,240 | 2,884 |
| `p2_rf_hard_taylor3` | P=3 | 89.26 | +0.01 | 92.87 | 3.96 | 88.61 | 738,240 | 2,884 |
| `p2_rf_hard_qubits2` | 2 qubits (48 router parameters) | 88.89 | -0.36 | 92.67 | 4.38 | 88.18 | 738,240 | 2,884 |
| `p2_rf_hard_qubits4` | 4 qubits (94 router parameters) | 88.82 | -0.43 | 92.59 | 4.15 | 88.30 | 738,240 | 2,884 |
| `p2_rf_hard_dynamic_k` | dynamic K' | 89.21 | -0.04 | 92.82 | 3.71 | 88.68 | 240,576 | 940 |
| `p2_rf_hard_2bit_qat` | 2-bit QAT | 89.35 | +0.10 | 93.01 | 4.07 | 88.82 | 738,240 | 212 |
| Baseline-TA | for comparison | 89.13 | -0.12 | 92.95 | 4.28 | 9.16 | 11,896,320 | 46,470 |

- All values of K', P and the qubit count are within 0.43 points of the reference. One seed
  shows low sensitivity, not that the defaults are optimal.
- Dynamic K' chose 4 for the first task and 1 for the other nine.
- 2-bit QAT uses 2.31 bits per parameter on average.

### Other class splits, seed 1993

| Benchmark | Method | A_B | Ā | F | `uniform` | `oracle` | `backbone_only` | Routing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-100 B50-Inc10 (6 tasks), AMP | Baseline-TA | 92.04 | 93.54 | 2.08 | 92.06 | 94.60 | 81.23 | 14.71 |
| CIFAR-100 B50-Inc10 (6 tasks), AMP | C3a rf-hard | 92.12 | 93.52 | 2.31 | 86.67 | 94.49 | 81.52 | 91.78 |
| CUB-200 B40-Inc40 (5 tasks), FP32 | Baseline-TA | 88.37 | 92.21 | 4.36 | 88.37 | 90.16 | 85.95 | 19.59 |
| CUB-200 B40-Inc40 (5 tasks), FP32 | C3a rf-hard | 88.73 | 92.04 | 4.23 | 86.43 | 90.56 | 85.26 | 90.08 |

### Without classifier alignment, CUB-200 B0-Inc20, seed 1993, FP32

| Method | CA | A_B | Ā | F | `uniform` | `oracle` | `backbone_only` | Routing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline-TA | on | 89.13 | 92.95 | 4.28 | 89.13 | 90.33 | 87.75 | 9.16 |
| `qkd_paper_kaggle` | off | 58.42 | 76.81 | 15.53 | 58.42 | 58.94 | 53.64 | 8.13 |
| C3a rf-hard | on | 89.25 | 92.87 | 3.89 | 87.69 | 90.59 | 87.12 | 88.44 |
| `p2_rf_hard_no_ca` | off | 35.86 | 63.80 | 25.88 | 32.02 | 35.93 | 31.55 | 88.75 |

Without CA the router of C3a rf-hard still finds the task (88.75%), and even `oracle`
routing gives only 35.93. The loss is in the classifier, not in the routing.

### AMP on CUB-200 B0-Inc20, seed 1993

| Method | Precision | A_B | Ā | F | ms/img (b=1) | ms/batch (b=32) | Peak training VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline-TA | FP32 | 89.13 | 92.95 | 4.28 | 31.96 | 445.3 | 3.25 |
| Baseline-TA | AMP | 88.95 | 92.96 | 4.39 | 35.61 | 169.5 | 3.05 |
| C3a rf-hard | FP32 | 89.25 | 92.87 | 3.89 | 8.30 | 82.4 | 3.10 |
| C3a rf-hard | AMP | 89.20 | 93.08 | 4.16 | 9.59 | 35.3 | 2.82 |

### Soft fusion at inference (E1)

The C3a rf-hard checkpoints, evaluated again with `weighted_fusion`:

| Dataset | Seed | `argmax` | Soft fusion | Soft − argmax |
|---|---:|---:|---:|---:|
| ImageNet-R | 1993 | 78.68 | 77.01 | -1.67 |
| ImageNet-R | 1994 | 78.49 | 76.51 | -1.98 |
| ImageNet-R | 1995 | 77.74 | 76.34 | -1.40 |
| CUB-200 | 1993 | 89.25 | 88.87 | -0.38 |

The fast path itself does not change the result. On 32 images per checkpoint (49
checkpoints; test images, or random noise for the 7 CIFAR-100 ones), fast path on and off
gave the same routes everywhere and the same classes except for one image, in an AMP run
(`ablation_rf_hard_router_attention`).

### Full record of the ablation, P2 and control runs

`as_trained` equals A_B in every run. Latency is with the fast path on where it applies.

| Dataset | Run | Seed | A_B | Ā | F | `argmax` | `uniform` | `oracle` | `backbone_only` | Routing | ms/img (b=1) | ms/batch (b=32) | Fast path off: b=1 / b=32 | Peak training VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet-R | `stiefel_c3a_fp32_argmax_kaggle` | 1993 | 78.81 | 83.41 | 3.68 | 78.81 | 71.87 | 84.71 | 63.40 | 77.64 | 10.23 | 35.3 | 25.17 / 78.8 | 1.78 |
| ImageNet-R | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1993 | 78.68 | 83.48 | 3.80 | 78.68 | 72.36 | 84.44 | 63.14 | 78.06 | 9.54 | 35.3 | 23.64 / 78.7 | 1.71 |
| ImageNet-R | `ablation_rf_hard_no_qr` | 1993 | 78.83 | 83.60 | 3.82 | 78.83 | 74.14 | 84.46 | 63.72 | 77.91 | 9.64 | 35.2 | 18.88 / 44.1 | 1.66 |
| ImageNet-R | `ablation_c3a_no_detach` | 1993 | 75.98 | 81.72 | 4.58 | 75.98 | 65.32 | 83.24 | 60.65 | 77.93 | 10.06 | 35.3 | 24.14 / 78.7 | 2.94 |
| ImageNet-R | `ablation_rf_hard_router_quantum_proto_only` | 1993 | 78.54 | 83.39 | 3.94 | 78.54 | 70.14 | 84.56 | 62.97 | 78.31 | 9.82 | 35.1 | 24.18 / 78.7 | 1.71 |
| ImageNet-R | `ablation_rf_hard_router_quantum_spectral_only` | 1993 | 77.56 | 82.61 | 4.52 | 77.56 | 71.52 | 84.86 | 64.07 | 12.04 | 9.56 | 35.0 | 23.35 / 78.5 | 1.71 |
| ImageNet-R | `ablation_rf_hard_router_proto_cosine` | 1993 | 78.71 | 83.54 | 3.88 | 78.71 | 72.01 | 84.39 | 63.25 | 78.04 | 8.61 | 33.4 | 23.82 / 76.8 | 1.71 |
| ImageNet-R | `ablation_rf_hard_router_linear` | 1993 | 78.68 | 83.57 | 4.01 | 78.68 | 71.27 | 84.34 | 62.70 | 78.16 | 8.34 | 33.5 | 22.89 / 76.9 | 1.71 |
| ImageNet-R | `ablation_rf_hard_router_mlp` | 1993 | 78.78 | 83.51 | 3.85 | 78.78 | 71.82 | 84.46 | 62.87 | 78.26 | 8.49 | 33.6 | 23.20 / 76.9 | 1.71 |
| ImageNet-R | `ablation_rf_hard_router_attention` | 1993 | 78.59 | 83.49 | 4.14 | 78.59 | 71.24 | 84.76 | 63.14 | 78.19 | 8.40 | 33.6 | 23.00 / 77.1 | 1.71 |
| ImageNet-R | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1994 | 78.49 | 83.34 | 4.65 | 78.49 | 68.54 | 85.18 | 63.27 | 77.26 | 10.07 | 35.3 | 24.65 / 78.9 | 1.71 |
| ImageNet-R | `ablation_rf_hard_router_proto_cosine` | 1994 | 78.49 | 83.21 | 4.75 | 78.49 | 68.04 | 84.88 | 63.12 | 77.66 | 7.82 | 33.4 | 21.89 / 76.8 | 1.71 |
| ImageNet-R | `ablation_rf_hard_router_mlp` | 1994 | 78.61 | 83.38 | 4.60 | 78.61 | 69.91 | 84.98 | 63.65 | 77.51 | 8.02 | 33.6 | 22.27 / 76.9 | 1.71 |
| ImageNet-R | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1995 | 77.74 | 82.71 | 4.70 | 77.74 | 70.92 | 83.79 | 64.29 | 76.49 | 10.11 | 35.4 | 24.62 / 78.8 | 1.71 |
| ImageNet-R | `ablation_rf_hard_router_proto_cosine` | 1995 | 77.78 | 82.67 | 4.30 | 77.78 | 72.09 | 83.74 | 64.02 | 76.94 | 7.89 | 33.4 | 21.95 / 76.8 | 1.71 |
| ImageNet-R | `ablation_rf_hard_router_mlp` | 1995 | 77.83 | 82.62 | 4.52 | 77.83 | 71.72 | 83.78 | 64.37 | 77.09 | 7.89 | 33.5 | 21.98 / 76.9 | 1.71 |
| ImageNet-A | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1993 | 58.73 | 68.80 | 9.80 | 58.73 | 54.60 | 60.93 | 52.33 | 55.33 | 8.54 | 82.9 | 22.55 / 127.9 | 3.12 |
| ImageNet-A | `ablation_rf_hard_router_proto_cosine` | 1993 | 57.80 | 68.66 | 10.52 | 57.80 | 54.60 | 60.40 | 52.60 | 54.60 | 6.52 | 81.5 | 19.80 / 126.2 | 3.12 |
| ImageNet-A | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1994 | 59.40 | 69.63 | 10.11 | 59.40 | 56.47 | 63.40 | 53.60 | 55.73 | 8.50 | 82.8 | 22.95 / 128.0 | 3.12 |
| ImageNet-A | `ablation_rf_hard_router_proto_cosine` | 1994 | 59.33 | 69.75 | 10.52 | 59.33 | 56.07 | 63.53 | 52.80 | 56.20 | 6.53 | 81.5 | 19.98 / 126.2 | 3.12 |
| ImageNet-A | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1995 | 57.87 | 64.60 | 10.11 | 57.87 | 55.20 | 60.67 | 53.13 | 53.53 | 8.32 | 82.7 | 21.67 / 127.9 | 3.12 |
| ImageNet-A | `ablation_rf_hard_router_proto_cosine` | 1995 | 58.07 | 64.85 | 9.73 | 58.07 | 55.13 | 60.93 | 53.40 | 52.93 | 6.56 | 81.0 | 20.46 / 126.2 | 3.12 |
| CUB-200 | `qkd_paper_ca_ta` | 1993 | 89.13 | 92.95 | 4.28 | 89.01 | 89.13 | 90.33 | 87.75 | 9.16 | 31.96 | 445.3 | - | 3.25 |
| CUB-200 | `stiefel_c3a_fp32_argmax` | 1993 | 89.16 | 92.84 | 4.22 | 89.16 | 87.90 | 90.63 | 87.38 | 88.09 | 8.35 | 82.6 | 22.07 / 127.7 | 3.12 |
| CUB-200 | `stiefel_c3a_fp32_argmax_rf_hard` | 1993 | 89.25 | 92.87 | 3.89 | 89.25 | 87.69 | 90.59 | 87.12 | 88.44 | 8.30 | 82.4 | 21.58 / 127.5 | 3.10 |
| CUB-200 | `ablation_rf_hard_no_qr` | 1993 | 89.04 | 92.91 | 4.27 | 89.04 | 87.85 | 90.42 | 87.42 | 88.21 | 8.58 | 82.6 | 17.27 / 92.0 | 3.10 |
| CUB-200 | `ablation_c3a_no_detach` | 1993 | 89.09 | 92.94 | 4.43 | 89.09 | 86.90 | 90.90 | 85.88 | 88.57 | 8.33 | 82.6 | 21.53 / 127.6 | 5.53 |
| CUB-200 | `ablation_rf_hard_spectral_only` | 1993 | 88.75 | 92.61 | 4.25 | 88.75 | 87.92 | 90.70 | 87.19 | 18.59 | 8.36 | 82.4 | 22.42 / 127.5 | 3.10 |
| CUB-200 | `ablation_rf_soft` | 1993 | 89.09 | 92.91 | 4.54 | 89.09 | 84.19 | 91.47 | 82.59 | 88.56 | 8.31 | 82.6 | 21.45 / 127.7 | 3.12 |
| CUB-200 | `p2_rf_hard_rank2` | 1993 | 89.06 | 92.77 | 4.14 | 89.06 | 87.40 | 90.92 | 87.09 | 88.47 | 8.41 | 82.6 | 21.18 / 127.7 | 3.09 |
| CUB-200 | `p2_rf_hard_rank8` | 1993 | 88.95 | 92.72 | 4.21 | 88.95 | 87.45 | 90.71 | 86.14 | 88.80 | 8.32 | 82.6 | 21.41 / 127.8 | 3.11 |
| CUB-200 | `p2_rf_hard_taylor2` | 1993 | 89.06 | 92.79 | 4.30 | 89.06 | 87.83 | 90.39 | 87.04 | 88.45 | 8.38 | 82.6 | 17.88 / 123.3 | 3.10 |
| CUB-200 | `p2_rf_hard_taylor3` | 1993 | 89.26 | 92.87 | 3.96 | 89.26 | 87.61 | 90.33 | 87.18 | 88.61 | 8.30 | 82.6 | 19.59 / 125.6 | 3.10 |
| CUB-200 | `p2_rf_hard_qubits2` | 1993 | 88.89 | 92.67 | 4.38 | 88.89 | 87.73 | 90.20 | 87.25 | 88.18 | 7.96 | 82.2 | 21.70 / 127.3 | 3.10 |
| CUB-200 | `p2_rf_hard_qubits4` | 1993 | 88.82 | 92.59 | 4.15 | 88.82 | 86.71 | 90.61 | 85.52 | 88.30 | 8.88 | 83.1 | 22.17 / 128.3 | 3.10 |
| CUB-200 | `p2_rf_hard_dynamic_k` | 1993 | 89.21 | 92.82 | 3.71 | 89.21 | 87.44 | 90.96 | 86.99 | 88.68 | 8.40 | 82.6 | 21.41 / 127.7 | 3.09 |
| CUB-200 | `p2_rf_hard_2bit_qat` | 1993 | 89.35 | 93.01 | 4.07 | 89.35 | 87.81 | 90.44 | 87.30 | 88.82 | 8.35 | 82.5 | 23.17 / 127.5 | 3.09 |
| CUB-200 | `p2_rf_hard_no_ca` | 1993 | 35.86 | 63.80 | 25.88 | 35.86 | 32.02 | 35.93 | 31.55 | 88.75 | 8.39 | 82.7 | 21.74 / 128.0 | 3.10 |
| CUB-200 | `qkd_paper` | 1993 | 58.42 | 76.81 | 15.53 | 58.20 | 58.42 | 58.94 | 53.64 | 8.13 | 32.18 | 445.8 | - | 3.25 |
| CUB-200 | `qkd_paper_ca_ta_amp` | 1993 | 88.95 | 92.96 | 4.39 | 89.11 | 88.95 | 90.39 | 87.73 | 10.86 | 35.61 | 169.5 | - | 3.05 |
| CUB-200 | `stiefel_c3a_fp32_argmax_rf_hard_amp` | 1993 | 89.20 | 93.08 | 4.16 | 89.20 | 87.71 | 90.65 | 87.47 | 88.61 | 9.59 | 35.3 | 23.66 / 78.9 | 2.82 |
| CUB-200 | `p2_b40_base_ta` | 1993 | 88.37 | 92.21 | 4.36 | 88.38 | 88.37 | 90.16 | 85.95 | 19.59 | 18.07 | 243.1 | - | 3.14 |
| CUB-200 | `p2_b40_rf_hard` | 1993 | 88.73 | 92.04 | 4.23 | 88.73 | 86.43 | 90.56 | 85.26 | 90.08 | 8.34 | 82.5 | 21.55 / 127.7 | 3.08 |
| CIFAR-100 | `p2_b50_base_ta` | 1993 | 92.04 | 93.54 | 2.08 | 91.59 | 92.06 | 94.60 | 81.23 | 14.71 | 23.41 | 108.2 | - | 4.18 |
| CIFAR-100 | `p2_b50_rf_hard` | 1993 | 92.12 | 93.52 | 2.31 | 92.12 | 86.67 | 94.49 | 81.52 | 91.78 | 9.67 | 35.3 | 23.73 / 78.9 | 3.96 |

Top-1 accuracy after each task:

| Dataset | Run | Seed | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet-R | `stiefel_c3a_fp32_argmax_kaggle` | 1993 | 92.69 | 88.32 | 86.14 | 84.25 | 82.50 | 80.86 | 80.89 | 80.30 | 79.33 | 78.81 |
| ImageNet-R | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1993 | 92.69 | 88.55 | 86.30 | 84.05 | 82.37 | 81.16 | 80.99 | 80.69 | 79.30 | 78.68 |
| ImageNet-R | `ablation_rf_hard_no_qr` | 1993 | 93.12 | 88.02 | 86.40 | 84.21 | 82.40 | 81.49 | 81.15 | 80.57 | 79.85 | 78.83 |
| ImageNet-R | `ablation_c3a_no_detach` | 1993 | 92.69 | 88.32 | 85.00 | 82.41 | 80.69 | 79.14 | 78.20 | 77.92 | 76.85 | 75.98 |
| ImageNet-R | `ablation_rf_hard_router_quantum_proto_only` | 1993 | 92.69 | 88.47 | 85.68 | 84.05 | 82.43 | 81.35 | 80.87 | 80.40 | 79.43 | 78.54 |
| ImageNet-R | `ablation_rf_hard_router_quantum_spectral_only` | 1993 | 92.55 | 87.20 | 85.37 | 84.13 | 81.34 | 80.32 | 79.92 | 79.15 | 78.56 | 77.56 |
| ImageNet-R | `ablation_rf_hard_router_proto_cosine` | 1993 | 92.69 | 88.70 | 85.88 | 84.21 | 82.53 | 81.35 | 81.25 | 80.40 | 79.65 | 78.71 |
| ImageNet-R | `ablation_rf_hard_router_linear` | 1993 | 92.69 | 88.85 | 86.46 | 84.13 | 82.93 | 81.19 | 81.08 | 80.42 | 79.26 | 78.68 |
| ImageNet-R | `ablation_rf_hard_router_mlp` | 1993 | 92.69 | 88.85 | 86.14 | 84.01 | 82.60 | 81.46 | 80.73 | 80.20 | 79.66 | 78.78 |
| ImageNet-R | `ablation_rf_hard_router_attention` | 1993 | 92.69 | 88.77 | 86.04 | 84.17 | 82.50 | 81.57 | 81.15 | 80.22 | 79.24 | 78.59 |
| ImageNet-R | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1994 | 91.30 | 88.95 | 86.26 | 84.27 | 83.46 | 81.11 | 80.78 | 79.90 | 78.85 | 78.49 |
| ImageNet-R | `ablation_rf_hard_router_proto_cosine` | 1994 | 91.30 | 88.33 | 86.94 | 84.19 | 83.39 | 80.80 | 80.42 | 79.53 | 78.71 | 78.49 |
| ImageNet-R | `ablation_rf_hard_router_mlp` | 1994 | 91.30 | 89.03 | 86.63 | 84.81 | 83.59 | 81.03 | 80.37 | 79.70 | 78.76 | 78.61 |
| ImageNet-R | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1995 | 91.42 | 88.36 | 85.10 | 83.48 | 82.39 | 81.39 | 80.00 | 79.60 | 77.59 | 77.74 |
| ImageNet-R | `ablation_rf_hard_router_proto_cosine` | 1995 | 91.42 | 87.67 | 85.61 | 83.06 | 82.39 | 81.58 | 79.78 | 79.54 | 77.85 | 77.78 |
| ImageNet-R | `ablation_rf_hard_router_mlp` | 1995 | 91.42 | 87.98 | 85.40 | 83.02 | 81.96 | 81.39 | 79.88 | 79.54 | 77.74 | 77.83 |
| CUB-200 | `qkd_paper_ca_ta` | 1993 | 96.96 | 97.12 | 95.43 | 94.17 | 93.21 | 92.29 | 90.95 | 90.31 | 89.94 | 89.13 |
| CUB-200 | `stiefel_c3a_fp32_argmax` | 1993 | 96.80 | 97.21 | 95.31 | 94.26 | 92.86 | 91.98 | 90.80 | 89.97 | 90.00 | 89.16 |
| CUB-200 | `stiefel_c3a_fp32_argmax_rf_hard` | 1993 | 96.80 | 97.03 | 95.43 | 94.48 | 93.24 | 91.89 | 90.58 | 90.10 | 89.93 | 89.25 |
| CUB-200 | `ablation_rf_hard_no_qr` | 1993 | 96.96 | 96.95 | 95.31 | 94.43 | 93.24 | 92.18 | 91.03 | 90.03 | 89.93 | 89.04 |
| CUB-200 | `ablation_c3a_no_detach` | 1993 | 96.80 | 97.21 | 95.08 | 94.61 | 93.14 | 91.95 | 91.15 | 90.27 | 90.08 | 89.09 |
| CUB-200 | `ablation_rf_hard_spectral_only` | 1993 | 97.13 | 96.51 | 94.61 | 94.17 | 93.03 | 91.69 | 90.68 | 90.01 | 89.50 | 88.75 |
| CUB-200 | `ablation_rf_soft` | 1993 | 96.80 | 97.21 | 95.49 | 94.43 | 93.14 | 91.89 | 90.80 | 90.36 | 89.91 | 89.09 |
| CUB-200 | `p2_rf_hard_rank2` | 1993 | 96.46 | 96.77 | 95.37 | 94.22 | 93.00 | 91.80 | 90.93 | 90.27 | 89.81 | 89.06 |
| CUB-200 | `p2_rf_hard_rank8` | 1993 | 97.13 | 96.60 | 95.08 | 93.91 | 92.96 | 91.77 | 90.88 | 90.14 | 89.73 | 88.95 |
| CUB-200 | `p2_rf_hard_taylor2` | 1993 | 96.96 | 97.12 | 95.49 | 94.17 | 92.89 | 91.95 | 90.56 | 89.99 | 89.71 | 89.06 |
| CUB-200 | `p2_rf_hard_taylor3` | 1993 | 96.80 | 96.95 | 95.25 | 94.35 | 93.10 | 92.06 | 90.90 | 90.10 | 89.94 | 89.26 |
| CUB-200 | `p2_rf_hard_qubits2` | 1993 | 97.30 | 96.86 | 95.37 | 94.00 | 92.58 | 91.72 | 90.56 | 89.95 | 89.45 | 88.89 |
| CUB-200 | `p2_rf_hard_qubits4` | 1993 | 96.63 | 96.60 | 95.37 | 93.83 | 92.93 | 91.57 | 90.53 | 89.88 | 89.71 | 88.82 |
| CUB-200 | `p2_rf_hard_dynamic_k` | 1993 | 96.80 | 96.86 | 94.90 | 94.17 | 92.89 | 92.21 | 91.08 | 90.29 | 89.83 | 89.21 |
| CUB-200 | `p2_rf_hard_2bit_qat` | 1993 | 96.96 | 97.03 | 95.25 | 94.52 | 93.14 | 92.21 | 91.12 | 90.44 | 90.04 | 89.35 |
| CUB-200 | `p2_rf_hard_no_ca` | 1993 | 96.80 | 89.27 | 80.14 | 72.78 | 63.15 | 58.59 | 50.75 | 47.50 | 43.16 | 35.86 |
| CUB-200 | `qkd_paper` | 1993 | 96.96 | 93.72 | 88.05 | 84.09 | 77.99 | 75.38 | 68.03 | 63.73 | 61.77 | 58.42 |
| CUB-200 | `qkd_paper_ca_ta_amp` | 1993 | 96.96 | 97.21 | 95.31 | 94.35 | 93.41 | 92.32 | 90.90 | 90.29 | 89.91 | 88.95 |
| CUB-200 | `stiefel_c3a_fp32_argmax_rf_hard_amp` | 1993 | 97.47 | 96.95 | 95.20 | 94.52 | 93.34 | 92.47 | 91.25 | 90.21 | 90.14 | 89.20 |
| CUB-200 | `p2_b40_base_ta` | 1993 | 96.95 | 94.22 | 91.80 | 89.69 | 88.37 | - | - | - | - | - |
| CUB-200 | `p2_b40_rf_hard` | 1993 | 96.51 | 93.87 | 91.43 | 89.66 | 88.73 | - | - | - | - | - |
| CIFAR-100 | `p2_b50_base_ta` | 1993 | 95.20 | 94.80 | 94.13 | 92.79 | 92.28 | 92.04 | - | - | - | - |
| CIFAR-100 | `p2_b50_rf_hard` | 1993 | 95.34 | 94.47 | 94.20 | 92.71 | 92.30 | 92.12 | - | - | - | - |

ImageNet-A (20 tasks):

| Dataset | Run | Seed | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet-A | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1993 | 90.91 | 84.36 | 78.23 | 75.82 | 74.54 | 72.67 | 71.50 | 69.54 | 68.83 | 66.39 |
| ImageNet-A | `ablation_rf_hard_router_proto_cosine` | 1993 | 90.91 | 84.92 | 78.60 | 76.90 | 74.31 | 73.68 | 71.99 | 69.11 | 68.44 | 66.75 |
| ImageNet-A | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1994 | 91.11 | 87.77 | 81.52 | 80.81 | 76.07 | 75.68 | 70.96 | 69.50 | 68.79 | 67.74 |
| ImageNet-A | `ablation_rf_hard_router_proto_cosine` | 1994 | 91.11 | 87.05 | 82.61 | 82.29 | 75.78 | 75.23 | 71.93 | 70.17 | 69.25 | 66.67 |
| ImageNet-A | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1995 | 74.51 | 80.38 | 74.69 | 71.43 | 69.50 | 68.25 | 67.18 | 63.67 | 63.11 | 63.21 |
| ImageNet-A | `ablation_rf_hard_router_proto_cosine` | 1995 | 74.51 | 81.01 | 73.86 | 71.75 | 69.25 | 68.71 | 67.38 | 64.19 | 63.98 | 63.08 |

| Dataset | Run | Seed | T10 | T11 | T12 | T13 | T14 | T15 | T16 | T17 | T18 | T19 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet-A | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1993 | 65.84 | 65.28 | 64.18 | 63.21 | 63.19 | 62.08 | 61.08 | 60.28 | 59.32 | 58.73 |
| ImageNet-A | `ablation_rf_hard_router_proto_cosine` | 1993 | 65.84 | 65.38 | 64.18 | 63.11 | 62.60 | 61.68 | 59.86 | 59.04 | 58.19 | 57.80 |
| ImageNet-A | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1994 | 65.18 | 63.99 | 64.23 | 63.61 | 62.05 | 62.64 | 61.38 | 60.65 | 59.57 | 59.40 |
| ImageNet-A | `ablation_rf_hard_router_proto_cosine` | 1994 | 64.81 | 63.53 | 63.40 | 63.41 | 61.96 | 63.37 | 61.98 | 61.15 | 59.99 | 59.33 |
| ImageNet-A | `stiefel_c3a_fp32_argmax_rf_hard_kaggle` | 1995 | 62.99 | 62.46 | 60.48 | 60.41 | 59.34 | 58.94 | 57.82 | 58.14 | 57.67 | 57.87 |
| ImageNet-A | `ablation_rf_hard_router_proto_cosine` | 1995 | 62.99 | 62.57 | 61.08 | 61.24 | 59.61 | 59.35 | 58.45 | 58.07 | 57.88 | 58.07 |

## Ablations repeated on Kaggle T4, seed 1993 (commit `5464133`)

The same 12 ablation configs as in the RTX 4090 section, run again on Kaggle T4×2
(one job per GPU), 27-29 December 2026. ImageNet-R used AMP, CUB-200 FP32. Each
difference is against the T4 reference run of seed 1993 (commits `d6d176b`, `08092c1`,
`f57efe3`, `034ef65`).

ImageNet-R B0-Inc20 (10 tasks), AMP:

| Run | What changes | Reference | Router parameters | A_B | ΔA_B | Ā | ΔĀ | F | `oracle` | Routing | A_B, 4090 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ablation_rf_hard_no_qr` | no QR re-orthonormalisation | C3a rf-hard | 71 | 78.96 | -0.22 | 83.71 | -0.14 | 3.87 | 84.26 | 77.74 | 78.83 |
| `ablation_c3a_no_detach` | `lie_detach_alpha` off | C3a argmax | 71 | 76.09 | -2.40 | 81.46 | -2.17 | 3.76 | 82.56 | 78.61 | 75.98 |
| `ablation_rf_hard_router_quantum_proto_only` | quantum router, prototype affinity only | C3a rf-hard | 35 | 78.89 | -0.29 | 83.78 | -0.07 | 4.04 | 84.38 | 78.43 | 78.54 |
| `ablation_rf_hard_router_quantum_spectral_only` | quantum router, spectral energies only | C3a rf-hard | 62 | 78.09 | -1.09 | 82.40 | -1.45 | 3.59 | 84.58 | 11.60 | 77.56 |
| `ablation_rf_hard_router_proto_cosine` | cosine to the class prototypes | C3a rf-hard | 0 | 78.88 | -0.30 | 83.90 | +0.05 | 3.78 | 84.76 | 78.24 | 78.71 |
| `ablation_rf_hard_router_linear` | linear router | C3a rf-hard | 17 | 79.08 | -0.10 | 83.81 | -0.04 | 3.78 | 84.64 | 78.41 | 78.68 |
| `ablation_rf_hard_router_mlp` | MLP router | C3a rf-hard | 70 | 78.98 | -0.20 | 83.62 | -0.22 | 3.77 | 84.54 | 78.48 | 78.78 |
| `ablation_rf_hard_router_attention` | attention router | C3a rf-hard | 370 | 78.91 | -0.27 | 83.72 | -0.13 | 3.79 | 84.64 | 78.34 | 78.59 |

CUB-200 B0-Inc20 (10 tasks), FP32:

| Run | What changes | Reference | Router parameters | A_B | ΔA_B | Ā | ΔĀ | F | `oracle` | Routing | A_B, 4090 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ablation_rf_hard_no_qr` | no QR re-orthonormalisation | C3a rf-hard | 71 | 89.28 | -0.07 | 92.89 | -0.05 | 3.69 | 90.51 | 88.28 | 89.04 |
| `ablation_c3a_no_detach` | `lie_detach_alpha` off | C3a argmax | 71 | 89.16 | -0.19 | 92.99 | -0.07 | 4.29 | 90.44 | 86.04 | 89.09 |
| `ablation_rf_hard_spectral_only` | quantum router, spectral energies only | C3a rf-hard | 62 | 88.44 | -0.91 | 92.57 | -0.37 | 4.59 | 90.65 | 19.18 | 88.75 |
| `ablation_rf_soft` | soft KD teacher (= C3a rf-soft) | C3a rf-hard | 71 | 89.13 | -0.22 | 92.97 | +0.03 | 4.41 | 90.96 | 88.42 | 89.09 |

- With spectral energies only, routing is 11.6% on ImageNet-R and 19.2% on CUB-200
  (chance is 10%), as on the RTX 4090.
- `ablation_c3a_no_detach` on ImageNet-R had NaN/Inf router gradients in 7 epochs (tasks
  1, 2, 3, 5, 7, 8). Report this run with that note, as for the RTX 4090 run.
- The other 11 runs have no NaN/Inf or out-of-memory message.

Full record. Latency is with the fast path on; the ImageNet-R sessions did not time it off.

| Dataset | Run | Seed | A_B | Ā | F | `argmax` | `uniform` | `oracle` | `backbone_only` | Routing | ms/img (b=1) | ms/batch (b=32) | Fast path off: b=1 / b=32 | Peak training VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet-R | `ablation_rf_hard_no_qr` | 1993 | 78.96 | 83.71 | 3.87 | 78.96 | 73.17 | 84.26 | 62.94 | 77.74 | 36.4 | 291.6 | N/A | 1.67 |
| ImageNet-R | `ablation_c3a_no_detach` | 1993 | 76.09 | 81.46 | 3.76 | 76.09 | 64.72 | 82.56 | 61.00 | 78.61 | 34.9 | 300.6 | N/A | 2.83 |
| ImageNet-R | `ablation_rf_hard_router_quantum_proto_only` | 1993 | 78.89 | 83.78 | 4.04 | 78.89 | 72.14 | 84.38 | 63.10 | 78.43 | 33.8 | 284.2 | N/A | 1.67 |
| ImageNet-R | `ablation_rf_hard_router_quantum_spectral_only` | 1993 | 78.09 | 82.40 | 3.59 | 78.09 | 70.02 | 84.58 | 63.77 | 11.60 | 33.8 | 264.3 | N/A | 1.67 |
| ImageNet-R | `ablation_rf_hard_router_proto_cosine` | 1993 | 78.88 | 83.90 | 3.78 | 78.88 | 71.82 | 84.76 | 63.22 | 78.24 | 27.6 | 242.8 | N/A | 1.67 |
| ImageNet-R | `ablation_rf_hard_router_linear` | 1993 | 79.08 | 83.81 | 3.78 | 79.08 | 71.89 | 84.64 | 63.20 | 78.41 | 28.0 | 261.9 | N/A | 1.67 |
| ImageNet-R | `ablation_rf_hard_router_mlp` | 1993 | 78.98 | 83.62 | 3.77 | 78.98 | 72.79 | 84.54 | 62.90 | 78.48 | 27.7 | 279.2 | N/A | 1.67 |
| ImageNet-R | `ablation_rf_hard_router_attention` | 1993 | 78.91 | 83.72 | 3.79 | 78.91 | 72.11 | 84.64 | 63.02 | 78.34 | 28.4 | 299.3 | N/A | 1.67 |
| CUB-200 | `ablation_rf_hard_no_qr` | 1993 | 89.28 | 92.89 | 3.69 | 89.28 | 87.73 | 90.51 | 87.25 | 88.28 | 39.7 | 825.6 | 58.65 / 849.4 | 3.11 |
| CUB-200 | `ablation_c3a_no_detach` | 1993 | 89.16 | 92.99 | 4.29 | 89.16 | 87.92 | 90.44 | 87.49 | 86.04 | 38.0 | 834.6 | 71.81 / 910.0 | 5.54 |
| CUB-200 | `ablation_rf_hard_spectral_only` | 1993 | 88.44 | 92.57 | 4.59 | 88.44 | 88.09 | 90.65 | 87.37 | 19.18 | 39.5 | 822.9 | 74.41 / 878.9 | 3.11 |
| CUB-200 | `ablation_rf_soft` | 1993 | 89.13 | 92.97 | 4.41 | 89.13 | 86.38 | 90.96 | 85.30 | 88.42 | 38.5 | 828.0 | 71.75 / 876.0 | 3.11 |

Top-1 after each task:

| Dataset | Run | Seed | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet-R | `ablation_rf_hard_no_qr` | 1993 | 93.27 | 89.00 | 86.14 | 84.53 | 82.73 | 81.46 | 81.10 | 80.40 | 79.54 | 78.96 |
| ImageNet-R | `ablation_c3a_no_detach` | 1993 | 92.84 | 88.77 | 84.74 | 82.25 | 79.53 | 78.51 | 78.37 | 77.23 | 76.24 | 76.09 |
| ImageNet-R | `ablation_rf_hard_router_quantum_proto_only` | 1993 | 92.84 | 88.70 | 86.25 | 84.69 | 82.56 | 81.86 | 81.41 | 80.69 | 79.90 | 78.89 |
| ImageNet-R | `ablation_rf_hard_router_quantum_spectral_only` | 1993 | 92.12 | 87.50 | 84.90 | 83.25 | 81.15 | 79.68 | 79.74 | 79.19 | 78.34 | 78.09 |
| ImageNet-R | `ablation_rf_hard_router_proto_cosine` | 1993 | 92.84 | 88.85 | 86.82 | 84.85 | 83.19 | 81.86 | 81.27 | 80.51 | 79.90 | 78.88 |
| ImageNet-R | `ablation_rf_hard_router_linear` | 1993 | 92.84 | 88.85 | 86.46 | 84.97 | 82.66 | 81.86 | 81.15 | 80.55 | 79.70 | 79.08 |
| ImageNet-R | `ablation_rf_hard_router_mlp` | 1993 | 92.84 | 88.85 | 85.94 | 84.49 | 82.30 | 81.62 | 81.15 | 80.49 | 79.59 | 78.98 |
| ImageNet-R | `ablation_rf_hard_router_attention` | 1993 | 92.84 | 88.92 | 85.94 | 84.77 | 82.66 | 81.73 | 80.87 | 80.75 | 79.76 | 78.91 |
| CUB-200 | `ablation_rf_hard_no_qr` | 1993 | 96.80 | 97.29 | 95.14 | 94.22 | 93.07 | 91.77 | 91.03 | 90.25 | 90.04 | 89.28 |
| CUB-200 | `ablation_c3a_no_detach` | 1993 | 96.80 | 97.03 | 95.55 | 94.52 | 93.07 | 92.18 | 91.03 | 90.38 | 90.16 | 89.16 |
| CUB-200 | `ablation_rf_hard_spectral_only` | 1993 | 96.96 | 96.51 | 94.79 | 94.00 | 93.10 | 91.80 | 90.75 | 89.88 | 89.48 | 88.44 |
| CUB-200 | `ablation_rf_soft` | 1993 | 96.80 | 97.03 | 95.49 | 94.17 | 93.28 | 92.12 | 91.10 | 90.51 | 90.12 | 89.13 |

## Screening runs: CUB-200, first 4 tasks (80 classes)

FP32, no 5-mode evaluation. Use them to choose a recipe, not to compare with the
10-task results. Commits are not recorded in these logs (N/A).

| Run | Setup | Seed | A_B | Ā | F | Routing |
|---|---|---:|---:|---:|---:|---:|
| `A` | QKD baseline + CA | 1993 | 94.26 | 95.94 | 2.27 | 23.91 |
| `A_s1994` | QKD baseline + CA (`legacy`) | 1994 | 93.48 | 96.26 | 3.29 | 26.84 |
| `A_s1995` | QKD baseline + CA (`legacy`) | 1995 | 92.95 | 95.03 | 2.76 | 24.03 |
| `B` | Stiefel-Taylor, FP32 history, `stiefel_lr` 0.005, `stiefel_B_lr_mult` 0.01 | 1993 | 94.35 | 95.93 | 2.08 | 28.74 |
| `C` | B with 2-bit history | 1993 | 94.39 | 95.92 | 2.02 | 28.26 |
| `B1` | B with `stiefel_lr` 0.01, `stiefel_B_lr_mult` 0.2 | 1993 | 93.70 | 95.60 | 3.67 | 28.57 |
| `B2` | B with `stiefel_lr` 0.01, `stiefel_B_lr_mult` 0.5 | 1993 | 92.00 | 94.26 | 6.33 | 22.78 |
| `B3` | B2 with Taylor order 6 | 1993 | 91.78 | 94.61 | 6.90 | 23.39 |
| `C1` | B2 + QR re-orthonormalisation | 1993 | 91.43 | 94.25 | 7.20 | 22.83 |
| `C2` | C1 + router upgrades (no prototype affinity) + router alignment | 1993 | 91.74 | 94.49 | 6.81 | 45.22 |
| `C3` | C2 + prototype affinity | 1993 | 93.91 | 95.76 | 2.67 | 89.48 |
| `C3a` | C3 + `lie_detach_alpha` | 1993 | 94.39 | 95.99 | 2.27 | 93.83 |
| `C3a_s1994` | C3a | 1994 | 93.52 | 96.33 | 3.05 | 87.05 |
| `C3a_s1995` | C3a | 1995 | 92.82 | 94.46 | 4.48 | 93.76 |
| `C3a_2bit_s1993` | C3a, 2-bit history, before the `τ` reset | 1993 | 94.17 | 95.92 | 2.04 | 66.78 |
| `C3a_2bit_s1993_reset_tau` | C3a, 2-bit history, with the `τ` reset | 1993 | 94.35 | 95.95 | 1.92 | 85.91 |

## Evaluation files without a training log

Two evaluations of `stiefel_taylor_full_2bit` (CUB-200, seed 1993) are the only
files left of that configuration. They give a top-1 of 58.15 (`lie_off_weighted`)
and 1.59 (`as_trained`). Ā, F and the commit are N/A. Do not use this
configuration.

## Archived sessions

The Kaggle session archives are stored outside Git. Names follow
`{dataset}__{setting}__{runs}__{seeds}__{precision}__{commit}.zip`; `_v2` marks the
logs-only copy of the session with the same name.

| Archive | Content | SHA-256 (first 12) |
|---|---|---|
| `cub200__b0-inc20-10t__base-ta__s1994-1995__fp32__f57efe3.zip` | full session (with .pt) | `42ba453ca5cb` |
| `cub200__b0-inc20-10t__base-ta_vs_c3a-rf-hard__s1993__fp32__f57efe3.zip` | full session (with .pt) | `0c65759a0370` |
| `cub200__b0-inc20-10t__c3a-argmax__s1993-1994-1995__fp32__034ef65.zip` | logs and eval only | `5c22a3e74be8` |
| `cub200__b0-inc20-10t__c3a-rf-hard__s1994-1995__fp32__f57efe3.zip` | full session (with .pt) | `9d7a7617333e` |
| `ina__b0-inc10-20t__base-ca-legacy_vs_c3a-argmax__s1993__fp32__034ef65.zip` | logs and eval only | `6c6ee2bd133b` |
| `ina__b0-inc10-20t__base-ta__s1994-1995__fp32__53277ae.zip` | full session (with .pt) | `9390f1cb2e52` |
| `ina__b0-inc10-20t__base-ta_vs_c3a-rf-hard__s1993__fp32__53277ae.zip` | full session (with .pt) | `656f0a85072b` |
| `ina__b0-inc10-20t__base-ta_vs_c3a-rf-hard__s1993__fp32__53277ae_v2.zip` | logs and eval only | `eab54227a16e` |
| `ina__b0-inc10-20t__c3a-rf-hard__s1994-1995__fp32__53277ae.zip` | full session (with .pt) | `df2e874a878e` |
| `ina__b0-inc10-20t__c3a-rf-hard__s1994-1995__fp32__53277ae_v2.zip` | logs and eval only | `0ed160bd81d1` |
| `inr__b0-inc20-10t__base-ta__s1993-1994__amp__9d21778.zip` | full session (with .pt) | `52ffd8523556` |
| `inr__b0-inc20-10t__base-ta__s1995__amp__9d21778.zip` | full session (with .pt) | `ecaf08e4f463` |
| `inr__b0-inc20-10t__c3a-rf-hard__s1993-1995__amp__d6d176b.zip` | full session (with .pt) | `5137b955c166` |
| `inr__b0-inc20-10t__c3a-rf-hard__s1994__amp__d6d176b.zip` | full session (with .pt) | `e51a478399ab` |

Seeds in a name are a list, not a range: `s1993-1995` holds seeds 1993 and 1995.
The ImageNet-R archives were zipped later from the extracted session folders.

Of the T4 runs, the ImageNet-R runs other than `Baseline-TA` and `C3a rf-hard`, the
CUB-200 `Baseline-legacy` and `C3a soft` runs, and the 4-task runs have no archive;
only their extracted result folders were kept.

### RTX 4090 sessions (commit `5464133`)

These 30 archives hold all 63 RTX 4090 runs and the soft fusion results (E1). Every
file matched its SHA-256 after it was copied off the training machine. `MANIFEST.csv`,
stored with them, has the full SHA-256 and the run folders in each archive.
`scripts/run_local.sh` lists what each session runs.

| Session | Archive | Content | SHA-256 (first 12) |
|---|---|---|---|
| K1 | `inr__b0-inc20-10t__c3a-rf-hard_vs_c3a-argmax__s1993__amp__5464133.zip` | full session (with .pt) | `bf99a3670841` |
| K2 | `cub200__b0-inc20-10t__c3a-rf-hard_vs_c3a-argmax__s1993__fp32__5464133.zip` | full session (with .pt) | `d31c4f7edb4d` |
| R1 | `inr__b0-inc20-10t__rf-hard-no-qr_vs_c3a-no-detach__s1993__amp__5464133.zip` | full session (with .pt) | `55a269637a51` |
| R2 | `inr__b0-inc20-10t__rf-hard-router-quantum-spectral-only_vs_rf-hard-router-quantum-proto-only__s1993__amp__5464133.zip` | full session (with .pt) | `049433d432cc` |
| R3 | `inr__b0-inc20-10t__rf-hard-router-proto-cosine_vs_rf-hard-router-linear__s1993__amp__5464133.zip` | full session (with .pt) | `b68287ceb3f0` |
| R4 | `inr__b0-inc20-10t__rf-hard-router-mlp_vs_rf-hard-router-attention__s1993__amp__5464133.zip` | full session (with .pt) | `9d1ef3b473b9` |
| C1 | `cub200__b0-inc20-10t__rf-hard-no-qr_vs_rf-hard-spectral-only__s1993__fp32__5464133.zip` | full session (with .pt) | `25bd13aa5d5d` |
| C2 | `cub200__b0-inc20-10t__c3a-no-detach_vs_rf-soft__s1993__fp32__5464133.zip` | full session (with .pt) | `bcd2ad6e3767` |
| K3 | `inr__b0-inc20-10t__c3a-rf-hard__s1994-1995__amp__5464133.zip` | full session (with .pt) | `bad362f65ff5` |
| R5 | `inr__b0-inc20-10t__rf-hard-router-proto-cosine__s1994-1995__amp__5464133.zip` | full session (with .pt) | `7c7b24341ac9` |
| R6 | `inr__b0-inc20-10t__rf-hard-router-mlp__s1994-1995__amp__5464133.zip` | full session (with .pt) | `ba80929f9199` |
| V1 | `vtab__b0-inc10-5t__base-ta_vs_c3a-rf-hard__s1993-1994-1995__fp32__5464133.zip` | full session (with .pt) | `2c9c6de32be3` |
| F1 | `cifar100__b0-inc10-10t__base-ta_vs_c3a-rf-hard__s1993__amp__5464133.zip` | full session (with .pt) | `803b793900aa` |
| F2 | `cifar100__b0-inc10-10t__base-ta__s1994-1995__amp__5464133.zip` | full session (with .pt) | `4fa43d2b0ad6` |
| F3 | `cifar100__b0-inc10-10t__c3a-rf-hard__s1994-1995__amp__5464133.zip` | full session (with .pt) | `b0abc6a53a80` |
| E1 | `inr__b0-inc20-10t__c3a-rf-hard-soft-eval__s1993-1994-1995__amp__5464133.zip` | logs and eval only | `ffe7a6d9b04d` |
| E1 | `cub200__b0-inc20-10t__c3a-rf-hard-soft-eval__s1993__fp32__5464133.zip` | logs and eval only | `a68203c3b78c` |
| K4 | `cub200__b0-inc20-10t__base-ta__s1993__fp32__5464133.zip` | full session (with .pt) | `e3b901ba6fba` |
| L1 | `cifar100__b50-inc10-6t__b50-base-ta_vs_b50-rf-hard__s1993__amp__5464133.zip` | full session (with .pt) | `aec11233a107` |
| L2 | `cub200__b40-inc40-5t__b40-base-ta_vs_b40-rf-hard__s1993__fp32__5464133.zip` | full session (with .pt) | `7f587ea73092` |
| S1 | `cub200__b0-inc20-10t__rf-hard-rank2_vs_rf-hard-rank8__s1993__fp32__5464133.zip` | full session (with .pt) | `a5c1b118db36` |
| S2 | `cub200__b0-inc20-10t__rf-hard-taylor2_vs_rf-hard-taylor3__s1993__fp32__5464133.zip` | full session (with .pt) | `4f1d056c3ad3` |
| S3 | `cub200__b0-inc20-10t__rf-hard-qubits2_vs_rf-hard-qubits4__s1993__fp32__5464133.zip` | full session (with .pt) | `67eb5bf52b99` |
| A1 | `cub200__b0-inc20-10t__base-ta_vs_c3a-rf-hard__s1993__amp__5464133.zip` | full session (with .pt) | `8383b5ca0c21` |
| N1 | `cub200__b0-inc20-10t__rf-hard-2bit-qat_vs_rf-hard-dynamic-k__s1993__fp32__5464133.zip` | full session (with .pt) | `61e381073ee2` |
| N2 | `cub200__b0-inc20-10t__base-no-ca_vs_rf-hard-no-ca__s1993__fp32__5464133.zip` | full session (with .pt) | `1c0ba66edd75` |
| L3 | `cifar100__b0-inc5-20t__b0inc5-base-ta_vs_b0inc5-rf-hard__s1993__amp__5464133.zip` | full session (with .pt) | `18ecd3a4e98d` |
| L4 | `cifar100__b0-inc5-20t__b0inc5-base-ta_vs_b0inc5-rf-hard__s1994-1995__amp__5464133.zip` | full session (with .pt) | `852af2eaab51` |
| K5 | `ina__b0-inc10-20t__c3a-rf-hard__s1993-1994-1995__fp32__5464133.zip` | full session (with .pt) | `c33bc12c426a` |
| R7 | `ina__b0-inc10-20t__rf-hard-router-proto-cosine__s1993-1994-1995__fp32__5464133.zip` | full session (with .pt) | `dd6b1725edb0` |

In these names `base-no-ca` is `qkd_paper_kaggle` (Baseline-TA without CA) and
`c3a-rf-hard-soft-eval` is E1. The checkpoints leave out the pretrained ViT weights.

### Kaggle T4 ablation sessions (commit `5464133`)

| Session | Archive | Content | SHA-256 (first 12) |
|---|---|---|---|
| R1 | `inr__b0-inc20-10t__no-qr_vs_no-detach__s1993__amp__5464133.zip` | full session (with .pt) | `964c35e31093` |
| R2 | `inr__b0-inc20-10t__router-quantum-spectral_vs_quantum-proto__s1993__amp__5464133.zip` | full session (with .pt) | `3525d6402c8d` |
| R3 | `inr__b0-inc20-10t__router-proto-cosine_vs_linear__s1993__amp__5464133.zip` | full session (with .pt) | `f9af5dac9764` |
| R4 | `inr__b0-inc20-10t__router-mlp_vs_attention__s1993__amp__5464133.zip` | full session (with .pt) | `bb8b6d128bed` |
| C1 | `cub200__b0-inc20-10t__no-qr_vs_spectral-only__s1993__fp32__5464133.zip` | full session (with .pt) | `89f8515bec35` |
| C2 | `cub200__b0-inc20-10t__no-detach_vs_rf-soft__s1993__fp32__5464133.zip` | full session (with .pt) | `367a02e06d77` |

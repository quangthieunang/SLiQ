# Benchmark results ledger

Every 10-task and 20-task run whose logs were kept, plus the 4-task CUB-200
screening runs. Values are read from the run files (`metrics_seed*.json`,
`train.log`, `eval_5modes*.json`, `benchmark.txt`, `run_meta.json`); nothing is
estimated. **`N/A`** means the value is not in the files that were kept.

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
  task, after the last task. Chance is 10% for 10 tasks and 5% for 20 tasks.
- `±` is the sample standard deviation over seeds (`ddof = 1`).
- `oracle` uses the true task identity, so it is an upper bound for routing and
  not a valid CIL result.
- Latency comes from `benchmark.txt`, measured after training with one job on the
  GPU (`argmax_fast_path` on for C3a). ImageNet-R ran with AMP and the other two
  datasets in FP32, so compare latency within a dataset only.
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

Paired difference, C3a rf-hard − Baseline-TA (same seed, same split):

| Benchmark | ΔA_B s1993 | ΔA_B s1994 | ΔA_B s1995 | ΔA_B mean | p (paired t) | ΔĀ mean | ΔF mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| CUB-200 B0-Inc20 (10 tasks) | +0.28 | +0.13 | +0.25 | +0.22 ± 0.08 | 0.041 | -0.05 ± 0.04 | -0.27 ± 0.17 |
| ImageNet-R B0-Inc20 (10 tasks) | +1.89 | +0.46 | +0.67 | +1.01 ± 0.77 | 0.152 | +0.74 ± 0.79 | -0.69 ± 0.14 |
| ImageNet-A B0-Inc10 (20 tasks) | +1.46 | +2.40 | +2.13 | +2.00 ± 0.48 | 0.019 | +1.59 ± 0.90 | -0.33 ± 0.42 |

Cost after the last task (mean over the three seeds):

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

The ImageNet-R runs other than `Baseline-TA` and `C3a rf-hard`, the CUB-200
`Baseline-legacy` and `C3a soft` runs, and the 4-task runs have no archive; only
their extracted result folders were kept.

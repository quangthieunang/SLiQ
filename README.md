# SLiQ

Research repository that extends **Quantum-Gated Task-interaction Knowledge
Distillation (QKD, CVPR 2026)** for exemplar-free, pre-trained model-based
class-incremental learning (CIL) on a frozen `ViT-B/16-IN21K`. It adds two
parameter-efficient, quantum-inspired branches on top of the released QKD code:

1. **QuanTA branch**: a high-rank tensor-circuit adapter (`768 = 8 × 8 × 12`).
2. **Quantum-PEFT branch** (main line): a low-rank Stiefel (orthogonal) adapter,
   a 71-parameter SVD-free quantum router, single-pass Lie-algebra fusion of
   task adapters, and optional 1–2 bit compression of the frozen adapter history.

**Headline result (3 seeds, 3 benchmarks).** Against the QKD baseline with the same
classifier alignment, the best C3a variant (**C3a rf-hard**) gains 2.00 points of
final accuracy on ImageNet-A (58.38% vs 56.38%) and 1.01 points on ImageNet-R
(78.28% vs 77.28%, not statistically significant), and is on par on CUB-200
(89.38% vs 89.16%). It uses 16.1× fewer adapter parameters and 65.2× fewer router
parameters, and single-image inference is 4.2–9.8× faster. On CUB-200 both methods
stay below the accuracy reported in the QKD paper (90.12%). See
[Verified results](#verified-results).

Every new component is switched on by an explicit JSON flag. With all new flags
at their defaults, the released baseline configs (`exps/*/quan_adapter.json`)
behave as in the original code.

## Overview: what is new compared with the released QKD

| Area | Component | Flag(s) | What it does |
|---|---|---|---|
| Adapter | QuanTA tensor adapter | `adapter_type="quanta"` | Mixes the 768-d feature with small gates acting on pairs of axes of an `8 × 8 × 12` tensor; starts as an exact no-op (`T(x) − S(x)`, `S` a frozen copy of `T`). |
| Adapter | Stiefel-Taylor SVD adapter | `adapter_type="stiefel_taylor"` | Learns an update `U diag(λ) Vᵀ` (`K = 8`) whose orthogonal bases come from a truncated Taylor map (order `P = 4` in the CUB configs) of a rank-`K' = 4` Lie generator. `λ = 0` at start, and no `768 × 768` matrix is ever built. |
| Adapter | QR re-orthonormalisation | `stiefel_qr_reorth` | A thin QR step after the Taylor map, with column signs locked by `sign(diag(R))`, keeps the bases orthonormal (max error ≈ 7 × 10⁻⁷ after 10 tasks). |
| Optimizer | `CompositeOptimizer` | `stiefel_lr`, `stiefel_wd`, `stiefel_B_lr_mult`, `qgtm_lr` | Keeps the baseline SGD for the classifier head and uses a separate AdamW for `λ`, the router and the Lie coordinates `B` (learning rate scaled by `stiefel_B_lr_mult`), all under one scheduler. |
| Router | SVD-free QGTM | `use_svd_free_qgtm` | Scores each old task by how much a feature lies in that task's cached orthogonal bases (sign-invariant, no truncated SVD at run time); a 3-qubit, 3-layer circuit read out with local Pauli-Z expectations turns the scores into routing weights. |
| Router | Router upgrades | `router_center_features`, `router_fix_spectral`, `router_use_proto_affinity`, `router_learnable_temp`, `router_init_temp` | Centres features on the mean of learned classes, uses squared-energy spectral weights on both the `U` and `V` sides, adds affinity to stored class prototypes, and learns the softmax temperature `τ`. With all upgrades the router has **71 parameters** (4,632 in the baseline QKD router). |
| Router | Router alignment | `router_alignment`, `router_align_*` | After each task, fits only the router to task identity on Gaussian samples of stored class statistics (exemplar-free, no ViT pass). `τ` is reset to `router_init_temp` at the start of every alignment, so it no longer gets stuck at its lower clamp. An entropy sparsity term replaces the constant `‖α‖₁`. |
| Distillation / inference | Lie-algebra fusion | `use_lie_algebra_fusion`, `use_lie_fusion_eval`, `lie_detach_alpha` | Mixes the old tasks' Lie generators with the routing weights into one fused adapter, so the KD teacher (training) and the prediction (eval) take a single pass whatever the number of tasks. `lie_detach_alpha` stops the KD gradient into the routing weights. |
| Inference | Hard routing | `inference_routing="argmax"` | Uses only the top-1 task adapter instead of the soft mixture, which removes cross-adapter mixing noise. |
| Storage | Adaptive 1–2 bit loading | `use_adaptive_bit_loading`, `quant_*`, `zero_bit_mode` | Quantises the Lie coordinates of frozen tasks group-wise (QAT or post-task) and packs them into real `uint8` storage; `λ` stays in float. |
| Storage | Dynamic intrinsic rank | `use_dynamic_k`, `dynamic_k_*` | Chooses `K'` per task from a spectral-energy probe. **Off by default and not recommended** (see limitations). |
| Training | Classifier-alignment (CA) fix | `classifier_alignment`, `ca_feature_source` | With `paper_qkd`, class statistics are taken from the adapter that was just trained (not from the newly added zero-initialised one), and alignment updates only the classifier head (not the router). `"legacy"` keeps the old path. |
| Engineering | FP16 AMP | `use_amp` / `--amp` | Autocast + `GradScaler`; the numerically sensitive Taylor, QR, circuit and quantisation code runs in FP32 (`fp32_region`). |
| Tooling | Full checkpoints, eval, benchmark, Kaggle | `save_final_checkpoint`, `scripts/` | `save_full_checkpoint` / `load_full_checkpoint` restore the per-task buffers and check metadata; scripts for 5-mode checkpoint evaluation, latency benchmarking, CUB preparation and a Kaggle 2× T4 launcher. |

The paper-style QKD path is selected with `method_variant="paper_qkd"` (SVD
task bank, differentiable quantum circuit, weighted task-interaction KD,
sparsity term); all Quantum-PEFT flags require it.
`method_variant="anchor_router"` (released code) remains the default.

## Repository structure

```text
main.py                     CLI entry point (--config, --exp, --output-dir, --amp, --data-path, --max-tasks)
trainer.py                  Multi-seed CIL loop, accuracy matrix, forgetting, run-folder outputs
requirements.txt            Python dependencies
backbone/
├── vit_quan_adapter.py     ViT-B/16 integration, adapter list, Lie-fusion forward, full checkpoints
├── paper_qkd.py            Paper QKD: task bank, quantum circuit, QGTM, weighted KD, sparsity
├── quanta_adapter.py       QuanTA two-axis tensor adapter
├── stiefel_adapter.py      Stiefel-Taylor map and adapter, QR re-orth, Lie fusion pool, compressed adapter
├── svd_free_qgtm.py        SVD-free QGTM router and its optional upgrades
├── lie_quantizer.py        Adaptive 1-2 bit quantiser and uint8 PackedLieTensor
├── amp_utils.py            fp32_region guards for AMP
├── task_identifiers.py     Classical anchor-router controls (cosine, MLP, attention, RBF)
└── linears.py              Classifier heads
models/
├── base.py                 BaseLearner evaluation utilities
└── quan_adapter.py         Learner: training, CompositeOptimizer, KD, router and classifier alignment
utils/
├── inc_net.py              Backbone factory; maps JSON flags to the backbone config
├── data.py                 Dataset definitions (CUB path resolution)
├── data_manager.py         Class order and incremental splits
├── factory.py              Model factory
└── toolkit.py              Metrics and count_parameters_breakdown()
exps/
├── cub/                    CUB-200 B0-Inc20: released baseline, paper QKD, QuanTA, Stiefel-Taylor,
│                           and the 10-task Kaggle configs (qkd_paper_ca_kaggle, stiefel_c3a_{fp32,2bit}_kaggle)
├── cifar/                  CIFAR-100 B0-Inc10: baseline and Stiefel-Taylor / SVD-free QGTM / Lie-fusion / 1-2 bit configs
└── {ina,inr,omni,vtab}/    Released baseline configs
scripts/
├── eval_checkpoint.py      Evaluate a finished run under several routing modes
├── benchmark_checkpoints.py  Post-training latency (ms/img) and peak VRAM
├── gpu_smoke_test.py       One real training step: VRAM and step time (FP32 / AMP)
├── prefetch_pretrained.py  Download / verify the ViT-B/16-IN21K checkpoint once
├── prepare_cub_kaggle.py   Build the CUB train/test ImageFolder layout with symlinks
├── kaggle_run_cub_t4x2.sh  Run two experiments in parallel on Kaggle 2× T4
└── common.py               Shared helpers for the scripts
tests/                      CPU unit tests (unittest)
results/                    Compact CSV summaries of reported runs
docs/                       Benchmark ledger, experiment report and QuanTA-QKD handoff notes
```

## Installation and data

### Environment

Python ≥ 3.10 and PyTorch ≥ 2.0. The CPU test suite was last run with Python
3.13, PyTorch 2.13 (CUDA 12.6) and timm 1.0.32. **Training needs a CUDA GPU**
(the learner calls `torch.cuda` APIs for timing and memory statistics).

```bash
# install the PyTorch wheel that matches your CUDA version first, e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Pretrained backbone

The backbone looks for
`/pretrains/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz`, then
falls back to `$TORCH_HOME/hub/checkpoints/` (default
`~/.cache/torch/hub/checkpoints/`). The JSON key `pretrained_checkpoint`
overrides the path. To fetch and verify it once:

```bash
python scripts/prefetch_pretrained.py
```

### CUB-200-2011

CUB is read as an ImageFolder with `train/` and `test/` sub-folders:

```text
<cub_root>/
├── train/<class_name>/*.jpg
└── test/<class_name>/*.jpg
```

The root is resolved in this order: `--data-path` (or JSON `data_path`) >
environment variable `CUB_DATA_DIR` > `/datasets/cub`.

`scripts/prepare_cub_kaggle.py` builds this layout with symlinks (no copy). It
recognises, under `--input-dir`, either the original `CUB_200_2011` release
(`images/`, `images.txt`, `image_class_labels.txt`, `train_test_split.txt`) or an
already split `train/` + `test/` tree; `--download` fetches the official tarball
if neither is found.

```bash
python scripts/prepare_cub_kaggle.py --input-dir /path/to/cub_source --output-dir /path/to/cub
export CUB_DATA_DIR=/path/to/cub   # or pass --data-path /path/to/cub
```

### CIFAR-100 and other benchmarks

CIFAR-100 is downloaded by torchvision into `/datasets`. ImageNet-R,
ImageNet-A, VTAB and OmniBenchmark use the hard-coded folders under
`/datasets/...` from the released code. `--data-path` and `CUB_DATA_DIR` apply
to CUB only.

## Quick start

Run everything from the repository root.

### Unit tests (CPU)

```bash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -p "test_*.py" -v
```

Current state: 132 tests, all passing; 2 Kaggle-notebook checks are skipped when
the notebook is not next to the repository.

### Training (CUB-200, 10 tasks)

```bash
# QKD baseline (bottleneck adapter + paper QKD router) with classifier alignment
python main.py --config exps/cub/qkd_paper_ca_kaggle.json --data-path /path/to/cub \
    --output-dir outputs/qkd_paper_ca_kaggle

# main recipe C3a: Stiefel-Taylor + QR + upgraded SVD-free QGTM + router alignment
# + Lie fusion (detached alpha) + CA, FP32 history
python main.py --config exps/cub/stiefel_c3a_fp32_kaggle.json --data-path /path/to/cub \
    --output-dir outputs/stiefel_c3a_fp32_kaggle

# same recipe with a 2-bit packed history (not yet verified at 10 tasks)
python main.py --config exps/cub/stiefel_c3a_2bit_kaggle.json --data-path /path/to/cub \
    --output-dir outputs/stiefel_c3a_2bit_kaggle

# short smoke run: first 2 tasks only, FP16 autocast
python main.py --config exps/cub/stiefel_c3a_fp32_kaggle.json --data-path /path/to/cub \
    --output-dir outputs/smoke_c3a --max-tasks 2 --amp
```

`--output-dir` writes `train.log`, `metrics_seed<seed>.json` and
`final_seed<seed>.pt` into one folder (without it, logs go to
`logs/<model>/<exp>/<dataset>/<init_cls>/<increment>/`). `--amp` sets
`use_amp=true`; `--max-tasks N` sets `max_tasks_to_run=N`. The released
baseline is still `python main.py --config exps/cub/quan_adapter.json --exp baseline_cub`.

### Evaluating a finished run

`scripts/eval_checkpoint.py` rebuilds the model from a run folder and evaluates
the learned classes under several inference modes, which separates routing
errors from adapter quality:

| Mode | Routing weights |
|---|---|
| `as_trained` | learned weights, settings of the run (Lie fusion on for C3a) |
| `argmax` | learned weights, hard choice of the top-1 task |
| `uniform` | equal weight `1/T` for every task |
| `oracle` | one-hot on the true task (upper bound for routing, not a valid CIL result) |
| `backbone_only` | no adapter (frozen ViT + trained head) |

Variants with Lie fusion forced on or off are also available: `lie_off_weighted`,
`lie_off_argmax`, `lie_off_uniform`, `oracle_lie_off`, `oracle_lie_on`.

```bash
python scripts/eval_checkpoint.py outputs/stiefel_c3a_fp32_kaggle --data-path /path/to/cub \
    --modes as_trained,argmax,uniform,oracle,backbone_only
```

Results go to `<run_dir>/eval_modes_seed<seed>.json` (or `--out`).

### Kaggle 2× T4, latency and VRAM

```bash
# one experiment per GPU; needs CUB prepared under $CUB_DATA_DIR
#   --pair main (default): GPU0 qkd_paper_ca_kaggle.json, GPU1 stiefel_c3a_fp32_kaggle.json
#   --pair 2bit:           GPU0 stiefel_c3a_fp32_kaggle.json, GPU1 stiefel_c3a_2bit_kaggle.json
bash scripts/kaggle_run_cub_t4x2.sh [--amp] [--pair main|2bit|legacy] [CFG_GPU0] [CFG_GPU1]

# batch-1 (ms/img) and batch-N latency of saved runs; run when the GPU is idle
python scripts/benchmark_checkpoints.py outputs/qkd_paper_ca_kaggle outputs/stiefel_c3a_fp32_kaggle

# one real training step: peak VRAM and step time in FP32 and AMP
python scripts/gpu_smoke_test.py --config exps/cub/stiefel_c3a_fp32_kaggle.json --modes fp32,amp
```

After both jobs finish, the Kaggle launcher runs `benchmark_checkpoints.py`
sequentially on GPU0 and writes `$OUT_ROOT/benchmark.txt` (`BENCH=0` skips it).
Setting `"benchmark_inference": true` in a config also logs batch-1 latency,
throughput and peak inference memory after each task.

## Key configuration flags

Flags read by `utils/inc_net.py` and `models/quan_adapter.py`. Defaults
reproduce the original behaviour; the last column gives the value in
`exps/cub/stiefel_c3a_fp32_kaggle.json`.

| Flag | Default | Meaning | C3a |
|---|---|---|---|
| `method_variant` | `"anchor_router"` | `"paper_qkd"` enables the paper-style QKD path required by every Quantum-PEFT flag. | `"paper_qkd"` |
| `adapter_type` | `"bottleneck"` | `"quanta"` or `"stiefel_taylor"`. | `"stiefel_taylor"` |
| `stiefel_rank` | `8` | Basis rank `K`. | `8` |
| `stiefel_intrinsic_rank` | `4` | Lie generator rank `K'`. | `4` |
| `taylor_order` | `3` | Taylor order `P`. | `4` |
| `stiefel_qr_reorth` | `false` | Thin QR with sign-locked columns after the Taylor map. | `true` |
| `use_svd_free_qgtm` | `false` | SVD-free QGTM router (requires `stiefel_taylor` and `paper_qkd`). | `true` |
| `router_center_features` | `false` | Centre features on the mean of learned class means. | `true` |
| `router_fix_spectral` | `false` | Squared-energy weights and averaged `U`/`V` projections. | `true` |
| `router_use_proto_affinity` | `false` | Add affinity to stored class prototypes as router inputs. | `true` |
| `router_learnable_temp` | `false` | Learn `τ` (initial `router_init_temp`, default `0.1`, clamped to `[0.02, 2]`). | `true` |
| `router_alignment` | `false` | Router-only alignment after each task (`router_align_epochs` 10, `router_align_lr` 0.01, `router_align_samples_per_class` 16). | `true` |
| `router_freeze_in_adapter_training` | `false` | Keep the aligned router fixed while the next adapter trains (requires `router_alignment`). With `lie_detach_alpha` the router would otherwise receive only the entropy gradient, which undoes the alignment. | `false` (`true` in `exps/inr/stiefel_c3a_fp32_argmax_rf_kaggle.json`, experimental) |
| `use_lie_algebra_fusion` | `false` | Single-pass fused KD teacher (supports `training_routing="historical_only"` only). | `true` |
| `use_lie_fusion_eval` | `false` | Single-pass fused adapter at evaluation. | `true` |
| `lie_detach_alpha` | `false` | Stop the KD gradient into the routing weights. | `true` |
| `teacher_routing` | `"soft"` | KD teacher in training: `"soft"` Lie-fuses the old adapters with `α`; `"argmax"` uses the router's top-1 frozen adapter, as `inference_routing="argmax"` does (requires `use_lie_algebra_fusion` and `router_freeze_in_adapter_training`). | `"soft"` (`"argmax"` in `exps/{cub,inr,ina}/stiefel_c3a_fp32_argmax_rf_hard_kaggle.json`, the C3a rf-hard recipe) |
| `inference_routing` | `"weighted_fusion"` | `"argmax"` uses only the top-1 task adapter. | `"weighted_fusion"` |
| `use_adaptive_bit_loading` | `false` | 1–2 bit packed history (`quant_bits` 2, `quant_mode` `"qat"` or `"post_task"`). | `false` (`true` in the 2-bit config) |
| `use_dynamic_k` | `false` | Per-task `K'` selection (experimental; keep `false`). | `false` |
| `classifier_alignment` | `true` | Gaussian-replay alignment of the classifier head after each task. | `true` |
| `ca_feature_source` | `"auto"` | `"trained_adapter"` or `"legacy"`; `auto` picks `trained_adapter` for `paper_qkd`. | `"trained_adapter"` |
| `use_amp` | `false` | FP16 autocast (same as `--amp`). | `false` |

Other optimizer settings of C3a: `stiefel_lr` 0.01, `stiefel_wd` 0.0,
`stiefel_B_lr_mult` 0.5. The baseline config `qkd_paper_ca_kaggle.json` uses the
same QKD/CA hyperparameters with the bottleneck adapter and
`ca_feature_source="trained_adapter"`, the CA source C3a uses. Baseline runs up to
commit `08092c1`, including the earlier seed-1993 run below, used `"legacy"`; the
3-seed comparison uses `"trained_adapter"` for both methods.

## Verified results

### Three benchmarks, seeds 1993/1994/1995

Both methods use the same splits, seeds and classifier-alignment source, so the
comparison is paired. **Baseline** is the QKD baseline with classifier alignment;
**C3a rf-hard** is C3a with `argmax` inference, a router that stays frozen while
adapters train, and a hard top-1 KD teacher. Values are top-1 accuracy (%), mean ±
sample standard deviation over three seeds.

| Benchmark | Method | Final acc. (A_B) | Average acc. (Ā) | Forgetting | Routing acc. |
|---|---|---:|---:|---:|---:|
| CUB-200 B0-Inc20, 10 tasks | Baseline | 89.16 ± 0.20 | 92.68 ± 0.61 | 4.42 ± 0.23 | 9.93 ± 1.08 |
| | C3a rf-hard | 89.38 ± 0.13 | 92.64 ± 0.59 | 4.15 ± 0.37 | 88.40 ± 0.79 |
| | *QKD paper* | *90.12* | *93.54* | — | — |
| ImageNet-R B0-Inc20, 10 tasks | Baseline | 77.28 ± 0.36 | 82.31 ± 0.22 | 4.85 ± 0.58 | 10.24 ± 0.75 |
| | C3a rf-hard | **78.28 ± 0.82** | **83.04 ± 0.73** | 4.16 ± 0.50 | 77.31 ± 0.65 |
| | *QKD paper* † | *77.67* | *81.79* | — | — |
| ImageNet-A B0-Inc10, 20 tasks | Baseline | 56.38 ± 0.62 | 66.08 ± 2.64 | 10.46 ± 0.20 | 4.44 ± 1.10 |
| | C3a rf-hard | **58.38 ± 0.73** | **67.66 ± 2.70** | 10.13 ± 0.39 | 55.20 ± 1.80 |
| | *QKD paper* † | *55.56* | *65.77* | — | — |

† Our ImageNet-R and ImageNet-A splits are 80/20 random splits, so the paper values
on these two datasets are only indicative.

| Benchmark | ΔA_B per seed (1993 / 1994 / 1995) | ΔA_B mean | Paired t-test |
|---|---|---:|---:|
| CUB-200 | +0.28 / +0.13 / +0.25 | +0.22 ± 0.08 | p = 0.041 |
| ImageNet-R | +1.89 / +0.46 / +0.67 | +1.01 ± 0.77 | p = 0.152 |
| ImageNet-A | +1.46 / +2.40 / +2.13 | +2.00 ± 0.48 | p = 0.019 |

- **Accuracy.** C3a rf-hard has the higher final accuracy on every seed of all three
  benchmarks. The gain is clear on ImageNet-A. On ImageNet-R it is not significant
  with three seeds. On CUB-200 it is about 13 of 5,794 test images and average
  accuracy does not improve, so treat CUB-200 as a tie.
- **Routing.** The baseline router stays at chance level (10% for 10 tasks, 5% for
  20 tasks), while the C3a router finds the right task for 55–88% of test images.

| Cost after the last task (3-seed mean) | CUB-200: Baseline → C3a | ImageNet-R: Baseline → C3a | ImageNet-A: Baseline → C3a |
|---|---:|---:|---:|
| Adapter parameters, all tasks | 11,896,320 → 738,240 (16.1×) | 11,896,320 → 738,240 (16.1×) | 23,792,640 → 1,476,480 (16.1×) |
| Router parameters | 4,632 → 71 (65.2×) | 4,632 → 71 (65.2×) | 4,632 → 71 (65.2×) |
| Latency, batch 1 (ms/img) | 181.8 → 39.7 (4.58×) | 146.9 → 35.2 (4.18×) | 375.3 → 38.3 (9.80×) |
| Latency, batch 32 (ms/batch) | 4,429 → 854 (5.19×) | 1,255 → 259 (4.85×) | 8,846 → 832 (10.63×) |
| Training time, all tasks (h) | 2.90 → 1.77 (1.63×) | 3.65 → 2.56 (1.43×) | 5.21 → 1.87 (2.79×) |
| Peak training VRAM (GB) | 3.27 → 3.11 | 1.80 → 1.67 | 3.49 → 3.14 |

ImageNet-R ran with AMP and batch size 16, the other two in FP32 with batch size 32,
so compare cost within a benchmark only. Training time leaves out evaluation and is
approximate, because most sessions ran two jobs on one machine.

Configs: `exps/{cub,inr,ina}/stiefel_c3a_fp32_argmax_rf_hard_kaggle.json` for C3a
rf-hard; `exps/cub/qkd_paper_ca_ta_kaggle.json`, `exps/inr/qkd_paper_ca_ta_s{1993,1994,1995}_kaggle.json` and `exps/ina/qkd_paper_ca_kaggle.json` for the baseline. Commits: `f57efe3` (CUB-200), `9d21778`
(ImageNet-R baseline), `d6d176b` (ImageNet-R C3a), `53277ae` (ImageNet-A).

Per-seed results, all 5 inference modes, accuracy after every task and the older C3a
variants are in [docs/BENCHMARK_RESULTS.md](docs/BENCHMARK_RESULTS.md).

### Earlier run: CUB-200, 10 tasks, seed 1993, commit `4c57270`

This run compares C3a with soft fusion against the baseline with the `"legacy"`
classifier-alignment source. The 3-seed comparison above replaces it. Its 5-mode
evaluation files were not kept, so the mode columns of Table A can no longer be
re-checked against raw files.

Both runs were trained at the same time on Kaggle 2× T4 (one GPU each, FP32,
20 epochs per task) with `kaggle_run_cub_t4x2.sh --pair main`. Numbers are
top-1 accuracy (%) read from `train.log`, `metrics_seed1993.json` and
`scripts/eval_checkpoint.py` on the final checkpoints. Routing accuracy is the
share of test images whose top routing weight is on the true task (10% is
chance at `T = 10`).

**Table A: accuracy and 5-mode evaluation at the last task (T9)**

| Run | Avg Acc | Final Acc | `as_trained` | `argmax` | `uniform` | `oracle`* | `backbone_only` | Forgetting | Routing T9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline + CA (`qkd_paper_ca_kaggle`) | 92.91 | 89.18 | 89.14 | 89.14 | — | 89.23 | 89.16 | 3.57 | 10.70 |
| C3a FP32 (`stiefel_c3a_fp32_kaggle`) | 92.90 | 89.01 | 88.99 | **89.35** | 88.18 | 90.46 | 87.66 | 4.28 | **88.68** |

\* `oracle` uses the true task identity at test time; it is an upper bound for
routing, not a valid CIL result.

- Accuracy is on par with the baseline (final 89.01 vs 89.18). Evaluated with
  hard `argmax` routing, the same C3a checkpoint reaches 89.35, ahead of the
  baseline's 89.14 under the same protocol, without retraining.
- In C3a the adapters and the router contribute: `as_trained − backbone_only =
  +1.33` points, against `−0.02` for the baseline, whose router stays at chance.
- Soft Lie fusion loses 0.36 points to `argmax` at T9, and a perfect router
  (`oracle`) would add about 1.5 points, so routing is the remaining bottleneck.

**Table B: parameters, speed and geometry after 10 tasks**

| Item | Baseline + CA | C3a FP32 | Ratio |
|---|---:|---:|---:|
| Adapter parameters, 10 tasks | 11,896,320 | 738,240 nominal / 735,840 effective | 16.1× fewer |
| Router parameters | 4,632 | 71 | 65.2× fewer |
| Adapter weights, FP32 (`adapter_storage_fp32_kb`) | 46,470 KiB | 2,884 KiB | 16.1× smaller |
| Adapter memory in the checkpoint, incl. fusion pool and `factor_U/V/lam` caches | 45.4 MiB | 11.9 MiB | 3.8× smaller |
| Adapter training time per task, T0 → T9 | 302 → 1,639 s (grows linearly) | 303 s at T0, then 621–626 s (constant) | — |
| Total training time / job wall-clock | 2.94 h / 5h27m | 1.79 h / 2h35m | 1.64× / ~2.1× faster |
| Inference latency at `T = 10`, batch 1 † | 185.0 ms/img | 84.8 ms/img | 2.18× faster |
| Inference latency at `T = 10`, batch 32 † | 4,342 ms/batch | 840 ms/batch | 5.17× faster |
| Peak training VRAM, T0 → T9 | 2.98 → 3.66 GB | 2.96 → 3.86 GB | +0.2 GB for C3a |
| Full checkpoint size (`final_seed1993.pt`) | 526 MB | 911 MB | see limitations |

† Logged in `train.log` (`benchmark_inference`) while both jobs shared the
machine; indicative only. The sequential `benchmark.txt` from the launcher was
not recovered for this run.

Geometry of C3a after 10 tasks × 12 layers: max ‖UᵀU − I‖_F = 7.6 × 10⁻⁷ and
max ‖VᵀV − I‖_F = 7.2 × 10⁻⁷; the learned router temperature stays in
`τ ∈ [0.0985, 0.1284]` (never at the 0.02 clamp), with no collapse onto the
latest task.

### Screening runs (CUB-200, first 4 tasks)

Used to select the recipe before the 10-task runs (local GPU, FP32):

- **C3a vs the QKD baseline with CA (Run A), seeds 1993/1994/1995:** final
  accuracy 93.58 ± 0.79 vs 93.56 ± 0.66 (equal within noise). The C3a 4-task
  runs predate the `τ` reset of commit `4c57270`.
- **Ablation path (seed 1993):** adding QR re-orthonormalisation, the router
  upgrades, router alignment, prototype affinity and `lie_detach_alpha` raised
  routing accuracy from 22.8% (about chance) to 93.8% and final accuracy from
  92.00 to 94.39. `lie_detach_alpha` also lowered peak training VRAM from 5.7 GB
  to 3.3 GB.
- **2-bit history (seed 1993, after the `τ` reset):** final accuracy 94.35, with
  a history about 13.6× smaller than FP32.

### Earlier results

- **Released baseline, full 10 tasks:** 92.678% average accuracy over seeds
  1993/1994/1995 (forgetting 3.295).
- **QuanTA vs bottleneck, first 3 tasks, seeds 1993/1994/1995, uniform router,
  classifier alignment off:** average accuracy 92.687 vs 91.134 (+1.552).
  Forgetting was not consistently lower.

Per-seed tables are in [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md)
and [results/cub_3task_summary.csv](results/cub_3task_summary.csv).

## Known limitations

- **Scope.** The fair comparison covers three seeds on CUB-200, ImageNet-R and
  ImageNet-A. CIFAR-100, VTAB and OmniBenchmark have not been run with the new
  components. On ImageNet-R the accuracy gain is not statistically significant, and
  on CUB-200 both methods are below the QKD paper (89.38 and 89.16 vs 90.12).
- **Routing is still the main accuracy gap.** A perfect router (`oracle`) would
  raise C3a rf-hard to 90.89 on CUB-200, 84.32 on ImageNet-R and 61.69 on
  ImageNet-A.
- **CA covariance storage.** The classifier-alignment covariances
  (`cls_cov` + `ref_cls_cov`, about 900 MiB in C3a) dominate the full checkpoint
  (911 MB vs 526 MB) and are the likely cause of the +0.2 GB peak VRAM; they
  outweigh the adapter-storage savings.
- **2-bit history at 10 tasks is not verified.** `stiefel_c3a_2bit_kaggle.json`
  (`--pair 2bit`) has only been run on the 4-task screening, not at 10 tasks.
- **Dynamic `K'`.** `use_dynamic_k` tends to saturate at `K' = 1` (in an older
  10-task run routing then fell to chance and accuracy collapsed). Keep it off
  and use a fixed `stiefel_intrinsic_rank = 4`. The older
  `exps/{cub,cifar}/stiefel_taylor_full_*.json` configs still enable it and do
  not include the QR, router or CA-fix settings; use the `*_c3a_*_kaggle.json`
  configs instead.
- **CUDA only.** `main.py` needs a CUDA GPU, because the learner calls
  `torch.cuda` memory and timing APIs without a device check.
- **AMP and QuanTA.** Only the ImageNet-R runs used AMP; there is no AMP vs FP32
  comparison on the same benchmark. QuanTA still uses the single baseline optimizer
  (`CompositeOptimizer` applies to `stiefel_taylor` only).

## Collaboration rules

1. Put each new hypothesis in a dedicated branch (e.g., `exp/<short-name>` or a contributor branch).
2. Keep a committed JSON config for every reported run.
3. Record per-seed metrics in `results/*.csv`.
4. Label unverified or diagnostic work clearly as experimental.
5. Never commit datasets, environments, checkpoints, raw caches, Kaggle training notebooks or large logs.
6. Merge into `main` only after CPU tests and at least one smoke run pass.

## Citation and acknowledgements

This repository builds on the released code for:

> Li et al., *Quantum-Gated Task-interaction Knowledge Distillation for
> Pre-trained Model-based Class-Incremental Learning*, CVPR 2026.

The tensor and Stiefel-manifold adapter branches are inspired by:

> Chen et al., *QuanTA: Efficient High-Rank Fine-Tuning of LLMs with
> Quantum-Informed Tensor Adaptation*, NeurIPS 2024. arXiv:2406.00132.

> *Quantum-PEFT: Ultra Parameter-Efficient Fine-Tuning via Quantum-Inspired
> Unitary Transformations*, ICLR 2025. arXiv:2503.05431.

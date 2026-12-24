#!/usr/bin/env python
"""Measure one real epoch of Task 0 and extrapolate the wall time of the full 10-task run.

  python scripts/estimate_kaggle_runtime.py --config exps/inr/qkd_paper_ca_kaggle.json \
      --device cuda:0 --out /kaggle/tmp/estimate/base.json            # AMP as in the config
  python scripts/estimate_kaggle_runtime.py --config ... --no-amp     # force FP32

The probe is the real pipeline (``trainer.train``) with ``epochs=1``, ``max_tasks_to_run=1``,
no checkpoint and no in-loop latency benchmark, writing into a scratch folder.  It reads the
measured Task-0 training throughput (img/s) and peak training VRAM from the probe's train.log.

Extrapolation: the *shape* of a 10-task run (how the epoch time grows once old adapters act
as teachers, eval / classifier-alignment / benchmark overheads) is taken from the real 10-task
CUB-200 runs on Kaggle T4 (FP32, commit 4c57270, seed 1993, results_lan_1):

  baseline QKD + CA (bottleneck)   5.46 h = adapter 2.71 + other train 0.23 + eval 0.88 + bench 1.64
  C3a (stiefel_taylor)             2.59 h = adapter 1.64 + other train 0.15 + eval 0.23 + bench 0.57
  both: Task-0 throughput ~39.7 img/s (batch 32, 5,994 train / 5,794 test images)

  estimate = [ (adapter + other_train) * train_scale + eval * test_scale ] * speed + bench
  speed       = 39.7 / measured Task-0 img/s   (folds in AMP, batch size, data loading, GPU sharing)
  train_scale = train images / 5,994 (ImageNet-R 80/20: ~4.0), test_scale = test images / 5,794
  bench       = in-loop latency benchmark: all tasks (true), last task only ("final"), none (false)

Run the two probes of a pair at the same time (one per GPU) so they share the 4 vCPUs as the
real jobs will.  It is an estimate (+-20 %), not a guarantee.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT  # noqa: E402,F401  (puts the repo on sys.path)

CUB_TRAIN, CUB_TEST = 5994, 5794
# measured 10-task CUB-200 profile on Kaggle T4, FP32 (hours; img/s at Task 0)
PROFILES = {
    "bottleneck": {"thr0": 39.72, "adapter_h": 2.71, "other_train_h": 0.23, "eval_h": 0.88,
                   "bench_h": 1.64, "bench_final_share": 10 / 55},   # bench cost ~ number of adapters
    "stiefel_taylor": {"thr0": 39.64, "adapter_h": 1.64, "other_train_h": 0.15, "eval_h": 0.23,
                       "bench_h": 0.57, "bench_final_share": 1 / 10},  # Lie fusion: one pass per image
}
WARN_HOURS = 10.5


def profile_for(cfg: dict) -> str:
    return "stiefel_taylor" if cfg.get("adapter_type") == "stiefel_taylor" else "bottleneck"


def _bench_factor(mode) -> float | str:
    if isinstance(mode, str):
        m = mode.strip().lower()
        if m == "final":
            return "final"
        return 1.0 if m in ("true", "every", "all") else 0.0
    return 1.0 if (mode is None or mode) else 0.0


def estimate_hours(profile: str, measured_thr: float, n_train: int, n_test: int,
                   benchmark_inference=True) -> dict:
    """Pure arithmetic (unit-tested): returns the estimate and its parts in hours."""
    p = PROFILES[profile]
    if measured_thr <= 0:
        raise ValueError("measured throughput must be > 0")
    speed = p["thr0"] / measured_thr
    train_scale, test_scale = n_train / CUB_TRAIN, n_test / CUB_TEST
    adapter = p["adapter_h"] * train_scale * speed
    other = p["other_train_h"] * train_scale * speed
    evaluation = p["eval_h"] * test_scale * speed
    b = _bench_factor(benchmark_inference)
    bench = p["bench_h"] * speed * (p["bench_final_share"] if b == "final" else b)
    total = adapter + other + evaluation + bench
    return {"profile": profile, "speed_vs_cub_fp32": speed, "train_scale": train_scale,
            "test_scale": test_scale, "adapter_h": adapter, "other_train_h": other,
            "eval_h": evaluation, "bench_h": bench, "total_h": total,
            "over_budget": total > WARN_HOURS}


def count_images(root: str | None) -> tuple[int, int]:
    """(train, test) image counts of an ImageFolder root; ImageNet-R 80/20 defaults otherwise."""
    if root and os.path.isdir(os.path.join(root, "train")):
        n = []
        for split in ("train", "test"):
            base = os.path.join(root, split)
            n.append(sum(len(os.listdir(os.path.join(base, c))) for c in os.listdir(base)
                         if os.path.isdir(os.path.join(base, c))))
        return n[0], n[1]
    return 24000, 6000


def parse_probe_log(path: str) -> dict:
    with open(path, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    thr = re.findall(r"\[ADAPTER TRAINING\] Avg Epoch Time: ([\d.]+)s, Avg Throughput: ([\d.]+) imgs/s", text)
    peak = re.findall(r"Peak Memory \(Training\): ([\d.]+) GB", text)
    if not thr:
        raise RuntimeError(f"no '[ADAPTER TRAINING] ... Avg Throughput' line in {path}")
    return {"epoch_s": float(thr[0][0]), "throughput": float(thr[0][1]),
            "peak_train_gb": float(peak[0]) if peak else None}


def run_probe(cfg_path: str, device: str, amp: bool | None, out_dir: str, data_path: str | None,
              epochs: int = 1) -> dict:
    """``epochs`` > 1 averages the Task-0 throughput over more epochs (small tasks: the first
    epoch's warm-up would otherwise dominate)."""
    import torch
    import trainer
    with open(cfg_path) as f:
        cfg = json.load(f)
    args = dict(cfg)
    args.update({"config": cfg_path, "exp": "estimate", "epochs": int(epochs), "max_tasks_to_run": 1,
                 "benchmark_inference": False, "save_final_checkpoint": False,
                 "output_dir": out_dir, "seed": cfg["seed"][:1]})
    if amp is not None:
        args["use_amp"] = amp
    if data_path:
        args["data_path"] = data_path
    if device.startswith("cuda"):
        idx = device.split(":")[1] if ":" in device else "0"
        if os.environ.get("CUDA_VISIBLE_DEVICES") in (None, ""):
            args["device"] = [idx]
        else:                                   # already pinned by CUDA_VISIBLE_DEVICES
            args["device"] = ["0"]
    else:
        args["device"] = [-1]                   # trainer._set_device: int -1 -> CPU
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    trainer.train(args)
    wall = time.time() - t0
    res = parse_probe_log(os.path.join(out_dir, "train.log"))
    res["task0_wall_s"] = wall
    res["use_amp"] = bool(args.get("use_amp", False))
    res["batch_size"] = args["batch_size"]
    res["epochs"] = int(epochs)
    res["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cuda:0")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--amp", dest="amp", action="store_const", const=True, default=None)
    g.add_argument("--no-amp", dest="amp", action="store_const", const=False)
    ap.add_argument("--data-path", default=None)
    ap.add_argument("--work-dir", default="/kaggle/tmp/estimate")
    ap.add_argument("--epochs", type=int, default=1,
                    help="Task-0 probe epochs (throughput = their mean; >1 for small tasks such as ImageNet-A)")
    ap.add_argument("--out", default=None, help="json result (default: <work-dir>/<config>.json)")
    a = ap.parse_args(argv)

    name = os.path.splitext(os.path.basename(a.config))[0]
    probe_dir = os.path.join(a.work_dir, name + ("" if a.amp is None else ("_amp" if a.amp else "_fp32")))
    with open(a.config) as f:
        cfg = json.load(f)
    if a.epochs < 1:
        ap.error("--epochs must be >= 1")
    probe = run_probe(a.config, a.device, a.amp, probe_dir, a.data_path, a.epochs)
    data_root = a.data_path or cfg.get("data_path") or os.environ.get("IMAGENETR_DATA_DIR")
    n_train, n_test = count_images(data_root)
    est = estimate_hours(profile_for(cfg), probe["throughput"], n_train, n_test,
                         cfg.get("benchmark_inference", True))
    result = {"config": a.config, "probe": probe, "n_train": n_train, "n_test": n_test, "estimate": est}
    out = a.out or os.path.join(a.work_dir, name + ".json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[estimate] {name}: Task-0 {probe['throughput']:.1f} img/s (epoch {probe['epoch_s']:.0f}s, "
          f"AMP={probe['use_amp']}, bs={probe['batch_size']}), peak train VRAM {probe['peak_train_gb']} GB")
    print(f"[estimate] {name}: 10 tasks ~ {est['total_h']:.1f} h  (adapter {est['adapter_h']:.1f} + other "
          f"{est['other_train_h']:.1f} + eval {est['eval_h']:.1f} + bench {est['bench_h']:.2f})")
    if est["over_budget"]:
        print(f"[estimate] WARNING: {name} is expected to exceed {WARN_HOURS} h - Kaggle stops at 12 h")
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

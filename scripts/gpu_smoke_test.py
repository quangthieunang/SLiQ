#!/usr/bin/env python
"""Multi-GPU smoke test + peak-VRAM probe of one real training step on a T4.

1. allocates/multiplies a tensor on every visible GPU
2. builds the *real* Learner (pretrained ViT-B/16) from a config and runs one
   epoch of ``Learner._init_train`` on random 224x224 data with T_old = 1
   (so the QGTM / Lie-fusion teacher branch is active), FP32 and/or AMP.
"""
import argparse
import gc
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from common import load_args  # noqa: E402


def check_gpus():
    import torch
    n = torch.cuda.device_count()
    print(f"cuda devices: {n}")
    for i in range(n):
        x = torch.randn(1024, 1024, device=f"cuda:{i}")
        y = (x @ x).sum().item()
        free, total = torch.cuda.mem_get_info(i)
        print(f"  cuda:{i} {torch.cuda.get_device_name(i)}  matmul OK ({y:.1e})  "
              f"free {free / 2**30:.1f}/{total / 2**30:.1f} GiB")
    return n


def train_step_probe(cfg, device, amp, batch_size, overrides):
    import torch
    from models.quan_adapter import Learner
    args = load_args(cfg, device, epochs=1, use_amp=amp, **overrides)
    dev = args["device"][0]
    torch.zeros(1, device=dev)          # initialise CUDA before touching the stats
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    learner = Learner(args)
    bb = learner._network.backbone
    bb.to(dev)
    # pretend task 0 is done: T_old = 1 -> teacher / routing branch is active
    bb.add_adapter_to_list()
    learner._cur_task, learner._known_classes, learner._total_classes = 1, 20, 40
    opt = learner.get_optimizer(bb)
    x = torch.randn(batch_size, 3, 224, 224)
    y = torch.randint(20, 40, (batch_size,))
    loader = [(None, x, y)] * 2
    t0 = time.time()
    try:
        learner._init_train(loader, None, opt, None)
        torch.cuda.synchronize(dev)
        status = "ok"
    except torch.cuda.OutOfMemoryError:
        status = "OOM"
    peak = torch.cuda.max_memory_allocated(dev) / 2**30
    dt = time.time() - t0
    del learner, bb, opt
    gc.collect()
    torch.cuda.empty_cache()
    return status, peak, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="exps/cub/stiefel_taylor_full_2bit.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--modes", default="fp32,amp", help="comma list of fp32,amp")
    ap.add_argument("--also-detach", action="store_true", help="also probe lie_detach_alpha=True")
    a = ap.parse_args()
    import torch
    assert torch.cuda.is_available(), "CUDA not available"
    check_gpus()
    variants = [("lie_detach_alpha=False", {})]
    if a.also_detach:
        variants.append(("lie_detach_alpha=True", {"lie_detach_alpha": True}))
    print(f"\n{a.config}  batch_size={a.batch_size}  device={a.device}")
    print("%-26s %-6s %-6s %10s %8s" % ("variant", "mode", "status", "peak GiB", "sec"))
    for name, ov in variants:
        for mode in a.modes.split(","):
            status, peak, dt = train_step_probe(a.config, a.device, mode == "amp", a.batch_size,
                                                {"batch_size": a.batch_size, **ov})
            print("%-26s %-6s %-6s %10.2f %8.1f" % (name, mode, status, peak, dt))


if __name__ == "__main__":
    main()

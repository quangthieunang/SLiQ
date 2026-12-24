#!/usr/bin/env python
"""Sequential inference micro-benchmark on ONE GPU after training has finished.

For every run folder (containing ``final_seed*.pt`` + ``metrics_seed*.json``)
rebuild the model from its config, load the slim checkpoint and time
``backbone(x, test=True)``: latency (ms/img at batch 1, ms/batch at batch N) and
peak VRAM.  Run it only when no training job is using the GPUs.
A ``final_seed*.pt`` file can be given instead of a folder; without a ``metrics_seed*.json``
next to it pass ``--config`` ("{seed}" in it is replaced by the seed in the file name).

``--inference-routing argmax`` times the hard arg-max route instead of the config's own
(``weighted_fusion`` for the C3a configs).  ``--argmax-fast-path`` selects how that route is
computed: ``on`` = cached factors, ``off`` = the reference one-hot Lie fusion (Taylor map + QR
per layer; same as the older ``--no-argmax-fast-path``), ``both`` = the same loaded checkpoint
timed off and then on with identical settings, plus max |logits_on - logits_off| on one batch
and the speed-up OFF / ON.  ``auto`` (default) keeps the normal behaviour (on).
"""
import argparse
import glob
import gc
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from common import load_args  # noqa: E402


def resolve_run(path, config=None):
    """Run folder or ``final_seed*.pt`` -> (name, checkpoint, config path); None if unfinished."""
    if path.endswith(".pt"):
        folder, ckpt = os.path.dirname(os.path.abspath(path)), path
        name = os.path.basename(folder) + "/" + os.path.basename(path)[:-len(".pt")]
    else:
        folder, hits = path, sorted(glob.glob(os.path.join(path, "final_seed*.pt")))
        ckpt = hits[0] if hits else None
        name = os.path.basename(path.rstrip("/\\"))
    if ckpt is None:
        return None
    if config:
        seed = re.search(r"seed(\d+)", os.path.basename(ckpt))
        cfg = config.replace("{seed}", seed.group(1) if seed else "")
    else:
        metrics = sorted(glob.glob(os.path.join(folder, "metrics_seed*.json")))
        if not metrics:
            if path.endswith(".pt"):
                raise SystemExit(f"{path}: no metrics_seed*.json next to it, pass --config")
            return None
        with open(metrics[0]) as f:
            cfg = json.load(f)["config"]
    return re.sub(r"\s+", "_", name), ckpt, cfg


def load_model(ckpt, cfg, device, amp, routing=None, fast_path=True):
    from utils.inc_net import get_backbone
    over = {"use_amp": amp, "argmax_fast_path": fast_path}
    if routing:
        over["inference_routing"] = routing
    args = load_args(cfg, device, **over)
    dev = args["device"][0]
    model = get_backbone(args).to(dev)
    model.load_full_checkpoint(ckpt, map_location="cpu")
    model.to(dev).eval()
    return model, dev


def has_fast_path(model):
    """The shortcut only exists for argmax on the Lie-fusion path (C3a), not for the baseline."""
    return (getattr(model, "inference_routing", None) == "argmax"
            and bool(getattr(model, "use_lie_fusion_eval", False)))


def fast_path_state(model):
    if not has_fast_path(model):
        return "n/a"
    return "on" if getattr(model, "argmax_fast_path", False) else "off"


def measure(model, dev, batch, warmup, iters):
    """Median latency and peak VRAM at batch 1 and ``batch``."""
    import torch
    cuda = dev.type == "cuda"
    out = {}
    for b in (1, batch):
        x = torch.randn(b, 3, 224, 224, device=dev)
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        with torch.no_grad():
            for _ in range(warmup):
                model(x, test=True)
            if cuda:
                torch.cuda.synchronize(dev)
            ts = []
            for _ in range(iters):
                t0 = time.perf_counter()
                model(x, test=True)
                if cuda:
                    torch.cuda.synchronize(dev)
                ts.append((time.perf_counter() - t0) * 1000)
        out[f"ms_batch{b}"] = statistics.median(ts)
        out[f"peak_gb_batch{b}"] = torch.cuda.max_memory_allocated(dev) / 2**30 if cuda else 0.0
    return out


def _release(dev):
    import torch
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def bench_run(run_dir, device, batch, warmup, iters, amp, routing=None, fast_path=True, config=None):
    found = resolve_run(run_dir, config)
    if found is None:
        return None
    name, ckpt, cfg = found
    model, dev = load_model(ckpt, cfg, device, amp, routing, fast_path)
    out = {"run": name, "tasks": len(model.adapter_list),
           "routing": getattr(model, "inference_routing", None), "fast_path": fast_path_state(model)}
    out.update(measure(model, dev, batch, warmup, iters))
    del model
    _release(dev)
    return out


# ------------------------------------------------------------ argmax_fast_path on vs off
def comparison_batch(batch, data_path=None):
    """``batch`` images for the logits check: evenly spaced test images of an ImageFolder tree
    (so several tasks are routed to), or fixed-seed noise without ``data_path``."""
    import torch
    if not data_path:
        return torch.randn(batch, 3, 224, 224, generator=torch.Generator().manual_seed(0)), "noise images"
    from torchvision import datasets, transforms
    tf = transforms.Compose([transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                             transforms.CenterCrop(224), transforms.ToTensor()])
    ds = datasets.ImageFolder(os.path.join(data_path, "test"), transform=tf)
    idx = torch.linspace(0, len(ds) - 1, batch).long().tolist()
    return torch.stack([ds[i][0] for i in idx]), "test images"


def compare_fast_path(run_dir, device, batch, warmup, iters, amp, routing=None, config=None,
                      data_path=None):
    """One loaded checkpoint, ``argmax_fast_path`` off then on -> (rows, comparison or None)."""
    import torch
    found = resolve_run(run_dir, config)
    if found is None:
        return [], None
    name, ckpt, cfg = found
    model, dev = load_model(ckpt, cfg, device, amp, routing, True)
    states = ("off", "on") if has_fast_path(model) else ("n/a",)
    rows, outs, source = {}, {}, None
    if "on" in states:
        x, source = comparison_batch(batch, data_path)
        x = x.to(dev)
    for state in states:
        if state != "n/a":
            model.argmax_fast_path = state == "on"
        rows[state] = {"run": name, "tasks": len(model.adapter_list),
                       "routing": getattr(model, "inference_routing", None), "fast_path": state,
                       **measure(model, dev, batch, warmup, iters)}
        if state != "n/a":
            with torch.no_grad():
                res = model(x, test=True)
            outs[state] = (res["logits"].float().cpu(), res["predicted_tasks"].cpu())
    comp = None
    if outs:
        (l_on, t_on), (l_off, t_off) = outs["on"], outs["off"]
        comp = {"run": name, "tasks": rows["on"]["tasks"], "config": cfg,
                "max_abs_diff": (l_on - l_off).abs().max().item(),
                "pred_mismatch": int((l_on.argmax(1) != l_off.argmax(1)).sum()),
                "route_mismatch": int((t_on != t_off).sum()),
                "routed_tasks": int(t_on.unique().numel()), "diff_input": source}
        for b in (1, batch):
            for s in ("on", "off"):
                comp[f"{s}_ms_batch{b}"] = rows[s][f"ms_batch{b}"]
                comp[f"{s}_peak_gb_batch{b}"] = rows[s][f"peak_gb_batch{b}"]
            comp[f"speedup_batch{b}"] = rows["off"][f"ms_batch{b}"] / rows["on"][f"ms_batch{b}"]
    del model
    _release(dev)
    return [rows[s] for s in ("on", "off", "n/a") if s in rows], comp


def print_rows(rows, batch):
    print("%-40s %6s %-16s %16s %12s %14s %12s %12s" % (
        "run", "tasks", "routing", "argmax_fast_path", "ms/img (b=1)", f"ms/batch (b={batch})",
        "peakGB b=1", f"peakGB b={batch}"))
    for r in rows:
        print("%-40s %6d %-16s %16s %12.2f %14.1f %12.2f %12.2f" % (
            r["run"], r["tasks"], r["routing"], r["fast_path"], r["ms_batch1"], r[f"ms_batch{batch}"],
            r["peak_gb_batch1"], r[f"peak_gb_batch{batch}"]))


def print_comparisons(comps, batch):
    print("\nargmax_fast_path OFF vs ON (same checkpoint, device and settings; speed-up = OFF / ON)")
    print("%-40s %14s %14s %14s %18s" % ("run", "speedup b=1", f"speedup b={batch}", "max_abs_diff",
                                         "class/route diffs"))
    for c in comps:
        print("%-40s %13.2fx %13.2fx %14.2e %18s" % (
            c["run"], c["speedup_batch1"], c[f"speedup_batch{batch}"], c["max_abs_diff"],
            f"{c['pred_mismatch']}/{c['route_mismatch']}"))
    print(f"logits compared on {batch} {comps[0]['diff_input']} per checkpoint; tasks routed to: "
          + ", ".join(str(c["routed_tasks"]) for c in comps))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders (/kaggle/working/outputs/*) or final_seed*.pt files")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--inference-routing", default=None, choices=("weighted_fusion", "argmax"),
                    help="override the config's inference_routing (default: keep it)")
    ap.add_argument("--no-argmax-fast-path", action="store_true",
                    help="same as --argmax-fast-path off")
    ap.add_argument("--argmax-fast-path", default="auto", choices=("auto", "on", "off", "both"),
                    help="argmax via cached factors (on), one-hot Lie fusion (off), or both compared")
    ap.add_argument("--config", default=None,
                    help='config JSON to use instead of the one named in metrics_seed*.json; '
                         '"{seed}" is filled in from final_seed<seed>.pt')
    ap.add_argument("--data-path", default=None,
                    help="with 'both': take the logits-check batch from <data-path>/test (default: noise)")
    ap.add_argument("--json", default=None, help="also write the results to this JSON file")
    a = ap.parse_args(argv)
    if a.no_argmax_fast_path and a.argmax_fast_path in ("on", "both"):
        ap.error(f"--no-argmax-fast-path contradicts --argmax-fast-path {a.argmax_fast_path}")

    rows, comps = [], []
    if a.argmax_fast_path == "both":
        for d in a.runs:
            r, c = compare_fast_path(d, a.device, a.batch, a.warmup, a.iters, a.amp, a.inference_routing,
                                     a.config, a.data_path)
            rows += r
            comps += [c] if c else []
    else:
        fast = not (a.no_argmax_fast_path or a.argmax_fast_path == "off")
        rows = [r for r in (bench_run(d, a.device, a.batch, a.warmup, a.iters, a.amp,
                                      a.inference_routing, fast, a.config) for d in a.runs) if r]
    print_rows(rows, a.batch)
    if comps:
        print_comparisons(comps, a.batch)
    if a.json:
        import torch
        dev = torch.device(a.device)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"device": a.device, "torch": torch.__version__,
                       "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
                       "batch": a.batch, "warmup": a.warmup, "iters": a.iters, "amp": a.amp,
                       "argmax_fast_path": a.argmax_fast_path, "rows": rows, "comparisons": comps}, f, indent=2)
    if a.argmax_fast_path == "both" and not comps:
        print("nothing to compare: no finished argmax + Lie-fusion checkpoint (for a weighted_fusion "
              "C3a config pass --inference-routing argmax)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

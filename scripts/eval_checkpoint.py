#!/usr/bin/env python
"""Eval-only diagnostic on a finished run (``final_seed*.pt`` + ``metrics_seed*.json``).

No training.  Rebuilds the learner from the run's config, loads the slim checkpoint
(backbone = frozen pretrained ViT, re-created by ``get_backbone``) and evaluates the
full test set (all learned classes; CUB, ImageNet-R, ...) under several inference modes,
to separate *routing* errors from *Lie-fusion* errors:

  as_trained        the model's own use_lie_fusion_eval + inference_routing  (== training-time eval)
  lie_off_weighted  Lie-fusion eval OFF, learned alpha, weighted_fusion   (each frozen adapter run separately)
  lie_off_argmax    Lie-fusion eval OFF, learned alpha, argmax task
  lie_off_uniform   Lie-fusion eval OFF, alpha = 1/T                      (what the baseline router degenerates to)
  oracle_lie_off    Lie-fusion eval OFF, alpha = one-hot(true task)       (upper bound for routing)
  oracle_lie_on     Lie-fusion eval ON,  alpha = one-hot(true task)

Short names (the model's own fusion path, i.e. Lie fusion when it was trained with it):

  argmax            learned alpha, hard arg-max task (one-hot)
  uniform           alpha = 1/T
  oracle            alpha = one-hot(true task)
  backbone_only     no adapter at all (frozen ViT + trained head)

Runs stopped early (``--max-tasks``) are evaluated on the classes they learned.

Usage (from the repo root, after the usual Kaggle env/data setup):

  python scripts/eval_checkpoint.py /kaggle/working/outputs/stiefel_taylor_full_2bit
  python scripts/eval_checkpoint.py RUN_DIR --modes as_trained,oracle_lie_off --batch-size 64
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from common import load_args  # noqa: E402

ALL_MODES = {
    # name: (use_lie_fusion_eval, inference_routing, alpha_override)
    # None -> keep the model's own setting (as_trained: both, i.e. exactly the training-time eval;
    # for weighted-fusion Lie models this is Lie ON + weighted_fusion as before)
    "as_trained": (None, None, None),
    "lie_off_weighted": (False, "weighted_fusion", None),
    "lie_off_argmax": (False, "argmax", None),
    "lie_off_uniform": (False, "weighted_fusion", "uniform"),
    "oracle_lie_off": (False, "weighted_fusion", "oracle"),
    "oracle_lie_on": (True, "weighted_fusion", "oracle"),
    "argmax": (None, "argmax", None),
    "uniform": (None, "weighted_fusion", "uniform"),
    "oracle": (None, "weighted_fusion", "oracle"),
    "backbone_only": (None, "weighted_fusion", "backbone"),
}
# checkpoint metadata keys copied verbatim into the args before the model is built
META_KEYS = ("method_variant", "adapter_type", "use_svd_free_qgtm", "use_lie_algebra_fusion",
             "use_lie_fusion_eval", "use_adaptive_bit_loading", "stiefel_qr_reorth",
             "use_cosine_head", "cosine_head_scale")


def _task_ids(targets, init_cls, inc):
    import torch
    return torch.where(targets < init_cls, torch.zeros_like(targets),
                       1 + (targets - init_cls) // inc).long()


def evaluate_mode(learner, loader, mode, init_cls, inc, device):
    """Runs the test loader once under ``mode``; returns a metrics dict."""
    import numpy as np
    import torch
    from utils.toolkit import accuracy

    lie_eval, routing, override = ALL_MODES[mode]
    bb = learner._network.backbone
    orig_weights = bb._paper_task_weights
    prev = (bb.use_lie_fusion_eval, bb.inference_routing)
    state = {"targets": None}

    def patched(sample_features, task_representations):
        scores, alpha = orig_weights(sample_features, task_representations)
        n_tasks = alpha.shape[1]
        if override == "uniform":
            alpha = torch.full_like(alpha, 1.0 / n_tasks)
        elif override == "oracle":
            t = _task_ids(state["targets"], init_cls, inc).to(alpha.device).clamp_max(n_tasks - 1)
            alpha = torch.nn.functional.one_hot(t, n_tasks).to(alpha.dtype)
        return scores, alpha

    bb.use_lie_fusion_eval = prev[0] if lie_eval is None else lie_eval
    bb.inference_routing = prev[1] if routing is None else routing
    if override in ("uniform", "oracle"):
        bb._paper_task_weights = patched

    y_pred, y_true = [], []
    task_correct = within_task_correct = route_correct = route_total = 0
    alpha_sum = None
    t0 = time.time()
    try:
        learner._network.eval()
        with torch.no_grad():
            for _, inputs, targets in loader:
                state["targets"] = targets
                if override == "backbone":
                    x = inputs.to(device)
                    out = {"logits": bb.head(bb._features_from_embedded(bb._embed_input(x), None))}
                else:
                    out = learner._network(inputs.to(device), test=True)
                # only the learned classes compete (rows of unseen classes are untrained)
                logits = out["logits"][:, :learner._known_classes].float()
                top = torch.topk(logits, k=learner.topk, dim=1)[1].cpu()
                y_pred.append(top.numpy())
                y_true.append(targets.numpy())
                tid = _task_ids(targets, init_cls, inc)
                # which task block does the arg-max class fall into?
                task_correct += (_task_ids(top[:, 0], init_cls, inc) == tid).sum().item()
                # accuracy when logits are restricted to the true task's block
                lo = torch.where(tid == 0, torch.zeros_like(tid), init_cls + (tid - 1) * inc)
                hi = torch.where(tid == 0, torch.full_like(tid, init_cls), lo + inc)
                cls = torch.arange(logits.shape[1]).unsqueeze(0)
                mask = (cls >= lo.unsqueeze(1)) & (cls < hi.unsqueeze(1))
                masked = logits.cpu().masked_fill(~mask, float("-inf"))
                within_task_correct += (masked.argmax(1) == targets).sum().item()
                if "predicted_tasks" in out and override is None:
                    route_correct += (out["predicted_tasks"].cpu() == tid).sum().item()
                    route_total += len(tid)
                if "task_alpha" in out:
                    a = out["task_alpha"].detach().float().sum(0).cpu()
                    alpha_sum = a if alpha_sum is None else alpha_sum + a
    finally:
        bb.use_lie_fusion_eval, bb.inference_routing = prev
        if override in ("uniform", "oracle"):
            bb._paper_task_weights = orig_weights

    y_pred = np.concatenate(y_pred)
    y_true = np.concatenate(y_true)
    grouped = accuracy(y_pred.T[0], y_true, learner._known_classes, init_cls, inc)
    n = len(y_true)
    res = {
        "mode": mode,
        "top1": float(grouped["total"]),
        "top5": float(np.around((y_pred == y_true[:, None]).any(1).mean() * 100, 2))
        if y_pred.shape[1] >= 5 else None,
        "per_task_top1": [float(v) for k, v in grouped.items() if "-" in k],
        "task_correct": 100.0 * task_correct / n,
        "within_task_acc": 100.0 * within_task_correct / n,
        "routing_acc": (100.0 * route_correct / route_total) if route_total else None,
        "mean_alpha": (alpha_sum / n).tolist() if alpha_sum is not None else None,
        "seconds": round(time.time() - t0, 1),
    }
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="folder with final_seed*.pt and metrics_seed*.json")
    ap.add_argument("--config", default=None, help="override the config stored in metrics_seed*.json")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--data-path", default=None,
                    help="dataset root (CUB / ImageNet-R / ImageNet-A: folder with train/ and test/)")
    amp = ap.add_mutually_exclusive_group()
    amp.add_argument("--no-amp", action="store_true",
                     help="evaluate in FP32 even if the config sets use_amp=true (match a --no-amp run)")
    amp.add_argument("--amp", action="store_true",
                     help="evaluate with AMP even if the config sets use_amp=false (match an --amp run)")
    ap.add_argument("--modes", default=",".join(ALL_MODES), help="comma list from: " + ",".join(ALL_MODES))
    ap.add_argument("--out", default=None, help="json output (default: RUN_DIR/eval_modes_seed*.json)")
    a = ap.parse_args()

    import glob
    import numpy as np
    import torch
    from models.quan_adapter import Learner
    from utils.data_manager import DataManager
    from utils.toolkit import make_loader

    metrics_path = sorted(glob.glob(os.path.join(a.run_dir, "metrics_seed*.json")))[0]
    ckpt_path = sorted(glob.glob(os.path.join(a.run_dir, "final_seed*.pt")))[0]
    metrics = json.load(open(metrics_path))
    cfg = a.config or metrics["config"]
    seed = a.seed if a.seed is not None else metrics["seed"]

    args = load_args(cfg, a.device, benchmark_inference=False, num_workers=a.num_workers)
    if a.no_amp:
        args["use_amp"] = False
    if a.amp:
        args["use_amp"] = True
    # The model must be built exactly as it was trained.  The config file in the checkout can
    # differ from the one that produced the checkpoint, so trust the checkpoint metadata.
    meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)["meta"]
    from_meta = {k: meta[k] for k in META_KEYS if k in meta}
    from_meta.update(meta.get("adapter_config") or {})
    from_meta.update(meta.get("router_config") or {})
    changed = {k: (args.get(k), v) for k, v in from_meta.items() if args.get(k) != v}
    if changed:
        print("config != checkpoint metadata, using the checkpoint values:")
        for k, (old, new) in changed.items():
            print(f"  {k}: config={old!r} -> checkpoint={new!r}")
    args.update(from_meta)
    if a.data_path:
        args["data_path"] = a.data_path
    args["seed"] = seed                      # class order is seed-dependent: must equal the training seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dev = args["device"][0]

    dm = DataManager(args["dataset"], args["shuffle"], seed, args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = dm.nb_classes, dm.nb_tasks
    learner = Learner(args)
    learner._network.backbone.to(dev)
    extra = learner.load_full_checkpoint(ckpt_path, map_location="cpu")
    learner._network.backbone.to(dev).eval()
    n_tasks = len(learner._network.backbone.adapter_list)
    print(f"loaded {ckpt_path}: {n_tasks} adapters, known_classes={learner._known_classes}, "
          f"ranks={learner._network.backbone.task_intrinsic_ranks}")
    n_run = len(metrics.get("top1_curve") or []) or dm.nb_tasks   # --max-tasks runs stop early
    assert n_tasks == n_run, f"checkpoint has {n_tasks} adapters but the run learned {n_run} tasks"
    bb = learner._network.backbone
    has_lie = hasattr(bb, "lie_pool")
    print(f"use_lie_algebra_fusion={bb.use_lie_algebra_fusion} use_lie_fusion_eval={bb.use_lie_fusion_eval} "
          f"lie_pool={'yes' if has_lie else 'NO'} bit_loading={bb.use_bit_loading}")

    test_ds = dm.get_dataset(np.arange(0, learner._known_classes), source="test", mode="test")
    loader = make_loader(test_ds, a.batch_size or args["batch_size"], False, a.num_workers, args)

    from utils.toolkit import count_parameters_breakdown
    audit = count_parameters_breakdown(learner._network, include_current=False)  # all tasks stored
    head_norm = bb.head.weight.detach()[:learner._known_classes].float().norm(dim=1)
    router = getattr(bb, "svd_free_qgtm", None)
    model_info = {
        "router_params": audit["router_params"],
        "adapter_params_per_task": audit["adapter_params_per_task"],
        "adapter_params_per_task_effective": audit["adapter_params_per_task_effective"],
        "head_max_row_norm": head_norm.max().item(), "head_mean_row_norm": head_norm.mean().item(),
        "router_temperature": (float(router.current_temperature()) if router is not None else None),
        "stiefel_qr_reorth": getattr(bb, "stiefel_qr_reorth", False),
        "router_config": getattr(bb, "router_config", None),
    }
    print("model:", model_info)

    rows = []
    for mode in [m.strip() for m in a.modes.split(",") if m.strip()]:
        if ALL_MODES[mode][0] and not has_lie:
            print(f"[{mode}] skipped: model was built without a Lie pool", flush=True)
            continue
        r = evaluate_mode(learner, loader, mode, args["init_cls"], args["increment"], dev)
        rows.append(r)
        print(f"[{mode}] top1={r['top1']:.2f} task_correct={r['task_correct']:.2f} "
              f"within_task={r['within_task_acc']:.2f} routing={r['routing_acc']} ({r['seconds']}s)", flush=True)

    print("\n%-18s %8s %9s %12s %9s" % ("mode", "top1", "task_ok", "within_task", "routing"))
    for r in rows:
        print("%-18s %8.2f %9.2f %12.2f %9s" % (
            r["mode"], r["top1"], r["task_correct"], r["within_task_acc"],
            "-" if r["routing_acc"] is None else f"{r['routing_acc']:.2f}"))
    print(f"\nper-task top1 ({args['increment']} classes each):")
    for r in rows:
        print("%-18s %s" % (r["mode"], " ".join(f"{v:5.1f}" for v in r["per_task_top1"])))

    out = a.out or os.path.join(a.run_dir, f"eval_modes_seed{seed}.json")
    with open(out, "w") as f:
        json.dump({"checkpoint": ckpt_path, "config": cfg, "seed": seed,
                   "training_final_top1": metrics.get("final_accuracy"), "model": model_info,
                   "results": rows}, f, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()

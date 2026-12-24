"""Shared helpers for the Kaggle scripts (run from the repo root)."""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def load_args(cfg_path, device, nb_classes=200, nb_tasks=10, **overrides):
    import torch
    with open(cfg_path) as f:
        args = json.load(f)
    args.update(overrides)
    args.update({"config": cfg_path, "exp": "scripts", "nb_classes": nb_classes,
                 "nb_tasks": nb_tasks, "device": [torch.device(device)], "seed": 0})
    return args

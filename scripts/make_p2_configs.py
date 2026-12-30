#!/usr/bin/env python3
"""Create the P2 configs of the benchmark checklist from the committed Base-TA and rf_hard configs.

  python scripts/make_p2_configs.py [--list]

Each file is a committed config with only the listed keys changed (plus prefix and _note), so a
P2 run differs from its reference run in exactly one factor.  Files that already exist with the
same content are left alone; a file with other content stops the script.  Standard library only.
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TA, RF = "qkd_paper_ca_ta_kaggle", "stiefel_c3a_fp32_argmax_rf_hard_kaggle"
B50, B40, INC5 = {"init_cls": 50}, {"init_cls": 40, "increment": 40}, {"init_cls": 5, "increment": 5}
# the router keys of exps/inr/ablation_rf_hard_router_proto_cosine.json
COSINE = {"router_backend": "proto_cosine", "router_use_spectral": False, "router_learnable_temp": False}
# the quantisation keys of exps/cub/stiefel_c3a_2bit_kaggle.json, the only 2-bit QAT run done so far
QAT = {"use_adaptive_bit_loading": True, "quant_mode": "qat", "quant_bits": 2, "quant_max_bits": 4,
       "quant_kappa": 1.0, "quant_group_size": 128, "quant_cache_unpacked": True, "zero_bit_mode": "zero"}

# (dataset folder, new name, base config, changed keys, session)
CONFIGS = [
    ("cifar", "p2_b50_base_ta", TA, B50, "L1 CIFAR-100 B50-Inc10"),
    ("cifar", "p2_b50_rf_hard", RF, B50, "L1 CIFAR-100 B50-Inc10"),
    ("cub", "p2_b40_base_ta", TA, B40, "L2 CUB-200 B40-Inc40"),
    ("cub", "p2_b40_rf_hard", RF, B40, "L2 CUB-200 B40-Inc40"),
    ("cub", "p2_rf_hard_rank2", RF, {"stiefel_intrinsic_rank": 2}, "S1 sensitivity K'"),
    ("cub", "p2_rf_hard_rank8", RF, {"stiefel_intrinsic_rank": 8}, "S1 sensitivity K'"),
    ("cub", "p2_rf_hard_taylor2", RF, {"taylor_order": 2}, "S2 sensitivity P"),
    ("cub", "p2_rf_hard_taylor3", RF, {"taylor_order": 3}, "S2 sensitivity P"),
    ("cub", "p2_rf_hard_qubits2", RF, {"n_qubits": 2}, "S3 sensitivity n_qubits"),
    ("cub", "p2_rf_hard_qubits4", RF, {"n_qubits": 4}, "S3 sensitivity n_qubits"),
    ("cub", "p2_rf_hard_2bit_qat", RF, QAT, "N1 2-bit QAT"),
    ("cub", "p2_rf_hard_dynamic_k", RF, {"use_dynamic_k": True}, "N1 Dynamic K'"),
    ("cub", "p2_rf_hard_no_ca", RF, {"classifier_alignment": False}, "N2 classifier alignment off"),
    ("ina", "ablation_rf_hard_router_proto_cosine", RF, COSINE, "R7 ImageNet-A router proto_cosine"),
    ("cifar", "p2_b0inc5_base_ta", TA, INC5, "L3 CIFAR-100 B0-Inc5"),
    ("cifar", "p2_b0inc5_rf_hard", RF, INC5, "L3 CIFAR-100 B0-Inc5"),
]


def build(ds, name, base, change, session):
    with open(os.path.join(ROOT, "exps", ds, base + ".json"), encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.update(change)
    cfg["prefix"] = f"{ds}_{name}"
    cfg["_note"] = (f"{session}: = exps/{ds}/{base}.json with "
                    + ", ".join(f"{k}={json.dumps(v)}" for k, v in change.items())
                    + ". Only these keys, prefix and _note differ. Written by scripts/make_p2_configs.py.")
    return cfg


def main():
    made = 0
    for ds, name, base, change, session in CONFIGS:
        path = os.path.join(ROOT, "exps", ds, name + ".json")
        cfg = build(ds, name, base, change, session)
        if "--list" in sys.argv[1:]:
            print(f"exps/{ds}/{name}.json  =  {base}  +  {json.dumps(change)}")
            continue
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                if json.load(f) != cfg:
                    print(f"{path} exists with other content; rename it first", file=sys.stderr)
                    return 2
            continue
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(cfg, f, indent=4)
            f.write("\n")
        made += 1
    if made:
        print(f"wrote {made} P2 configs under exps/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

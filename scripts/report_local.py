#!/usr/bin/env python3
"""Check and summarise finished runs (Cell 6 of the kaggle_train_*_t4x2.ipynb notebooks, any machine).

  python scripts/report_local.py OUT_ROOT [--expect RUN ...] [--zip]

Reads every <OUT_ROOT>/**/metrics_seed*.json (folders named smoke* or *.incomplete_* are left out),
prints accuracy, 5-mode eval, routing, speed and a health verdict per run, then
  - each ablation / P2 run minus its reference run of the same seed on the same machine,
  - Base-TA vs rf_hard, mean +- sample std over the seeds.
Writes OUT_ROOT/summary_local.md; --zip also packs everything except *.pt into logs_and_eval.zip.
Exit code 1 if a run has a problem or a run of --expect is missing.  Standard library only.
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys
import zipfile

MODES = ["as_trained", "argmax", "uniform", "oracle", "backbone_only"]
AMP = {"imagenetr": "True", "cifar224": "True", "cub": "False", "vtab": "False", "imageneta": "False"}
PAPER = {"cifar224": (94.08, 90.20), "imagenetr": (81.79, 77.67), "imageneta": (65.77, 55.56),
         "cub": (93.54, 90.12), "vtab": (95.81, 92.20)}              # QKD paper, Table 1: A_avg, A_B
RF, OLD, TA = "stiefel_c3a_fp32_argmax_rf_hard", "stiefel_c3a_fp32_argmax", "qkd_paper_ca_ta"
# the same configs on Kaggle T4, docs/BENCHMARK_RESULTS.md: A_B, A_avg, forgetting
T4 = {("imagenetr", RF, 1993): (79.18, 83.85, 3.58), ("imagenetr", RF, 1994): (78.09, 82.85, 4.40),
      ("imagenetr", RF, 1995): (77.58, 82.43, 4.49), ("imagenetr", OLD, 1993): (78.49, 83.63, 4.60),
      ("cub", RF, 1993): (89.35, 92.94, 3.83), ("cub", OLD, 1993): (89.35, 93.06, 4.29),
      ("cub", TA, 1993): (89.07, 92.95, 4.29), ("imageneta", RF, 1993): (58.13, 68.57, 10.19),
      ("imageneta", RF, 1994): (59.20, 69.79, 10.49), ("imageneta", RF, 1995): (57.80, 64.63, 9.72)}
FREE_GPU = "# no other program used the GPU"                         # written by scripts/run_local.sh
NEED = ["train.log", "metrics_seed*.json", "eval_5modes*.json", "benchmark.txt", "final_seed*.pt"]


def read(path):
    if not os.path.isfile(path):
        return ""
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def load(d, pat):
    f = sorted(glob.glob(os.path.join(glob.escape(d), pat)))
    return json.loads(read(f[0])) if f else None


class Run:
    def __init__(self, d):
        self.d, self.name = d, os.path.basename(d)
        self.m = load(d, "metrics_seed*.json")
        self.log = read(os.path.join(d, "train.log"))
        ev = load(d, "eval_5modes*.json")
        self.ev = {r["mode"]: r for r in ev["results"]} if ev else {}
        self.meta = load(d, "run_meta.json") or {}
        self.seed, self.dataset = self.m["seed"], self.setting("dataset")
        cfg = os.path.splitext(os.path.basename(self.m.get("config") or ""))[0]
        self.amp_run = bool(re.search(r"_amp_s\d+$", self.name))    # AMP on a dataset that runs in FP32
        self.method = re.sub(r"_s\d+$", "", re.sub(r"_kaggle$", "", cfg)) + ("_amp" if self.amp_run else "")
        self.bench, text = {}, read(os.path.join(d, "benchmark.txt"))
        self.gpu_free = FREE_GPU in text
        for line in text.splitlines():
            p = line.split()
            if len(p) == 8 and p[0] == self.name and p[1].isdigit():
                self.bench[p[3]] = {"tasks": int(p[1]), "b1": float(p[4]), "b32": float(p[5]), "gb32": float(p[7])}
        x = re.search(r"Running \d+/(\d+) incremental tasks", self.log)
        self.n_tasks = int(x.group(1)) if x else 0
        self.problems, self.frozen = self.health()

    def setting(self, key):
        """Value the run really used: config dump at the top of train.log ("=> key: value")."""
        m = re.search(rf"=> {key}: (\S+)", self.log)
        return m.group(1) if m else None

    @property
    def ca_source(self):
        """"auto" or no key in the config means trained_adapter for these paper_qkd runs."""
        v = self.setting("ca_feature_source")
        return "trained_adapter" if v in (None, "auto") else v

    def top1(self, mode):
        return self.ev[mode]["top1"] if mode in self.ev else None

    @property
    def routing_acc(self):
        return self.ev.get("as_trained", {}).get("routing_acc")

    def health(self):
        m, bad = self.m, []
        curve = m["top1_curve"]
        if len(curve) != self.n_tasks:
            bad.append(f"{len(curve)}/{self.n_tasks} tasks")
        lines = re.split(r"[\r\n]+", self.log + "\n" + read(os.path.join(self.d, "stdout.log")))
        nums = [*curve, m["final_accuracy"], m["average_accuracy"], m["forgetting"]]
        where = {}                                       # what is NaN/Inf -> tasks (as printed in the logs)
        if any(x != x or abs(x) == float("inf") for x in nums):
            where["final metrics"] = set()
        for l in lines:
            t = re.search(r"Task (\d+)", l)
            for x in re.finditer(r"(?:(\w+)[ =:]+)?-?(?<!\w)(?:nan|inf)(?!\w)", l, re.I):
                where.setdefault(x.group(1) or "unnamed value", set()).add(int(t.group(1)) if t else -1)
        if where:                                        # QGTM_grad alone: AMP overflow, GradScaler skips the step
            bad.append("NaN/Inf in " + ", ".join(
                k + (" (T" + ",".join(str(t) for t in sorted(v) if t >= 0) + ")" if max(v, default=-1) >= 0 else "")
                for k, v in sorted(where.items())))
        if re.search(r"using identity|[Nn]o valid|sampling failed|computation failed", self.log):
            bad.append("class-statistics fallback")
        want = "True" if self.amp_run else AMP.get(self.dataset)
        if want and self.setting("use_amp") != want:
            bad.append(f"use_amp={self.setting('use_amp')}")
        if self.ca_source != "trained_adapter":
            bad.append(f"ca_feature_source={self.ca_source}")
        # weighted-fusion runs (Base-TA): argmax is another inference rule, only as_trained must match
        for mode in ("as_trained", "argmax") if self.setting("inference_routing") == "argmax" else ("as_trained",):
            if mode in self.ev and abs(self.top1(mode) - m["final_accuracy"]) > 0.05:
                bad.append(f"{mode} {self.top1(mode):.2f} != final {m['final_accuracy']:.2f}")
        missing = [x for x in MODES if x not in self.ev]
        if missing:
            bad.append("eval modes missing: " + ", ".join(missing))
        frozen = "-"
        if self.setting("router_freeze_in_adapter_training") == "True":
            # a frozen router gets no gradient; with the argmax teacher alpha is one-hot, so H(alpha) = 0 too.
            # The soft teacher has H(alpha) > 0 from T2 on although the router is frozen.
            hard = self.setting("teacher_routing") == "argmax"
            seen = {}                                    # task -> values that must be 0
            for l in lines:
                x = re.search(r"Task (\d+), Epoch \d+/\d+ => .*Sparse (nan|inf|[\d.]+).*"
                              r"QGTM_grad (nan|inf|[\d.]+(?:e[+-]?\d+)?)", l)
                if x:
                    seen.setdefault(int(x.group(1)), set()).update(
                        {float(x.group(3))} | ({float(x.group(2))} if hard else set()))
            off = [t for t in range(1, len(curve)) if seen.get(t) != {0.0}]
            frozen = "NOT at T" + ",".join(map(str, off)) if off else f"T1-T{len(curve) - 1}"
            if off:
                bad.append("router not frozen (or not logged)")
        if not self.bench or any(b["tasks"] != len(curve) for b in self.bench.values()):
            bad.append(f"no T={len(curve)} benchmark yet")
        return bad, frozen

    def files_missing(self):
        return [p for p in NEED if not glob.glob(os.path.join(glob.escape(self.d), p))]


def base_method(method):
    """Run an ablation / P2 run is compared with: No Detach uses the old C3a, large-base rf_hard its
    Base-TA, the baseline without CA the one with CA, AMP runs their FP32 twin, the others rf_hard."""
    if method.startswith("ablation_"):
        return OLD if "no_detach" in method else RF
    if method.endswith("_amp"):
        return method[:-4]
    return {"p2_b50_rf_hard": "p2_b50_base_ta", "p2_b40_rf_hard": "p2_b40_base_ta",
            "p2_b0inc5_rf_hard": "p2_b0inc5_base_ta", "qkd_paper": TA}.get(
        method, RF if method.startswith("p2_rf_hard") else None)


def fmt(v, sign=""):
    return "-" if v is None else f"{v:{sign}.2f}"


def diff(a, b):
    return None if a is None or b is None else a - b


def mean_std(xs):
    if not xs:
        return "-"
    return (f"{statistics.mean(xs):.2f} ± {statistics.stdev(xs):.2f} (n={len(xs)})" if len(xs) > 1
            else f"{xs[0]:.2f} (n=1)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_root")
    ap.add_argument("--expect", nargs="*", default=[], help="run folders that must be finished")
    ap.add_argument("--zip", action="store_true", help="also write logs_and_eval.zip (no .pt)")
    a = ap.parse_args()
    root = os.path.abspath(os.path.expanduser(a.out_root))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    runs = []
    for p in sorted(glob.glob(os.path.join(glob.escape(root), "**", "metrics_seed*.json"), recursive=True)):
        rel = os.path.relpath(os.path.dirname(p), root)
        if not any(x.startswith("smoke") or ".incomplete_" in x for x in rel.split(os.sep)):
            runs.append(Run(os.path.dirname(p)))
    unfinished = [n for n in a.expect if n not in {r.name for r in runs}]
    md = []

    def emit(line=""):
        print(line)
        md.append(line)

    def table(head, rows):
        emit("| " + " | ".join(head) + " |")
        emit("|" + "---|" * len(head))
        for r in rows:
            emit("| " + " | ".join(str(c) for c in r) + " |")

    emit("# Local benchmark report")
    for n in unfinished:
        emit(f"- NOT FINISHED: {n} (see {n}/stdout.log)")
    for what in ("git_commit", "gpu", "torch"):
        emit(f"- {what}: " + ", ".join(sorted({str(r.meta.get(what)) for r in runs})))
    splits = {}
    for r in runs:
        s = r.meta.get("split_meta") or {}
        splits.setdefault(r.dataset, set()).add((s.get("train_images", s.get("num_train")), s.get("test_images", s.get("num_test"))))
    for ds, v in sorted(splits.items(), key=str):
        emit(f"- split {ds}: " + ", ".join(f"train={x} test={y}" for x, y in sorted(v, key=str)))

    emit("\n## 1. Accuracy, eval and health")
    table(["run", "A_B", "A_avg", "F", *MODES, "routing", "router frozen", "verdict"],
          [[r.name, fmt(r.m["final_accuracy"]), fmt(r.m["average_accuracy"]), fmt(r.m["forgetting"]),
            *(fmt(r.top1(x)) for x in MODES), fmt(r.routing_acc), r.frozen,
            "PROBLEM: " + "; ".join(r.problems) if r.problems else "OK"] for r in runs])

    by = {(r.dataset, r.method, r.seed): r for r in runs}
    rows = [[r.name, fmt(r.m["final_accuracy"]), *(fmt(v) for v in T4[k][:2]),
             fmt(r.m["final_accuracy"] - T4[k][0], "+"), fmt(r.m["average_accuracy"] - T4[k][1], "+")]
            for k, r in sorted(by.items(), key=str) if k in T4]
    if rows:
        emit("\n## 2. Controls: this machine minus the Kaggle T4 run of the same config and seed")
        table(["run", "A_B here", "A_B T4", "A_avg T4", "ΔA_B", "ΔA_avg"], rows)

    rows = []
    for (ds, method, seed), r in sorted(by.items(), key=str):
        if base_method(method):
            b = by.get((ds, base_method(method), seed))
            f = lambda get: fmt(diff(get(r), get(b)) if b else None, "+")
            rows.append([ds, method, seed, r.m.get("param_breakdown", {}).get("router_params", "-"),
                         fmt(r.m["final_accuracy"]), b.name if b else "base run missing",
                         f(lambda x: x.m["final_accuracy"]), f(lambda x: x.m["average_accuracy"]),
                         f(lambda x: x.m["forgetting"]), f(lambda x: x.top1("oracle")), f(lambda x: x.routing_acc)])
    if rows:
        emit("\n## 3. Ablations and P2: run minus its reference (same machine, same seed)")
        table(["dataset", "run", "seed", "router params", "A_B", "reference", "ΔA_B", "ΔA_avg", "ΔF", "Δoracle", "Δrouting"], rows)
        emit("\nStd of A_B over seeds on T4: rf_hard 0.82 on ImageNet-R, 0.73 on ImageNet-A, 0.13 on CUB-200; "
             "one seed cannot settle differences of that size.")

    rows = []
    for ds, method in sorted({(d, m) for d, m, _ in by if base_method(m)}, key=str):
        base = base_method(method)
        seeds = sorted(s for d, m, s in by if (d, m) == (ds, method) and (ds, base, s) in by)
        if len(seeds) > 1:
            ab = lambda m: [by[ds, m, s].m["final_accuracy"] for s in seeds]
            rows.append([ds, method, ", ".join(map(str, seeds)), mean_std(ab(method)), mean_std(ab(base)),
                         mean_std([x - y for x, y in zip(ab(method), ab(base))])])
    if rows:
        emit("\n### Several seeds, A_B (mean ± sample std; paired = same seed)")
        table(["dataset", "run", "seeds", "A_B", "reference", "paired difference"], rows)

    rows = []
    for p in sorted(glob.glob(os.path.join(glob.escape(root), "E1", "soft_eval_*_s*.json"))):
        ds, seed = re.search(r"soft_eval_(\w+)_s(\d+)\.json$", os.path.basename(p)).groups()
        r = by.get(({"inr": "imagenetr"}.get(ds, ds), RF, int(seed)))
        soft = {x["mode"]: x for x in json.loads(read(p))["results"]}["as_trained"]["top1"]
        rows.append([ds, seed, fmt(r.top1("argmax")) if r else "-", fmt(soft),
                     fmt(diff(soft, r.top1("argmax")) if r else None, "+")])
    if rows:
        emit("\n### E1: the same rf_hard checkpoint, argmax or soft fusion at eval time")
        table(["dataset", "seed", "argmax", "soft", "soft - argmax"], rows)

    rows = []
    for ds in PAPER:
        base = {s: r for (d, m, s), r in by.items() if d == ds and m == TA
                or d == ds and m == "qkd_paper_ca" and r.ca_source == "trained_adapter"}
        rf = {s: r for (d, m, s), r in by.items() if d == ds and m == RF}
        if not base or not rf:
            continue
        for label, get, ref in (("A_B", lambda r: r.m["final_accuracy"], PAPER[ds][1]),
                                ("A_avg", lambda r: r.m["average_accuracy"], PAPER[ds][0]),
                                ("F", lambda r: r.m["forgetting"], None)):
            rows.append([ds, label, mean_std([get(r) for r in base.values()]), mean_std([get(r) for r in rf.values()]),
                         mean_std([get(rf[s]) - get(base[s]) for s in base if s in rf]), fmt(ref)])
    if rows:
        emit("\n## 4. Base-TA vs rf_hard (sample std over seeds; paired = same seed)")
        table(["dataset", "metric", "Base-TA", "rf_hard", "paired rf_hard - Base-TA", "QKD paper"], rows)

    emit("\n## 5. Speed (benchmark.txt; compare only rows of one GPU model and one precision)")
    if any(r.bench and not r.gpu_free for r in runs):
        emit("Rows with \"free GPU: ?\" may have been measured while another program used the GPU: do not cite them.\n")
    table(["run", "T", "GPU", "free GPU", "fast path", "ms/img b=1", "ms/batch b=32", "peak GB b=32"],
          [[r.name, b["tasks"], r.meta.get("gpu", "-"), "yes" if r.gpu_free else "?", k, fmt(b["b1"]), fmt(b["b32"]), fmt(b["gb32"])]
           for r in runs for k, b in r.bench.items()])

    lacking = {r.name: r.files_missing() for r in runs if r.files_missing()}
    if lacking:
        emit("\n## 6. Missing files")
        for n, f in lacking.items():
            emit(f"- {n}: {', '.join(f)}")
    n_bad = sum(bool(r.problems) for r in runs)
    emit(f"\n{len(runs)} runs, {n_bad} with a problem, {len(lacking)} with missing files, {len(unfinished)} not finished")

    with open(os.path.join(root, "summary_local.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    if a.zip:
        path = os.path.join(root, "logs_and_eval.zip")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for dp, _, fs in os.walk(root):
                for fn in fs:
                    if not fn.endswith((".pt", ".zip")):
                        z.write(os.path.join(dp, fn), os.path.relpath(os.path.join(dp, fn), root))
        print(f"wrote {path} ({os.path.getsize(path) / 2**20:.1f} MiB)")
    return 1 if n_bad or lacking or unfinished else 0


if __name__ == "__main__":
    sys.exit(main())

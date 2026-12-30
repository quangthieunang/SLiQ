#!/usr/bin/env python3
"""Zip the finished sessions of scripts/run_local.sh, one archive per session, with the .pt files.

  python scripts/archive_local.py OUT_ROOT [--dest DIR] [--sessions V1 F1 ...] [--list]

Names follow docs/BENCHMARK_RESULTS.md, "Archived sessions":
{dataset}__{setting}__{runs}__{seeds}__{precision}__{commit}.zip.  A session is archived only if every
run has the files the checklist asks for; each zip is read back after writing.  DEST (default:
benchmark_archives_4090 next to OUT_ROOT) also gets MANIFEST.csv with the SHA-256 of every archive.
OUT_ROOT is only read.  Exit code 1 if a session was left out.  Standard library only.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
QUEUE = "scripts/run_local.sh"
NEED = ["train.log", "metrics_seed*.json", "eval_5modes*.json", "benchmark.txt", "split_meta.json", "final_seed*.pt"]
DATASET = {"inr": "inr", "ina": "ina", "cub": "cub200", "vtab": "vtab", "cifar": "cifar100"}
SHORT = {"qkd_paper_ca_ta": "base-ta", "qkd_paper": "base-no-ca", "stiefel_c3a_fp32_argmax": "c3a-argmax",
         "stiefel_c3a_fp32_argmax_rf_hard": "c3a-rf-hard"}
FIELDS = ["archive", "session", "content", "sha256", "bytes", "gpu", "runs"]


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find(folder, pattern):
    return sorted(glob.glob(os.path.join(glob.escape(folder), pattern)))


def short(config):
    name = re.sub(r"(_s\d+)?(_kaggle)?$", "", os.path.splitext(os.path.basename(config))[0])
    return SHORT.get(name) or re.sub(r"^(ablation|p2)_", "", name).replace("_", "-")


def session_runs(session, out_root):
    """[(run folder name, "amp" or "fp32", config)], as listed by the queue script itself."""
    env = dict(os.environ, OUT_ROOT=out_root, PYTHON=sys.executable)
    p = subprocess.run(["bash", QUEUE, "--dry-run", session], cwd=ROOT, env=env, text=True, capture_output=True)
    if p.returncode:
        sys.exit(f"{QUEUE} --dry-run {session} failed:\n{p.stdout}{p.stderr}")
    found = re.findall(r"^\s*\d+\. \[[^\]]*\] (\S+)\s+--(no-amp|amp)\s+(\S+)\s*$", p.stdout, re.M)
    return [(name, "amp" if amp == "amp" else "fp32", cfg) for name, amp, cfg in found]


def archive_name(ds, setting, methods, seeds, precision, commit):
    seeds = "-".join(str(s) for s in sorted(set(seeds)))
    return f"{ds}__{setting}__{'_vs_'.join(dict.fromkeys(methods))}__s{seeds}__{precision}__{commit[:7]}.zip"


def plan_runs(session, out_root):
    """-> (archive name, [(file, name in zip)], gpu, [runs]) or a string that says what is missing."""
    runs, files, lacking, info = session_runs(session, out_root), [], [], []
    if not runs:
        return "no runs"
    for name, precision, cfg in runs:
        d = os.path.join(out_root, name)
        gone = [n for n in NEED if not any(os.path.getsize(p) for p in find(d, n))]
        if gone:
            lacking.append(f"{name}: {', '.join(gone)}")
            continue
        meta, m = read_json(os.path.join(d, "run_meta.json")), read_json(find(d, "metrics_seed*.json")[0])
        own = os.path.join(d, "config.json")
        cfg_file = own if os.path.isfile(own) else os.path.join(ROOT, cfg)
        c, tasks = read_json(cfg_file), len(m["top1_curve"])
        base = c["init_cls"] if c["init_cls"] != c["increment"] or "_b40_" in cfg else 0
        info.append((DATASET[meta["dataset"]], f"b{base}-inc{c['increment']}-{tasks}t", short(cfg), m["seed"],
                     precision, meta["git_commit"], meta["gpu"]))
        for dp, _, fs in os.walk(d):
            files += [(os.path.join(dp, f), f"{name}/{os.path.relpath(os.path.join(dp, f), d)}") for f in sorted(fs)]
        if cfg_file != own:
            files.append((cfg_file, f"{name}/config.json"))
    if lacking:
        return "missing " + "; ".join(lacking)
    ds, setting, methods, seeds, precision, commit, gpu = zip(*info)
    for what, values in (("dataset", ds), ("setting", setting), ("precision", precision), ("commit", commit)):
        if len(set(values)) > 1:
            return f"the runs differ in {what}: {sorted(set(values))}"
    return (archive_name(ds[0], setting[0], methods, seeds, precision[0], commit[0]), files,
            " + ".join(sorted(set(gpu))), [r[0] for r in runs])


def plan_e1(out_root, commit, gpu):
    """E1 has no run folders: its results are OUT_ROOT/E1/soft_eval_<dataset>_s<seed>.json and .log."""
    plans = []
    for ds, precision, seeds in (("inr", "amp", (1993, 1994, 1995)), ("cub", "fp32", (1993,))):
        names = [f"soft_eval_{ds}_s{s}" for s in seeds]
        gone = [n for n in names if not os.path.isfile(os.path.join(out_root, "E1", n + ".json"))]
        if gone:
            plans.append(f"missing E1/{', E1/'.join(gone)}")
            continue
        files = [(p, f"E1/{os.path.basename(p)}") for n in names for p in find(os.path.join(out_root, "E1"), n + ".*")]
        plans.append((archive_name(DATASET[ds], "b0-inc20-10t", ["c3a-rf-hard-soft-eval"], seeds, precision, commit),
                      files, gpu, names))
    return plans


def write_zip(path, files):
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for src, name in files:             # weights do not compress; storing them is much faster
            z.write(src, name, zipfile.ZIP_STORED if src.endswith(".pt") else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp) as z:
        bad = z.testzip()
        if bad or len(z.namelist()) != len(files):
            sys.exit(f"{tmp} is damaged ({bad or 'files missing'})")
    h = hashlib.sha256()
    with open(tmp, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    os.replace(tmp, path)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_root")
    ap.add_argument("--dest")
    ap.add_argument("--sessions", nargs="*", help="default: every session of the queue script")
    ap.add_argument("--list", action="store_true", help="only show what would be written")
    a = ap.parse_args()
    out_root = os.path.abspath(os.path.expanduser(a.out_root))
    dest = os.path.abspath(os.path.expanduser(a.dest or os.path.join(out_root, "..", "benchmark_archives_4090")))
    with open(os.path.join(ROOT, QUEUE), encoding="utf-8") as f:
        sessions = a.sessions or re.search(r'^ALL="([^"]+)"', f.read(), re.M).group(1).split()

    plans, left_out = [], 0
    metas = find(out_root, "*_s[0-9]*/run_meta.json")
    any_meta = read_json(metas[0]) if metas else {"git_commit": "unknown", "gpu": "unknown"}
    for s in sessions:
        for p in plan_e1(out_root, any_meta["git_commit"], any_meta["gpu"]) if s == "E1" else [plan_runs(s, out_root)]:
            if isinstance(p, str):
                print(f"  {s:3} LEFT OUT  {p}")
                left_out += 1
            else:
                plans.append((s, *p))
    names = [p[1] for p in plans]
    if len(set(names)) != len(names):
        sys.exit("two sessions would get the same archive name")
    total = sum(os.path.getsize(src) for p in plans for src, _ in p[2])
    for s, name, files, _, _ in plans:
        print(f"  {s:3} {sum(os.path.getsize(f) for f, _ in files) / 2**30:6.2f} GiB  {name}")
    print(f"{len(plans)} archives, {total / 2**30:.1f} GiB in total")
    if a.list or not plans:
        return 1 if left_out else 0
    os.makedirs(dest, exist_ok=True)
    free = shutil.disk_usage(dest).free
    if free < total * 1.05:
        sys.exit(f"only {free / 2**30:.1f} GiB free at {dest}")

    manifest, rows = os.path.join(dest, "MANIFEST.csv"), {}
    if os.path.isfile(manifest):
        with open(manifest, encoding="utf-8", newline="") as f:
            rows = {r["archive"]: r for r in csv.DictReader(f)}
    for i, (s, name, files, gpu, runs) in enumerate(plans, 1):
        digest = write_zip(os.path.join(dest, name), files)
        full = any(src.endswith(".pt") for src, _ in files)
        rows[name] = dict(zip(FIELDS, [name, s, "full session (with .pt)" if full else "logs and eval only", digest,
                                       os.path.getsize(os.path.join(dest, name)), gpu, " ".join(runs)]))
        with open(manifest, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows.values())
        print(f"  [{i}/{len(plans)}] OK  {digest[:12]}  {name}", flush=True)
    print(f"=== {len(plans)} archives written to {dest}, {left_out} left out ===")
    return 1 if left_out else 0


if __name__ == "__main__":
    sys.exit(main())

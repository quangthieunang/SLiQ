#!/usr/bin/env bash
# Baseline QKD + CA on 10-task CUB-200 (B0-Inc20), seeds 1993/1994/1995, FP32, in two Kaggle 2x T4
# sessions.  Counterpart of the finished C3a runs (kaggle_run_cub_c3a_3seeds_t4x2.sh); those are not
# retrained here.
#
#   scripts/kaggle_run_cub_baseline_3seeds_t4x2.sh --session 1|2 [--out-root DIR] [--data-path DIR]
#        [--gpu1-config CFG] [--c3a-ckpt-dir DIR] [--force]
#
#   --session 1   GPU0: exps/cub/qkd_paper_ca_ta_s1993_kaggle.json -> $OUT_ROOT/cub200_qkd_paper_ca_ta_s1993/
#                 GPU1: exps/cub/qkd_paper_ca_ta_s1994_kaggle.json -> $OUT_ROOT/cub200_qkd_paper_ca_ta_s1994/
#   --session 2   GPU0: exps/cub/qkd_paper_ca_ta_s1995_kaggle.json -> $OUT_ROOT/cub200_qkd_paper_ca_ta_s1995/
#                 GPU1: idle, or --gpu1-config CFG (another CUB config, with the seed written in it)
#   --c3a-ckpt-dir DIR   no training: time argmax_fast_path ON vs OFF on the C3a checkpoints
#                 final_seed1993.pt / 1994 / 1995 found under DIR (any depth)
#                 -> $OUT_ROOT/c3a_fast_path_ablation.txt + .json
#
# After ALL training, sequentially on cuda:0 and only for finished runs:
#   scripts/eval_checkpoint.py        5 modes -> <run>/eval_5modes_seed<seed>.json + eval_5modes.log
#   scripts/benchmark_checkpoints.py  -> <run>/benchmark.txt, all runs collected in $OUT_ROOT/benchmark.txt
#   then the fast-path ablation, and an artifact checklist.
# split_meta.json of the data folder is copied to $OUT_ROOT.  A run folder that already holds
# final_seed*.pt + metrics_seed*.json is not retrained unless --force.
# Exit code: 0 ok, 1 a training failed, 2 bad arguments / data, 3 prefetch failed, 4 training ok but
# post-processing failed or an artifact is missing.
# Env: OUT_ROOT, CUB_DATA_DIR, POLL (60 s), EVAL=0 / BENCH=0 (skip), EVAL_MODES, PYTHON.
set -u
cd "$(dirname "$0")/.."

ORIG_ARGS="$*"
SESSION=""
OUT_ROOT="${OUT_ROOT:-/kaggle/working/outputs}"
DATA_PATH=""
GPU1_CFG=""
C3A_DIR=""
FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --session) shift; SESSION="${1:-}" ;;
    --session=*) SESSION="${1#--session=}" ;;
    --out-root) shift; OUT_ROOT="${1:-}" ;;
    --out-root=*) OUT_ROOT="${1#--out-root=}" ;;
    --data-path) shift; DATA_PATH="${1:-}" ;;
    --data-path=*) DATA_PATH="${1#--data-path=}" ;;
    --gpu1-config) shift; GPU1_CFG="${1:-}" ;;
    --gpu1-config=*) GPU1_CFG="${1#--gpu1-config=}" ;;
    --c3a-ckpt-dir) shift; C3A_DIR="${1:-}" ;;
    --c3a-ckpt-dir=*) C3A_DIR="${1#--c3a-ckpt-dir=}" ;;
    --force) FORCE=1 ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown argument: '$1' (see --help)" >&2; exit 2 ;;
  esac
  [ $# -gt 0 ] && shift
done

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_HOME="${TORCH_HOME:-/kaggle/tmp/cache/torch}"
export HF_HOME="${HF_HOME:-/kaggle/tmp/cache/hf}"
export CUB_DATA_DIR="${CUB_DATA_DIR:-/kaggle/working/data/cub}"
DATA_PATH="${DATA_PATH:-$CUB_DATA_DIR}"
export CUB_DATA_DIR="$DATA_PATH"          # one data root for training, eval and every child process
PY="${PYTHON:-python}"                    # interpreter (tests swap in a stub)
POLL="${POLL:-60}"
EVAL="${EVAL:-1}"
BENCH="${BENCH:-1}"
EVAL_MODES="${EVAL_MODES:-as_trained,argmax,uniform,oracle,backbone_only}"
SEEDS_C3A=(1993 1994 1995)
C3A_CFG='exps/cub/stiefel_c3a_fp32_argmax_s{seed}_kaggle.json'

compact() { tr -d ' \t\r\n' < "$1"; }
json_seed() { compact "$1" | sed -n 's/.*"seed":\[\{0,1\}\([0-9][0-9]*\).*/\1/p'; }
is_argmax() { compact "$1" | grep -q '"inference_routing":"argmax"'; }
run_name() {   # <cfg> <seed> -> cub200_<config without _s<seed>_kaggle>_s<seed>
  local b; b="$(basename "$1" .json)"
  if [[ "$b" =~ ^(.*)_s[0-9]+_kaggle$ ]]; then b="${BASH_REMATCH[1]}"; fi
  echo "cub200_${b}_s$2"
}

# ------------------------------------------------- jobs: index = GPU; everything checked before launch
[ -n "$OUT_ROOT" ] || { echo "--out-root is empty" >&2; exit 2; }
case "$SESSION" in
  1) CFGS=(exps/cub/qkd_paper_ca_ta_s1993_kaggle.json exps/cub/qkd_paper_ca_ta_s1994_kaggle.json)
     [ -z "$GPU1_CFG" ] || { echo "--gpu1-config is only for --session 2 (session 1 uses both GPUs)" >&2; exit 2; } ;;
  2) CFGS=(exps/cub/qkd_paper_ca_ta_s1995_kaggle.json)
     [ -z "$GPU1_CFG" ] || CFGS+=("$GPU1_CFG") ;;
  *) echo "--session must be 1 or 2 (got '$SESSION')" >&2; exit 2 ;;
esac
SEEDS=(); NAMES=(); OUTS=()
for c in "${CFGS[@]}"; do
  [ -f "$c" ] || { echo "config not found: $c" >&2; exit 2; }
  compact "$c" | grep -q '"dataset":"cub"' || { echo "not a CUB config: $c" >&2; exit 2; }
  s="$(json_seed "$c")"; [ -n "$s" ] || { echo "no seed in $c" >&2; exit 2; }
  n="$(run_name "$c" "$s")"
  SEEDS+=("$s"); NAMES+=("$n"); OUTS+=("$OUT_ROOT/$n")
done
if [ "${#NAMES[@]}" -eq 2 ] && [ "${NAMES[0]}" = "${NAMES[1]}" ]; then
  echo "both GPUs would write to ${NAMES[0]}" >&2; exit 2
fi
if [ ! -d "$DATA_PATH/train" ] || [ ! -d "$DATA_PATH/test" ]; then
  echo "CUB not prepared at $DATA_PATH (run scripts/prepare_cub_kaggle.py)" >&2; exit 2
fi

C3A_CKPTS=()
if [ -n "$C3A_DIR" ]; then
  [ -d "$C3A_DIR" ] || { echo "--c3a-ckpt-dir not found: $C3A_DIR" >&2; exit 2; }
  for s in "${SEEDS_C3A[@]}"; do
    # a folder tree may also hold baseline checkpoints with the same file name
    hits="$(find -L "$C3A_DIR" -type f -name "final_seed$s.pt" 2>/dev/null | grep -v 'qkd_paper' | sort)"
    c3a="$(printf '%s\n' "$hits" | grep -i 'c3a')"; [ -n "$c3a" ] && hits="$c3a"
    n="$(printf '%s' "$hits" | grep -c .)"
    if [ "$n" -eq 0 ]; then echo "WARNING: no C3a final_seed$s.pt under $C3A_DIR" >&2; continue; fi
    f="$(printf '%s\n' "$hits" | head -n 1)"
    [ "$n" -gt 1 ] && echo "WARNING: $n files final_seed$s.pt under $C3A_DIR, using $f" >&2
    C3A_CKPTS+=("$f")
  done
  [ "${#C3A_CKPTS[@]}" -gt 0 ] || { echo "no C3a final_seed{1993,1994,1995}.pt under $C3A_DIR" >&2; exit 2; }
fi

mkdir -p "$TORCH_HOME" "$HF_HOME" "$OUT_ROOT"
NCLS=$(find -L "$DATA_PATH/train" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l | tr -d ' ')
[ "$NCLS" = "200" ] || echo "WARNING: $DATA_PATH/train has $NCLS class folders (expected 200)" >&2
if [ -f "$DATA_PATH/split_meta.json" ]; then cp "$DATA_PATH/split_meta.json" "$OUT_ROOT/split_meta.json"
else echo "WARNING: no $DATA_PATH/split_meta.json (re-run scripts/prepare_cub_kaggle.py)" >&2; fi
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
[ "${NGPU:-0}" -gt 0 ] && [ "$NGPU" -lt "${#CFGS[@]}" ] && \
  echo "WARNING: only $NGPU GPU visible; the GPU1 job will fail (Kaggle accelerator must be 'GPU T4 x2')" >&2

GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
GIT_BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
jstr() { local s="$1"; s="${s//\\/\\\\}"; s="${s//\"/\\\"}"; printf '"%s"' "$s"; }
write_meta() {   # <gpu>
  {
    echo "{"
    echo "  \"git_commit\": $(jstr "$GIT_COMMIT"), \"git_branch\": $(jstr "$GIT_BRANCH"),"
    echo "  \"command\": $(jstr "scripts/kaggle_run_cub_baseline_3seeds_t4x2.sh $ORIG_ARGS"),"
    echo "  \"session\": $SESSION, \"gpu\": $1, \"config\": $(jstr "${CFGS[$1]}"), \"seed\": ${SEEDS[$1]}, \"run\": $(jstr "${NAMES[$1]}"),"
    echo "  \"use_amp\": false, \"data_path\": $(jstr "$DATA_PATH"),"
    echo "  \"started_utc\": $(jstr "$(date -u +%Y-%m-%dT%H:%M:%SZ)")"
    echo "}"
  } > "${OUTS[$1]}/run_meta.json"
}

echo "[setup] session=$SESSION FP32 out_root=$OUT_ROOT data=$DATA_PATH ($NCLS classes) commit=$GIT_COMMIT ($GIT_BRANCH)"
echo "[prefetch] pretrained ViT-B/16 in21k (once, before forking)"
"$PY" scripts/prefetch_pretrained.py || { echo "prefetch failed" >&2; exit 3; }

# ------------------------------------------------------------------ training, one process per GPU
T0=$(date +%s)
PIDS=()
for i in "${!CFGS[@]}"; do
  out="${OUTS[$i]}"; mkdir -p "$out"
  if [ "$FORCE" != "1" ] && ls "$out"/final_seed*.pt >/dev/null 2>&1 && ls "$out"/metrics_seed*.json >/dev/null 2>&1; then
    echo "[skip] GPU$i ${NAMES[$i]}: already trained (--force retrains)"
    PIDS+=(""); continue
  fi
  write_meta "$i"
  echo "[launch] GPU$i: ${CFGS[$i]} seed=${SEEDS[$i]} -> $out"
  CUDA_VISIBLE_DEVICES=$i "$PY" -u main.py --config "${CFGS[$i]}" --exp "${NAMES[$i]}" \
      --output-dir "$out" --data-path "$DATA_PATH" --no-amp > "$out/stdout.log" 2>&1 &
  PIDS+=($!)
done

alive() { local p; for p in "${PIDS[@]}"; do [ -n "$p" ] && kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
while alive; do
  sleep "$POLL"
  echo "----- session $SESSION  $(date +%H:%M:%S)  elapsed $(( ($(date +%s) - T0) / 60 )) min -----"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu \
             --format=csv,noheader 2>/dev/null
  for i in "${!PIDS[@]}"; do
    state=running
    { [ -z "${PIDS[$i]}" ] || ! kill -0 "${PIDS[$i]}" 2>/dev/null; } && state=done
    echo "GPU$i s${SEEDS[$i]} [$state]: $(tail -n 1 "${OUTS[$i]}/train.log" 2>/dev/null | cut -c1-200)"
  done
done

TRAIN_FAIL=0; DONE=()
for i in "${!PIDS[@]}"; do
  rc=0
  [ -z "${PIDS[$i]}" ] || { wait "${PIDS[$i]}"; rc=$?; }
  echo "exit code GPU$i seed ${SEEDS[$i]} = $rc (${NAMES[$i]})"
  if [ "$rc" -ne 0 ]; then
    echo "FAILED: GPU$i seed ${SEEDS[$i]} (${NAMES[$i]}) exit $rc - see ${OUTS[$i]}/stdout.log" >&2
    tail -n 15 "${OUTS[$i]}/stdout.log" >&2 2>/dev/null
    TRAIN_FAIL=1
  elif ls "${OUTS[$i]}"/final_seed*.pt >/dev/null 2>&1; then
    DONE+=("$i")
  fi
done
echo "training done after $(( ($(date +%s) - T0) / 60 )) min"

# ------------------------------------------------------- post-processing on cuda:0, sequential
POST_FAIL=0
if [ "$EVAL" != "0" ]; then
  for i in ${DONE[@]+"${DONE[@]}"}; do
    out="${OUTS[$i]}"; seed="${SEEDS[$i]}"
    echo "[eval] ${NAMES[$i]}: $EVAL_MODES"
    CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/eval_checkpoint.py "$out" --device cuda:0 --data-path "$DATA_PATH" \
        --modes "$EVAL_MODES" --out "$out/eval_5modes_seed${seed}.json" --no-amp 2>&1 | tee "$out/eval_5modes.log"
    if [ "${PIPESTATUS[0]}" -ne 0 ]; then
      echo "eval failed for $out (training results are kept)" >&2; POST_FAIL=1; continue
    fi
    # as_trained of the eval must reproduce the last-task accuracy the training reported
    "$PY" - "$out" "$seed" <<'PYCHECK' || echo "WARNING: as_trained-vs-A_B check could not run for $out" >&2
import json, os, sys
out, seed = sys.argv[1:3]
ev = json.load(open(os.path.join(out, "eval_5modes_seed%s.json" % seed)))
top = {r["mode"]: r["top1"] for r in ev["results"]}
ab = json.load(open(os.path.join(out, "metrics_seed%s.json" % seed)))["final_accuracy"]
if "as_trained" in top:
    d = abs(top["as_trained"] - ab)
    print("[check] %s: eval as_trained = %.2f | training A_B = %.2f | |diff| = %.2f  %s" % (
        os.path.basename(out), top["as_trained"], ab, d,
        "OK" if d <= 0.1 else "WARNING: differs by more than 0.1 point"))
PYCHECK
  done
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 2>/dev/null | head -n 1)"
if [ "$BENCH" != "0" ]; then
  for i in ${DONE[@]+"${DONE[@]}"}; do
    out="${OUTS[$i]}"; ROUT=(); RNAME="config routing"
    if is_argmax "${CFGS[$i]}"; then ROUT=(--inference-routing argmax); RNAME="argmax (argmax_fast_path on)"; fi
    echo "[benchmark] ${NAMES[$i]} on cuda:0 ($RNAME)"
    {
      echo "# ${NAMES[$i]}: ${CFGS[$i]} | routing=$RNAME | amp=0 | gpu=${GPU_NAME:-?} | commit=$GIT_COMMIT"
      CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/benchmark_checkpoints.py "$out" --device cuda:0 --batch 32 \
          ${ROUT[@]+"${ROUT[@]}"}
    } 2>&1 | tee "$out/benchmark.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "benchmark failed for $out (training results are kept)" >&2; POST_FAIL=1; }
  done
  if [ "${#DONE[@]}" -gt 0 ]; then       # every CUB run under OUT_ROOT, also those of an earlier session
    : > "$OUT_ROOT/benchmark.txt"
    for f in "$OUT_ROOT"/cub200_*/benchmark.txt; do
      [ -f "$f" ] && { cat "$f"; echo; } >> "$OUT_ROOT/benchmark.txt"
    done
    echo "[benchmark] collected -> $OUT_ROOT/benchmark.txt"
  fi
fi

if [ "${#C3A_CKPTS[@]}" -gt 0 ]; then
  ABL="$OUT_ROOT/c3a_fast_path_ablation"
  echo "[ablation] argmax_fast_path ON vs OFF on cuda:0: ${C3A_CKPTS[*]}"
  {
    echo "# C3a FP32 argmax, argmax_fast_path ON vs OFF | amp=0 | gpu=${GPU_NAME:-?} | commit=$GIT_COMMIT"
    CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/benchmark_checkpoints.py "${C3A_CKPTS[@]}" --config "$C3A_CFG" \
        --inference-routing argmax --argmax-fast-path both --device cuda:0 --batch 32 \
        --data-path "$DATA_PATH" --json "$ABL.json"
  } 2>&1 | tee "$ABL.txt"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "fast-path ablation failed (see $ABL.txt)" >&2; POST_FAIL=1; }
fi

# ------------------------------------------------------------------ artifact checklist
MISSING=0
check() {   # <dir> <glob>
  local f; f="$(ls "$1"/$2 2>/dev/null | head -n 1)"
  if [ -n "$f" ] && [ -s "$f" ]; then printf "  [ok]      %-34s %8s\n" "$(basename "$f")" "$(du -h "$f" | cut -f1)"
  else printf "  [MISSING] %s\n" "$2"; MISSING=1; fi
}
echo "================ artifacts ================"
for i in "${!OUTS[@]}"; do
  echo "${NAMES[$i]}  (seed ${SEEDS[$i]})"
  for g in train.log "metrics_seed*.json" "eval_5modes_seed*.json" benchmark.txt "final_seed*.pt"; do
    check "${OUTS[$i]}" "$g"
  done
done
echo "$OUT_ROOT"
check "$OUT_ROOT" split_meta.json
check "$OUT_ROOT" benchmark.txt
if [ -n "$C3A_DIR" ]; then
  check "$OUT_ROOT" c3a_fast_path_ablation.txt
  check "$OUT_ROOT" c3a_fast_path_ablation.json
fi
echo "total wall time $(( ($(date +%s) - T0) / 60 )) min"

if [ "$TRAIN_FAIL" -ne 0 ]; then echo "RESULT: at least one training FAILED (see FAILED lines above)" >&2; exit 1; fi
if [ "$POST_FAIL" -ne 0 ] || [ "$MISSING" -ne 0 ]; then
  echo "RESULT: training ok, but post-processing failed or artifacts are missing" >&2; exit 4
fi
echo "RESULT: session $SESSION complete"
exit 0

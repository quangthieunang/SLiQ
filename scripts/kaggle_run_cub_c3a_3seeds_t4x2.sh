#!/usr/bin/env bash
# Full 10-task CUB-200 (B0-Inc20) for C3a FP32 + argmax routing, seeds 1993/1994/1995, on Kaggle 2x T4.
# Job-level parallelism: one training per GPU (no DataParallel/DDP), two waves.
#
#   scripts/kaggle_run_cub_c3a_3seeds_t4x2.sh [--wave all|1|2] [--out-root DIR] [--data-path DIR]
#        [--amp] [--wave2-gpu1-cfg CFG] [--wave2-gpu1-seed N] [--force]
#
#   wave 1   GPU0: exps/cub/stiefel_c3a_fp32_argmax_s1993_kaggle.json -> $OUT_ROOT/cub200_c3a_argmax_s1993/
#            GPU1: exps/cub/stiefel_c3a_fp32_argmax_s1994_kaggle.json -> $OUT_ROOT/cub200_c3a_argmax_s1994/
#   wave 2   GPU0: exps/cub/stiefel_c3a_fp32_argmax_s1995_kaggle.json -> $OUT_ROOT/cub200_c3a_argmax_s1995/
#            GPU1: only with --wave2-gpu1-cfg (e.g. exps/cub/qkd_paper_ca_kaggle.json) ->
#                  $OUT_ROOT/cub200_<config name>_s<seed>/  (--wave2-gpu1-seed needs main.py --seed)
#   --wave all (default) runs wave 1 then wave 2 in one session (~2.2 h each on T4 + ~0.6 h eval).
#
# Always all 10 tasks (no --max-tasks).  FP32 by default (--amp turns autocast on and adds _amp to
# the folder names).  A folder that already holds final_seed*.pt + metrics_seed*.json is not retrained
# unless --force.  After ALL training has finished, sequentially on cuda:0 and only for finished runs:
#   scripts/eval_checkpoint.py   as_trained,argmax,uniform,oracle,backbone_only
#                                -> <run>/eval_5modes_seed<seed>.json + <run>/eval_5modes.log,
#                                then argmax top-1 vs the task-9 A_B of train.log (warns if > 0.1)
#   scripts/benchmark_checkpoints.py  (argmax runs: --inference-routing argmax, cached fast path)
#                                -> <run>/benchmark.txt, all runs collected in $OUT_ROOT/benchmark.txt
# and finally an artifact checklist.  Exit code: 1 if a training failed, 4 if only post-processing
# failed or an artifact is missing, 0 otherwise.
# Env: OUT_ROOT, CUB_DATA_DIR, POLL (60 s), EVAL=0 / BENCH=0 (skip), EVAL_MODES, PYTHON.
set -u
cd "$(dirname "$0")/.."

ORIG_ARGS="$*"
WAVE="${WAVE:-all}"
OUT_ROOT="${OUT_ROOT:-/kaggle/working/outputs}"
DATA_PATH=""
USE_AMP="${USE_AMP:-0}"
W2_CFG="${WAVE2_GPU1_CFG:-}"
W2_SEED="${WAVE2_GPU1_SEED:-}"
FORCE="${FORCE:-0}"
while [ $# -gt 0 ]; do
  case "$1" in
    --wave) shift; WAVE="${1:-}" ;;
    --wave=*) WAVE="${1#--wave=}" ;;
    --out-root) shift; OUT_ROOT="${1:-}" ;;
    --out-root=*) OUT_ROOT="${1#--out-root=}" ;;
    --data-path) shift; DATA_PATH="${1:-}" ;;
    --data-path=*) DATA_PATH="${1#--data-path=}" ;;
    --amp) USE_AMP=1 ;;
    --no-amp) USE_AMP=0 ;;
    --wave2-gpu1-cfg) shift; W2_CFG="${1:-}" ;;
    --wave2-gpu1-cfg=*) W2_CFG="${1#--wave2-gpu1-cfg=}" ;;
    --wave2-gpu1-seed) shift; W2_SEED="${1:-}" ;;
    --wave2-gpu1-seed=*) W2_SEED="${1#--wave2-gpu1-seed=}" ;;
    --force) FORCE=1 ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "unknown argument: '$1' (see --help)" >&2; exit 2 ;;
  esac
  shift
done
case "$WAVE" in all|1|2) ;; *) echo "--wave must be all | 1 | 2 (got '$WAVE')" >&2; exit 2 ;; esac
[ -n "$OUT_ROOT" ] || { echo "--out-root is empty" >&2; exit 2; }
if [ -n "$W2_SEED" ] && ! [[ "$W2_SEED" =~ ^[0-9]+$ ]]; then
  echo "--wave2-gpu1-seed must be an integer (got '$W2_SEED')" >&2; exit 2
fi
if [ -n "$W2_SEED" ] && [ -z "$W2_CFG" ]; then echo "--wave2-gpu1-seed needs --wave2-gpu1-cfg" >&2; exit 2; fi
if [ -n "$W2_CFG" ] && [ "$WAVE" = "1" ]; then
  echo "WARNING: --wave2-gpu1-cfg is ignored with --wave 1" >&2
fi

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_HOME="${TORCH_HOME:-/kaggle/tmp/cache/torch}"
export HF_HOME="${HF_HOME:-/kaggle/tmp/cache/hf}"
export CUB_DATA_DIR="${CUB_DATA_DIR:-/kaggle/working/data/cub}"
DATA_PATH="${DATA_PATH:-$CUB_DATA_DIR}"
export CUB_DATA_DIR="$DATA_PATH"          # one data root for training, eval and every child process
mkdir -p "$TORCH_HOME" "$HF_HOME" "$OUT_ROOT"

PY="${PYTHON:-python}"   # interpreter (tests swap in a stub)
POLL="${POLL:-60}"       # seconds between progress reports
EVAL="${EVAL:-1}"
BENCH="${BENCH:-1}"
EVAL_MODES="${EVAL_MODES:-as_trained,argmax,uniform,oracle,backbone_only}"
if [ "$USE_AMP" = "1" ]; then AMP_FLAG="--amp"; EVAL_AMP=""; BENCH_AMP="--amp"; TAG="_amp"
else AMP_FLAG="--no-amp"; EVAL_AMP="--no-amp"; BENCH_AMP=""; TAG=""; fi

D=exps/cub
C3A_PREFIX="cub200_c3a_argmax${TAG}"
cfg_of() { echo "$D/stiefel_c3a_fp32_argmax_s$1_kaggle.json"; }
json_seed() {   # first entry of the config's "seed" list (configs are multi-line JSON)
  tr -d ' \t\r\n' < "$1" | sed -n 's/.*"seed":\[\{0,1\}\([0-9][0-9]*\).*/\1/p'
}
is_argmax() { tr -d ' \t\r\n' < "$1" | grep -q '"inference_routing":"argmax"'; }

# ------------------------------------------------------------------ job table per wave
W1_CFGS=("$(cfg_of 1993)" "$(cfg_of 1994)"); W1_SEEDS=(1993 1994)
W1_NAMES=("${C3A_PREFIX}_s1993" "${C3A_PREFIX}_s1994")
W2_CFGS=("$(cfg_of 1995)"); W2_SEEDS=(1995); W2_NAMES=("${C3A_PREFIX}_s1995"); W2_SEEDARG=("")
if [ -n "$W2_CFG" ]; then
  [ -f "$W2_CFG" ] || { echo "config not found: $W2_CFG" >&2; exit 2; }
  s="${W2_SEED:-$(json_seed "$W2_CFG")}"
  [ -n "$s" ] || { echo "no seed in $W2_CFG (pass --wave2-gpu1-seed)" >&2; exit 2; }
  b="$(basename "$W2_CFG" .json)"
  W2_CFGS+=("$W2_CFG"); W2_SEEDS+=("$s"); W2_NAMES+=("cub200_${b}${TAG}_s${s}"); W2_SEEDARG+=("$W2_SEED")
fi
WAVES=(); case "$WAVE" in all) WAVES=(1 2) ;; *) WAVES=("$WAVE") ;; esac

for w in "${WAVES[@]}"; do
  if [ "$w" = 1 ]; then list=("${W1_CFGS[@]}"); else list=("${W2_CFGS[@]}"); fi
  for c in "${list[@]}"; do [ -f "$c" ] || { echo "config not found: $c" >&2; exit 2; }; done
done
if [ ! -d "$DATA_PATH/train" ] || [ ! -d "$DATA_PATH/test" ]; then
  echo "CUB not prepared at $DATA_PATH (run scripts/prepare_cub_kaggle.py)" >&2; exit 2
fi
NCLS=$(find -L "$DATA_PATH/train" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l | tr -d ' ')
[ "$NCLS" = "200" ] || echo "WARNING: $DATA_PATH/train has $NCLS class folders (expected 200)" >&2
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
[ -n "$NGPU" ] && [ "$NGPU" -gt 0 ] && [ "$NGPU" -lt 2 ] && \
  echo "WARNING: only $NGPU GPU visible; the GPU1 jobs will fail (Kaggle accelerator must be 'GPU T4 x2')" >&2

GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
GIT_BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
jstr() { local s="$1"; s="${s//\\/\\\\}"; s="${s//\"/\\\"}"; printf '"%s"' "$s"; }
write_meta() {   # <out> <wave> <gpu> <cfg> <seed> <name>
  {
    echo "{"
    echo "  \"git_commit\": $(jstr "$GIT_COMMIT"), \"git_branch\": $(jstr "$GIT_BRANCH"),"
    echo "  \"command\": $(jstr "scripts/kaggle_run_cub_c3a_3seeds_t4x2.sh $ORIG_ARGS"),"
    echo "  \"wave\": $2, \"gpu\": $3, \"config\": $(jstr "$4"), \"seed\": $5, \"run\": $(jstr "$6"),"
    echo "  \"use_amp\": $([ "$USE_AMP" = "1" ] && echo true || echo false), \"data_path\": $(jstr "$DATA_PATH"),"
    echo "  \"started_utc\": $(jstr "$(date -u +%Y-%m-%dT%H:%M:%SZ)")"
    echo "}"
  } > "$1/run_meta.json"
}

echo "[setup] wave=$WAVE amp=$USE_AMP out_root=$OUT_ROOT data=$DATA_PATH ($NCLS classes) commit=$GIT_COMMIT ($GIT_BRANCH)"
echo "[prefetch] pretrained ViT-B/16 in21k (once, before forking)"
"$PY" scripts/prefetch_pretrained.py || { echo "prefetch failed" >&2; exit 3; }

# results of every job of this invocation (filled by run_wave)
ALL_OUTS=(); ALL_CFGS=(); ALL_SEEDS=(); ALL_STATUS=(); TRAIN_FAIL=0
T_ALL=$(date +%s)

run_wave() {   # <wave number>; launches the wave's jobs (GPU i = job i), monitors, waits
  local w="$1" i s
  local -a cfgs seeds names seedargs pids outs
  if [ "$w" = 1 ]; then cfgs=("${W1_CFGS[@]}"); seeds=("${W1_SEEDS[@]}"); names=("${W1_NAMES[@]}"); seedargs=("" "")
  else cfgs=("${W2_CFGS[@]}"); seeds=("${W2_SEEDS[@]}"); names=("${W2_NAMES[@]}"); seedargs=("${W2_SEEDARG[@]}"); fi
  local t0; t0=$(date +%s)
  echo "================ wave $w: ${#cfgs[@]} job(s) ================"
  for i in "${!cfgs[@]}"; do
    local out="$OUT_ROOT/${names[$i]}"
    outs+=("$out"); mkdir -p "$out"
    if [ "$FORCE" != "1" ] && ls "$out"/final_seed*.pt >/dev/null 2>&1 && ls "$out"/metrics_seed*.json >/dev/null 2>&1; then
      echo "[skip] GPU$i ${names[$i]}: already trained (final_seed*.pt + metrics present; --force retrains)"
      pids+=("")
      continue
    fi
    write_meta "$out" "$w" "$i" "${cfgs[$i]}" "${seeds[$i]}" "${names[$i]}"
    local -a sarg=(); [ -n "${seedargs[$i]}" ] && sarg=(--seed "${seedargs[$i]}")
    echo "[launch] wave $w GPU$i: ${cfgs[$i]} seed=${seeds[$i]} -> $out"
    CUDA_VISIBLE_DEVICES=$i "$PY" -u main.py --config "${cfgs[$i]}" --exp "${names[$i]}" \
        --output-dir "$out" --data-path "$DATA_PATH" ${sarg[@]+"${sarg[@]}"} $AMP_FLAG \
        > "$out/stdout.log" 2>&1 &
    pids+=($!)
  done
  echo "[launch] PIDs: ${pids[*]:-none}"

  alive() { local p; for p in "${pids[@]}"; do [ -n "$p" ] && kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
  while alive; do
    sleep "$POLL"
    echo "----- wave $w  $(date +%H:%M:%S)  elapsed $(( ($(date +%s) - t0) / 60 )) min -----"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu \
               --format=csv,noheader 2>/dev/null
    for i in "${!pids[@]}"; do
      local state=running
      { [ -z "${pids[$i]}" ] || ! kill -0 "${pids[$i]}" 2>/dev/null; } && state=done
      echo "GPU$i s${seeds[$i]} [$state]: $(tail -n 1 "${outs[$i]}/train.log" 2>/dev/null | cut -c1-200)"
    done
  done

  for i in "${!pids[@]}"; do
    if [ -z "${pids[$i]}" ]; then s=0
    else wait "${pids[$i]}"; s=$?; fi
    echo "exit code wave $w GPU$i seed ${seeds[$i]} = $s (${names[$i]})"
    if [ "$s" -ne 0 ]; then
      echo "FAILED: wave $w GPU$i seed ${seeds[$i]} (${names[$i]}) exit $s - see ${outs[$i]}/stdout.log" >&2
      tail -n 15 "${outs[$i]}/stdout.log" >&2 2>/dev/null
      TRAIN_FAIL=1
    fi
    ALL_OUTS+=("${outs[$i]}"); ALL_CFGS+=("${cfgs[$i]}"); ALL_SEEDS+=("${seeds[$i]}"); ALL_STATUS+=("$s")
  done
  echo "wave $w done after $(( ($(date +%s) - t0) / 60 )) min"
}

for w in "${WAVES[@]}"; do run_wave "$w"; done
echo "all training done after $(( ($(date +%s) - T_ALL) / 60 )) min"

# ------------------------------------------------- post-processing on cuda:0, sequential
DONE=(); DONE_CFG=(); DONE_SEED=()
for i in "${!ALL_OUTS[@]}"; do
  if [ "${ALL_STATUS[$i]}" -eq 0 ] && ls "${ALL_OUTS[$i]}"/final_seed*.pt >/dev/null 2>&1; then
    DONE+=("${ALL_OUTS[$i]}"); DONE_CFG+=("${ALL_CFGS[$i]}"); DONE_SEED+=("${ALL_SEEDS[$i]}")
  fi
done
POST_FAIL=0

if [ "$EVAL" != "0" ] && [ ${#DONE[@]} -gt 0 ]; then
  for i in "${!DONE[@]}"; do
    out="${DONE[$i]}"; seed="${DONE_SEED[$i]}"
    ev_json="$out/eval_5modes_seed${seed}.json"
    echo "[eval] $(basename "$out"): $EVAL_MODES -> $ev_json"
    CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/eval_checkpoint.py "$out" --device cuda:0 --data-path "$DATA_PATH" \
        --modes "$EVAL_MODES" --out "$ev_json" $EVAL_AMP 2>&1 | tee "$out/eval_5modes.log"
    if [ "${PIPESTATUS[0]}" -ne 0 ]; then
      echo "eval failed for $out (training results are kept)" >&2; POST_FAIL=1; continue
    fi
    # argmax top-1 of the eval must reproduce the last-task A_B the training logged
    "$PY" - "$out" "$seed" <<'PYCHECK' || echo "WARNING: argmax-vs-A_B check could not run for $out" >&2
import glob, json, os, re, sys
out, seed = sys.argv[1], sys.argv[2]
ev = json.load(open(os.path.join(out, "eval_5modes_seed%s.json" % seed)))
top = {r["mode"]: r["top1"] for r in ev.get("results", [])}
curve = None
log = os.path.join(out, "train.log")
if os.path.isfile(log):
    for line in open(log, encoding="utf-8", errors="replace"):
        if "CNN top1 curve:" in line:
            s = line.split("CNN top1 curve:", 1)[1].replace("np.float64(", "").replace(")", "")
            curve = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", s)]
src = "train.log"
if not curve:
    m = sorted(glob.glob(os.path.join(out, "metrics_seed*.json")))
    curve = json.load(open(m[0])).get("top1_curve") if m else None
    src = "metrics json"
if not curve or "argmax" not in top:
    print("[check] %s: nothing to compare (curve=%s, modes=%s)" % (os.path.basename(out), bool(curve), sorted(top)))
    sys.exit(0)
ab, am = curve[-1], top["argmax"]
d = abs(am - ab)
flag = "OK" if d <= 0.1 else "WARNING: differs by more than 0.1 point"
print("[check] %s: eval argmax top-1 = %.2f | %s A_B (task %d) = %.2f | |diff| = %.2f  %s"
      % (os.path.basename(out), am, src, len(curve) - 1, ab, d, flag))
if "as_trained" in top:
    print("[check] %s: eval as_trained top-1 = %.2f" % (os.path.basename(out), top["as_trained"]))
if d > 0.1:
    sys.stderr.write("WARNING: %s argmax %.2f vs A_B %.2f\n" % (out, am, ab))
PYCHECK
  done
fi

if [ "$BENCH" != "0" ] && [ ${#DONE[@]} -gt 0 ]; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 2>/dev/null | head -n 1)"
  for i in "${!DONE[@]}"; do
    out="${DONE[$i]}"
    if is_argmax "${DONE_CFG[$i]}"; then ROUT=(--inference-routing argmax); RNAME="argmax (argmax_fast_path on)"
    else ROUT=(); RNAME="config routing"; fi
    echo "[benchmark] $(basename "$out") on cuda:0 ($RNAME)"
    {
      echo "# $(basename "$out"): ${DONE_CFG[$i]} | routing=$RNAME | amp=$USE_AMP | gpu=${GPU_NAME:-?} | commit=$GIT_COMMIT"
      CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/benchmark_checkpoints.py "$out" --device cuda:0 --batch 32 \
          $BENCH_AMP ${ROUT[@]+"${ROUT[@]}"}
    } 2>&1 | tee "$out/benchmark.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "benchmark failed for $out (training results are kept)" >&2; POST_FAIL=1; }
  done
  # collected table of every CUB run under OUT_ROOT (also the ones of an earlier wave)
  : > "$OUT_ROOT/benchmark.txt"
  for f in "$OUT_ROOT"/cub200_*/benchmark.txt; do
    [ -f "$f" ] && { cat "$f"; echo; } >> "$OUT_ROOT/benchmark.txt"
  done
  echo "[benchmark] collected -> $OUT_ROOT/benchmark.txt"
fi

# ------------------------------------------------------------------ artifact checklist
MISSING=0
fsize() { du -h "$1" 2>/dev/null | cut -f1; }
check() {   # <dir> <glob>
  local f; f="$(ls "$1"/$2 2>/dev/null | head -n 1)"
  if [ -n "$f" ] && [ -s "$f" ]; then printf "  [ok]      %-34s %8s\n" "$(basename "$f")" "$(fsize "$f")"
  else printf "  [MISSING] %s\n" "$2"; MISSING=1; fi
}
echo "================ artifacts ================"
for i in "${!ALL_OUTS[@]}"; do
  out="${ALL_OUTS[$i]}"
  echo "$(basename "$out")  (seed ${ALL_SEEDS[$i]}, train exit ${ALL_STATUS[$i]})"
  for g in train.log "metrics_seed*.json" "final_seed*.pt" "eval_5modes_seed*.json" eval_5modes.log benchmark.txt; do
    check "$out" "$g"
  done
  ca="$(ls "$out"/ca_stats_seed*.pt 2>/dev/null | head -n 1)"
  [ -n "$ca" ] && printf "  [info]    %-34s %8s  (CA statistics, not needed for eval/benchmark)\n" "$(basename "$ca")" "$(fsize "$ca")"
done
echo "total wall time $(( ($(date +%s) - T_ALL) / 60 )) min"

if [ "$TRAIN_FAIL" -ne 0 ]; then echo "RESULT: at least one training FAILED (see FAILED lines above)" >&2; exit 1; fi
if [ "$POST_FAIL" -ne 0 ] || [ "$MISSING" -ne 0 ]; then
  echo "RESULT: training ok, but post-processing failed or artifacts are missing" >&2; exit 4
fi
echo "RESULT: all runs complete"
exit 0

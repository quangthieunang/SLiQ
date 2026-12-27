#!/usr/bin/env bash
# VTAB (B0-Inc10, 50 classes / 5 tasks) on Kaggle 2x T4: a queue of seeds per GPU (no DataParallel/DDP).
#
#   scripts/kaggle_run_vtab_t4x2.sh [--seeds "1993 1994 1995"] [--amp|--no-amp]
#                                   [--save-ca-stats inline|separate|none]
#                                   [--data-path DIR] [--out-root DIR] [CFG_GPU0 [CFG_GPU1]]
#
# Default = the whole 3-seed comparison in one session, 6 runs:
#   GPU0: exps/vtab/qkd_paper_ca_ta_kaggle.json (Base-TA)                    s1993 -> s1994 -> s1995
#   GPU1: exps/vtab/stiefel_c3a_fp32_argmax_rf_hard_kaggle.json (rf_hard)    s1993 -> s1994 -> s1995
# --seeds (env SEEDS; spaces or commas) is the queue of both GPUs, CFG_GPU0 / CFG_GPU1 replace their configs.
# A failed seed stops the rest of that GPU's queue; the other GPU keeps training.
# FP32 by default (--amp, or env USE_AMP=1, switches both GPUs, eval and benchmark).
# Run folder: $OUT_ROOT/vtab_<config>_s<seed>/, one per config + seed.
# Every run folder gets run_meta.json (git commit, command, seeds, AMP, split) and split_meta.json.
# When every training job has ended: on cuda:0, sequentially and only for runs that finished,
#   scripts/eval_checkpoint.py, 5 modes -> <run>/eval_5modes.json + .log   (EVAL=0 skips)
#   scripts/benchmark_checkpoints.py at T=5, one call per run (argmax runs with --inference-routing
#     argmax) -> $OUT_ROOT/benchmark.txt + a copy in every run   (BENCH=0 skips)
#   a checklist of the files every run must have.
# Exit code: 0 = all trained and post-processed, 1 = a failure (named in the output), 2 = bad arguments
# or data not prepared, 3 = no pretrained checkpoint.
# Env: OUT_ROOT, VTAB_DATA_DIR, POLL (60 s), EVAL_MODES, PYTHON.
set -u
cd "$(dirname "$0")/.."

ORIG_ARGS="$*"
SEEDS="${SEEDS:-1993 1994 1995}"
USE_AMP="${USE_AMP:-0}"
SAVE_CA_STATS="${SAVE_CA_STATS:-}"      # empty: keep the config's value
OUT_ROOT="${OUT_ROOT:-/kaggle/working/outputs}"
DATA_PATH="${VTAB_DATA_DIR:-/kaggle/working/data/vtab}"
POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --amp) USE_AMP=1 ;;
    --no-amp) USE_AMP=0 ;;
    --seeds) shift; SEEDS="${1:-}" ;;
    --seeds=*) SEEDS="${1#--seeds=}" ;;
    --save-ca-stats) shift; SAVE_CA_STATS="${1:-?}" ;;
    --save-ca-stats=*) SAVE_CA_STATS="${1#--save-ca-stats=}"; SAVE_CA_STATS="${SAVE_CA_STATS:-?}" ;;
    --data-path) shift; DATA_PATH="${1:-}" ;;
    --data-path=*) DATA_PATH="${1#--data-path=}" ;;
    --out-root) shift; OUT_ROOT="${1:-}" ;;
    --out-root=*) OUT_ROOT="${1#--out-root=}" ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *) POS+=("$1") ;;
  esac
  shift
done
[ -n "$OUT_ROOT" ] || { echo "--out-root needs a folder" >&2; exit 2; }
[ -n "$DATA_PATH" ] || { echo "--data-path needs a folder" >&2; exit 2; }
case "$SAVE_CA_STATS" in
  ""|inline|separate|none) ;;
  *) echo "--save-ca-stats must be inline, separate or none (got '$SAVE_CA_STATS')" >&2; exit 2 ;;
esac
if [ ${#POS[@]} -gt 2 ]; then echo "at most two configs (one per GPU)" >&2; exit 2; fi
read -r -a SEED_LIST <<< "${SEEDS//,/ }"
[ ${#SEED_LIST[@]} -gt 0 ] || { echo "--seeds needs at least one integer" >&2; exit 2; }
for s in "${SEED_LIST[@]}"; do
  [[ "$s" =~ ^[0-9]+$ ]] || { echo "seed must be an integer (got '$s')" >&2; exit 2; }
done
if [ "$(printf '%s\n' "${SEED_LIST[@]}" | sort -u | wc -l)" -ne ${#SEED_LIST[@]} ]; then
  echo "--seeds has a repeated seed: ${SEED_LIST[*]}" >&2; exit 2
fi

compact() { tr -d ' \t\r\n' < "$1"; }
json_seed() { compact "$1" | sed -n 's/.*"seed":\[\{0,1\}\([0-9][0-9]*\).*/\1/p'; }
is_argmax() { compact "$1" | grep -q '"inference_routing":"argmax"'; }
J_CFG=(); J_GPU=(); J_SEED=(); J_NAME=()
add_job() {   # <config> <gpu> <seed>
  local b; b="$(basename "$1" .json)"; b="${b#vtab_}"; b="${b%_kaggle}"
  [ -n "$3" ] || { echo "no \"seed\" in $1" >&2; exit 2; }
  J_CFG+=("$1"); J_GPU+=("$2"); J_SEED+=("$3"); J_NAME+=("vtab_${b}_s$3")
}
CFGS=("${POS[0]:-exps/vtab/qkd_paper_ca_ta_kaggle.json}"
      "${POS[1]:-exps/vtab/stiefel_c3a_fp32_argmax_rf_hard_kaggle.json}")
for g in 0 1; do
  [ -f "${CFGS[$g]}" ] || { echo "config not found: ${CFGS[$g]}" >&2; exit 2; }
  for s in "${SEED_LIST[@]}"; do add_job "${CFGS[$g]}" "$g" "$s"; done
done

if [ "$(printf '%s\n' "${J_NAME[@]}" | sort -u | wc -l)" -ne ${#J_NAME[@]} ]; then   # same config + seed on both GPUs
  for i in "${!J_NAME[@]}"; do J_NAME[$i]="${J_NAME[$i]}_gpu${J_GPU[$i]}"; done
fi

if [ "$USE_AMP" = "0" ]; then AMP_FLAG="--no-amp"; BENCH_AMP=""
else AMP_FLAG="--amp"; BENCH_AMP="--amp"; fi
BENCH="${BENCH:-1}"
EVAL="${EVAL:-1}"
EVAL_MODES="${EVAL_MODES:-as_trained,argmax,uniform,oracle,backbone_only}"
PY="${PYTHON:-python}"   # interpreter (tests swap in a stub)
POLL="${POLL:-60}"       # seconds between progress reports

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_HOME="${TORCH_HOME:-/kaggle/tmp/cache/torch}"
export HF_HOME="${HF_HOME:-/kaggle/tmp/cache/hf}"
export VTAB_DATA_DIR="$DATA_PATH"
for d in train test; do
  if [ ! -d "$DATA_PATH/$d" ]; then
    echo "VTAB not prepared: $DATA_PATH/$d missing (run scripts/prepare_vtab_kaggle.py)" >&2; exit 2
  fi
done
mkdir -p "$TORCH_HOME" "$HF_HOME" "$OUT_ROOT"
J_OUT=()
for n in "${J_NAME[@]}"; do J_OUT+=("$OUT_ROOT/$n"); mkdir -p "$OUT_ROOT/$n"; done

# ---------------------------------------------------------------- run metadata
jstr() { local s="$1"; s="${s//\\/\\\\}"; s="${s//\"/\\\"}"; printf '"%s"' "$s"; }
GIT_COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
SPLIT_META="$DATA_PATH/split_meta.json"
META="$OUT_ROOT/run_meta.json"
{
  echo "{"
  echo "  \"dataset\": \"vtab\", \"protocol\": \"B0-Inc10 (5 tasks)\","
  echo "  \"git_commit\": $(jstr "$GIT_COMMIT"), \"git_branch\": $(jstr "$GIT_BRANCH"),"
  echo "  \"command\": $(jstr "scripts/kaggle_run_vtab_t4x2.sh $ORIG_ARGS"), \"seeds\": $(jstr "${SEED_LIST[*]}"),"
  echo "  \"use_amp\": $([ "$USE_AMP" = "0" ] && echo false || echo true), \"save_ca_stats\": $(jstr "${SAVE_CA_STATS:-from config}"),"
  echo "  \"started_utc\": $(jstr "$(date -u +%Y-%m-%dT%H:%M:%SZ)"), \"data_path\": $(jstr "$DATA_PATH"),"
  echo "  \"jobs\": ["
  for i in "${!J_CFG[@]}"; do
    sep=","; [ "$i" -eq $(( ${#J_CFG[@]} - 1 )) ] && sep=""
    echo "    {\"gpu\": ${J_GPU[$i]}, \"config\": $(jstr "${J_CFG[$i]}"), \"seed\": ${J_SEED[$i]}, \"run\": $(jstr "${J_NAME[$i]}")}$sep"
  done
  echo "  ],"
  if [ -f "$SPLIT_META" ]; then echo "  \"split_meta\": $(cat "$SPLIT_META")"
  else echo "  \"split_meta\": null"; fi
  echo "}"
} > "$META"
for out in "${J_OUT[@]}"; do
  cp "$META" "$out/run_meta.json"
  if [ -f "$SPLIT_META" ]; then cp "$SPLIT_META" "$out/split_meta.json"; fi
done
[ -f "$SPLIT_META" ] || echo "WARNING: $SPLIT_META missing (run scripts/prepare_vtab_kaggle.py)" >&2

echo "[prefetch] pretrained ViT-B/16 in21k (once, before forking)"
"$PY" scripts/prefetch_pretrained.py || { echo "prefetch failed" >&2; exit 3; }

# ------------------------------------------------------------ training: one background queue per GPU
echo "[launch] amp=$USE_AMP save_ca_stats=${SAVE_CA_STATS:-config} data=$DATA_PATH out=$OUT_ROOT commit=$GIT_COMMIT"
T_START=$(date +%s)
RC_DIR="$(mktemp -d)"          # one exit-code file per ended job
trap 'rm -rf "$RC_DIR"' EXIT
run_queue() {   # jobs $@ one after the other on their (common) GPU; stops at the first failure
  local i rc
  for i in "$@"; do
    echo "[launch] GPU${J_GPU[$i]}: ${J_CFG[$i]} seed=${J_SEED[$i]} -> ${J_OUT[$i]}"
    CUDA_VISIBLE_DEVICES=${J_GPU[$i]} "$PY" -u main.py --config "${J_CFG[$i]}" --exp "${J_NAME[$i]}" \
        --output-dir "${J_OUT[$i]}" --data-path "$DATA_PATH" --seed "${J_SEED[$i]}" \
        ${SAVE_CA_STATS:+--save-ca-stats "$SAVE_CA_STATS"} $AMP_FLAG > "${J_OUT[$i]}/stdout.log" 2>&1
    rc=$?
    echo "$rc" > "$RC_DIR/$i"
    [ "$rc" -eq 0 ] || return "$rc"
  done
}
PIDS=(); QUEUE=()
for g in 0 1; do
  q=()
  for i in "${!J_CFG[@]}"; do if [ "${J_GPU[$i]}" -eq "$g" ]; then q+=("$i"); fi; done
  [ ${#q[@]} -gt 0 ] || continue
  ( trap - EXIT; run_queue "${q[@]}" ) &
  PIDS+=($!); QUEUE+=("${q[*]}")
done
echo "[launch] PIDs: ${PIDS[*]}"

alive() { local p; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
while alive; do
  sleep "$POLL"
  echo "----- $(date +%H:%M:%S)  elapsed $(( ($(date +%s) - T_START) / 60 )) min -----"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu \
             --format=csv,noheader 2>/dev/null
  for k in "${!PIDS[@]}"; do
    for i in ${QUEUE[$k]}; do
      if [ -f "$RC_DIR/$i" ]; then echo "GPU${J_GPU[$i]} ${J_NAME[$i]} [exit code $(cat "$RC_DIR/$i")]"; continue; fi
      if kill -0 "${PIDS[$k]}" 2>/dev/null; then
        echo "GPU${J_GPU[$i]} ${J_NAME[$i]} [running]: $(tail -n 1 "${J_OUT[$i]}/train.log" 2>/dev/null | cut -c1-200)"
      fi
      break                    # later jobs of this queue have not started
    done
  done
done

ANY_FAIL=0; DONE=()            # DONE: indices of the finished jobs
for k in "${!PIDS[@]}"; do
  wait "${PIDS[$k]}"; qs=$?
  [ "$qs" -eq 0 ] || ANY_FAIL=1
  for i in ${QUEUE[$k]}; do
    if [ ! -f "$RC_DIR/$i" ]; then
      echo "GPU${J_GPU[$i]} NOT FINISHED (${J_NAME[$i]}): its queue stopped with exit code $qs" >&2
      ANY_FAIL=1; continue
    fi
    s="$(cat "$RC_DIR/$i")"
    echo "exit code GPU${J_GPU[$i]}=$s (${J_NAME[$i]})"
    if [ "$s" -ne 0 ]; then
      echo "GPU${J_GPU[$i]} FAILED (${J_NAME[$i]}) - see ${J_OUT[$i]}/stdout.log" >&2; ANY_FAIL=1
    elif ls "${J_OUT[$i]}"/final_seed*.pt >/dev/null 2>&1; then DONE+=("$i")
    else
      echo "GPU${J_GPU[$i]} NO CHECKPOINT (${J_NAME[$i]}): exit code 0 but no final_seed*.pt" >&2; ANY_FAIL=1
    fi
  done
done
echo "all jobs ended after $(( ($(date +%s) - T_START) / 60 )) min: ${#DONE[@]}/${#J_CFG[@]} finished"

# ----------------------------------------------- post-processing (cuda:0, sequential)
POST_FAIL=0
if [ "$EVAL" != "0" ]; then
  for i in ${DONE[@]+"${DONE[@]}"}; do
    out="${J_OUT[$i]}"
    echo "[eval] $EVAL_MODES -> $out/eval_5modes.json"
    CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/eval_checkpoint.py "$out" --device cuda:0 --data-path "$DATA_PATH" \
        --modes "$EVAL_MODES" --out "$out/eval_5modes.json" $AMP_FLAG 2>&1 | tee "$out/eval_5modes.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "eval failed for $out (training results are kept)" >&2; POST_FAIL=1; }
  done
fi
if [ "$BENCH" != "0" ] && [ ${#DONE[@]} -gt 0 ]; then
  BENCH_TXT="$OUT_ROOT/benchmark.txt"
  : > "$BENCH_TXT"
  for i in "${DONE[@]}"; do
    out="${J_OUT[$i]}"
    if is_argmax "${J_CFG[$i]}"; then ROUT=(--inference-routing argmax); RNAME="argmax (argmax_fast_path on)"
    else ROUT=(); RNAME="config routing"; fi
    echo "# ${J_NAME[$i]}: ${J_CFG[$i]} | T=5 | routing=$RNAME | amp=$USE_AMP | cuda:0 alone" | tee -a "$BENCH_TXT"
    CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/benchmark_checkpoints.py "$out" --device cuda:0 --batch 32 $BENCH_AMP \
        ${ROUT[@]+"${ROUT[@]}"} 2>&1 | tee -a "$BENCH_TXT"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "benchmark failed for $out (training results are kept)" >&2; POST_FAIL=1; }
  done
  for i in "${DONE[@]}"; do cp "$BENCH_TXT" "${J_OUT[$i]}/benchmark.txt"; done
fi

# ------------------------------------------------------------------ checklist
echo "[checklist] artifacts per run"
WANT=(train.log "metrics_seed*.json" "final_seed*.pt" run_meta.json split_meta.json)
[ "$EVAL" != "0" ] && WANT+=(eval_5modes.json eval_5modes.log)
[ "$BENCH" != "0" ] && WANT+=(benchmark.txt)
for i in "${!J_OUT[@]}"; do
  miss=()
  for pat in "${WANT[@]}"; do ls "${J_OUT[$i]}"/$pat >/dev/null 2>&1 || miss+=("$pat"); done
  if [ ${#miss[@]} -eq 0 ]; then echo "  OK       ${J_NAME[$i]}"
  else echo "  MISSING  ${J_NAME[$i]}: ${miss[*]}"; fi
done
[ "$POST_FAIL" -eq 0 ] || echo "post-processing had failures (see messages above)" >&2
[ "$ANY_FAIL" -eq 0 ] && [ "$POST_FAIL" -eq 0 ]

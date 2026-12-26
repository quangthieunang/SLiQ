#!/usr/bin/env bash
# Job-level parallelism on Kaggle 2x T4: one experiment per GPU (no DataParallel/DDP).
#
#   scripts/kaggle_run_cub_t4x2.sh [--amp|--no-amp] [--pair NAME] [--seed0 N] [--seed1 N]
#                                  [--save-ca-stats inline|separate|none] [CFG_GPU0] [CFG_GPU1]
#
# --pair NAME (or env PAIR=NAME) picks the two 10-task CUB configs:
#   main    (default) GPU0 = exps/cub/qkd_paper_ca_kaggle.json      (baseline QKD + CA = Run A)
#                     GPU1 = exps/cub/stiefel_c3a_fp32_kaggle.json  (C3a, FP32 history)
#   2bit              GPU0 = exps/cub/stiefel_c3a_fp32_kaggle.json
#                     GPU1 = exps/cub/stiefel_c3a_2bit_kaggle.json  (C3a, 2-bit history)
#   legacy            GPU0 = exps/cub/qkd_paper_kaggle.json, GPU1 = exps/cub/stiefel_taylor_full_2bit.json
# Explicit CFG_GPU0 / CFG_GPU1 paths override the pair.  --seed0 / --seed1 override the seed of that
# GPU, so one file can run two seeds; --save-ca-stats overrides the configs' save_ca_stats.
# Run folder: $OUT_ROOT/<config name>/, or $OUT_ROOT/cub200_<config>_s<seed>/ for a GPU with --seedN.
# Every run folder gets run_meta.json (commit, command, seeds, split_meta.json of the data).
# After both jobs, sequentially on GPU0 and only for finished runs:
#   scripts/eval_checkpoint.py, 5 modes -> <run>/eval_5modes.json + .log
#     (on for explicit configs, off for a --pair preset; EVAL=1 / EVAL=0 forces it)
#   scripts/benchmark_checkpoints.py (ms/img) -> $OUT_ROOT/benchmark.txt + a copy in every run; argmax
#     configs are timed with argmax_fast_path on and off   (BENCH=0 skips)
# Env: OUT_ROOT, CUB_DATA_DIR, EVAL_MODES, POLL (60 s), PYTHON.
set -u
cd "$(dirname "$0")/.."

ORIG_ARGS="$*"
AMP_FLAG=""
PAIR="${PAIR:-main}"
SEED0=""; SEED1=""; SAVE_CA_STATS=""     # empty: the config's own value
POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --amp) AMP_FLAG="--amp" ;;
    --no-amp) AMP_FLAG="--no-amp" ;;
    --pair) shift; PAIR="${1:-}" ;;
    --pair=*) PAIR="${1#--pair=}" ;;
    --seed0) shift; SEED0="${1:-?}" ;;
    --seed0=*) SEED0="${1#--seed0=}"; SEED0="${SEED0:-?}" ;;
    --seed1) shift; SEED1="${1:-?}" ;;
    --seed1=*) SEED1="${1#--seed1=}"; SEED1="${SEED1:-?}" ;;
    --save-ca-stats) shift; SAVE_CA_STATS="${1:-?}" ;;
    --save-ca-stats=*) SAVE_CA_STATS="${1#--save-ca-stats=}"; SAVE_CA_STATS="${SAVE_CA_STATS:-?}" ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) POS+=("$1") ;;
  esac
  shift
done
case "$PAIR" in
  main)   DEF0=exps/cub/qkd_paper_ca_kaggle.json;     DEF1=exps/cub/stiefel_c3a_fp32_kaggle.json ;;
  2bit)   DEF0=exps/cub/stiefel_c3a_fp32_kaggle.json; DEF1=exps/cub/stiefel_c3a_2bit_kaggle.json ;;
  legacy) DEF0=exps/cub/qkd_paper_kaggle.json;        DEF1=exps/cub/stiefel_taylor_full_2bit.json ;;
  *) echo "unknown pair: '$PAIR' (main | 2bit | legacy)" >&2; exit 2 ;;
esac
for s in "$SEED0" "$SEED1"; do
  if [ -n "$s" ] && ! [[ "$s" =~ ^[0-9]+$ ]]; then echo "seed must be an integer (got '$s')" >&2; exit 2; fi
done
case "$SAVE_CA_STATS" in
  ""|inline|separate|none) ;;
  *) echo "--save-ca-stats must be inline, separate or none (got '$SAVE_CA_STATS')" >&2; exit 2 ;;
esac
CFG_GPU0="${POS[0]:-$DEF0}"
CFG_GPU1="${POS[1]:-$DEF1}"
if [ ${#POS[@]} -gt 0 ]; then PAIR=custom; EVAL="${EVAL:-1}"; else EVAL="${EVAL:-0}"; fi
OUT_ROOT="${OUT_ROOT:-/kaggle/working/outputs}"
BENCH="${BENCH:-1}"
EVAL_MODES="${EVAL_MODES:-as_trained,argmax,uniform,oracle,backbone_only}"
PY="${PYTHON:-python}"   # interpreter (tests swap in a stub)
POLL="${POLL:-60}"       # seconds between progress reports

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_HOME="${TORCH_HOME:-/kaggle/tmp/cache/torch}"
export HF_HOME="${HF_HOME:-/kaggle/tmp/cache/hf}"
export CUB_DATA_DIR="${CUB_DATA_DIR:-/kaggle/working/data/cub}"
mkdir -p "$TORCH_HOME" "$HF_HOME" "$OUT_ROOT"

for c in "$CFG_GPU0" "$CFG_GPU1"; do
  [ -f "$c" ] || { echo "config not found: $c" >&2; exit 2; }
done
[ -d "$CUB_DATA_DIR/train" ] || { echo "CUB not prepared at $CUB_DATA_DIR (run scripts/prepare_cub_kaggle.py)" >&2; exit 2; }

compact() { tr -d ' \t\r\n' < "$1"; }
json_seed() { compact "$1" | sed -n 's/.*"seed":\[\{0,1\}\([0-9][0-9]*\).*/\1/p'; }
is_argmax() { compact "$1" | grep -q '"inference_routing":"argmax"'; }
run_name() {   # <config> <seed override or "">
  local b; b="$(basename "$1" .json)"
  if [ -n "$2" ]; then
    b="${b%_kaggle}"
    if [[ "$b" =~ ^(.*)_s[0-9]+$ ]]; then b="${BASH_REMATCH[1]}"; fi   # per-seed files: show the real seed once
    b="cub200_${b}_s$2"
  fi
  echo "$b"
}
NAME0="$(run_name "$CFG_GPU0" "$SEED0")"; NAME1="$(run_name "$CFG_GPU1" "$SEED1")"
if [ "$NAME0" = "$NAME1" ]; then NAME0="${NAME0}_gpu0"; NAME1="${NAME1}_gpu1"; fi
OUT0="$OUT_ROOT/$NAME0"; OUT1="$OUT_ROOT/$NAME1"
mkdir -p "$OUT0" "$OUT1"
CA_FLAG="${SAVE_CA_STATS:+--save-ca-stats $SAVE_CA_STATS}"

# ---------------------------------------------------------------- run metadata
jstr() { local s="$1"; s="${s//\\/\\\\}"; s="${s//\"/\\\"}"; printf '"%s"' "$s"; }
GIT_COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
SPLIT_META="$CUB_DATA_DIR/split_meta.json"
case "$AMP_FLAG" in --amp) AMP_META=true ;; --no-amp) AMP_META=false ;; *) AMP_META='"from config"' ;; esac
{
  echo "{"
  echo "  \"dataset\": \"cub\", \"git_commit\": $(jstr "$GIT_COMMIT"),"
  echo "  \"command\": $(jstr "scripts/kaggle_run_cub_t4x2.sh $ORIG_ARGS"), \"pair\": $(jstr "$PAIR"),"
  echo "  \"use_amp\": $AMP_META, \"save_ca_stats\": $(jstr "${SAVE_CA_STATS:-from config}"),"
  echo "  \"started_utc\": $(jstr "$(date -u +%Y-%m-%dT%H:%M:%SZ)"),"
  echo "  \"jobs\": ["
  echo "    {\"gpu\": 0, \"config\": $(jstr "$CFG_GPU0"), \"seed\": ${SEED0:-$(json_seed "$CFG_GPU0")}, \"run\": $(jstr "$NAME0")},"
  echo "    {\"gpu\": 1, \"config\": $(jstr "$CFG_GPU1"), \"seed\": ${SEED1:-$(json_seed "$CFG_GPU1")}, \"run\": $(jstr "$NAME1")}"
  echo "  ],"
  if [ -f "$SPLIT_META" ]; then echo "  \"split_meta\": $(cat "$SPLIT_META")"
  else echo "  \"split_meta\": null"; fi
  echo "}"
} > "$OUT0/run_meta.json"
cp "$OUT0/run_meta.json" "$OUT1/run_meta.json"

echo "[prefetch] pretrained ViT-B/16 (once, before forking)"
"$PY" scripts/prefetch_pretrained.py || { echo "prefetch failed" >&2; exit 3; }

echo "[launch] pair=$PAIR  GPU0: $CFG_GPU0 ${SEED0:+seed=$SEED0 }-> $OUT0   |   GPU1: $CFG_GPU1 ${SEED1:+seed=$SEED1 }-> $OUT1   ${AMP_FLAG:+($AMP_FLAG)}"
CUDA_VISIBLE_DEVICES=0 "$PY" -u main.py --config "$CFG_GPU0" --exp "$NAME0" \
    --output-dir "$OUT0" ${SEED0:+--seed "$SEED0"} $CA_FLAG $AMP_FLAG > "$OUT0/stdout.log" 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" -u main.py --config "$CFG_GPU1" --exp "$NAME1" \
    --output-dir "$OUT1" ${SEED1:+--seed "$SEED1"} $CA_FLAG $AMP_FLAG > "$OUT1/stdout.log" 2>&1 &
PID1=$!

while kill -0 "$PID0" 2>/dev/null || kill -0 "$PID1" 2>/dev/null; do
  sleep "$POLL"
  echo "----- $(date +%H:%M:%S) -----"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu \
             --format=csv,noheader 2>/dev/null
  for pair in "GPU0:$OUT0" "GPU1:$OUT1"; do
    echo "${pair%%:*}: $(tail -n 1 "${pair#*:}/train.log" 2>/dev/null | cut -c1-200)"
  done
done

wait "$PID0"; S0=$?
wait "$PID1"; S1=$?
echo "exit codes: GPU0=$S0 ($NAME0)  GPU1=$S1 ($NAME1)"
[ "$S0" -ne 0 ] && echo "GPU0 FAILED - see $OUT0/stdout.log" >&2
[ "$S1" -ne 0 ] && echo "GPU1 FAILED - see $OUT1/stdout.log" >&2

# ------------------- post-processing: sequential on one idle GPU, only for runs that finished
DONE=(); FAST_PATH=()
if [ "$S0" -eq 0 ]; then DONE+=("$OUT0"); is_argmax "$CFG_GPU0" && FAST_PATH=(--argmax-fast-path both --data-path "$CUB_DATA_DIR"); fi
if [ "$S1" -eq 0 ]; then DONE+=("$OUT1"); is_argmax "$CFG_GPU1" && FAST_PATH=(--argmax-fast-path both --data-path "$CUB_DATA_DIR"); fi
if [ "$EVAL" != "0" ]; then
  for out in ${DONE[@]+"${DONE[@]}"}; do
    echo "[eval] $EVAL_MODES -> $out/eval_5modes.json"
    CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/eval_checkpoint.py "$out" --device cuda:0 --data-path "$CUB_DATA_DIR" \
        --modes "$EVAL_MODES" --out "$out/eval_5modes.json" $AMP_FLAG 2>&1 | tee "$out/eval_5modes.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || echo "eval failed for $out (training results are kept)" >&2
  done
fi
if [ "$BENCH" != "0" ] && [ ${#DONE[@]} -gt 0 ]; then
  echo "[benchmark] ms/img on GPU0: ${DONE[*]}"
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/benchmark_checkpoints.py "${DONE[@]}" --device cuda:0 ${AMP_FLAG%--no-amp} \
      ${FAST_PATH[@]+"${FAST_PATH[@]}"} 2>&1 | tee "$OUT_ROOT/benchmark.txt"
  [ "${PIPESTATUS[0]}" -eq 0 ] || echo "benchmark failed (training results are kept)" >&2
  for out in "${DONE[@]}"; do cp "$OUT_ROOT/benchmark.txt" "$out/benchmark.txt"; done
fi

echo "[checklist] artifacts per run"
WANT=(train.log "metrics_seed*.json" "final_seed*.pt")
[ "$EVAL" != "0" ] && WANT+=(eval_5modes.json)
[ "$BENCH" != "0" ] && WANT+=(benchmark.txt)
for out in "$OUT0" "$OUT1"; do
  miss=()
  for pat in "${WANT[@]}"; do ls "$out"/$pat >/dev/null 2>&1 || miss+=("$pat"); done
  if [ ${#miss[@]} -eq 0 ]; then echo "  OK       $(basename "$out")"
  else echo "  MISSING  $(basename "$out"): ${miss[*]}"; fi
done
[ "$S0" -eq 0 ] && [ "$S1" -eq 0 ]

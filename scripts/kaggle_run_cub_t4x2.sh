#!/usr/bin/env bash
# Job-level parallelism on Kaggle 2x T4: one experiment per GPU (no DataParallel/DDP).
#
#   scripts/kaggle_run_cub_t4x2.sh [--amp] [--pair NAME] [CFG_GPU0] [CFG_GPU1]
#
# --pair NAME (or env PAIR=NAME) picks the two 10-task CUB configs:
#   main    (default) GPU0 = exps/cub/qkd_paper_ca_kaggle.json      (baseline QKD + CA = Run A)
#                     GPU1 = exps/cub/stiefel_c3a_fp32_kaggle.json  (C3a, FP32 history)
#   2bit              GPU0 = exps/cub/stiefel_c3a_fp32_kaggle.json
#                     GPU1 = exps/cub/stiefel_c3a_2bit_kaggle.json  (C3a, 2-bit history)
#   legacy            GPU0 = exps/cub/qkd_paper_kaggle.json, GPU1 = exps/cub/stiefel_taylor_full_2bit.json
# Explicit CFG_GPU0 / CFG_GPU1 paths override the pair.  After both jobs finish,
# scripts/benchmark_checkpoints.py times every finished run on GPU0 (ms/img);
# BENCH=0 skips it.  Results: $OUT_ROOT/<config name>/, benchmark in $OUT_ROOT/benchmark.txt
set -u
cd "$(dirname "$0")/.."

AMP_FLAG=""
PAIR="${PAIR:-main}"
POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --amp) AMP_FLAG="--amp" ;;
    --pair) shift; PAIR="${1:-}" ;;
    --pair=*) PAIR="${1#--pair=}" ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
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
CFG_GPU0="${POS[0]:-$DEF0}"
CFG_GPU1="${POS[1]:-$DEF1}"
OUT_ROOT="${OUT_ROOT:-/kaggle/working/outputs}"
BENCH="${BENCH:-1}"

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

NAME0="$(basename "$CFG_GPU0" .json)"; NAME1="$(basename "$CFG_GPU1" .json)"
if [ "$NAME0" = "$NAME1" ]; then NAME0="${NAME0}_gpu0"; NAME1="${NAME1}_gpu1"; fi
OUT0="$OUT_ROOT/$NAME0"; OUT1="$OUT_ROOT/$NAME1"
mkdir -p "$OUT0" "$OUT1"

echo "[prefetch] pretrained ViT-B/16 (once, before forking)"
python scripts/prefetch_pretrained.py || { echo "prefetch failed" >&2; exit 3; }

echo "[launch] pair=$PAIR  GPU0: $CFG_GPU0 -> $OUT0   |   GPU1: $CFG_GPU1 -> $OUT1   ${AMP_FLAG:+(AMP)}"
CUDA_VISIBLE_DEVICES=0 python -u main.py --config "$CFG_GPU0" --exp "$NAME0" \
    --output-dir "$OUT0" $AMP_FLAG > "$OUT0/stdout.log" 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 python -u main.py --config "$CFG_GPU1" --exp "$NAME1" \
    --output-dir "$OUT1" $AMP_FLAG > "$OUT1/stdout.log" 2>&1 &
PID1=$!

while kill -0 "$PID0" 2>/dev/null || kill -0 "$PID1" 2>/dev/null; do
  sleep 60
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

# inference micro-benchmark, sequential on one idle GPU, only for runs that finished
if [ "$BENCH" != "0" ]; then
  DONE=()
  [ "$S0" -eq 0 ] && DONE+=("$OUT0")
  [ "$S1" -eq 0 ] && DONE+=("$OUT1")
  if [ ${#DONE[@]} -gt 0 ]; then
    echo "[benchmark] ms/img on GPU0: ${DONE[*]}"
    CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_checkpoints.py "${DONE[@]}" --device cuda:0 $AMP_FLAG \
        2>&1 | tee "$OUT_ROOT/benchmark.txt" || echo "benchmark failed (training results are kept)" >&2
  fi
fi
[ "$S0" -eq 0 ] && [ "$S1" -eq 0 ]

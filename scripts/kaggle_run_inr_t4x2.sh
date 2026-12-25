#!/usr/bin/env bash
# ImageNet-R (B0-Inc20, 200 classes / 10 tasks) on Kaggle 2x T4:
# job-level parallelism, one experiment per GPU (no DataParallel/DDP).
#
#   scripts/kaggle_run_inr_t4x2.sh [--pair P] [--seed0 N] [--seed1 N] [--save-ca-stats inline|separate|none]
#                                  [--amp|--no-amp] [CFG_GPU0] [CFG_GPU1]
#
# --pair (or env PAIR) picks the configs of exps/inr/ and their default seeds:
#   1 (default)   GPU0 = qkd_paper_ca_kaggle.json        (baseline QKD + CA)
#                 GPU1 = stiefel_c3a_fp32_kaggle.json    (C3a, FP32 history)          seeds: from the JSON
#   2             GPU0 = stiefel_c3a_fp32_kaggle.json  || GPU1 = stiefel_c3a_2bit_kaggle.json (C3a 2-bit)
#   3 | argmax    GPU0 = qkd_paper_ca_kaggle.json      || GPU1 = stiefel_c3a_fp32_argmax_kaggle.json
#   multiseed_a   GPU0 = qkd_paper_ca_kaggle.json s1994 || GPU1 = stiefel_c3a_fp32_argmax_kaggle.json s1993
#   multiseed_b   GPU0 = stiefel_c3a_fp32_argmax_kaggle.json s1994 || GPU1 = same config s1995
#   base_s1995    GPU0 only = qkd_paper_ca_kaggle.json s1995
#   base_12       GPU0 = qkd_paper_ca_ta_s1993_kaggle.json || GPU1 = qkd_paper_ca_ta_s1994_kaggle.json
#   base_3        GPU0 only = qkd_paper_ca_ta_s1995_kaggle.json
#                 (baseline, ca_feature_source=trained_adapter -> $OUT_ROOT/inr_qkd_paper_ca_ta_s<seed>/)
#   c3a_rf_12     GPU0 = stiefel_c3a_fp32_argmax_rf_kaggle.json s1993 || GPU1 = same config s1994
#   c3a_rf_3      GPU0 only = stiefel_c3a_fp32_argmax_rf_kaggle.json s1995
#                 (C3a argmax with the router frozen during adapter training)
#   c3a_rf_hard_s1994   GPU0 only = stiefel_c3a_fp32_argmax_rf_hard_kaggle.json s1994
#                 (router frozen + teacher_routing=argmax: hard top-1 KD teacher)
# --seed0 / --seed1 (env SEED0 / SEED1) override the seed of each GPU; --save-ca-stats (env
# SAVE_CA_STATS) overrides the configs' save_ca_stats ("separate" in exps/inr; "none" = smallest
# output).  Explicit CFG_GPU0 / CFG_GPU1 paths override the pair.  AMP is ON by default
# (--no-amp, or env USE_AMP=0, forces FP32).
# Every run folder is $OUT_ROOT/inr_<config name>_s<seed>/ (seeds never overwrite each other) and
# gets a copy of run_meta.json (git commit/branch, command, seeds, AMP, ImageNet-R split_meta.json).
# After the jobs: on cuda:0, sequentially and only for runs that finished,
#   scripts/eval_checkpoint.py  5 modes -> <run>/eval_5modes.json   (EVAL=0 skips)
#   scripts/benchmark_checkpoints.py, one call per run with that run's routing (argmax runs:
#     --inference-routing argmax, cached-factor fast path) -> $OUT_ROOT/benchmark.txt + a copy in
#     every run (BENCH=0 skips)
#   a checklist of train.log, metrics_seed*.json, final_seed*.pt, eval_5modes*, benchmark.txt per run.
# Env: OUT_ROOT (/kaggle/working/outputs), IMAGENETR_DATA_DIR (/kaggle/working/data/imagenetr),
#      POLL (60 s), EVAL_MODES.
set -u
cd "$(dirname "$0")/.."

ORIG_ARGS="$*"
PAIR="${PAIR:-1}"
USE_AMP="${USE_AMP:-1}"
SEED0="${SEED0:-}"
SEED1="${SEED1:-}"
SAVE_CA_STATS="${SAVE_CA_STATS:-}"
POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --amp) USE_AMP=1 ;;
    --no-amp) USE_AMP=0 ;;
    --pair) shift; PAIR="${1:-}" ;;
    --pair=*) PAIR="${1#--pair=}" ;;
    --seed0) shift; SEED0="${1:-}" ;;
    --seed0=*) SEED0="${1#--seed0=}" ;;
    --seed1) shift; SEED1="${1:-}" ;;
    --seed1=*) SEED1="${1#--seed1=}" ;;
    --save-ca-stats) shift; SAVE_CA_STATS="${1:-}" ;;
    --save-ca-stats=*) SAVE_CA_STATS="${1#--save-ca-stats=}" ;;
    -h|--help) sed -n '2,37p' "$0"; exit 0 ;;
    *) POS+=("$1") ;;
  esac
  shift
done
D=exps/inr
PSEED0=""; PSEED1=""           # seeds a preset pins (empty: the config's own)
case "$PAIR" in
  1|main)      DEF0=$D/qkd_paper_ca_kaggle.json;     DEF1=$D/stiefel_c3a_fp32_kaggle.json ;;
  2|2bit)      DEF0=$D/stiefel_c3a_fp32_kaggle.json; DEF1=$D/stiefel_c3a_2bit_kaggle.json ;;
  3|argmax)    DEF0=$D/qkd_paper_ca_kaggle.json;     DEF1=$D/stiefel_c3a_fp32_argmax_kaggle.json ;;
  multiseed_a) DEF0=$D/qkd_paper_ca_kaggle.json;     DEF1=$D/stiefel_c3a_fp32_argmax_kaggle.json
               PSEED0=1994; PSEED1=1993 ;;
  multiseed_b) DEF0=$D/stiefel_c3a_fp32_argmax_kaggle.json; DEF1=$D/stiefel_c3a_fp32_argmax_kaggle.json
               PSEED0=1994; PSEED1=1995 ;;
  base_s1995)  DEF0=$D/qkd_paper_ca_kaggle.json;     DEF1=""; PSEED0=1995 ;;
  base_12)     DEF0=$D/qkd_paper_ca_ta_s1993_kaggle.json; DEF1=$D/qkd_paper_ca_ta_s1994_kaggle.json ;;
  base_3)      DEF0=$D/qkd_paper_ca_ta_s1995_kaggle.json; DEF1="" ;;
  c3a_rf_12)   DEF0=$D/stiefel_c3a_fp32_argmax_rf_kaggle.json; DEF1=$D/stiefel_c3a_fp32_argmax_rf_kaggle.json
               PSEED0=1993; PSEED1=1994 ;;
  c3a_rf_3)    DEF0=$D/stiefel_c3a_fp32_argmax_rf_kaggle.json; DEF1=""; PSEED0=1995 ;;
  c3a_rf_hard_s1994) DEF0=$D/stiefel_c3a_fp32_argmax_rf_hard_kaggle.json; DEF1=""; PSEED0=1994 ;;
  *) echo "unknown pair: '$PAIR' (1 | 2 | 3 | argmax | multiseed_a | multiseed_b | base_s1995 | base_12 | base_3 | c3a_rf_12 | c3a_rf_3 | c3a_rf_hard_s1994)" >&2; exit 2 ;;
esac
CFG_GPU0="${POS[0]:-$DEF0}"
CFG_GPU1="${POS[1]:-$DEF1}"
case "$SAVE_CA_STATS" in
  ""|inline|separate|none) ;;
  *) echo "--save-ca-stats must be inline | separate | none (got '$SAVE_CA_STATS')" >&2; exit 2 ;;
esac
for s in "$SEED0" "$SEED1"; do
  if [ -n "$s" ] && ! [[ "$s" =~ ^[0-9]+$ ]]; then echo "seed must be an integer (got '$s')" >&2; exit 2; fi
done
if [ "$USE_AMP" = "0" ]; then AMP_FLAG="--no-amp"; BENCH_AMP=""; EVAL_AMP="--no-amp"
else AMP_FLAG="--amp"; BENCH_AMP="--amp"; EVAL_AMP=""; fi
OUT_ROOT="${OUT_ROOT:-/kaggle/working/outputs}"
BENCH="${BENCH:-1}"
EVAL="${EVAL:-1}"
EVAL_MODES="${EVAL_MODES:-as_trained,argmax,uniform,oracle,backbone_only}"
PY="${PYTHON:-python}"   # interpreter (tests swap in a stub)
POLL="${POLL:-60}"       # seconds between progress reports

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_HOME="${TORCH_HOME:-/kaggle/tmp/cache/torch}"
export HF_HOME="${HF_HOME:-/kaggle/tmp/cache/hf}"
export IMAGENETR_DATA_DIR="${IMAGENETR_DATA_DIR:-/kaggle/working/data/imagenetr}"
mkdir -p "$TORCH_HOME" "$HF_HOME" "$OUT_ROOT"

CFGS=("$CFG_GPU0"); [ -n "$CFG_GPU1" ] && CFGS+=("$CFG_GPU1")
for c in "${CFGS[@]}"; do
  [ -f "$c" ] || { echo "config not found: $c" >&2; exit 2; }
done
if [ ! -d "$IMAGENETR_DATA_DIR/train" ] || [ ! -d "$IMAGENETR_DATA_DIR/test" ]; then
  echo "ImageNet-R not prepared at $IMAGENETR_DATA_DIR (run scripts/prepare_inr_kaggle.py)" >&2
  exit 2
fi

json_seed() {   # first entry of the config's "seed" list (configs are multi-line JSON)
  tr -d ' \t\r\n' < "$1" | sed -n 's/.*"seed":\[\{0,1\}\([0-9][0-9]*\).*/\1/p'
}
is_argmax() { tr -d ' \t\r\n' < "$1" | grep -q '"inference_routing":"argmax"'; }
run_name() {   # inr_<config basename>_s<seed>: never mixed up with CUB runs or other seeds
  local b; b="$(basename "$1" .json)"
  # per-seed files (qkd_paper_ca_ta_s1993_kaggle): the folder shows the seed that really runs, once
  if [[ "$b" =~ ^(.*_ta)_s[0-9]+_kaggle$ ]]; then b="${BASH_REMATCH[1]}"; fi
  case "$b" in inr_*) ;; *) b="inr_$b" ;; esac
  echo "${b}_s$2"
}
SEEDS=("${SEED0:-${PSEED0:-$(json_seed "$CFG_GPU0")}}")
[ -n "$CFG_GPU1" ] && SEEDS+=("${SEED1:-${PSEED1:-$(json_seed "$CFG_GPU1")}}")
NAMES=(); OUTS=()
for i in "${!CFGS[@]}"; do
  [ -n "${SEEDS[$i]}" ] || { echo "no seed for ${CFGS[$i]} (pass --seed$i)" >&2; exit 2; }
  NAMES+=("$(run_name "${CFGS[$i]}" "${SEEDS[$i]}")")
done
if [ ${#NAMES[@]} -eq 2 ] && [ "${NAMES[0]}" = "${NAMES[1]}" ]; then
  NAMES=("${NAMES[0]}_gpu0" "${NAMES[1]}_gpu1")
fi
for n in "${NAMES[@]}"; do OUTS+=("$OUT_ROOT/$n"); mkdir -p "$OUT_ROOT/$n"; done
CA_FLAG=(); [ -n "$SAVE_CA_STATS" ] && CA_FLAG=(--save-ca-stats "$SAVE_CA_STATS")

# ---------------------------------------------------------------- run metadata
jstr() { local s="$1"; s="${s//\\/\\\\}"; s="${s//\"/\\\"}"; printf '"%s"' "$s"; }
GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
GIT_BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
SPLIT_META="$IMAGENETR_DATA_DIR/split_meta.json"
META="$OUT_ROOT/run_meta.json"
{
  echo "{"
  echo "  \"git_commit\": $(jstr "$GIT_COMMIT"), \"git_branch\": $(jstr "$GIT_BRANCH"),"
  echo "  \"command\": $(jstr "scripts/kaggle_run_inr_t4x2.sh $ORIG_ARGS"), \"pair\": $(jstr "$PAIR"),"
  echo "  \"seed0\": ${SEEDS[0]}, \"seed1\": ${SEEDS[1]:-null}, \"use_amp\": $([ "$USE_AMP" = "0" ] && echo false || echo true),"
  echo "  \"save_ca_stats\": $( [ -n "$SAVE_CA_STATS" ] && jstr "$SAVE_CA_STATS" || echo '"from config"'),"
  echo "  \"started_utc\": $(jstr "$(date -u +%Y-%m-%dT%H:%M:%SZ)"),"
  echo "  \"imagenetr_data_dir\": $(jstr "$IMAGENETR_DATA_DIR"),"
  echo "  \"jobs\": ["
  for i in "${!CFGS[@]}"; do
    sep=","; [ "$i" -eq $(( ${#CFGS[@]} - 1 )) ] && sep=""
    echo "    {\"gpu\": $i, \"config\": $(jstr "${CFGS[$i]}"), \"seed\": ${SEEDS[$i]}, \"run\": $(jstr "${NAMES[$i]}")}$sep"
  done
  echo "  ],"
  if [ -f "$SPLIT_META" ]; then echo "  \"split_meta\": $(cat "$SPLIT_META")"
  else echo "  \"split_meta\": null"; fi
  echo "}"
} > "$META"
for out in "${OUTS[@]}"; do cp "$META" "$out/run_meta.json"; done
[ -f "$SPLIT_META" ] || echo "WARNING: $SPLIT_META missing (data prepared by an older prepare_inr_kaggle.py?)" >&2

echo "[prefetch] pretrained ViT-B/16 in21k (once, before forking)"
"$PY" scripts/prefetch_pretrained.py || { echo "prefetch failed" >&2; exit 3; }

echo "[launch] pair=$PAIR amp=$USE_AMP save_ca_stats=${SAVE_CA_STATS:-config} commit=$GIT_COMMIT"
T_START=$(date +%s)
PIDS=()
for i in "${!CFGS[@]}"; do
  echo "[launch] GPU$i: ${CFGS[$i]} seed=${SEEDS[$i]} -> ${OUTS[$i]}"
  CUDA_VISIBLE_DEVICES=$i "$PY" -u main.py --config "${CFGS[$i]}" --exp "${NAMES[$i]}" \
      --output-dir "${OUTS[$i]}" --seed "${SEEDS[$i]}" ${CA_FLAG[@]+"${CA_FLAG[@]}"} $AMP_FLAG \
      > "${OUTS[$i]}/stdout.log" 2>&1 &
  PIDS+=($!)
done
echo "[launch] PIDs: ${PIDS[*]}"

alive() { local p; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
while alive; do
  sleep "$POLL"
  echo "----- $(date +%H:%M:%S)  elapsed $(( ($(date +%s) - T_START) / 60 )) min -----"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu \
             --format=csv,noheader 2>/dev/null
  for i in "${!PIDS[@]}"; do
    state=running; kill -0 "${PIDS[$i]}" 2>/dev/null || state=done
    echo "GPU$i [$state]: $(tail -n 1 "${OUTS[$i]}/train.log" 2>/dev/null | cut -c1-200)"
  done
done

STATUS=(); ANY_FAIL=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}"; s=$?; STATUS+=("$s")
  echo "exit code GPU$i=$s (${NAMES[$i]})"
  if [ "$s" -ne 0 ]; then echo "GPU$i FAILED - see ${OUTS[$i]}/stdout.log" >&2; ANY_FAIL=1; fi
done
echo "all jobs done after $(( ($(date +%s) - T_START) / 60 )) min"

DONE=(); DONE_CFG=()
for i in "${!OUTS[@]}"; do
  if [ "${STATUS[$i]}" -eq 0 ] && ls "${OUTS[$i]}"/final_seed*.pt >/dev/null 2>&1; then
    DONE+=("${OUTS[$i]}"); DONE_CFG+=("${CFGS[$i]}")
  fi
done
POST_FAIL=0

# post-processing runs sequentially on one idle GPU (cuda:0), only for finished runs
if [ "$EVAL" != "0" ] && [ ${#DONE[@]} -gt 0 ]; then
  for out in "${DONE[@]}"; do
    echo "[eval] $EVAL_MODES -> $out/eval_5modes.json"
    CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/eval_checkpoint.py "$out" --device cuda:0 \
        --modes "$EVAL_MODES" --out "$out/eval_5modes.json" $EVAL_AMP 2>&1 | tee "$out/eval_5modes.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "eval failed for $out (training results are kept)" >&2; POST_FAIL=1; }
  done
fi
if [ "$BENCH" != "0" ] && [ ${#DONE[@]} -gt 0 ]; then
  BENCH_TXT="$OUT_ROOT/benchmark.txt"
  : > "$BENCH_TXT"
  BENCH_OK=1
  for i in "${!DONE[@]}"; do
    out="${DONE[$i]}"
    if is_argmax "${DONE_CFG[$i]}"; then ROUT=(--inference-routing argmax); RNAME="argmax (argmax_fast_path on)"
    else ROUT=(); RNAME="config routing"; fi
    echo "# $(basename "$out"): ${DONE_CFG[$i]} | routing=$RNAME | amp=$USE_AMP" | tee -a "$BENCH_TXT"
    CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/benchmark_checkpoints.py "$out" --device cuda:0 $BENCH_AMP \
        ${ROUT[@]+"${ROUT[@]}"} 2>&1 | tee -a "$BENCH_TXT"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "benchmark failed for $out (training results are kept)" >&2; BENCH_OK=0; }
  done
  for out in "${DONE[@]}"; do cp "$BENCH_TXT" "$out/benchmark.txt"; done
  [ "$BENCH_OK" -eq 1 ] || POST_FAIL=1
fi

echo "[checklist] artifacts per run"
for i in "${!OUTS[@]}"; do
  miss=()
  for pat in train.log "metrics_seed*.json" "final_seed*.pt" "eval_5modes*.json" eval_5modes.log benchmark.txt; do
    ls "${OUTS[$i]}"/$pat >/dev/null 2>&1 || miss+=("$pat")
  done
  if [ ${#miss[@]} -eq 0 ]; then echo "  OK       ${NAMES[$i]}"
  else echo "  MISSING  ${NAMES[$i]}: ${miss[*]}"; fi
done
[ "$POST_FAIL" -ne 0 ] && echo "post-processing had failures (see messages above)" >&2
[ "$ANY_FAIL" -eq 0 ]

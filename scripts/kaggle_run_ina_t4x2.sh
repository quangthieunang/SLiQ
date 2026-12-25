#!/usr/bin/env bash
# ImageNet-A (B0-Inc10, 200 classes / 20 tasks) on Kaggle 2x T4:
# job-level parallelism, one experiment per GPU (no DataParallel/DDP).
#
#   scripts/kaggle_run_ina_t4x2.sh [--pair 1|2|c3a_all|sync1|base_23|ina_rf_hard_pair1|ina_rf_hard_pair2]
#                                  [--amp|--no-amp] [--out-root DIR] [--data-path DIR]
#                                  [--save-ca-stats separate|none|inline]
#                                  [--seed0 N] [--seed1 N] [CFG_GPU0 [CFG_GPU1]]
#
# --pair (or env PAIR) picks the configs of exps/ina/ (seeds come from each JSON):
#   1 (default)  GPU0 = qkd_paper_ca_kaggle.json                 -> $OUT_ROOT/ina_qkd_paper_ca_s1993/
#                GPU1 = stiefel_c3a_fp32_argmax_s1993_kaggle.json -> $OUT_ROOT/ina_c3a_argmax_s1993/
#   2            GPU0 = stiefel_c3a_fp32_argmax_s1994_kaggle.json -> $OUT_ROOT/ina_c3a_argmax_s1994/
#                GPU1 = stiefel_c3a_fp32_argmax_s1995_kaggle.json -> $OUT_ROOT/ina_c3a_argmax_s1995/
#   c3a_all      wave 1: s1993 (GPU0) || s1994 (GPU1); wave 2: s1995 (GPU0)  (all three C3a seeds)
#   sync1        GPU0 = qkd_paper_ca_kaggle.json --seed 1993      -> $OUT_ROOT/ina_qkd_paper_ca_ta_s1993/
#                GPU1 = C3a argmax s1994, then s1995              -> $OUT_ROOT/ina_c3a_argmax_s{1994,1995}/
#   base_23      GPU0 = qkd_paper_ca_kaggle.json --seed 1994      -> $OUT_ROOT/ina_qkd_paper_ca_ta_s1994/
#                GPU1 = qkd_paper_ca_kaggle.json --seed 1995      -> $OUT_ROOT/ina_qkd_paper_ca_ta_s1995/
#   ina_rf_hard_pair1  GPU0 = qkd_paper_ca_kaggle.json --seed 1993 -> $OUT_ROOT/ina_qkd_paper_ca_ta_s1993/
#                      GPU1 = stiefel_c3a_fp32_argmax_rf_hard_kaggle.json --seed 1993 -> $OUT_ROOT/ina_c3a_rf_hard_s1993/
#   ina_rf_hard_pair2  GPU0 = the same rf_hard config --seed 1994, GPU1 = --seed 1995 -> $OUT_ROOT/ina_c3a_rf_hard_s{1994,1995}/
#                      (C3a argmax, router frozen during adapter training + hard top-1 KD teacher)
#   ("_ta" = ca_feature_source "trained_adapter"; the old ina_qkd_paper_ca_s1993 results used "legacy")
# Jobs of one wave on the same GPU run one after the other; a failure stops the rest of that GPU's
# queue only, the other GPU keeps training.
# Explicit CFG_GPU0 [CFG_GPU1] paths override the pair (-> $OUT_ROOT/ina_<config>_s<seed>/);
# --seed0 / --seed1 override their seeds, so one file can run two seeds.  Presets pin theirs.
# FP32 by default (the configs set use_amp=false); --amp (env USE_AMP=1) switches BOTH GPUs, and the
# eval / benchmark that follow, to AMP.  All 20 tasks always run (no --max-tasks).
# After the jobs: on cuda:0, sequentially and only for runs that finished,
#   scripts/eval_checkpoint.py 5 modes -> <run>/eval_5modes.json + eval_5modes.log, plus a check of
#     as_trained / argmax top-1 against A_B (last "CNN top1 curve" of <run>/train.log)   (EVAL=0 skips)
#   scripts/benchmark_checkpoints.py at T=20 (ms/img b=1, ms/batch b=32, peak VRAM; argmax runs with
#     --inference-routing argmax) -> $OUT_ROOT/benchmark.txt + a copy in every run   (BENCH=0 skips)
#   a checklist of train.log, metrics_seed*.json, final_seed*.pt, eval_5modes*, benchmark.txt per run.
# --save-ca-stats (env SAVE_CA_STATS) overrides the configs' save_ca_stats ("separate").
# Env: OUT_ROOT (/kaggle/working/outputs), IMAGENETA_DATA_DIR (/kaggle/working/data/imageneta),
#      POLL (60 s), EVAL_MODES, PYTHON.
set -u
cd "$(dirname "$0")/.."

ORIG_ARGS="$*"
PAIR="${PAIR:-1}"
USE_AMP="${USE_AMP:-0}"
SAVE_CA_STATS="${SAVE_CA_STATS:-}"      # empty: keep the config's value
OUT_ROOT="${OUT_ROOT:-/kaggle/working/outputs}"
DATA_PATH="${IMAGENETA_DATA_DIR:-/kaggle/working/data/imageneta}"
SEED0=""; SEED1=""        # --seed0 / --seed1, explicit configs only; empty: the config's own seed
POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --amp) USE_AMP=1 ;;
    --no-amp) USE_AMP=0 ;;
    --pair) shift; PAIR="${1:-}" ;;
    --pair=*) PAIR="${1#--pair=}" ;;
    --out-root) shift; OUT_ROOT="${1:-}" ;;
    --out-root=*) OUT_ROOT="${1#--out-root=}" ;;
    --data-path) shift; DATA_PATH="${1:-}" ;;
    --data-path=*) DATA_PATH="${1#--data-path=}" ;;
    --save-ca-stats) shift; SAVE_CA_STATS="${1:-?}" ;;
    --save-ca-stats=*) SAVE_CA_STATS="${1#--save-ca-stats=}"; SAVE_CA_STATS="${SAVE_CA_STATS:-?}" ;;
    --seed0) shift; SEED0="${1:-?}" ;;
    --seed0=*) SEED0="${1#--seed0=}"; SEED0="${SEED0:-?}" ;;
    --seed1) shift; SEED1="${1:-?}" ;;
    --seed1=*) SEED1="${1#--seed1=}"; SEED1="${SEED1:-?}" ;;
    --max-tasks|--max-tasks=*) echo "--max-tasks is not supported: ImageNet-A always runs all 20 tasks" >&2; exit 2 ;;
    -h|--help) sed -n '2,39p' "$0"; exit 0 ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *) POS+=("$1") ;;
  esac
  shift
done
[ -n "$OUT_ROOT" ] || { echo "--out-root needs a folder" >&2; exit 2; }
[ -n "$DATA_PATH" ] || { echo "--data-path needs a folder" >&2; exit 2; }
case "$SAVE_CA_STATS" in
  ""|separate|none|inline) ;;
  *) echo "--save-ca-stats must be separate, none or inline" >&2; exit 2 ;;
esac
for s in "$SEED0" "$SEED1"; do
  if [ -n "$s" ] && ! [[ "$s" =~ ^[0-9]+$ ]]; then echo "seed must be an integer (got '$s')" >&2; exit 2; fi
done
if { [ -n "$SEED0" ] && [ ${#POS[@]} -lt 1 ]; } || { [ -n "$SEED1" ] && [ ${#POS[@]} -lt 2 ]; }; then
  echo "--seed0 / --seed1 need an explicit config for that GPU (presets pin their seeds)" >&2; exit 2
fi

D=exps/ina
C3A=$D/stiefel_c3a_fp32_argmax
RF_HARD=$D/stiefel_c3a_fp32_argmax_rf_hard_kaggle.json
SEED_OVERRIDE=("$SEED0" "$SEED1")
# job table: config | run folder name | GPU | wave | seed override (optional, default: the config's seed)
J_CFG=(); J_NAME=(); J_GPU=(); J_WAVE=(); J_SEEDARG=()
add_job() { J_CFG+=("$1"); J_NAME+=("$2"); J_GPU+=("$3"); J_WAVE+=("$4"); J_SEEDARG+=("${5:-}"); }

json_seed() {   # first entry of the config's "seed" list (configs are multi-line JSON)
  tr -d ' \t\r\n' < "$1" | sed -n 's/.*"seed":\[\{0,1\}\([0-9][0-9]*\).*/\1/p'
}
json_str() {   # value of a string key of the config ("" when absent)
  tr -d ' \t\r\n' < "$1" | sed -n "s/.*\"$2\":\"\([^\"]*\)\".*/\1/p"
}
is_argmax() { tr -d ' \t\r\n' < "$1" | grep -q '"inference_routing":"argmax"'; }

if [ ${#POS[@]} -gt 2 ]; then echo "at most two configs (one per GPU)" >&2; exit 2; fi
if [ ${#POS[@]} -gt 0 ]; then
  PAIR="custom"
  for i in "${!POS[@]}"; do
    c="${POS[$i]}"
    [ -f "$c" ] || { echo "config not found: $c" >&2; exit 2; }
    s="${SEED_OVERRIDE[$i]:-$(json_seed "$c")}"
    [ -n "$s" ] || { echo "no \"seed\" in $c" >&2; exit 2; }
    b="$(basename "$c" .json)"; b="${b#ina_}"; b="${b%_kaggle}"
    add_job "$c" "ina_${b}_s${s}" "$i" 1 "${SEED_OVERRIDE[$i]:-}"
  done
  if [ ${#J_NAME[@]} -eq 2 ] && [ "${J_NAME[0]}" = "${J_NAME[1]}" ]; then
    J_NAME=("${J_NAME[0]}_gpu0" "${J_NAME[1]}_gpu1")
  fi
else
  case "$PAIR" in
    1)       add_job "$D/qkd_paper_ca_kaggle.json"        ina_qkd_paper_ca_s1993 0 1
             add_job "${C3A}_s1993_kaggle.json"            ina_c3a_argmax_s1993   1 1 ;;
    2)       add_job "${C3A}_s1994_kaggle.json"            ina_c3a_argmax_s1994   0 1
             add_job "${C3A}_s1995_kaggle.json"            ina_c3a_argmax_s1995   1 1 ;;
    c3a_all) add_job "${C3A}_s1993_kaggle.json"            ina_c3a_argmax_s1993   0 1
             add_job "${C3A}_s1994_kaggle.json"            ina_c3a_argmax_s1994   1 1
             add_job "${C3A}_s1995_kaggle.json"            ina_c3a_argmax_s1995   0 2 ;;
    sync1)   add_job "$D/qkd_paper_ca_kaggle.json"        ina_qkd_paper_ca_ta_s1993 0 1 1993
             add_job "${C3A}_s1994_kaggle.json"            ina_c3a_argmax_s1994   1 1
             add_job "${C3A}_s1995_kaggle.json"            ina_c3a_argmax_s1995   1 1 ;;
    base_23) add_job "$D/qkd_paper_ca_kaggle.json"        ina_qkd_paper_ca_ta_s1994 0 1 1994
             add_job "$D/qkd_paper_ca_kaggle.json"        ina_qkd_paper_ca_ta_s1995 1 1 1995 ;;
    ina_rf_hard_pair1)
             add_job "$D/qkd_paper_ca_kaggle.json"        ina_qkd_paper_ca_ta_s1993 0 1 1993
             add_job "$RF_HARD"                            ina_c3a_rf_hard_s1993  1 1 1993 ;;
    ina_rf_hard_pair2)
             add_job "$RF_HARD"                            ina_c3a_rf_hard_s1994  0 1 1994
             add_job "$RF_HARD"                            ina_c3a_rf_hard_s1995  1 1 1995 ;;
    *) echo "unknown pair: '$PAIR' (1 | 2 | c3a_all | sync1 | base_23 | ina_rf_hard_pair1 | ina_rf_hard_pair2)" >&2
       exit 2 ;;
  esac
fi
for c in "${J_CFG[@]}"; do [ -f "$c" ] || { echo "config not found: $c" >&2; exit 2; }; done

if [ "$USE_AMP" = "0" ]; then AMP_FLAG="--no-amp"; EVAL_AMP="--no-amp"; BENCH_AMP=""
else AMP_FLAG="--amp"; EVAL_AMP="--amp"; BENCH_AMP="--amp"; fi
BENCH="${BENCH:-1}"
EVAL="${EVAL:-1}"
EVAL_MODES="${EVAL_MODES:-as_trained,argmax,uniform,oracle,backbone_only}"
PY="${PYTHON:-python}"   # interpreter (tests swap in a stub)
POLL="${POLL:-60}"       # seconds between progress reports

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_HOME="${TORCH_HOME:-/kaggle/tmp/cache/torch}"
export HF_HOME="${HF_HOME:-/kaggle/tmp/cache/hf}"
export IMAGENETA_DATA_DIR="$DATA_PATH"
mkdir -p "$TORCH_HOME" "$HF_HOME" "$OUT_ROOT"

if [ ! -d "$IMAGENETA_DATA_DIR/train" ] || [ ! -d "$IMAGENETA_DATA_DIR/test" ]; then
  echo "ImageNet-A not prepared at $IMAGENETA_DATA_DIR (run scripts/prepare_ina_kaggle.py)" >&2
  exit 2
fi
J_OUT=(); J_SEED=()
for i in "${!J_CFG[@]}"; do
  J_OUT+=("$OUT_ROOT/${J_NAME[$i]}"); J_SEED+=("${J_SEEDARG[$i]:-$(json_seed "${J_CFG[$i]}")}")
  mkdir -p "${J_OUT[$i]}"
done

# ---------------------------------------------------------------- run metadata
jstr() { local s="$1"; s="${s//\\/\\\\}"; s="${s//\"/\\\"}"; printf '"%s"' "$s"; }
GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
GIT_BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
SPLIT_META="$IMAGENETA_DATA_DIR/split_meta.json"
META="$OUT_ROOT/run_meta.json"
{
  echo "{"
  echo "  \"dataset\": \"imageneta\", \"protocol\": \"B0-Inc10 (20 tasks)\","
  echo "  \"git_commit\": $(jstr "$GIT_COMMIT"), \"git_branch\": $(jstr "$GIT_BRANCH"),"
  echo "  \"command\": $(jstr "scripts/kaggle_run_ina_t4x2.sh $ORIG_ARGS"), \"pair\": $(jstr "$PAIR"),"
  echo "  \"use_amp\": $([ "$USE_AMP" = "0" ] && echo false || echo true),"
  echo "  \"save_ca_stats\": $([ -n "$SAVE_CA_STATS" ] && jstr "$SAVE_CA_STATS" || echo '"from config"'),"
  echo "  \"started_utc\": $(jstr "$(date -u +%Y-%m-%dT%H:%M:%SZ)"),"
  echo "  \"imageneta_data_dir\": $(jstr "$IMAGENETA_DATA_DIR"),"
  echo "  \"jobs\": ["
  for i in "${!J_CFG[@]}"; do
    sep=","; [ "$i" -eq $(( ${#J_CFG[@]} - 1 )) ] && sep=""
    echo "    {\"gpu\": ${J_GPU[$i]}, \"wave\": ${J_WAVE[$i]}, \"config\": $(jstr "${J_CFG[$i]}"), \"seed\": ${J_SEED[$i]}, \"run\": $(jstr "${J_NAME[$i]}"), \"ca_feature_source\": $(jstr "$(json_str "${J_CFG[$i]}" ca_feature_source)")}$sep"
  done
  echo "  ],"
  if [ -f "$SPLIT_META" ]; then echo "  \"split_meta\": $(cat "$SPLIT_META")"
  else echo "  \"split_meta\": null"; fi
  echo "}"
} > "$META"
for out in "${J_OUT[@]}"; do cp "$META" "$out/run_meta.json"; done
[ -f "$SPLIT_META" ] || echo "WARNING: $SPLIT_META missing (data not prepared by scripts/prepare_ina_kaggle.py?)" >&2

echo "[prefetch] pretrained ViT-B/16 in21k (once, before forking)"
"$PY" scripts/prefetch_pretrained.py || { echo "prefetch failed" >&2; exit 3; }

# ------------------------------------------------------------------ training
echo "[launch] pair=$PAIR amp=$USE_AMP data=$IMAGENETA_DATA_DIR out=$OUT_ROOT commit=$GIT_COMMIT"
T_START=$(date +%s)
STATUS=(); ANY_FAIL=0
for i in "${!J_CFG[@]}"; do STATUS+=(99); done
LAST_WAVE=1
for w in "${J_WAVE[@]}"; do [ "$w" -gt "$LAST_WAVE" ] && LAST_WAVE=$w; done
RC_DIR="$(mktemp -d)"          # one exit-code file per finished job
trap 'rm -rf "$RC_DIR"' EXIT
run_queue() {   # jobs $@ one after the other on their (common) GPU; stops at the first failure
  local i rc
  for i in "$@"; do
    echo "[launch] GPU${J_GPU[$i]}: ${J_CFG[$i]} seed=${J_SEED[$i]} -> ${J_OUT[$i]}"
    CUDA_VISIBLE_DEVICES=${J_GPU[$i]} "$PY" -u main.py --config "${J_CFG[$i]}" --exp "${J_NAME[$i]}" \
        --output-dir "${J_OUT[$i]}" --data-path "$IMAGENETA_DATA_DIR" \
        ${J_SEEDARG[$i]:+--seed "${J_SEEDARG[$i]}"} ${SAVE_CA_STATS:+--save-ca-stats "$SAVE_CA_STATS"} $AMP_FLAG \
        > "${J_OUT[$i]}/stdout.log" 2>&1
    rc=$?
    echo "$rc" > "$RC_DIR/$i"
    [ "$rc" -eq 0 ] || return "$rc"
  done
}
for wave in $(seq 1 "$LAST_WAVE"); do
  PIDS=(); QGPU=(); QUEUE=()     # one background queue per GPU
  for g in 0 1; do
    q=()
    for i in "${!J_CFG[@]}"; do
      if [ "${J_WAVE[$i]}" -eq "$wave" ] && [ "${J_GPU[$i]}" -eq "$g" ]; then q+=("$i"); fi
    done
    [ ${#q[@]} -gt 0 ] || continue
    ( trap - EXIT; run_queue "${q[@]}" ) &
    PIDS+=($!); QGPU+=("$g"); QUEUE+=("${q[*]}")
  done
  echo "[launch] wave $wave PIDs: ${PIDS[*]}"
  alive() { local p; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
  while alive; do
    sleep "$POLL"
    echo "----- $(date +%H:%M:%S)  wave $wave  elapsed $(( ($(date +%s) - T_START) / 60 )) min -----"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu \
               --format=csv,noheader 2>/dev/null
    for k in "${!PIDS[@]}"; do
      qstate=running; kill -0 "${PIDS[$k]}" 2>/dev/null || qstate=done
      for i in ${QUEUE[$k]}; do
        if [ -f "$RC_DIR/$i" ]; then state=done
        elif [ "$qstate" = running ]; then state=running
        else state="not run"; fi
        echo "GPU${J_GPU[$i]} ${J_NAME[$i]} [$state]: $(tail -n 1 "${J_OUT[$i]}/train.log" 2>/dev/null | cut -c1-200)"
        [ "$state" = running ] && break          # later jobs of this queue have not started
      done
    done
  done
  for k in "${!PIDS[@]}"; do
    wait "${PIDS[$k]}"; qs=$?
    [ "$qs" -eq 0 ] || ANY_FAIL=1
    for i in ${QUEUE[$k]}; do
      if [ -f "$RC_DIR/$i" ]; then
        s="$(cat "$RC_DIR/$i")"; STATUS[$i]=$s
        echo "exit code GPU${J_GPU[$i]}=$s (${J_NAME[$i]})"
        [ "$s" -eq 0 ] || echo "GPU${J_GPU[$i]} FAILED (${J_NAME[$i]}) - see ${J_OUT[$i]}/stdout.log" >&2
      else
        echo "GPU${J_GPU[$i]} NOT FINISHED (${J_NAME[$i]}): its queue stopped with exit code $qs" >&2
      fi
    done
    echo "queue GPU${QGPU[$k]} exit code=$qs"
  done
done
echo "all jobs done after $(( ($(date +%s) - T_START) / 60 )) min"

DONE=(); DONE_CFG=()
for i in "${!J_OUT[@]}"; do
  if [ "${STATUS[$i]}" -eq 0 ] && ls "${J_OUT[$i]}"/final_seed*.pt >/dev/null 2>&1; then
    DONE+=("${J_OUT[$i]}"); DONE_CFG+=("${J_CFG[$i]}")
  fi
done
POST_FAIL=0

# ----------------------------------------------- post-processing (cuda:0, sequential)
last_float() { grep -o '[0-9][0-9]*\.[0-9][0-9]*' | tail -n 1; }
mode_top1() { grep "^\[$1\] top1=" "$2" 2>/dev/null | tail -n 1 | sed 's/^[^=]*=\([0-9.]*\).*/\1/'; }
absdiff() { awk -v a="$1" -v b="$2" 'BEGIN { d = a - b; if (d < 0) d = -d; printf "%.2f", d }'; }
check_eval() {   # as_trained / argmax top-1 of the 5-mode eval vs A_B of the training log
  local out="$1" log="$1/eval_5modes.log" curve n ab at am msg
  curve="$(grep 'CNN top1 curve' "$out/train.log" 2>/dev/null | tail -n 1)"
  n="$(echo "$curve" | grep -o '[0-9][0-9]*\.[0-9][0-9]*' | wc -l | tr -d ' ')"
  ab="$(echo "$curve" | last_float)"
  at="$(mode_top1 as_trained "$log")"; am="$(mode_top1 argmax "$log")"
  if [ -z "$ab" ] || [ -z "$at" ]; then
    msg="[check] $(basename "$out"): A_B or as_trained top-1 not found (train.log / eval_5modes.log)"
  else
    msg="[check] $(basename "$out"): T=$n A_B(train.log)=$ab | as_trained=$at (|d|=$(absdiff "$at" "$ab"))"
    if [ -n "$am" ]; then
      msg="$msg | argmax=$am (argmax-A_B=$(awk -v a="$am" -v b="$ab" 'BEGIN { printf "%+.2f", a - b }'))"
    fi
    if awk -v d="$(absdiff "$at" "$ab")" 'BEGIN { exit !(d > 0.1) }'; then
      msg="$msg  WARNING: as_trained differs from the training-time A_B by > 0.1 (expected only while"
      msg="$msg some head rows are unlearned, T < 20: the training-time eval ranks all 200 rows)"
    fi
  fi
  echo "$msg" | tee -a "$log"
}
if [ "$EVAL" != "0" ] && [ ${#DONE[@]} -gt 0 ]; then
  for out in "${DONE[@]}"; do
    echo "[eval] $EVAL_MODES -> $out/eval_5modes.json"
    CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/eval_checkpoint.py "$out" --device cuda:0 \
        --modes "$EVAL_MODES" --out "$out/eval_5modes.json" --data-path "$IMAGENETA_DATA_DIR" $EVAL_AMP \
        2>&1 | tee "$out/eval_5modes.log"
    if [ "${PIPESTATUS[0]}" -eq 0 ]; then check_eval "$out"
    else echo "eval failed for $out (training results are kept)" >&2; POST_FAIL=1; fi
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
    echo "# $(basename "$out"): ${DONE_CFG[$i]} | T=20 | routing=$RNAME | amp=$USE_AMP | cuda:0 alone" | tee -a "$BENCH_TXT"
    CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/benchmark_checkpoints.py "$out" --device cuda:0 --batch 32 $BENCH_AMP \
        ${ROUT[@]+"${ROUT[@]}"} 2>&1 | tee -a "$BENCH_TXT"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "benchmark failed for $out (training results are kept)" >&2; BENCH_OK=0; }
  done
  for out in "${DONE[@]}"; do cp "$BENCH_TXT" "$out/benchmark.txt"; done
  [ "$BENCH_OK" -eq 1 ] || POST_FAIL=1
fi

# ------------------------------------------------------------------ checklist
echo "[checklist] artifacts per run"
for i in "${!J_OUT[@]}"; do
  out="${J_OUT[$i]}"; miss=()
  for pat in train.log "metrics_seed*.json" "final_seed*.pt" "eval_5modes*.json" eval_5modes.log benchmark.txt; do
    ls "$out"/$pat >/dev/null 2>&1 || miss+=("$pat")
  done
  if [ ${#miss[@]} -eq 0 ]; then echo "  OK       ${J_NAME[$i]}"
  else echo "  MISSING  ${J_NAME[$i]}: ${miss[*]}"; fi
done
[ "$POST_FAIL" -ne 0 ] && echo "post-processing had failures (see messages above)" >&2
[ "$ANY_FAIL" -eq 0 ]

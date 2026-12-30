#!/usr/bin/env bash
# P1 and P2 sessions of the benchmark checklist on a non-Kaggle Linux machine with any number of GPUs.
# Same train / eval / benchmark commands as the scripts/kaggle_run_*_t4x2.sh runners (Cell 5 of the
# notebooks), but jobs wait in a queue instead of being pinned to GPU 0 and GPU 1.
#
#   scripts/run_local.sh [--dry-run | --smoke] SESSION [SESSION ...]      ("all" = every session below but L4)
#
#   K1  ImageNet-R  controls on this machine: C3a rf_hard, old C3a (both s1993)
#   K2  CUB-200     controls on this machine: C3a rf_hard, old C3a (both s1993)
#   K3  ImageNet-R  controls for R5 / R6: C3a rf_hard s1994, s1995
#   K4  CUB-200     control for A1 / N2: Base-TA s1993
#   R1  ImageNet-R  No QR, No Detach
#   R2  ImageNet-R  router: quantum_spectral_only, quantum_proto_only
#   R3  ImageNet-R  router: proto_cosine, linear
#   R4  ImageNet-R  router: mlp, attention
#   R5  ImageNet-R  router: proto_cosine s1994, s1995      R6  the same for mlp
#   C1  CUB-200     No QR, Spectral-only
#   C2  CUB-200     No Detach, frozen router + soft teacher
#   V1  VTAB        Base-TA and rf_hard, s1993 s1994 s1995
#   F1  CIFAR-100   Base-TA s1993, rf_hard s1993
#   F2  CIFAR-100   Base-TA s1994, s1995                   F3  the same for rf_hard
#   E1  no training: soft fusion at eval time on the rf_hard runs of K1, K2, K3
#       (fast path on / off is part of every argmax benchmark)
#   L1  CIFAR-100   B50-Inc10: Base-TA, rf_hard            L2  CUB-200 B40-Inc40: Base-TA, rf_hard
#   S1  CUB-200     rf_hard with K'=2, K'=8                S2  P=2, P=3      S3  n_qubits=2, 4
#   A1  CUB-200     Base-TA and rf_hard with AMP (run folders end in _amp_s1993)
#   N1  CUB-200     rf_hard + 2-bit QAT, rf_hard + Dynamic K'
#   N2  CUB-200     Baseline without classifier alignment, rf_hard without it
#   K5  ImageNet-A  controls on this machine for R7: C3a rf_hard s1993 s1994 s1995
#   R7  ImageNet-A  router: proto_cosine s1993 s1994 s1995
#   L3  CIFAR-100   B0-Inc5 (20 tasks): Base-TA, rf_hard, s1993
#   L4  the same for s1994 s1995; not part of "all"
#
# ImageNet-R and CIFAR-100 run with AMP, CUB-200, VTAB and ImageNet-A in FP32; every run uses --save-ca-stats none.
# Finished runs are skipped, so the same command resumes the queue.  An unfinished run
# restarts from task 0; its old folder is renamed to <run>.incomplete_<time>, never deleted.
# A failed run is tried once more at the end.  A queue started while another one is running waits for it.
# Closing the terminal does not stop the queue; Ctrl+C does.  Output is also added to $OUT_ROOT/queue.log.
# Speed is measured last, one run at a time and only while no other program uses the GPU: results
# taken on a shared GPU are kept as benchmark_unchecked.txt / benchmark_shared_gpu.txt and measured again.
# scripts/report_local.py checks every run and writes $OUT_ROOT/summary_local.md.
#
# --smoke: 1 epoch, 3 tasks, then eval and benchmark, for each config that has no finished run yet.
#
# Env: GPUS       one worker per entry: "0" (default), "0 1", or "0 0" for two jobs on GPU 0
#      DATA_ROOT  folder with imagenetr/ imageneta/ cub/ vtab/ cifar100/ (default: ../data next to the repository)
#      OUT_ROOT   run folders                     (default: ../outputs next to the repository)
#      BENCH_WAIT minutes to wait for a free GPU before giving up on the speed part (default 720)
#      COMMIT     commit all runs must use; ANY_COMMIT=1 turns the check off
#      EVAL_MODES, PYTHON
set -u
cd "$(dirname "$0")/.." || exit 2
SELF="scripts/$(basename "$0")"
usage() { sed -n '2,/^set -u/p' "$SELF" | sed '$d'; }

COMMIT="${COMMIT:-54641334ed4ffdf4253cfb062a77e9d3ef91ab31}"
GPUS="${GPUS:-0}"
DATA_ROOT="${DATA_ROOT:-$(cd .. && pwd)/data}"
OUT_ROOT="${OUT_ROOT:-$(cd .. && pwd)/outputs}"
EVAL_MODES="${EVAL_MODES:-as_trained,argmax,uniform,oracle,backbone_only}"
BENCH_WAIT="${BENCH_WAIT:-720}"
IDLE_STEP="${IDLE_STEP:-20}"             # seconds between two looks at the GPU
PY="${PYTHON:-python}"
ALL="K1 K2 R1 R2 R3 R4 C1 C2 K3 R5 R6 V1 F1 F2 F3 E1 K4 L1 L2 S1 S2 S3 A1 N1 N2 K5 R7 L3"

session_jobs() {   # -> "<dataset> <seed> <config> [amp]" lines; amp = AMP on a dataset that runs in FP32
  local r=exps/inr c=exps/cub f=exps/cifar v=exps/vtab a=exps/ina s
  local rf=stiefel_c3a_fp32_argmax_rf_hard_kaggle.json ta=qkd_paper_ca_ta_kaggle.json
  local router=$r/ablation_rf_hard_router
  case "$1" in
    K1) echo "inr 1993 $r/$rf"
        echo "inr 1993 $r/stiefel_c3a_fp32_argmax_kaggle.json" ;;
    K2) echo "cub 1993 $c/$rf"
        echo "cub 1993 $c/stiefel_c3a_fp32_argmax_s1993_kaggle.json" ;;
    K3) for s in 1994 1995; do echo "inr $s $r/$rf"; done ;;
    K4) echo "cub 1993 $c/$ta" ;;
    R1) echo "inr 1993 $r/ablation_rf_hard_no_qr.json"
        echo "inr 1993 $r/ablation_c3a_no_detach.json" ;;
    R2) echo "inr 1993 ${router}_quantum_spectral_only.json"
        echo "inr 1993 ${router}_quantum_proto_only.json" ;;
    R3) echo "inr 1993 ${router}_proto_cosine.json"
        echo "inr 1993 ${router}_linear.json" ;;
    R4) echo "inr 1993 ${router}_mlp.json"
        echo "inr 1993 ${router}_attention.json" ;;
    R5) for s in 1994 1995; do echo "inr $s ${router}_proto_cosine.json"; done ;;
    R6) for s in 1994 1995; do echo "inr $s ${router}_mlp.json"; done ;;
    C1) echo "cub 1993 $c/ablation_rf_hard_no_qr.json"
        echo "cub 1993 $c/ablation_rf_hard_spectral_only.json" ;;
    C2) echo "cub 1993 $c/ablation_c3a_no_detach.json"
        echo "cub 1993 $c/ablation_rf_soft.json" ;;
    V1) for s in 1993 1994 1995; do echo "vtab $s $v/$ta"; echo "vtab $s $v/$rf"; done ;;
    F1) echo "cifar 1993 $f/$ta"; echo "cifar 1993 $f/$rf" ;;
    F2) for s in 1994 1995; do echo "cifar $s $f/$ta"; done ;;
    F3) for s in 1994 1995; do echo "cifar $s $f/$rf"; done ;;
    E1) ;;
    L1) echo "cifar 1993 $f/p2_b50_base_ta.json"; echo "cifar 1993 $f/p2_b50_rf_hard.json" ;;
    L2) echo "cub 1993 $c/p2_b40_base_ta.json"; echo "cub 1993 $c/p2_b40_rf_hard.json" ;;
    S1) echo "cub 1993 $c/p2_rf_hard_rank2.json"; echo "cub 1993 $c/p2_rf_hard_rank8.json" ;;
    S2) echo "cub 1993 $c/p2_rf_hard_taylor2.json"; echo "cub 1993 $c/p2_rf_hard_taylor3.json" ;;
    S3) echo "cub 1993 $c/p2_rf_hard_qubits2.json"; echo "cub 1993 $c/p2_rf_hard_qubits4.json" ;;
    A1) echo "cub 1993 $c/$ta amp"; echo "cub 1993 $c/$rf amp" ;;
    N1) echo "cub 1993 $c/p2_rf_hard_2bit_qat.json"; echo "cub 1993 $c/p2_rf_hard_dynamic_k.json" ;;
    N2) echo "cub 1993 $c/qkd_paper_kaggle.json"; echo "cub 1993 $c/p2_rf_hard_no_ca.json" ;;
    K5) for s in 1993 1994 1995; do echo "ina $s $a/$rf"; done ;;
    R7) for s in 1993 1994 1995; do echo "ina $s $a/ablation_rf_hard_router_proto_cosine.json"; done ;;
    L3) echo "cifar 1993 $f/p2_b0inc5_base_ta.json"; echo "cifar 1993 $f/p2_b0inc5_rf_hard.json" ;;
    L4) for s in 1994 1995; do echo "cifar $s $f/p2_b0inc5_base_ta.json"; echo "cifar $s $f/p2_b0inc5_rf_hard.json"; done ;;
    *)  return 1 ;;
  esac
}

run_name() {   # <dataset> <seed> <config> [amp]: the folder names the Kaggle runners use
  local b; b="$(basename "$3" .json)"
  [ "$1" = inr ] && { echo "inr_${b}_s$2"; return; }
  b="${b%_kaggle}"
  if [[ "$b" =~ ^(.*)_s[0-9]+$ ]]; then b="${BASH_REMATCH[1]}"; fi
  b="$b${4:+_$4}"
  case "$1" in cub) echo "cub200_${b}_s$2" ;; *) echo "$1_${b}_s$2" ;; esac
}
data_dir() {
  case "$1" in inr) echo "$DATA_ROOT/imagenetr" ;; ina) echo "$DATA_ROOT/imageneta" ;; cifar) echo "$DATA_ROOT/cifar100" ;; *) echo "$DATA_ROOT/$1" ;; esac
}
is_argmax() { tr -d ' \t\r\n' < "$1" | grep -q '"inference_routing":"argmax"'; }
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# ------------------------------------------------------------------ arguments
DRY=0; SMOKE=0; SESSIONS=()
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    -h|--help) usage; exit 0 ;;
    all) for s in $ALL; do SESSIONS+=("$s"); done ;;
    *) SESSIONS+=("$a") ;;
  esac
done
[ ${#SESSIONS[@]} -gt 0 ] || { usage; exit 2; }

"$PY" scripts/make_p2_configs.py || exit 2
DS=(); CFG=(); NAME=(); SEED=(); AMP=(); E1=0; KNOWN=" "
for s in "${SESSIONS[@]}"; do
  lines="$(session_jobs "$s")" || { echo "unknown session: $s" >&2; exit 2; }
  [ "$s" = E1 ] && E1=1
  while read -r d sd c extra; do
    [ -n "$d" ] || continue
    [ -f "$c" ] || { echo "config not found: $c" >&2; exit 2; }
    n="$(run_name "$d" "$sd" "$c" "$extra")"
    case " ${NAME[*]-} " in *" $n "*) continue ;; esac      # session given twice
    [ -f "$OUT_ROOT/$n/.train_ok" ] && KNOWN="$KNOWN$c$extra "
    case "$d$extra" in inr|cifar|*amp) p="--amp" ;; *) p="--no-amp" ;; esac
    DS+=("$d"); CFG+=("$c"); NAME+=("$n"); SEED+=("$sd"); AMP+=("$p")
  done <<< "$lines"
done

if [ "$SMOKE" -eq 1 ]; then            # one seed of each config without a finished run
  d0=("${DS[@]}"); c0=("${CFG[@]}"); n0=("${NAME[@]}"); s0=("${SEED[@]}"); a0=("${AMP[@]}")
  DS=(); CFG=(); NAME=(); SEED=(); AMP=(); E1=0
  for i in "${!n0[@]}"; do
    extra=""; case "${n0[$i]}" in *_amp_s*) extra=amp ;; esac
    case "$KNOWN" in *" ${c0[$i]}$extra "*) continue ;; esac
    KNOWN="$KNOWN${c0[$i]}$extra "
    DS+=("${d0[$i]}"); CFG+=("${c0[$i]}"); NAME+=("${n0[$i]}"); SEED+=("${s0[$i]}"); AMP+=("${a0[$i]}")
  done
  OUT_ROOT="$OUT_ROOT/smoke_queue"
  [ ${#NAME[@]} -gt 0 ] || { echo "every config already has a finished run"; exit 0; }
fi

echo "GPUS='$GPUS'  DATA_ROOT=$DATA_ROOT  OUT_ROOT=$OUT_ROOT"
for i in ${NAME[@]+"${!NAME[@]}"}; do
  state="to run"; [ -f "$OUT_ROOT/${NAME[$i]}/.train_ok" ] && state="trained"
  echo "  $((i + 1)). [$state] ${NAME[$i]}  ${AMP[$i]}  ${CFG[$i]}"
done
[ "$E1" -eq 1 ] && echo "  E1: soft fusion at eval time, after the training"
[ "$DRY" -eq 1 ] && exit 0

# ------------------------------------------------------------------ preflight
HEAD="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
if [ "${ANY_COMMIT:-0}" != 1 ]; then
  if [ "$HEAD" != "$COMMIT" ]; then
    echo "HEAD is $HEAD, runs must use $COMMIT: git checkout $COMMIT" >&2; exit 2
  fi
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "tracked files were modified; restore them first (git status)" >&2; exit 2
  fi
fi
for d in $(printf '%s\n' ${DS[@]+"${DS[@]}"} | sort -u); do
  p="$(data_dir "$d")"
  need_list="train test"; [ "$d" = cifar ] && need_list="cifar-100-python"
  for need in $need_list split_meta.json; do
    [ -e "$p/$need" ] || { echo "missing $p/$need (run the prepare script of this dataset)" >&2; exit 2; }
  done
done
read -r -a GPU_LIST <<< "$GPUS"
[ ${#GPU_LIST[@]} -gt 0 ] || { echo "GPUS is empty" >&2; exit 2; }
for g in "${GPU_LIST[@]}"; do
  CUDA_VISIBLE_DEVICES="$g" "$PY" -c "import torch; assert torch.cuda.is_available()" \
    || { echo "PyTorch cannot use GPU $g" >&2; exit 2; }
done
G="${GPU_LIST[0]}"

mkdir -p "$OUT_ROOT"
trap '' HUP                                    # closing the terminal must not stop the training
exec > >(tee -i -a "$OUT_ROOT/queue.log") 2>&1
LOCK="$OUT_ROOT/.queue_pid"                    # two queues would restart each other's unfinished runs
queue_alive() {
  local p; p="$(cat "$LOCK" 2>/dev/null)"
  [ -n "$p" ] && [ "$p" != $$ ] && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "run_[a-z0-9_]*local"
}
if queue_alive; then
  log "another queue is running (pid $(cat "$LOCK")); this one starts when it ends"
  while queue_alive; do sleep "$IDLE_STEP"; done
fi
echo $$ > "$LOCK"
CLAIMS="$(mktemp -d)"
unlock() { [ "$(cat "$LOCK" 2>/dev/null)" = $$ ] && rm -f "$LOCK"; }
trap 'rm -rf "$CLAIMS"; unlock' EXIT
children() { local s; for s in /proc/[0-9]*/stat; do sed 's/^\([0-9]*\) (.*) [A-Za-z] \([0-9]*\) .*/\1 \2/' "$s" 2>/dev/null; done | awk -v p="$1" '$2 == p {print $1}'; }
stop_all() {   # stop the workers and the training process each one started
  local w kids=""
  for w in ${PIDS[@]+"${PIDS[@]}"}; do kids="$kids $(children "$w")"; done
  kill ${PIDS[@]+"${PIDS[@]}"} $kids 2>/dev/null
  log "queue stopped; the same command continues it"
  exit 130
}
PIDS=()
trap stop_all INT TERM

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PY" scripts/prefetch_pretrained.py || { echo "prefetch failed" >&2; exit 3; }

TRAIN_EXTRA=(); BENCH_EXTRA=()
if [ "$SMOKE" -eq 1 ]; then
  TRAIN_EXTRA=(--max-tasks 3); BENCH_EXTRA=(--warmup 1 --iters 3)
  mkdir -p "$OUT_ROOT/configs"
  for i in "${!CFG[@]}"; do
    q="$OUT_ROOT/configs/${DS[$i]}_$(basename "${CFG[$i]}")"
    "$PY" -c 'import json, sys
c = json.load(open(sys.argv[1]))
c.update({k: 1 for k in ("epochs", "crct_epochs", "router_align_epochs") if k in c})
json.dump(c, open(sys.argv[2], "w"), indent=2)' "${CFG[$i]}" "$q" || exit 2
    CFG[$i]="$q"
  done
fi

# ---------------------------------------------------------------------- one run
write_meta() {   # <index> <gpu> <out>
  CUDA_VISIBLE_DEVICES="$2" "$PY" - "$3/run_meta.json" "$HEAD" "${DS[$1]}" "${CFG[$1]}" "${SEED[$1]}" "${AMP[$1]}" \
      "$(data_dir "${DS[$1]}")/split_meta.json" <<'PYEOF'
import json, sys, time
import torch, torchvision, timm
out, commit, dataset, config, seed, amp, split = sys.argv[1:]
json.dump({"git_commit": commit, "runner": "scripts/run_local.sh", "dataset": dataset,
           "config": config, "seed": int(seed), "use_amp": amp == "--amp", "save_ca_stats": "none",
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "torchvision": torchvision.__version__, "timm": timm.__version__,
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "split_meta": json.load(open(split))}, open(out, "w"), indent=2)
PYEOF
}

run_job() {   # <index> <gpu>
  local d="${DS[$1]}" cfg="${CFG[$1]}" name="${NAME[$1]}" seed="${SEED[$1]}" amp="${AMP[$1]}" gpu="$2" out data rc
  out="$OUT_ROOT/$name"; data="$(data_dir "$d")"
  if [ ! -f "$out/.train_ok" ]; then
    [ -e "$out" ] && mv "$out" "$out.incomplete_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$out"
    cp "$data/split_meta.json" "$out/split_meta.json"
    cp "$cfg" "$out/config.json"               # the P2 configs are not in the pinned commit
    write_meta "$1" "$gpu" "$out" || log "WARNING: run_meta.json not written for $name"
    log "GPU $gpu  train  $name"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u main.py --config "$cfg" --exp "$name" --output-dir "$out" \
        --data-path "$data" --seed "$seed" --save-ca-stats none "$amp" ${TRAIN_EXTRA[@]+"${TRAIN_EXTRA[@]}"} \
        > "$out/stdout.log" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ] || ! ls "$out"/final_seed*.pt >/dev/null 2>&1; then
      log "GPU $gpu  FAILED (exit $rc)  $name - see $out/stdout.log"
      return 1
    fi
    touch "$out/.train_ok"
  fi
  if [ ! -f "$out/eval_5modes.json" ]; then
    log "GPU $gpu  eval   $name"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u scripts/eval_checkpoint.py "$out" --device cuda:0 \
        --data-path "$data" --modes "$EVAL_MODES" --out "$out/eval_5modes.json" "$amp" \
        > "$out/eval_5modes.log" 2>&1 || { log "eval FAILED  $name - see $out/eval_5modes.log"; return 1; }
    log "GPU $gpu  done   $name"
  fi
}

worker() {   # <gpu>: mkdir is atomic, so each job is claimed by one worker
  local i
  for i in ${NAME[@]+"${!NAME[@]}"}; do
    mkdir "$CLAIMS/$i" 2>/dev/null || continue
    run_job "$i" "$1" || touch "$CLAIMS/failed"
  done
}

for pass in 1 2; do                            # the second pass repeats what failed in the first
  for g in "${GPU_LIST[@]}"; do worker "$g" & PIDS+=($!); done
  for p in "${PIDS[@]}"; do wait "$p"; done
  PIDS=()
  [ -f "$CLAIMS/failed" ] || break
  rm -rf "$CLAIMS"; CLAIMS="$(mktemp -d)"
  [ "$pass" -eq 1 ] && log "some runs failed; trying them once more"
done

# ------------------------------------- E1: weighted (soft) fusion at eval time, rf_hard checkpoints
soft_eval() {   # <run> <dataset> <config> <amp> <out>
  [ -f "$OUT_ROOT/$1/.train_ok" ] && [ ! -f "$OUT_ROOT/E1/$5.json" ] || return 0
  mkdir -p "$OUT_ROOT/E1"
  log "GPU $G  E1     $5"
  CUDA_VISIBLE_DEVICES="$G" "$PY" -u scripts/eval_checkpoint.py "$OUT_ROOT/$1" --device cuda:0 --modes as_trained \
      --config "$3" --data-path "$(data_dir "$2")" --out "$OUT_ROOT/E1/$5.json" "$4" \
      > "$OUT_ROOT/E1/$5.log" 2>&1 || log "E1 FAILED  $5 - see $OUT_ROOT/E1/$5.log"
}
if [ "$E1" -eq 1 ]; then
  for s in 1993 1994 1995; do
    soft_eval "inr_stiefel_c3a_fp32_argmax_rf_hard_kaggle_s$s" inr exps/inr/stiefel_c3a_fp32_kaggle.json --amp "soft_eval_inr_s$s"
  done
  soft_eval cub200_stiefel_c3a_fp32_argmax_rf_hard_s1993 cub exps/cub/stiefel_c3a_fp32_kaggle.json --no-amp soft_eval_cub_s1993
fi

# ------------------------------------- latency: one run at a time, after all training
MARK="# no other program used the GPU before or after this measurement"
gpu_others() { nvidia-smi -i "$G" --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null; }
bench() {   # <index> -> $out/benchmark.tmp
  local i="$1" out="$OUT_ROOT/${NAME[$1]}" B=()
  [ "${AMP[$i]}" = "--amp" ] && B+=(--amp)
  if is_argmax "${CFG[$i]}"; then              # fast path on and off, as the CUB-200 runner does
    B+=(--argmax-fast-path both)
    [ "${DS[$i]}" = cifar ] || B+=(--data-path "$(data_dir "${DS[$i]}")")     # needs an image folder test/
  fi
  log "GPU $G  bench  ${NAME[$i]}"
  CUDA_VISIBLE_DEVICES="$G" "$PY" -u scripts/benchmark_checkpoints.py "$out" --device cuda:0 \
      ${B[@]+"${B[@]}"} ${BENCH_EXTRA[@]+"${BENCH_EXTRA[@]}"} > "$out/benchmark.tmp" 2>&1 && return 0
  log "benchmark FAILED  ${NAME[$i]} - see $out/benchmark.tmp"; return 1
}
bench_pending() {   # -> indices without a measurement on a free GPU
  local i out
  for i in ${NAME[@]+"${!NAME[@]}"}; do
    out="$OUT_ROOT/${NAME[$i]}"
    [ -f "$out/.train_ok" ] && [ ! -f "$CLAIMS/bench_failed_$i" ] && ! grep -qF "$MARK" "$out/benchmark.txt" 2>/dev/null && echo "$i"
  done
}
bench_all() {   # 0 = nothing left to measure, 1 = another program is using the GPU
  local i out
  for i in $(bench_pending); do
    out="$OUT_ROOT/${NAME[$i]}"
    [ -z "$(gpu_others)" ] || return 1
    bench "$i" || { touch "$CLAIMS/bench_failed_$i"; continue; }
    if [ -n "$(gpu_others)" ]; then mv "$out/benchmark.tmp" "$out/benchmark_shared_gpu.txt"; return 1; fi
    [ -f "$out/benchmark.txt" ] && mv "$out/benchmark.txt" "$out/benchmark_unchecked.txt"
    echo "$MARK" >> "$out/benchmark.tmp"
    mv "$out/benchmark.tmp" "$out/benchmark.txt"
  done
  return 0
}

if [ "$SMOKE" -eq 1 ]; then
  bad=0
  echo; echo "=== SMOKE TEST ==="
  for i in "${!NAME[@]}"; do
    out="$OUT_ROOT/${NAME[$i]}"; verdict=OK
    if [ ! -f "$out/.train_ok" ]; then verdict="FAILED in training: $out/stdout.log"
    elif [ ! -f "$out/eval_5modes.json" ]; then verdict="FAILED in eval: $out/eval_5modes.log"
    elif ! bench "$i" > /dev/null; then verdict="FAILED in benchmark: $out/benchmark.tmp"
    elif tr '\r' '\n' < "$out/stdout.log" | grep -qE 'Loss (nan|inf)'; then verdict="FAILED: loss is NaN/Inf"; fi
    [ "$verdict" = OK ] || bad=$((bad + 1))
    echo "  $((i + 1)). ${NAME[$i]}: $verdict"
  done
  echo "=== $((${#NAME[@]} - bad))/${#NAME[@]} OK ==="
  [ "$bad" -eq 0 ]; exit
fi

report() { "$PY" scripts/report_local.py "$OUT_ROOT" --expect ${NAME[@]+"${NAME[@]}"}; }
if command -v nvidia-smi >/dev/null 2>&1; then
  unlock                                       # another queue may start training while this one waits
  deadline=$((SECONDS + BENCH_WAIT * 60)); told=0
  until bench_all; do
    if [ "$told" -eq 0 ]; then
      report
      log "TRAINING IS FINISHED. Speed: $(bench_pending | wc -l) runs wait for a free GPU, now used by:"
      gpu_others
      echo "Ctrl+C is safe here; the same command measures the rest later."
      told=1
    fi
    free=0
    while [ "$free" -lt 3 ] && [ "$SECONDS" -lt "$deadline" ]; do     # free three times in a row
      sleep "$IDLE_STEP"
      if [ -z "$(gpu_others)" ]; then free=$((free + 1)); else free=0; fi
    done
    [ "$free" -ge 3 ] || { log "the GPU was not free for $BENCH_WAIT minutes; speed left out"; break; }
  done
else
  log "nvidia-smi not found: cannot tell whether the GPU is shared, speed not measured"
fi

# --------------------------------------------------------------------- summary
report

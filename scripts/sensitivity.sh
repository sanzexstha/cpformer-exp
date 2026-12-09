#!/bin/bash
# Input-length and hyperparameter sensitivity for CPformer (model=mcformer), built on scripts/ablation.sh.
# Usage: bash scripts/sensitivity.sh <sweep> [data]
#   sweeps: seq_len   ablation variants (ABLAS) for seq_len in SEQ_LENS (default 192 336 512 720 1440;
#                     seq_len 96 comes from scripts/ablation.sh)
#           lw        intra-scale local window (same value for every scale)
#           stride    intra-scale stride (same value for every scale)
#           ps        multi-scale patch-size sets
#           d_model   transformer width
#           depth     number of encoder layers
#           lr        learning rate
#           all       every hyperparameter sweep above (not seq_len)
#   env:  SEQ_LEN (input length(s) for hyperparameter sweeps, e.g. '96 336 720 1440'; default 720),
#         PRED_LENS (default 96 192 336 720),
#         JOBS (parallel runs, default 6), GPU (default 0), ABLAS (seq_len sweep variants)
# Runs are logged to logs/sensitivity/<data>/<name>.log; a finished run leaves <name>.done and is skipped
# when the sweep is relaunched.
# Summarise with: python scripts/sensitivity_table.py [--data ETTh1]  (ablation vs seq_len: scripts/ablation_table.py)

sweep=${1:?sweep name required}
data=${2:-ETTh1}
seq_lens=${SEQ_LEN:-720}
pred_lens=${PRED_LENS:-96 192 336 720}
jobs=${JOBS:-6}
export GPU=${GPU:-0}
export WANDB_MODE=${WANDB_MODE:-disabled}   # keep sweep runs out of the wandb project
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}   # parallel jobs share the CPU
logdir=logs/sensitivity/$data
mkdir -p "$logdir"

# One job per line: <name> PL=<pred_len> <env assignments...>  (EXTRA uses ':' for spaces)
emit() {  # $1=name prefix, remaining=env assignments; one job per pred_len
  local name=$1; shift
  for pl in $pred_lens; do echo "${name}_pl$pl PL=$pl $*"; done
}

sweep_seq_len() {
  for sl in ${SEQ_LENS:-192 336 512 720 1440}; do
    for abla in ${ABLAS:-full vanilla single_scale single_scale_vanilla no_inter no_intra}; do
      emit "seq_sl${sl}_$abla" SEQ_LEN=$sl ABLAS=$abla
    done
  done
}
# Hyperparameter sweeps: full model only, tagged <param>-<value> so each run has its own checkpoint
hp() {  # $1=param $2=value, remaining=env assignments
  local p=$1 v=$2 sl; shift 2
  for sl in $seq_lens; do emit "${p}-${v}_sl$sl" SEQ_LEN=$sl ABLAS=full TAG=${p}-${v} "$@"; done
}
sweep_lw()      { for v in 1 3 5 7 9;          do hp lw $v LOCAL_WINDOWS=$v; done; }
sweep_stride()  { for v in 0 3 7 11 15;        do hp stride $v STRIDES=$v; done; }
sweep_d_model() { for v in 64 128 256 512;     do hp dm $v EXTRA=--d_model:$v; done; }
sweep_depth()   { for v in 1 2 3 4;            do hp depth $v EXTRA=--encoder_depth:$v; done; }
sweep_lr()      { for v in 5e-5 1e-4 5e-4 1e-3; do hp lr $v LR=$v; done; }
sweep_ps() {
  # name:patch_sizes (local_window/stride broadcast to every scale)
  for v in 12.24.48 24.48.96 48.96.192 12.24.48.96 24.48 24.96 16.32.64.128; do
    hp ps $v "PATCH_SIZES=${v//./,}" LOCAL_WINDOWS=3 STRIDES=7
  done
}

case $sweep in
  all) list=$(for s in lw stride ps d_model depth lr; do sweep_$s; done) ;;
  seq_len|lw|stride|ps|d_model|depth|lr) list=$(sweep_$sweep) ;;
  *) echo "Unknown sweep: $sweep" >&2; exit 1 ;;
esac

run_job() {  # $1=name, remaining=env assignments
  local name=$1; shift
  local log=$logdir/$name.log
  [ -f "$logdir/$name.done" ] && { echo "skip $name"; return; }
  local envs=() pl
  for kv in "$@"; do
    case $kv in
      PL=*)    pl=${kv#PL=} ;;
      EXTRA=*) envs+=("EXTRA=${kv#EXTRA=}"); envs[-1]=${envs[-1]//:/ } ;;
      *)       envs+=("$kv") ;;
    esac
  done
  echo "start $name"
  if env "${envs[@]}" bash scripts/ablation.sh $data $pl > "$log" 2>&1 && grep -q '^mse:' "$log"; then
    touch "$logdir/$name.done"; echo "done  $name"
  else
    echo "FAIL  $name (see $log)"
  fi
}
export -f run_job
export data logdir

echo "$list" | wc -l | xargs echo "sweep=$sweep data=$data jobs:"
echo "$list" | xargs -P "$jobs" -L 1 bash -c 'run_job "$@"' _

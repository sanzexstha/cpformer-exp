#!/bin/bash
# Ablation study for CPformer (model=mcformer).
# Usage: bash scripts/ablation.sh [data] [pred_lens...]
#   e.g. bash scripts/ablation.sh ETTh1 96 192 336 720
#        bash scripts/ablation.sh ILI            # uses the dataset's default pred_lens
#        SEQ_LEN=720 bash scripts/ablation.sh ETTh1 96 192 336 720
#        ABLAS="full vanilla" bash scripts/ablation.sh Traffic
# Summarise afterwards with: python scripts/ablation_table.py --data ETTh1
#
# Computational efficiency (no training; params / FLOPs / latency / memory per variant):
#   EFFICIENCY=1 bash scripts/ablation.sh ETTh1 96      # EFF_GPU=0 by default
#   python scripts/efficiency.py --table --data ETTh1
#
# Overrides for sensitivity sweeps (see scripts/sensitivity.sh):
#   PATCH_SIZES / LOCAL_WINDOWS / STRIDES / LR replace the dataset defaults,
#   EXTRA='--d_model 128 --encoder_depth 3' is appended to every run, TAG names the run (--tag),
#   GPU=0 picks the device.
#
# Per-dataset hyperparameters mirror scripts/<dataset>.sh.

data=${1:-ETTh1}
shift
model=mcformer
seed=2023
seq_len=${SEQ_LEN:-96}
ablas=${ABLAS:-single_scale single_scale_vanilla no_inter no_intra vanilla full}

# ---------------------------------------------------------------- defaults
pred_lens_default='96 192 336 720'
label_len=96
embed_dim=8
vary_len=1
devices=1
gpu=0
extra=()   # extra args passed to every run of this dataset
#etth1 now = 5e-5, previous = 1e-4
# elctricity previous = 9e-2, new = 1e-3
# weather prev 1e-3, now : 1e-4
# exchange now: 24, 48, 96, prev: 58, 96
# need to revise ettm2
# ---------------------------------------------------------------- per-dataset
case $data in
  ETTh1)
    lr=5e-5
    patch_sizes='24, 48, 96'; local_windows='3, 3, 3'; strides='7, 7, 7'
    ;;
  ETTh2)
    lr=1e-4
    patch_sizes='24, 48, 96'; local_windows='3, 3, 2'; strides='7, 7, 3'
    ;;
  ETTm1)
    lr=8e-5
    patch_sizes='12, 16'; local_windows='2, 1'; strides='4, 0'
    devices=0; gpu=0
    ;;
  ETTm2)
    lr=5e-5
    patch_sizes='12, 16'; local_windows='2, 1'; strides='4, 0'
    ;;
  Exchange|Exchange_Rate)
    data=Exchange
    lr=5e-5
    patch_sizes='24, 48, 96'; local_windows='3, 3, 3'; strides='0, 0, 0'
    embed_dim=32
    extra=(--dropout 0.2 --loss L1)
    ;;
  ILI)
    lr=5e-4
    patch_sizes='24, 48, 96'; local_windows='3, 3, 3'; strides='0, 0, 0'
    pred_lens_default='24 36 48 60'
    label_len=24; embed_dim=64
    ;;
  Weather|WTH)
    data=Weather
    lr=1e-4
    patch_sizes='12, 96'; local_windows='3, 3'; strides='3, 3'
    devices=0; gpu=0
    ;;
  electricity|ECL)
    data=electricity
    lr=1e-3
    patch_sizes='58, 96'; local_windows='1, 1'; strides='2, 1'
    extra=(--d_model 256)
    ;;
  Traffic|traffic)
    data=Traffic
    lr=5e-4
    patch_sizes='8, 24, 48'; local_windows='3, 3, 3'; strides='2, 2, 2'
    ;;
  *)
    echo "Unknown dataset: $data" >&2; exit 1
    ;;
esac

patch_sizes=${PATCH_SIZES:-$patch_sizes}
local_windows=${LOCAL_WINDOWS:-$local_windows}
strides=${STRIDES:-$strides}
lr=${LR:-$lr}
if [ -n "$GPU" ]; then devices=$GPU; gpu=$GPU; fi

# Per-pred_len overrides (prints extra args for the given pred_len)
pred_args() {
  case "$data:$1" in
    Exchange:192) echo "--label_len 48" ;;
    ILI:60)       echo "--dropout 0.2" ;;
    ILI:*)        echo "--dropout 0.4" ;;
    Traffic:720)  echo "--batch_size 16" ;;
    Traffic:*)    echo "--batch_size 32" ;;
  esac
}

pred_lens=${*:-$pred_lens_default}

# Single-scale variants use the first entry of the multi-scale set
single_patch_size=${patch_sizes%%,*}
single_local_window=${local_windows%%,*}
single_stride=${strides%%,*}

run() {
  # $1=abla_type $2=pred_len $3=patch_sizes $4=local_windows $5=strides
  # pred_args is unquoted on purpose so it splits into separate args;
  # later flags override earlier ones (argparse keeps the last value).
  if [ -n "$EFFICIENCY" ]; then
    entry=(scripts/efficiency.py); eff_args=(--gpu ${EFF_GPU:-0} --devices ${EFF_GPU:-0})
  else
    entry=(run.py); eff_args=()
  fi
  python "${entry[@]}" --seed $seed --data $data --model $model --moving_avg '13, 17' \
    --seq_len $seq_len --label_len $label_len --pred_len $2 --embed_dim $embed_dim \
    --learning_rate $lr \
    --local_windows "$4" --strides "$5" --vary_len $vary_len --patch_sizes "$3" \
    --devices "$devices" --gpu $gpu --abla_type $1 \
    "${extra[@]}" $(pred_args $2) $EXTRA ${TAG:+--tag "$TAG"} "${eff_args[@]}"
}

echo "Ablation on $data | pred_lens: $pred_lens | lr=$lr | patch_sizes='$patch_sizes'"
for pred_len in $pred_lens
do
  for abla in $ablas
  do
    case $abla in
      single_scale*) run $abla $pred_len "$single_patch_size" "$single_local_window" "$single_stride" ;;
      *)             run $abla $pred_len "$patch_sizes" "$local_windows" "$strides" ;;
    esac
  done
done
printf '\a'

#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT
GPU="${1:-1}"
# E3 on ActivityNet-RF: E2 + residual_mod + inject_ot_stats (259d)
python main.py \
  --task activitynet_RF --save_dir datasets --model_dir checkpoints/activitynet_rf \
  --model_name GDD_E3 --test_name activitynet_test2.0.json --val_name activitynet_val2.0.json \
  --video_feature_dim 500 \
  --batch_size 16 --init_lr 2e-3 --warmup_proportion 0. --epochs 150 --mode train \
  --threshold 0.5 --gama 6. --beta 5. --n_heads 8 \
  --tau_ot 0.5 --ot_eps 0.08 --ot_rho 0.3 --sinkhorn_iters 5 --aca_sigmas 1 \
  --mu_ot 0.3 --tau_nce 0.07 --lambda_ot 1.0 --lambda_fg 0.0 \
  --neg_sample_mode derangement --ot_marginal_mode modal_symmetric --ot_dustbin_mass 1.0 \
  --ot_pool_mode residual_mod --inject_ot_stats \
  --gpu_idx "$GPU"

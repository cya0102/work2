#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT
GPU="${1:-0}"
# E1: 修复负采样(derangement) + 关停宽核高斯(aca_sigmas=1) + 关停 L_fg-NCE(lambda_fg=0.0)
python main.py \
  --task charades_RF --save_dir datasets --model_dir checkpoints/charades_rf \
  --model_name GDD_E1 --test_name charades_sta_test2.0.json --val_name charades_sta_val2.0.json \
  --batch_size 16 --init_lr 2e-3 --warmup_proportion 0. --epochs 100 --mode train \
  --threshold 0.5 --gama 6. --beta 6. --n_heads 8 \
  --tau_ot 0.5 --ot_eps 0.2 --ot_rho 0.3 --sinkhorn_iters 5 --aca_sigmas 1 \
  --mu_ot 0.3 --tau_nce 0.07 --lambda_ot 1.0 --lambda_fg 0.0 \
  --neg_sample_mode derangement --ot_marginal_mode length_coupled --ot_pool_mode replace \
  --gpu_idx "$GPU"

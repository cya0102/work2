#!/usr/bin/env bash
set -euo pipefail
cd /data/chenyuan/videogrounding/work2/GDD-OT
GPU="${1:-0}"
# E2: E1 + 对称归一化 OT 边缘 (modal_symmetric, gamma=1.0) + 调小 ot_eps=0.08
python main.py \
  --task charades_RF --save_dir datasets --model_dir checkpoints/charades_rf \
  --model_name GDD_E2 --test_name charades_sta_test2.0.json --val_name charades_sta_val2.0.json \
  --batch_size 16 --init_lr 2e-3 --warmup_proportion 0. --epochs 100 --mode train \
  --threshold 0.5 --gama 6. --beta 6. --n_heads 8 \
  --tau_ot 0.5 --ot_eps 0.08 --ot_rho 0.3 --sinkhorn_iters 5 --aca_sigmas 1 \
  --mu_ot 0.3 --tau_nce 0.07 --lambda_ot 1.0 --lambda_fg 0.0 \
  --neg_sample_mode derangement --ot_marginal_mode modal_symmetric --ot_dustbin_mass 1.0 \
  --ot_pool_mode replace \
  --gpu_idx "$GPU"

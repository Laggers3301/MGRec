#!/bin/bash
# ============================================================
# Stage 2: 模态自适应轻量化双流图协同召回
# Modality-Adaptive Lightweight Dual-Stream Graph Collaborative Recall
# ============================================================
# 对应论文架构图 ②: ISMG 门控 + 双流 LightGCN + InfoNCE 对比学习
#
# 模型组件:
#   - ISMG: 物品自适应多模态门控 (MLP + Tanh + Softmax)
#   - Dual-Stream LightGCN: ID View + Semantic View 并行传播
#   - InfoNCE: 跨视图对比损失对齐两路表征
#   - BPR Loss: 贝叶斯个性化排序
#
# 损失函数: L_total = L_BPR + λ * L_InfoNCE
# ============================================================

set -e

DATASET=${1:-"MicroLens"}
GPU_ID=${2:-0}

echo "============================================"
echo " Stage 2: 双流图协同召回训练"
echo " 数据集: $DATASET | GPU: $GPU_ID"
echo "============================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

# MicroLens 配置 (音频模态激活)
if [ "$DATASET" = "MicroLens" ]; then
    python main.py \
        --dataset "$DATASET" \
        --data_path ./data/ \
        --embed_size 128 \
        --weight_size "[128,128,128]" \
        --epoch 1000 \
        --batch_size 256 \
        --lr 0.001 \
        --regs 0.001 \
        --temperature 0.3 \
        --topk 5 \
        --UI_layers 2 \
        --User_layers 3 \
        --Item_layers 2 \
        --verbose 10 \
        --Ks "[10,20]" \
        --early_stopping_patience 8 \
        --seed 2024 \
        --gpu_id "$GPU_ID" \
        --user_loss_ratio 0.3 \
        --item_loss_ratio 0.7

# Amazon 配置 (无音频模态)
elif [ "$DATASET" = "Amazon2023_Movies_and_TV" ] || [ "$DATASET" = "Amazon" ]; then
    python main.py \
        --dataset "$DATASET" \
        --data_path ./data/ \
        --embed_size 128 \
        --weight_size "[128,128,128]" \
        --epoch 1000 \
        --batch_size 1024 \
        --lr 0.001 \
        --regs 0.001 \
        --temperature 0.3 \
        --topk 10 \
        --UI_layers 2 \
        --User_layers 3 \
        --Item_layers 2 \
        --verbose 5 \
        --Ks "[10,20]" \
        --early_stopping_patience 10 \
        --seed 2024 \
        --gpu_id "$GPU_ID" \
        --user_loss_ratio 0.0 \
        --item_loss_ratio 0.0
fi

echo "============================================"
echo " Stage 2 完成! 模型权重保存至 output/$DATASET/"
echo "============================================"

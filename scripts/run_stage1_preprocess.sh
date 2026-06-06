#!/bin/bash
# ============================================================
# Stage 1: 离线 MLLM 增强的语义交互图谱
# Offline MLLM-Enhanced Semantic Interaction Graph Construction
# ============================================================
# 对应论文架构图 ①: 数据预处理 + 多模态特征提取 + MLLM 增强
#
# 步骤:
#   step1: 解析原始评论数据
#   step2: K-core 过滤 + ID 重映射
#   step3: 冷启动用户分析
#   step4: 训练/验证/测试集切分
#   step5: 提取物品元数据 + 下载图片
#   step6: Qwen3-VL 离线 MLLM 语义增强
#   step7: 多模态专家编码 (SigLIP/BGE-M3/CLAP)
# ============================================================

set -e

DATASET=${1:-"amazon2023"}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "============================================"
echo " Stage 1: 离线 MLLM 增强语义交互图谱"
echo " 数据集: $DATASET"
echo "============================================"

cd "$PROJECT_ROOT/preprocess/$DATASET"

# Step 1: 解析原始评论
echo "[Step 1/7] 解析原始评论数据..."
python step1_parse_raw.py

# Step 2: K-core 过滤
echo "[Step 2/7] K-core 过滤 + ID 重映射..."
python step2_kcore_filter.py

# Step 3: 冷启动分析
echo "[Step 3/7] 冷启动用户分析..."
python step3_cold_start_analysis.py

# Step 4: 数据集切分
echo "[Step 4/7] 训练/验证/测试集切分..."
python step4_split_dataset.py

# Step 5: 提取元数据
echo "[Step 5/7] 提取物品元数据..."
python step5_extract_item_metadata.py

# Step 6: MLLM 语义增强 (需要 GPU + 模型)
echo "[Step 6/7] Qwen3-VL 离线语义增强..."
python step6_local_qwen_orchestration.py

# Step 7: 多模态专家编码
echo "[Step 7/7] 多模态专家特征编码 (SigLIP/BGE-M3/CLAP)..."
python step7_multimodal_expert_encoding.py

echo "============================================"
echo " Stage 1 完成! 数据已保存至 data/$DATASET/"
echo "============================================"

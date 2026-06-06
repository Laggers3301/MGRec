#!/bin/bash
# ============================================================
# LLM 增强模块: 物品属性 + 用户画像 + 交互增强 + 特征编码
# ============================================================
#
# 步骤:
#   1. 准备物品标题数据 (prepare_item_data)
#   2. Qwen VL 物品属性增强 (可选 API 或本地)
#   3. 用户画像增强
#   4. 交互增强 (去噪 + 边预测)
#   5. Sentence-BERT 特征编码
#
# 用法:
#   bash scripts/run_llm_augmentation.sh [DATASET] [API_KEY]
#   例如: bash scripts/run_llm_augmentation.sh MicroLens
# ============================================================

set -e

DATASET=${1:-"MicroLens"}
API_KEY=${2:-""}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

echo "============================================"
echo " LLM 增强模块"
echo " 数据集: $DATASET"
echo "============================================"

# Step 1: 准备物品标题
echo ""
echo "[Step 1/5] 准备物品标题数据..."
python llm_augmentation/prepare_item_data.py \
    --data_dir "./data/$DATASET/5-core-10000items/" \
    --titles_csv "./data/$DATASET/MicroLens-50k_titles.csv" \
    --output "./llm_augmentation/target_items_with_titles.json"

# Step 2: 物品属性增强 (API 版)
if [ -n "$API_KEY" ]; then
    echo ""
    echo "[Step 2/5] Qwen VL 物品属性增强 (API)..."
    python llm_augmentation/qwen_vl_augmentation_api.py \
        --input_json "./llm_augmentation/target_items_with_titles.json" \
        --output_json "./llm_augmentation/item_attributes_augmented.json" \
        --video_dir "./data/$DATASET/videos/" \
        --api_key "$API_KEY"
else
    echo ""
    echo "[Step 2/5] 跳过物品属性增强 (未提供 API_KEY，需本地 GPU)"
    echo "  提示: 使用 --api_key 或手动运行 qwen_vl_augmentation.py"
fi

# Step 3: 用户画像增强
echo ""
echo "[Step 3/5] 跳过用户画像增强 (需本地 GPU)"
echo "  提示: 手动运行 llm_augmentation/llm_user_profile_aug.py"

# Step 4: 交互增强
echo ""
echo "[Step 4/5] 跳过交互增强 (需本地 GPU)"
echo "  提示: 手动运行 llm_augmentation/llm_interaction_aug.py"

# Step 5: 特征编码
echo ""
echo "[Step 5/5] Sentence-BERT 特征编码..."
if [ -f "./llm_augmentation/item_attributes_augmented.json" ] || [ -f "./llm_augmentation/user_profiles_augmented.json" ]; then
    python llm_augmentation/encode_features.py
else
    echo "  跳过: 增强数据文件不存在，请先运行 Step 2-4"
fi

echo ""
echo "============================================"
echo " LLM 增强模块完成!"
echo "============================================"

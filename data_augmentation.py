"""
MGRec 数据增强管线
Data Augmentation Pipeline

包含三大核心策略:
  1. 缺失模态属性补全 (MLLM-based Attribute Completion)
  2. 冷启动用户伪交互预测 (Pseudo-Interaction Prediction)
  3. 高斯语义去噪 (Gaussian Semantic Denoising)

使用前请先设置环境变量:
  export OPENAI_API_KEY="your-api-key-here"
  export OPENAI_BASE_URL="https://api.openai.com/v1"  # 或兼容 API 地址
"""

import os
import json
import math
import random
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ============================================================
# 配置: 请在此处填写您的 API Key
# ============================================================
API_KEY = os.environ.get("OPENAI_API_KEY", "")  # 留空则使用环境变量
API_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
MLLM_MODEL = "gpt-4o"  # 用于属性补全的多模态大语言模型


# ============================================================
# 1. 稀疏度量化与动态路由
# ============================================================
def compute_sparsity(item_modality_counts: dict) -> dict:
    """
    计算每个物品的模态缺失率

    Args:
        item_modality_counts: {item_id: {"vision": 1, "text": 1, "audio": 0}}

    Returns:
        {item_id: {"missing_rate": 0.33, "missing_modalities": ["audio"]}}
    """
    results = {}
    for item_id, counts in item_modality_counts.items():
        total = sum(counts.values())
        missing = [k for k, v in counts.items() if v == 0]
        results[item_id] = {
            "missing_rate": len(missing) / max(total, 1),
            "missing_modalities": missing,
        }
    return results


def dynamic_routing(sparsity_info: dict, threshold: float = 0.8) -> list:
    """
    动态路由: 仅对模态缺失严重的物品触发 MLLM 补全

    Args:
        sparsity_info: compute_sparsity 的输出
        threshold: 路由阈值 (论文中 0.8, 仅约 13.7% 的节点被路由)

    Returns:
        需要补全的物品 ID 列表
    """
    to_augment = []
    for item_id, info in sparsity_info.items():
        if info["missing_rate"] >= threshold:
            to_augment.append(item_id)
    return to_augment


# ============================================================
# 2. MLLM 缺失模态属性补全
# ============================================================
def complete_missing_attributes(
    item_id: str,
    existing_attributes: dict,
    missing_modalities: list,
    image_url: Optional[str] = None,
) -> dict:
    """
    调用 MLLM 为缺失模态生成属性描述

    Args:
        item_id: 物品 ID
        existing_attributes: 已有的属性信息 {"title": "...", "description": "..."}
        missing_modalities: 缺失的模态列表 ["audio", ...]
        image_url: 物品图片 URL (视觉模态)

    Returns:
        生成的缺失模态属性
    """
    if not API_KEY:
        logger.warning(f"[{item_id}] API_KEY 未设置, 跳过属性补全")
        return {}

    prompt = f"""你是一个多模态推荐系统的数据增强助手。
现有物品属性:
- ID: {item_id}
- 标题: {existing_attributes.get('title', '未知')}
- 描述: {existing_attributes.get('description', '未知')}
- 已有模态: {list(existing_attributes.get('available_modalities', []))}
- 缺失模态: {missing_modalities}

请为该物品的缺失模态生成合理的属性描述。返回 JSON 格式, 例如:
{{"audio_description": "轻柔的钢琴背景音乐", "visual_style": "现代简约风"}}
只返回 JSON, 不要其他内容。"""

    try:
        import openai
        client = openai.OpenAI(api_key=API_KEY, base_url=API_BASE_URL)
        response = client.chat.completions.create(
            model=MLLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=256,
        )
        content = response.choices[0].message.content.strip()
        # 尝试解析 JSON
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        return json.loads(content)
    except Exception as e:
        logger.error(f"[{item_id}] 属性补全失败: {e}")
        return {}


# ============================================================
# 3. 冷启动用户伪交互预测
# ============================================================
def predict_pseudo_interactions(
    user_id: str,
    user_history: list,
    candidate_items: list,
    topk: int = 10,
) -> list:
    """
    为冷启动用户 (交互数 < 5) 预测伪交互边

    策略: 启发式粗筛 + Logits 截断
      1. 基于用户已有交互的标签共现频率排序候选物品
      2. 取 Top-K 作为伪正样本

    Args:
        user_id: 用户 ID
        user_history: 用户历史交互的物品 ID 列表
        candidate_items: 候选物品列表 [{"item_id": ..., "tags": [...]}]
        topk: 预测的伪交互数量

    Returns:
        预测的伪交互物品 ID 列表
    """
    if len(user_history) >= 5:
        return []  # 非冷启动用户不需要

    # 统计用户历史交互物品的标签频率
    tag_freq = {}
    for item in candidate_items:
        if item["item_id"] in user_history:
            for tag in item.get("tags", []):
                tag_freq[tag] = tag_freq.get(tag, 0) + 1

    # 按标签共现频率对候选物品打分
    scores = []
    for item in candidate_items:
        if item["item_id"] not in user_history:
            score = sum(tag_freq.get(tag, 0) for tag in item.get("tags", []))
            scores.append((score, item["item_id"]))

    scores.sort(key=lambda x: x[0], reverse=True)
    return [item_id for _, item_id in scores[:topk]]


# ============================================================
# 4. 高斯语义去噪
# ============================================================
def gaussian_semantic_denoising(
    interaction_matrix: np.ndarray,
    item_features: np.ndarray,
    sigma: float = 2.0,
) -> np.ndarray:
    """
    高斯语义去噪: 剔除高活用户历史行为中的噪声交互

    原理: 计算每条交互边的用户-物品语义距离, 如果距离超过阈值 σ, 则视为噪声边并移除

    Args:
        interaction_matrix: [num_users, num_items] 交互矩阵 (0/1)
        item_features: [num_items, feature_dim] 物品特征 (用于计算语义距离)
        sigma: 高斯去噪阈值 (论文中 σ=2.0)

    Returns:
        去噪后的交互矩阵
    """
    from sklearn.metrics.pairwise import cosine_distances

    # 计算物品间的余弦距离矩阵
    item_dist = cosine_distances(item_features)  # [num_items, num_items]

    cleaned = interaction_matrix.copy()
    num_users, num_items = cleaned.shape

    for u in range(num_users):
        pos_items = np.where(cleaned[u] > 0)[0]
        if len(pos_items) <= 3:
            continue  # 低活用户不去噪

        # 计算每条交互边的平均邻居距离
        for i in pos_items:
            neighbors = [j for j in pos_items if j != i]
            if not neighbors:
                continue
            avg_dist = np.mean([item_dist[i, j] for j in neighbors])
            # 如果该物品与用户其他交互物品的平均距离过大, 视为噪声
            if avg_dist > sigma:
                cleaned[u, i] = 0

    removed = (interaction_matrix.sum() - cleaned.sum())
    logger.info(f"高斯去噪: 移除 {int(removed)} 条噪声交互边 (σ={sigma})")
    return cleaned


# ============================================================
# 完整增强管线
# ============================================================
def run_augmentation_pipeline(
    item_modality_counts: dict,
    user_interactions: dict,
    candidate_items: list,
    item_features: np.ndarray,
    config: dict = None,
) -> dict:
    """
    运行完整的数据增强管线

    Args:
        item_modality_counts: 物品模态统计
        user_interactions: {user_id: [item_id, ...]}
        candidate_items: 候选物品列表
        item_features: [num_items, dim] 物品特征矩阵
        config: 增强配置 (可选)

    Returns:
        增强后的数据统计
    """
    config = config or {}
    sigma = config.get("denoising_sigma", 2.0)
    routing_threshold = config.get("routing_threshold", 0.8)
    pseudo_topk = config.get("pseudo_edge_topk", 10)

    stats = {"completed_items": 0, "pseudo_edges": 0, "denoised_edges": 0}

    # Step 1: 模态补全
    sparsity = compute_sparsity(item_modality_counts)
    to_augment = dynamic_routing(sparsity, threshold=routing_threshold)
    logger.info(f"需要补全的物品: {len(to_augment)} / {len(item_modality_counts)}")

    for item_id in to_augment:
        info = sparsity[item_id]
        item = next((x for x in candidate_items if x["item_id"] == item_id), None)
        if item:
            completed = complete_missing_attributes(
                item_id=item_id,
                existing_attributes=item,
                missing_modalities=info["missing_modalities"],
            )
            if completed:
                stats["completed_items"] += 1

    # Step 2: 伪交互预测
    cold_start_users = [uid for uid, hist in user_interactions.items() if len(hist) < 5]
    for uid in cold_start_users:
        pseudo = predict_pseudo_interactions(
            user_id=uid,
            user_history=user_interactions[uid],
            candidate_items=candidate_items,
            topk=pseudo_topk,
        )
        stats["pseudo_edges"] += len(pseudo)

    logger.info(f"增强统计: {stats}")
    return stats

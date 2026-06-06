"""
MGRec 训练脚本
三阶段训练流程:
  Stage 1: 图召回预训练 (BPR + InfoNCE)
  Stage 2: DoRA SFT 微调 (LLM 推荐重排)
  Stage 3: DPO 偏好对齐 (防幻觉)
"""

import os
import yaml
import logging
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, Dataset

from models import MGRec
from data_augmentation import run_augmentation_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ============================================================
# 数据集
# ============================================================
class InteractionDataset(Dataset):
    """用户-物品交互数据集, 用于 BPR 训练"""

    def __init__(self, user_ids, pos_ids, num_items, neg_ratio=1):
        self.user_ids = user_ids
        self.pos_ids = pos_ids
        self.num_items = num_items
        self.neg_ratio = neg_ratio

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, idx):
        u = self.user_ids[idx]
        pos = self.pos_ids[idx]
        neg = np.random.randint(0, self.num_items)
        while neg in set(self.pos_ids[self.user_ids == u]):
            neg = np.random.randint(0, self.num_items)
        return u, pos, neg


# ============================================================
# Stage 1: 图召回预训练
# ============================================================
def train_graph_recall(config, model, data):
    """BPR + InfoNCE 联合训练"""
    cfg = config["graph_recall"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["bpr_reg"])
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg["lr_decay_step"], gamma=cfg["lr_decay"]
    )

    best_metric = 0.0
    patience_counter = 0

    logger.info("=" * 60)
    logger.info("Stage 1: 图召回预训练")
    logger.info(f"  嵌入维度: {cfg['embed_dim']}, 传播层数: {cfg['num_layers']}")
    logger.info(f"  Epochs: {cfg['max_epochs']}, LR: {cfg['lr']}, τ: {cfg['tau']}")
    logger.info("=" * 60)

    for epoch in range(cfg["max_epochs"]):
        model.train()
        total_loss = 0.0
        num_batches = 0

        dataset = InteractionDataset(
            data["train_user_ids"], data["train_pos_ids"], model.num_items
        )
        loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

        for user_ids, pos_ids, neg_ids in loader:
            user_ids = user_ids.to(device)
            pos_ids = pos_ids.to(device)
            neg_ids = neg_ids.to(device)

            losses = model.compute_loss(
                user_ids, pos_ids, neg_ids,
                data["norm_adj"].to(device),
                data["vision_features"].to(device),
                data["text_features"].to(device),
                data["audio_features"].to(device),
            )

            optimizer.zero_grad()
            losses["total"].backward()
            optimizer.step()

            total_loss += losses["total"].item()
            num_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(num_batches, 1)

        # 评估
        if (epoch + 1) % 5 == 0:
            metrics = evaluate(model, data, cfg["eval_metric"])
            logger.info(f"Epoch {epoch+1}/{cfg['max_epochs']} | Loss: {avg_loss:.4f} | {metrics}")

            main_metric = list(metrics.values())[0] if metrics else 0
            if main_metric > best_metric:
                best_metric = main_metric
                patience_counter = 0
                torch.save(model.state_dict(), "best_graph_recall.pt")
            else:
                patience_counter += 1
                if patience_counter >= cfg["early_stop_patience"]:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        else:
            logger.info(f"Epoch {epoch+1}/{cfg['max_epochs']} | Loss: {avg_loss:.4f}")

    # 加载最优模型
    if os.path.exists("best_graph_recall.pt"):
        model.load_state_dict(torch.load("best_graph_recall.pt"))
    return model


# ============================================================
# 评估函数
# ============================================================
def evaluate(model, data, metric="ndcg@20", k=20):
    """在测试集上评估模型"""
    model.eval()
    device = next(model.parameters()).device

    with torch.no_grad():
        id_user, id_item, _, _, _, _, _ = model.forward(
            data["norm_adj"].to(device),
            data["vision_features"].to(device),
            data["text_features"].to(device),
            data["audio_features"].to(device),
        )

    hits = 0
    ndcg = 0
    num_users = len(data["test_user_ids"])

    for i in range(num_users):
        u = data["test_user_ids"][i]
        pos = data["test_pos_ids"][i]

        scores = torch.mm(id_user[u:u+1], id_item.t()).squeeze(0)
        _, topk_indices = torch.topk(scores, k)

        if pos in topk_indices:
            hits += 1
            rank = (topk_indices == pos).nonzero(as_tuple=True)[0].item()
            ndcg += 1.0 / np.log2(rank + 2)

    recall = hits / max(num_users, 1)
    ndcg_val = ndcg / max(num_users, 1)

    return {f"recall@{k}": round(recall, 4), f"ndcg@{k}": round(ndcg_val, 4)}


# ============================================================
# 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="MGRec Training")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--stage", type=str, default="graph_recall",
                        choices=["graph_recall", "dora_sft", "dpo"])
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info(f"MGRec Training | Config: {args.config} | Stage: {args.stage}")

    if args.stage == "graph_recall":
        # TODO: 加载真实数据
        logger.info("请准备数据后运行此脚本")
        logger.info("数据格式参考: data/ 目录下的说明文件")

    elif args.stage == "dora_sft":
        logger.info("DoRA SFT 阶段需要 Qwen3-VL 基座模型")
        logger.info("请确保已安装: pip install transformers peft")

    elif args.stage == "dpo":
        logger.info("DPO 偏好对齐阶段需要 SFT 后的模型和偏好数据对")
        logger.info("偏好对构建参考论文 4.2.4 节")


if __name__ == "__main__":
    main()

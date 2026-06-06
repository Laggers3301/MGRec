"""
ISMG: Item-Specific Modality Gating
物品主导自适应多模态门控融合模块

根据物品自身模态分布，通过两层 MLP + Tanh + Softmax 动态分配
视觉、文本、音频特征的融合权重，避免固定融合策略导致的模态塌陷。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ISMG(nn.Module):
    """
    Item-Specific Modality Gating Module

    对每个物品，根据其多模态特征向量自动学习三种模态（视觉/文本/音频）的融合权重。
    结构: Linear(d_in, hidden) -> Tanh -> Linear(hidden, n_modalities) -> Softmax

    Args:
        input_dim: 每种模态特征的维度 (如 SigLIP 1152, BGE-M3 1024, CLAP 512)
        n_modalities: 模态数量，默认 3 (vision, text, audio)
        hidden_dim: MLP 隐层维度，默认 512
    """

    def __init__(self, input_dim: int = 1024, n_modalities: int = 3, hidden_dim: int = 512):
        super().__init__()
        self.n_modalities = n_modalities
        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_modalities),
        )

    def forward(self, modality_features: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            modality_features: list of [batch_size, feature_dim] tensors
                               顺序: [vision, text, audio]

        Returns:
            fused_features: [batch_size, feature_dim] 融合后的特征
            weights: [batch_size, n_modalities] 各模态权重 (alpha_v, alpha_t, alpha_a)
        """
        # 拼接所有模态特征作为门控输入: [batch, n_modalities * feature_dim]
        concat_features = torch.cat(modality_features, dim=-1)

        # 计算门控权重: [batch, n_modalities]
        logits = self.gate(concat_features)
        weights = F.softmax(logits, dim=-1)  # [batch, 3]

        # 加权融合: 对每个特征维度，按模态权重求和
        # stacked: [batch, n_modalities, feature_dim]
        stacked = torch.stack(modality_features, dim=1)
        # weights.unsqueeze(-1): [batch, n_modalities, 1]
        fused_features = (stacked * weights.unsqueeze(-1)).sum(dim=1)

        return fused_features, weights

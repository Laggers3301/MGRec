"""
MGRec: Modality-Gated Recommendation
融合模态自适应门控与生成式重排的多模态推荐框架

整体架构:
  1. 数据增强 (离线): 稀疏度量化 + 动态路由 + 伪交互 + 属性补全 + 高斯去噪
  2. ISMG 门控融合: 物品级自适应多模态权重分配
  3. 双流 LightGCN: ID View + Semantic View 协同/语义信号捕获
  4. CLP 投影: 图信号 -> LLM 软词元
  5. LLM 重排: DoRA 微调 + DPO 偏好对齐
"""

import torch
import torch.nn as nn

from .ismg import ISMG
from .dual_stream_lightgcn import DualStreamLightGCN
from .clp import CollaborativeLanguageProjector


class MGRec(nn.Module):
    """
    MGRec 完整模型

    Args:
        num_users: 用户数量
        num_items: 物品数量
        vision_dim: 视觉特征维度 (SigLIP: 1152)
        text_dim: 文本特征维度 (BGE-M3: 1024)
        audio_dim: 音频特征维度 (CLAP: 512)
        embed_dim: 图嵌入维度 (默认 128)
        num_gcn_layers: LightGCN 传播层数 (默认 3)
        llm_dim: 大模型隐藏层维度 (Qwen3-VL: 4096)
        tau: InfoNCE 温度 (默认 0.2)
        lambda_cl: 对比损失权重 (默认 0.1)
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        vision_dim: int = 1152,
        text_dim: int = 1024,
        audio_dim: int = 512,
        embed_dim: int = 128,
        num_gcn_layers: int = 3,
        llm_dim: int = 4096,
        tau: float = 0.2,
        lambda_cl: float = 0.1,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim

        # 模态特征投影: 将各模态特征映射到统一维度
        self.vision_proj = nn.Linear(vision_dim, embed_dim)
        self.text_proj = nn.Linear(text_dim, embed_dim)
        self.audio_proj = nn.Linear(audio_dim, embed_dim)

        # ISMG 门控融合
        self.ismg = ISMG(input_dim=embed_dim, n_modalities=3, hidden_dim=512)

        # 双流 LightGCN
        self.dual_gcn = DualStreamLightGCN(
            num_users=num_users,
            num_items=num_items,
            embed_dim=embed_dim,
            num_layers=num_gcn_layers,
            tau=tau,
            lambda_cl=lambda_cl,
        )

        # CLP 协同语言投影器
        self.clp = CollaborativeLanguageProjector(embed_dim=embed_dim, llm_dim=llm_dim)

    def forward(
        self,
        norm_adj: torch.Tensor,
        vision_features: torch.Tensor,
        text_features: torch.Tensor,
        audio_features: torch.Tensor,
    ):
        """
        完整前向传播

        Args:
            norm_adj: [N, N] 对称归一化邻接矩阵 (N = num_users + num_items)
            vision_features: [num_items, vision_dim]
            text_features: [num_items, text_dim]
            audio_features: [num_items, audio_dim]

        Returns:
            id_user_emb, id_item_emb: ID View 嵌入
            sem_user_emb, sem_item_emb: Semantic View 嵌入
            modality_weights: [num_items, 3] 各物品的模态权重
            user_soft_tokens: [num_users, llm_dim] 用户的 LLM 软词元
            item_soft_tokens: [num_items, llm_dim] 物品的 LLM 软词元
        """
        # Step 1: 模态特征投影到统一维度
        v = self.vision_proj(vision_features)   # [num_items, embed_dim]
        t = self.text_proj(text_features)       # [num_items, embed_dim]
        a = self.audio_proj(audio_features)     # [num_items, embed_dim]

        # Step 2: ISMG 门控融合
        fused_features, modality_weights = self.ismg([v, t, a])
        # fused_features: [num_items, embed_dim]
        # modality_weights: [num_items, 3]

        # Step 3: 用融合特征初始化语义视图
        self.dual_gcn.init_semantic_view(fused_features)

        # Step 4: 双流 LightGCN 传播
        id_user, id_item, sem_user, sem_item = self.dual_gcn(norm_adj)

        # Step 5: CLP 投影为 LLM 软词元
        user_soft_tokens = self.clp(id_user)   # [num_users, llm_dim]
        item_soft_tokens = self.clp(id_item)   # [num_items, llm_dim]

        return (
            id_user, id_item,
            sem_user, sem_item,
            modality_weights,
            user_soft_tokens,
            item_soft_tokens,
        )

    def compute_loss(
        self,
        user_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        neg_ids: torch.Tensor,
        norm_adj: torch.Tensor,
        vision_features: torch.Tensor,
        text_features: torch.Tensor,
        audio_features: torch.Tensor,
    ) -> dict:
        """
        计算总损失 = BPR Loss + λ * InfoNCE Loss

        Returns:
            dict with 'total', 'bpr', 'cl' losses
        """
        (
            id_user, id_item, sem_user, sem_item,
            modality_weights, _, _,
        ) = self.forward(norm_adj, vision_features, text_features, audio_features)

        # BPR Loss (基于 ID View)
        bpr = self.dual_gcn.bpr_loss(user_ids, pos_ids, neg_ids, id_user, id_item)

        # InfoNCE 对比损失 (对齐 ID View 和 Semantic View 的物品嵌入)
        cl = self.dual_gcn.info_nce_loss(id_item, sem_item)

        total = bpr + self.dual_gcn.lambda_cl * cl

        return {"total": total, "bpr": bpr, "cl": cl}

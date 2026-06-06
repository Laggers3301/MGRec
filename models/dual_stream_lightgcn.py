"""
Dual-Stream LightGCN
双流 LightGCN 传播与跨视图对比学习

两路独立的 LightGCN 在同一增强二部图 G' 上进行邻域聚合:
  - ID View:  随机初始化, 捕获纯协同信号
  - Semantic View: ISMG 输出初始化, 捕获多模态语义信号

通过 InfoNCE 跨视图对比学习对齐两路表征。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightGCNLayer(nn.Module):
    """单层 LightGCN: 仅邻居聚合, 无特征变换和非线性激活"""

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [num_nodes, dim] 节点嵌入
            norm_adj: [num_nodes, num_nodes] 对称归一化邻接矩阵 (稀疏)
        Returns:
            [num_nodes, dim] 聚合后的嵌入
        """
        return torch.sparse.mm(norm_adj, x)


class DualStreamLightGCN(nn.Module):
    """
    双流 LightGCN: ID View + Semantic View

    Args:
        num_users: 用户数量
        num_items: 物品数量
        embed_dim: 嵌入维度 (默认 128)
        num_layers: 传播层数 (默认 3)
        tau: InfoNCE 温度参数 (默认 0.2)
        lambda_cl: 对比损失权重 (默认 0.1)
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embed_dim: int = 128,
        num_layers: int = 3,
        tau: float = 0.2,
        lambda_cl: float = 0.1,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.tau = tau
        self.lambda_cl = lambda_cl

        # === ID View (协同信号) ===
        self.id_user_embed = nn.Embedding(num_users, embed_dim)
        self.id_item_embed = nn.Embedding(num_items, embed_dim)

        # === Semantic View (多模态语义信号) ===
        # 初始化由 ISMG 输出决定, 训练时可微调
        self.sem_user_embed = nn.Embedding(num_users, embed_dim)
        self.sem_item_embed = nn.Embedding(num_items, embed_dim)

        # GCN 层 (两路共享参数或独立均可, 此处独立)
        self.id_gcn = nn.ModuleList([LightGCNLayer() for _ in range(num_layers)])
        self.sem_gcn = nn.ModuleList([LightGCNLayer() for _ in range(num_layers)])

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.id_user_embed.weight)
        nn.init.xavier_uniform_(self.id_item_embed.weight)
        nn.init.xavier_uniform_(self.sem_user_embed.weight)
        nn.init.xavier_uniform_(self.sem_item_embed.weight)

    def init_semantic_view(self, item_features: torch.Tensor):
        """
        用 ISMG 融合后的多模态特征初始化语义视图物品嵌入
        Args:
            item_features: [num_items, embed_dim] 来自 ISMG 的融合特征
        """
        with torch.no_grad():
            self.sem_item_embed.weight.copy_(item_features)

    def _ propagate(self, user_embed, item_embed, gcn_layers, norm_adj):
        """在增强二部图上进行 L 层邻域聚合"""
        # 拼接用户和物品嵌入: [num_users + num_items, dim]
        all_embed = torch.cat([user_embed, item_embed], dim=0)
        layer_embeds = [all_embed]

        for gcn in gcn_layers:
            all_embed = gcn(all_embed, norm_adj)
            layer_embeds.append(all_embed)

        # 各层均值聚合
        final_embed = torch.stack(layer_embeds, dim=0).mean(dim=0)
        return final_embed[:self.num_users], final_embed[self.num_users:]

    def forward(self, norm_adj: torch.Tensor):
        """
        双流前向传播

        Args:
            norm_adj: [num_users + num_items, num_users + num_items] 对称归一化邻接矩阵

        Returns:
            id_user, id_item: ID View 的用户/物品嵌入
            sem_user, sem_item: Semantic View 的用户/物品嵌入
        """
        id_user, id_item = self._propagate(
            self.id_user_embed.weight, self.id_item_embed.weight, self.id_gcn, norm_adj
        )
        sem_user, sem_item = self._propagate(
            self.sem_user_embed.weight, self.sem_item_embed.weight, self.sem_gcn, norm_adj
        )
        return id_user, id_item, sem_user, sem_item

    def info_nce_loss(self, z_id: torch.Tensor, z_sem: torch.Tensor) -> torch.Tensor:
        """
        InfoNCE 跨视图对比损失
        拉近同一物品在 ID View 和 Semantic View 的表示, 推远不同物品

        Args:
            z_id: [batch_size, dim] ID View 嵌入
            z_sem: [batch_size, dim] Semantic View 嵌入
        Returns:
            scalar loss
        """
        z_id = F.normalize(z_id, dim=-1)
        z_sem = F.normalize(z_sem, dim=-1)

        sim_matrix = torch.mm(z_id, z_sem.t()) / self.tau  # [B, B]
        labels = torch.arange(sim_matrix.size(0), device=sim_matrix.device)

        loss_i2s = F.cross_entropy(sim_matrix, labels)
        loss_s2i = F.cross_entropy(sim_matrix.t(), labels)
        return (loss_i2s + loss_s2i) / 2

    def bpr_loss(
        self,
        user_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        neg_ids: torch.Tensor,
        user_embed: torch.Tensor,
        item_embed: torch.Tensor,
    ) -> torch.Tensor:
        """
        BPR (Bayesian Personalized Ranking) 损失

        Args:
            user_ids: [batch_size] 用户索引
            pos_ids: [batch_size] 正样本物品索引
            neg_ids: [batch_size] 负样本物品索引
            user_embed: [num_users, dim] 用户嵌入表
            item_embed: [num_items, dim] 物品嵌入表

        Returns:
            scalar BPR loss
        """
        u = user_embed[user_ids]        # [B, dim]
        i_pos = item_embed[pos_ids]    # [B, dim]
        i_neg = item_embed[neg_ids]    # [B, dim]

        pos_scores = (u * i_pos).sum(dim=-1)  # [B]
        neg_scores = (u * i_neg).sum(dim=-1)  # [B]

        loss = -F.logsigmoid(pos_scores - neg_scores).mean()
        return loss

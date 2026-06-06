"""
MGRec: Modality-Gated Recommendation
基于 MMHCL 代码重构，保留核心 ISMG + LightGCN + InfoNCE 架构
重命名为 MGRec，适配论文中的双流传播与 CLP 投影逻辑
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from utils.parser import parse_args

args = parse_args()


class ItemSpecificGating(nn.Module):
    """
    ISMG: Item-Specific Modality Gating
    两层 MLP + Tanh + Softmax，为每个物品动态分配模态权重
    """
    def __init__(self, input_dim, hidden_dim=64):
        super(ItemSpecificGating, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 3)  # 输出对应 文本、图片、音频 的权重
        )

    def forward(self, x):
        # x: [N, D]
        weights = self.mlp(x)  # [N, 3]
        return F.softmax(weights, dim=1)  # [N, 3]


class LightGCN(nn.Module):
    """
    LightGCN 图卷积层: 仅邻居聚合，无特征变换和非线性激活
    """
    def __init__(self, n_users, n_items, embedding_dim):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim

        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_id_embedding = nn.Embedding(n_items, embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)

    def forward(self, adj):
        ego_embeddings = torch.cat((self.user_embedding.weight, self.item_id_embedding.weight), dim=0)
        all_embeddings = [ego_embeddings]
        for i in range(args.UI_layers):
            side_embeddings = torch.sparse.mm(adj, ego_embeddings)
            ego_embeddings = side_embeddings
            all_embeddings += [ego_embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = all_embeddings.mean(dim=1, keepdim=False)
        u_g_embeddings, i_g_embeddings = torch.split(all_embeddings, [self.n_users, self.n_items], dim=0)
        return u_g_embeddings, i_g_embeddings


class MGRec(nn.Module):
    """
    MGRec 完整模型: ISMG 门控 + 双流 LightGCN + InfoNCE 对比学习

    基于 MMHCL 重构，核心改动:
    1. 类名从 MMHCL → MGRec
    2. ISMG 门控保持不变（MLP+Tanh+Softmax）
    3. 双流传播: UI 图 (协同) + II/UU 图 (辅助)
    4. InfoNCE 批量对比损失
    5. 语义视图融合: ISMG 加权后的多模态特征 + 协同嵌入
    """
    def __init__(self, n_users, n_items, embedding_dim, image_feats=None, text_feats=None, audio_feats=None):
        super(MGRec, self).__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embeddings_dim = embedding_dim

        # === 协同过滤嵌入 (ID View) ===
        self.user_ui_embedding = nn.Embedding(n_users, self.embeddings_dim)
        self.item_ui_embedding = nn.Embedding(n_items, self.embeddings_dim)

        # === 辅助视图嵌入 (用于对比学习) ===
        self.uu_embedding = nn.Embedding(n_users, self.embeddings_dim)
        self.ii_embedding = nn.Embedding(n_items, self.embeddings_dim)

        if args.cf_model == 'NGCF':
            self.GC_Linear_list = nn.ModuleList()
            self.Bi_Linear_list = nn.ModuleList()
            self.dropout_list = nn.ModuleList()
            for i in range(args.UI_layers):
                self.GC_Linear_list.append(nn.Linear(eval(args.weight_size)[i], eval(args.weight_size)[i + 1]))
                self.Bi_Linear_list.append(nn.Linear(eval(args.weight_size)[i], eval(args.weight_size)[i + 1]))
                self.dropout_list.append(nn.Dropout(0.1))

        nn.init.xavier_uniform_(self.user_ui_embedding.weight)
        nn.init.xavier_uniform_(self.item_ui_embedding.weight)
        nn.init.xavier_uniform_(self.uu_embedding.weight)
        nn.init.xavier_uniform_(self.ii_embedding.weight)

        # === ISMG 门控网络 ===
        self.gating_network = ItemSpecificGating(input_dim=self.embeddings_dim)

        # === 多模态特征降维投影层 ===
        if image_feats is not None:
            self.image_feats = image_feats.cuda()
            self.img_proj = nn.Linear(image_feats.shape[1], self.embeddings_dim)
            nn.init.xavier_uniform_(self.img_proj.weight)
        else:
            self.image_feats = None

        if text_feats is not None:
            self.text_feats = text_feats.cuda()
            self.txt_proj = nn.Linear(text_feats.shape[1], self.embeddings_dim)
            nn.init.xavier_uniform_(self.txt_proj.weight)
        else:
            self.text_feats = None

        if audio_feats is not None:
            self.audio_feats = audio_feats.cuda()
            self.aud_proj = nn.Linear(audio_feats.shape[1], self.embeddings_dim)
            nn.init.xavier_uniform_(self.aud_proj.weight)
        else:
            self.audio_feats = None

        self.tau = args.temperature

    def forward(self, UI_mat, I2I_mat, U2U_mat):
        """
        前向传播: 双流传播 + ISMG 融合

        Returns:
            u_ui_emb: 用户协同嵌入
            i_ui_emb: 物品协同+语义融合嵌入
            ii_emb: 物品辅助视图嵌入
            uu_emb: 用户辅助视图嵌入
        """
        ii_emb = self.ii_embedding.weight
        uu_emb = self.uu_embedding.weight

        # 辅助图传播 (用于对比学习)
        if args.item_loss_ratio != 0 and I2I_mat is not None:
            for i in range(args.Item_layers):
                ii_emb = torch.sparse.mm(I2I_mat, ii_emb)

        if args.user_loss_ratio != 0 and U2U_mat is not None:
            for i in range(args.User_layers):
                uu_emb = torch.sparse.mm(U2U_mat, uu_emb)

        # === 主图传播 (协同信号) ===
        if args.cf_model == 'LightGCN':
            ego_embeddings = torch.cat((self.user_ui_embedding.weight, self.item_ui_embedding.weight), dim=0)
            all_embeddings = [ego_embeddings]
            for i in range(args.UI_layers):
                side_embeddings = torch.sparse.mm(UI_mat, ego_embeddings)
                ego_embeddings = side_embeddings
                all_embeddings += [ego_embeddings]
            all_embeddings = torch.stack(all_embeddings, dim=1)
            all_embeddings = all_embeddings.mean(dim=1, keepdim=False)
            u_ui_emb, i_ui_emb = torch.split(all_embeddings, [self.n_users, self.n_items], dim=0)

        elif args.cf_model == 'NGCF':
            ego_embeddings = torch.cat((self.user_ui_embedding.weight, self.item_ui_embedding.weight), dim=0)
            all_embeddings = [ego_embeddings]
            for i in range(args.UI_layers):
                side_embeddings = torch.sparse.mm(UI_mat, ego_embeddings)
                sum_embeddings = F.leaky_relu(self.GC_Linear_list[i](side_embeddings))
                bi_embeddings = torch.mul(ego_embeddings, side_embeddings)
                bi_embeddings = F.leaky_relu(self.Bi_Linear_list[i](bi_embeddings))
                ego_embeddings = sum_embeddings + bi_embeddings
                ego_embeddings = self.dropout_list[i](ego_embeddings)
                norm_embeddings = F.normalize(ego_embeddings, p=2, dim=1)
                all_embeddings += [norm_embeddings]
            all_embeddings = torch.stack(all_embeddings, dim=1)
            all_embeddings = all_embeddings.mean(dim=1, keepdim=False)
            u_ui_emb, i_ui_emb = torch.split(all_embeddings, [self.n_users, self.n_items], dim=0)

        elif args.cf_model == 'MF':
            u_ui_emb, i_ui_emb = self.user_ui_embedding.weight, self.item_ui_embedding.weight

        # ==========================================
        # ISMG 动态门控融合逻辑 (文本+图像+音频)
        # ==========================================
        # 使用 ii_emb (当前的 item ID 嵌入) 作为 Query 来预测模态重要性
        gate_weights = self.gating_network(ii_emb)  # [N, 3]
        alpha_txt = gate_weights[:, 0:1]
        alpha_img = gate_weights[:, 1:2]
        alpha_aud = gate_weights[:, 2:3]

        # 融合后的语义表示 (Semantic View)
        h_txt = self.txt_proj(self.text_feats) if self.text_feats is not None else torch.zeros_like(ii_emb)
        h_img = self.img_proj(self.image_feats) if self.image_feats is not None else torch.zeros_like(ii_emb)
        h_aud = self.aud_proj(self.audio_feats) if self.audio_feats is not None else torch.zeros_like(ii_emb)

        # ISMG 加权融合
        h_semantic = alpha_txt * h_txt + alpha_img * h_img + alpha_aud * h_aud

        # 将语义特征与协同过滤特征结合
        i_ui_emb = i_ui_emb + F.normalize(h_semantic, p=2, dim=1)

        return u_ui_emb, i_ui_emb, ii_emb, uu_emb

    def batched_contrastive_loss(self, z1, z2, batch_size=4096):
        """
        InfoNCE 批量对比损失
        对齐 ID View 和 Semantic View 的表征
        """
        device = z1.device
        num_nodes = z1.size(0)
        num_batches = (num_nodes - 1) // batch_size + 1
        f = lambda x: torch.exp(x / self.tau)
        indices = torch.arange(0, num_nodes).to(device)
        losses = []

        for i in range(num_batches):
            mask = indices[i * batch_size:(i + 1) * batch_size]
            refl_sim = f(self.sim(z1[mask], z1))  # [B, N]
            between_sim = f(self.sim(z1[mask], z2))  # [B, N]

            losses.append(-torch.log(
                between_sim[:, i * batch_size:(i + 1) * batch_size].diag()
                / (refl_sim.sum(1) + between_sim.sum(1)
                   - refl_sim[:, i * batch_size:(i + 1) * batch_size].diag())))
        loss_vec = torch.cat(losses)
        return loss_vec.mean()

    def sim(self, z1, z2):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

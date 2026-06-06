"""
CLP: Collaborative Language Projector
协同语言投影器

将图拓扑信号 (GNN 输出的协同嵌入) 投影为大语言模型可理解的软词元 (Soft Tokens),
注入到 Prompt 的虚拟槽位 <user_collab> / <item_collab> 中。
"""

import torch
import torch.nn as nn


class CollaborativeLanguageProjector(nn.Module):
    """
    协同语言投影器: 两层 MLP 将图嵌入映射为 LLM 隐藏层维度的软词元

    Args:
        embed_dim: 图嵌入维度 (默认 128, 来自 LightGCN)
        llm_dim: 大模型隐藏层维度 (Qwen3-VL-7B 为 4096)
    """

    def __init__(self, embed_dim: int = 128, llm_dim: int = 4096):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, llm_dim // 2),
            nn.GELU(),
            nn.Linear(llm_dim // 2, llm_dim),
            nn.LayerNorm(llm_dim),
        )

    def forward(self, graph_embeds: torch.Tensor) -> torch.Tensor:
        """
        Args:
            graph_embeds: [batch_size, embed_dim] 图协同嵌入
        Returns:
            soft_tokens: [batch_size, llm_dim] 可注入 Prompt 的软词元
        """
        return self.projector(graph_embeds)

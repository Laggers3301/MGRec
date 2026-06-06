"""
RecallEngine: Faiss-based Vector Retrieval
基于 Faiss 的向量检索引擎, 用于召回阶段的 Top-K 粗筛
"""

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None


class RecallEngine:
    """
    基于 Faiss 的向量检索引擎

    Args:
        dim: 嵌入维度 (默认 128)
        use_gpu: 是否使用 GPU 加速 (默认 True)
    """

    def __init__(self, dim: int = 128, use_gpu: bool = True):
        if faiss is None:
            raise ImportError("请安装 faiss: pip install faiss-gpu 或 faiss-cpu")

        self.dim = dim
        self.use_gpu = use_gpu

        # 内积索引, 归一化后等价于余弦相似度
        self.index = faiss.IndexFlatIP(dim)
        if use_gpu and faiss.get_num_gpus() > 0:
            self.index = faiss.index_cpu_to_all_gpus(self.index)

    def add_embeddings(self, item_embeddings: np.ndarray):
        """
        添加物品嵌入到索引
        Args:
            item_embeddings: [num_items, dim] numpy 数组
        """
        norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-8, None)
        item_embeddings = item_embeddings / norms
        self.index.add(item_embeddings.astype(np.float32))

    def search(self, user_embed: np.ndarray, topk: int = 100):
        """
        检索 Top-K 相似物品
        Args:
            user_embed: [dim] 用户嵌入向量
            topk: 返回数量
        Returns:
            indices: [topk] 物品索引
            scores: [topk] 相似度分数
        """
        norm = np.linalg.norm(user_embed)
        if norm > 0:
            user_embed = user_embed / norm
        scores, indices = self.index.search(
            user_embed.reshape(1, -1).astype(np.float32), topk
        )
        return indices[0], scores[0]

    def save(self, path: str):
        """保存索引到文件"""
        faiss.write_index(self.index, path)

    def load(self, path: str):
        """从文件加载索引"""
        self.index = faiss.read_index(path)

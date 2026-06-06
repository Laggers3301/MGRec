"""
DoRA Reranker: 基于 Qwen-VL 的协同感知重排模型
使用 DoRA (Weight-Decomposed Low-Rank Adaptation) 进行参数高效微调
将图协同信号通过 CLP 投影器注入大语言模型
"""

import torch
import torch.nn as nn
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model, TaskType


class DoRAReranker(nn.Module):
    """
    DoRA 重排模型

    架构:
      1. 加载 Qwen3-VL 基座模型
      2. 注入协同专用 Token: <user_collab>, <item_collab>
      3. CLP 投影器: 图嵌入 (128d) → LLM 隐藏层 (4096d)
      4. DoRA 适配器: 对 Attention 层进行幅度-方向解耦微调

    Args:
        model_path: Qwen-VL 模型路径
        mmhcl_dim: 图嵌入维度 (默认 128)
        llm_dim: LLM 隐藏层维度 (Qwen3-VL-7B 为 4096)
    """
    def __init__(self, model_path, mmhcl_dim=128, llm_dim=4096):
        super().__init__()
        print(f"Initializing DoRA Reranker (based on Qwen-VL)...")

        # 1. 加载基础模型
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        self.processor = AutoProcessor.from_pretrained(model_path)

        # 2. 注入协同专用 Token
        self.special_tokens = ["<user_collab>", "<item_collab>"]
        num_new_tokens = self.processor.tokenizer.add_tokens(self.special_tokens)
        self.model.resize_token_embeddings(len(self.processor.tokenizer))

        # 3. CLP 协同嵌入映射层
        self.collab_aligner = nn.Sequential(
            nn.Linear(mmhcl_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim)
        ).to(torch.bfloat16).to(self.model.device)

        # 4. DoRA 适配器配置
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            use_dora=True  # 开启 DoRA 模式: W = m * (W_0 + BA / ||W_0 + BA||)
        )
        self.model = get_peft_model(self.model, peft_config)
        print("DoRA adapter bound successfully.")

    def forward(self, input_ids, pixel_values, mmhcl_embeddings, labels=None):
        """
        Args:
            input_ids: [batch, seq_len]
            pixel_values: [batch, channels, h, w]
            mmhcl_embeddings: tuple (user_emb, item_emb) 或 [batch, num_tokens, 128]
            labels: [batch, seq_len] (SFT/DPO 时使用)
        """
        # 1. 获取原始词嵌入
        inputs_embeds = self.model.get_input_embeddings()(input_ids)

        # 2. 精准 Token 替换 (Soft Token Injection)
        if mmhcl_embeddings is not None and isinstance(mmhcl_embeddings, tuple):
            user_features, item_features = mmhcl_embeddings
            mapped_user = self.collab_aligner(user_features)
            mapped_item = self.collab_aligner(item_features)

            user_collab_id = self.processor.tokenizer.convert_tokens_to_ids("<user_collab>")
            item_collab_id = self.processor.tokenizer.convert_tokens_to_ids("<item_collab>")
            user_mask = (input_ids == user_collab_id)
            item_mask = (input_ids == item_collab_id)

            for b in range(input_ids.shape[0]):
                if user_mask[b].any():
                    inputs_embeds[b, user_mask[b]] = mapped_user[b].to(inputs_embeds.dtype)
                if item_mask[b].any():
                    inputs_embeds[b, item_mask[b]] = mapped_item[b].to(inputs_embeds.dtype)

        outputs = self.model(
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            labels=labels
        )
        return outputs

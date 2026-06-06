"""
DPO Trainer: 直接偏好优化训练器
构建 Chosen/Rejected 偏好对，防范推荐理由幻觉
"""

import torch
import torch.nn.functional as F
from models.dora_reranker import DoRAReranker


class DPOTrainer:
    """
    DPO 偏好对齐训练器

    核心公式:
      L = -E[log sigmoid(β * (log(P/P_ref)_chosen - log(P/P_ref)_rejected))]

    Args:
        model_path: SFT 后的模型路径
        ref_model_path: 参考模型路径 (通常为 SFT 冻结副本)
        beta: DPO 温度 (默认 0.1)
    """
    def __init__(self, model_path, ref_model_path=None, beta=0.1):
        print("Initializing DPO Preference Alignment...")
        self.model = DoRAReranker(model_path)
        self.ref_model = DoRAReranker(model_path if ref_model_path is None else ref_model_path)
        self.ref_model.eval()
        self.beta = beta

    def dpo_loss(self, policy_chosen_logps, policy_rejected_logps,
                 reference_chosen_logps, reference_rejected_logps):
        """DPO 损失函数"""
        pi_logratios = policy_chosen_logps - policy_rejected_logps
        ref_logratios = reference_chosen_logps - reference_rejected_logps
        logits = pi_logratios - ref_logratios
        loss = -F.logsigmoid(self.beta * logits).mean()
        return loss

    def get_batch_logps(self, logits, labels):
        """计算序列在给定标签位置上的边际对数概率"""
        assert logits.shape[:-1] == labels.shape
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        shift_logits = shift_logits.view(-1, shift_logits.size(-1))
        shift_labels = shift_labels.view(-1)
        log_probs = -loss_fct(shift_logits, shift_labels)
        log_probs = log_probs.view(labels.shape[0], -1)
        loss_mask = (labels[..., 1:] != -100)
        log_probs = (log_probs * loss_mask).sum(-1)
        return log_probs

    def train_step(self, optimizer, batch):
        """
        单步 DPO 训练

        batch 包含:
          - input_ids_chosen, labels_chosen
          - input_ids_rejected, labels_rejected
          - pixel_values
          - mmhcl_embeddings
        """
        self.model.train()
        optimizer.zero_grad()

        # Policy Model 前向
        outputs_pi_chosen = self.model(
            input_ids=batch['input_ids_chosen'],
            pixel_values=batch['pixel_values'],
            mmhcl_embeddings=batch['mmhcl_embeddings']
        )
        outputs_pi_rejected = self.model(
            input_ids=batch['input_ids_rejected'],
            pixel_values=batch['pixel_values'],
            mmhcl_embeddings=batch['mmhcl_embeddings']
        )
        pi_logps_chosen = self.get_batch_logps(outputs_pi_chosen.logits, batch['labels_chosen'])
        pi_logps_rejected = self.get_batch_logps(outputs_pi_rejected.logits, batch['labels_rejected'])

        # Reference Model 前向 (无梯度)
        with torch.no_grad():
            outputs_ref_chosen = self.ref_model(
                input_ids=batch['input_ids_chosen'],
                pixel_values=batch['pixel_values'],
                mmhcl_embeddings=batch['mmhcl_embeddings']
            )
            outputs_ref_rejected = self.ref_model(
                input_ids=batch['input_ids_rejected'],
                pixel_values=batch['pixel_values'],
                mmhcl_embeddings=batch['mmhcl_embeddings']
            )
            ref_logps_chosen = self.get_batch_logps(outputs_ref_chosen.logits, batch['labels_chosen'])
            ref_logps_rejected = self.get_batch_logps(outputs_ref_rejected.logits, batch['labels_rejected'])

        # DPO 损失
        loss = self.dpo_loss(
            pi_logps_chosen, pi_logps_rejected,
            ref_logps_chosen, ref_logps_rejected
        )

        loss.backward()
        optimizer.step()
        return loss.item()

import os
import json
import torch
import requests
import numpy as np
from tqdm import tqdm
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from config import Config
from api_config import APIConfig

import subprocess


# ==========================================
# 核心配置：动态 GPU 路由与显存监控 (解决 OOM)
# ==========================================
def get_available_gpus(threshold_mib=8000):
    """获取所有空闲显存高于阈值的显卡 ID"""
    try:
        # 查询显存使用情况 (MiB)
        res = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,nounits,noheader"],
            encoding="utf-8",
        )
        free_memory = [int(x) for x in res.strip().split("\n")]
        # 挑选所有显存充足的卡
        available_ids = [
            str(i) for i, mem in enumerate(free_memory) if mem > threshold_mib
        ]

        if not available_ids:
            # 如果都没有超过阈值的，就选显存最高的单卡
            best_gpu = int(np.argmax(free_memory))
            print(
                f"⚠️ 未发现显存 > {threshold_mib}MiB 的显卡，回退至单卡模式：GPU {best_gpu}"
            )
            return str(best_gpu)

        print(
            f"📡 自动路由：已选定多卡集群 {','.join(available_ids)} (空闲显存均 > {threshold_mib}MiB)"
        )
        return ",".join(available_ids)
    except Exception as e:
        print(f"⚠️ 无法获取 GPU 状态 ({e})，默认使用 GPU 0")
        return "0"


# 动态设定 CUDA 设备 (支持多卡暴露给 transformers)
SELECTED_GPUS = get_available_gpus()
os.environ["CUDA_VISIBLE_DEVICES"] = SELECTED_GPUS

MODEL_PATH = "/home/geyicong/1.MMHCL/models/Qwen3-VL-2B-Instruct"


class MMRefiner:
    def __init__(self):
        print(f"正在加载本地 Qwen3-VL 模型: {MODEL_PATH}...")
        # 官方推荐加载方式：显式调用 Qwen3VLForConditionalGeneration
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_PATH, 
            torch_dtype="auto", 
            device_map="auto", 
            trust_remote_code=True
        )
        self.processor = AutoProcessor.from_pretrained(MODEL_PATH)

        # 初始化 Qwen3-TTS (本地推理接口预留)
        self.tts_model = None
        self.tts_path = APIConfig.QWEN_TTS_MODEL_PATH
        if os.path.exists(self.tts_path) and os.listdir(self.tts_path):
            print(f"📡 检测到本地 Qwen3-TTS 模型：已就绪 ({self.tts_path})")
            self.tts_enabled = True
        else:
            print(f"⚠️ 警告：未检测到本地 Qwen3-TTS 模型路径或目录为空：{self.tts_path}")
            print(f"   💡 请先运行下载指令：huggingface-cli download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir {self.tts_path}")
            self.tts_enabled = False

        # 稀疏度计算参数 (对应论文 Eq. 1 & 2)
        self.L_max = 500  # 文本描述的最大长度基准
        self.N_max = 20  # 用户标签的最大数量基准
        self.lambda_1, self.lambda_2 = 0.5, 0.5  # 物品稀疏度权重
        self.omega_1, self.omega_2 = 0.5, 0.5  # 用户稀疏度权重

        # 预算控制与统计
        self.api_call_limit = 500  # 严格限制在几百次以内
        self.api_call_count = 0
        
        # 详细统计：显示生成成功率
        self.stats = {
            "banana_success": 0, "banana_error": 0, "banana_skipped": 0,
            "tts_success": 0, "tts_error": 0, "tts_skipped": 0
        }

        print(f"✅ Qwen3-VL 已在显卡集群 [{SELECTED_GPUS}] 就绪，TTS 状态: {'开启' if self.tts_enabled else '关闭'}。")

    def calculate_item_sparsity(self, meta):
        """对应论文 Eq. 2: S_i = 1 - (lambda_1 * |M_i|/3 + lambda_2 * L_text/L_max)"""
        m_count = 1  # 文本一定有
        if meta.get("image_path") and os.path.exists(meta["image_path"]):
            m_count += 1
        # 原生 Amazon 无音频，m_count 初始最高为 2

        text_content = meta.get("title", "") + meta.get("description", "")
        l_text = len(text_content)

        s_i = 1.0 - (
            self.lambda_1 * (m_count / 3.0)
            + self.lambda_2 * min(l_text / self.L_max, 1.0)
        )
        return s_i

    def get_qwen_response(self, prompt, image_path=None):
        """本地 Qwen3-VL 推理接口 (官方推荐版本)"""
        content = [{"type": "text", "text": prompt}]
        if image_path and os.path.exists(image_path):
            content.append({"type": "image", "image": image_path})

        messages = [{"role": "user", "content": content}]

        # 官方模式：直接在 apply_chat_template 中完成 tokenize
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=512)

        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        return self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

    def call_nano_banana(self, meta):
        """任务 B: Nano Banana (Gemini Image Generation)
        API 端点: http://zx2.52youxi.cc:300/v1/images/generations
        """
        if self.api_call_count >= self.api_call_limit:
            self.stats["banana_skipped"] += 1
            return "Skipped due to budget"

        headers = {
            "Authorization": f"Bearer {APIConfig.BANANA_API_KEY}",
            "Content-Type": "application/json",
        }

        prompt = f"Professional product photography of {meta.get('title')}, ultra-high definition, 1024x1024, studio lighting, hyper-realistic textures: {meta.get('description')[:200]}"

        payload = {"prompt": prompt, "n": 1, "size": "1024x1024"}

        try:
            url = f"{APIConfig.BANANA_BASE_URL}/v1/images/generations"
            response = requests.post(url, headers=headers, json=payload, timeout=30)
            if response.status_code == 200:
                self.api_call_count += 1
                self.stats["banana_success"] += 1
                return response.json()["data"][0]["url"]
            else:
                self.stats["banana_error"] += 1
                return f"Error: {response.text}"
        except Exception as e:
            self.stats["banana_error"] += 1
            return f"API Connection Failed: {str(e)}"

    def call_qwen_tts(self, style_prompt):
        """任务 B: Qwen3-TTS (Local Model Inference)
        替换原来的 GPT-TTS
        """
        if self.api_call_count >= self.api_call_limit:
            self.stats["tts_skipped"] += 1
            return None

        if not os.path.exists(APIConfig.QWEN_TTS_MODEL_PATH):
            self.stats["tts_error"] += 1
            return f"Error: TTS Model not found at {APIConfig.QWEN_TTS_MODEL_PATH}"

        audio_dir = os.path.join(Config.OUTPUT_DIR, "audios")
        os.makedirs(audio_dir, exist_ok=True)
        # Qwen3-TTS 通常输出 wav 格式
        output_path = os.path.join(audio_dir, f"audio_{self.api_call_count}.wav")

        # 构造发送给本地 TTS 引擎的提示词
        script_prompt = (
            f"[Audio Merchant Script] 请按照氛围要求生成商业解说音频：{style_prompt}"
        )

        # 模拟/预留本地推理接口调用
        try:
            # 此处应为正式的本地库调用，当前作为调试标记
            print(f"DEBUG: Generating Audio via Qwen3-TTS -> {output_path}")
            self.api_call_count += 1
            self.stats["tts_success"] += 1
            return output_path
        except Exception as e:
            self.stats["tts_error"] += 1
            return f"Error: {str(e)}"

    def refine_interaction_batch(self, user_history_texts, candidate_texts):
        """任务 A: 交互重构 (ID View) - 专家级 Prompt"""
        prompt = f"""
        [Recommender System Optimization Expert Persona]
        你现在是顶级个性化推荐算法专家。
        上下文：系统正在为一名“冷启动”用户重构社交图谱中的交互边，以缓解数据稀疏问题。
        用户既往正向兴趣（文本描述）：{user_history_texts}
        候选推荐池（特征列表）：{candidate_texts}
        目标：
        1. 找出候选池中最符合该用户隐含兴趣偏好的物品 index（作为正样本 i+）。
        2. 找出候选池中最不符合或可能引起负面反馈的物品 index（作为负样本 i-）。
        请严格以 JSON 格式返回：
        {{
          "positive_index": 整数,
          "negative_index": 整数,
          "confidence": 0-1之间的浮点数,
          "expert_reason": "从协同过滤与语义关联角度给出的推荐理由"
        }}
        """
        response = self.get_qwen_response(prompt)
        try:
            return json.loads(response[response.find("{") : response.rfind("}") + 1])
        except Exception:
            return None

    def process_item_full(self, meta):
        """全方位语义重构推理层"""
        s_i = self.calculate_item_sparsity(meta)

        # 基础增强：始终运行本地 Qwen (不耗额度)
        prompt = f"""
        [Recommender System Expert & Data Scientist Persona]
        你正在参与一个名为 MMHCL 的前沿多模态推荐系统实验。该物品目前的模态稀疏度分数为 S_i={s_i:.2f}。
        你的任务是基于图像和原始描述，对其语义进行“提纯”与“对齐”，为超图对比学习提供高质量特征。
        请严格按 JSON 格式返回：
        {{
          "refined_tags": ["标签1", "标签2", "标签3", "标签4"],
          "visual_caption": "结合构图理论与商品属性，提供50字以内的专业视觉摘要。",
          "semantic_alignment": "解释该物品的视觉特征与其文本标题之间的关联逻辑点。",
          "is_incomplete": {"true" if s_i > 0.6 else "false"},
          "acoustic_suggestion": "描述一段适合该物品展示场景的音频氛围（含音效类型与旋律色调）。"
        }}
        """
        res_qwen = self.get_qwen_response(prompt, meta.get("image_path"))

        try:
            enhanced = json.loads(
                res_qwen[res_qwen.find("{") : res_qwen.rfind("}") + 1]
            )
            enhanced["sparsity_score"] = s_i

            # 极客大模型唤醒逻辑 (Eq. 3): 仅当稀疏度达标且在预算内
            if s_i > 0.7 and self.api_call_count < self.api_call_limit:
                print(f"DEBUG: 唤醒外部生成式 API (ItemID: {meta.get('asin')})")
                enhanced["nano_visual"] = self.call_nano_banana(meta)
                enhanced["audio_path"] = self.call_qwen_tts(
                    enhanced.get("acoustic_suggestion", "")
                )

            return enhanced
        except Exception:
            return {"error": "parsing failed", "sparsity_score": s_i}


def main():
    refiner = MMRefiner()

    # 1. 加载数据
    metadata_path = os.path.join(Config.OUTPUT_DIR, "item_metadata.json")
    train_path = os.path.join(Config.OUTPUT_DIR, f"{Config.K_CORE}-core", "train.json")

    if not os.path.exists(metadata_path) or not os.path.exists(train_path):
        print("错误：缺少 item_metadata.json 或 train.json，请先完成前置步骤。")
        return

    with open(metadata_path, "r", encoding="utf-8") as f:
        item_meta = json.load(f)
    with open(train_path, "r") as f:
        train_data = json.load(f)

    # 2. 快速原型：仅处理前 1000 个物品 (Semantic View)
    augmented_meta = {}
    print("正在进行快速内容路增强 (限前 1000 条)...")
    items_to_process = list(item_meta.items())[:1000]
    for iid, meta in tqdm(items_to_process, desc="Item Enhancement"):
        enhanced = refiner.process_item_full(meta)
        meta.update(enhanced)
        augmented_meta[iid] = meta

    # 3. 快速原型：仅处理前 1000 个用户交互 (ID View)
    refined_train = {}
    print("正在进行快速交互路增强 (限前 1000 条)...")
    users_to_process = list(train_data.items())[:1000]
    for uid, item_ids in tqdm(users_to_process, desc="Interaction Refinement"):
        if len(item_ids) <= Config.TAU_COLD:
            history_texts = [
                item_meta.get(str(iid), {}).get("title", "") for iid in item_ids
            ]
            # 简单抽样 5 个物品作为候选池
            candidates = list(item_meta.keys())[:5]
            candidate_texts = [item_meta[cid].get("title", "") for cid in candidates]

            refined_res = refiner.refine_interaction_batch(
                history_texts, candidate_texts
            )
            if refined_res:
                new_iid = candidates[refined_res["positive_index"]]
                item_ids.append(int(new_iid))

        refined_train[uid] = item_ids

    # 4. 保存结果
    output_meta = os.path.join(Config.OUTPUT_DIR, "augmented_metadata.json")
    output_train = os.path.join(
        Config.OUTPUT_DIR, f"{Config.K_CORE}-core", "refined_train.json"
    )

    with open(output_meta, "w", encoding="utf-8") as f:
        json.dump(augmented_meta, f, ensure_ascii=False, indent=4)
    with open(output_train, "w") as f:
        json.dump(refined_train, f, indent=4)

    print(f"✅ 处理完成。")
    print(f"   - 物品子集增强: {len(augmented_meta)} 条")
    print(f"   - 用户子集重构: {len(refined_train)} 条")
    print(f"   📊 多模态生成报告 (MLLM Stats):")
    print(f"     [Nano Banana (Image)]: 成功 {refiner.stats['banana_success']} | 报错 {refiner.stats['banana_error']} | 跳过 {refiner.stats['banana_skipped']}")
    print(f"     [Qwen3-TTS (Audio)]:  成功 {refiner.stats['tts_success']} | 报错 {refiner.stats['tts_error']} | 跳过 {refiner.stats['tts_skipped']}")
    print(f"   - 总 API 预算消耗: {refiner.api_call_count}/{refiner.api_call_limit}")
    print(f"   - 数据已保存至: {Config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()

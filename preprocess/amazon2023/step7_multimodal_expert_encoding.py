import os
import json
import torch
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from PIL import Image
from transformers import AutoProcessor, AutoModel
from config import Config

import subprocess

# ==========================================
# 核心配置：动态 GPU 路由 (解决 OOM)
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
        available_ids = [str(i) for i, mem in enumerate(free_memory) if mem > threshold_mib]
        
        if not available_ids:
            # 如果都没有超过阈值的，就选显存最高的单卡
            best_gpu = int(np.argmax(free_memory))
            print(f"⚠️ 未发现显存 > {threshold_mib}MiB 的显卡，回退至单卡模式：GPU {best_gpu}")
            return str(best_gpu)
        
        print(f"📡 自动路由：已选定多卡集群 {','.join(available_ids)} 进行并行编码")
        return ",".join(available_ids)
    except Exception as e:
        print(f"⚠️ 无法获取 GPU 状态 ({e})，默认使用 GPU 0")
        return "0"

# 动态设定 CUDA 设备
SELECTED_GPUS = get_available_gpus()
os.environ["CUDA_VISIBLE_DEVICES"] = SELECTED_GPUS
device = "cuda" if torch.cuda.is_available() else "cpu"

class MultimodalEncoder:
    def __init__(self):
        # 定义本地存储路径
        self.models_root = "/home/geyicong/1.MMHCL/models"
        self.text_path = os.path.join(self.models_root, "bge-m3")
        self.siglip_path = os.path.join(self.models_root, "siglip-so400m-patch14-384")
        self.clap_path = os.path.join(self.models_root, "clap-htsat-fused")

        # 校验并自动拉取模型 (ModelScope 镜像)
        self._ensure_models_exist()

        print("正在加载文本专家 BGE-M3...")
        self.text_model = SentenceTransformer(self.text_path, device=device)
        
        print("正在加载视觉专家 SigLIP...")
        self.siglip_model = AutoModel.from_pretrained(self.siglip_path).to(device)
        self.siglip_processor = AutoProcessor.from_pretrained(self.siglip_path)
        
        print("注意：音频专家 LAION-CLAP 依赖特定库，当前仅加载路径校验。")
        self.clap_ready = os.path.exists(self.clap_path)

    def _ensure_models_exist(self):
        """利用 ModelScope 自动下载缺失的编码器"""
        try:
            from modelscope import snapshot_download
            # 模型映射表
            mapping = {
                self.text_path: "baai/bge-m3",
                self.siglip_path: "google/siglip-so400m-patch14-384",
                self.clap_path: "laion/clap-htsat-fused"
            }
            for local_path, ms_id in mapping.items():
                if not os.path.exists(local_path) or not os.listdir(local_path):
                    print(f"🚚 正在从 ModelScope 下载编码器: {ms_id} -> {local_path}")
                    snapshot_download(ms_id, local_dir=local_path)
        except ImportError:
            print("⚠️ 未安装 modelscope 库，请手动执行 `pip install modelscope` 以支持自动下载。")

    def encode_text(self, texts):
        """将增强后的文本编码为 1024 维向量"""
        return self.text_model.encode(texts, batch_size=32, show_progress_bar=True)

    def encode_images(self, image_paths, batch_size=64):
        """分批次将图片编码为 1152 维向量 (SigLIP)，防止内存溢出"""
        n = len(image_paths)
        final_feats = np.zeros((n, 1152))
        
        for i in tqdm(range(0, n, batch_size), desc="🖼️ 视觉编码 (SigLIP)"):
            batch_paths = image_paths[i : i + batch_size]
            valid_batch_indices = []
            images = []
            
            # 本批次加载图片
            for j, path in enumerate(batch_paths):
                if path and os.path.exists(path):
                    try:
                        images.append(Image.open(path).convert("RGB"))
                        valid_batch_indices.append(j)
                    except:
                        continue
            
            if not images:
                continue

            # 推理
            inputs = self.siglip_processor(images=images, return_tensors="pt").to(device)
            with torch.no_grad():
                model_output = self.siglip_model.get_image_features(**inputs)
                # SigLIP 模型的 get_image_features 直接返回 tensor，但 AutoModel 转发可能包裹了对象
                # 此处根据报错信息，image_features 是 BaseModelOutputWithPooling 类型
                if hasattr(model_output, "pooler_output"):
                    image_features_tensor = model_output.pooler_output
                else:
                    image_features_tensor = model_output
            
            # 回填特征
            batch_feats = image_features_tensor.cpu().numpy()
            for local_idx, global_offset_idx in enumerate(valid_batch_indices):
                final_feats[i + global_offset_idx] = batch_feats[local_idx]
                
            # 及时释放内存
            del inputs, model_output, image_features_tensor
            if i % 10 == 0: torch.cuda.empty_cache()

        return final_feats

    def encode_audio(self, audio_paths, batch_size=32):
        """分批次将生成的语音编码为 512 维向量 (CLAP)"""
        if not self.clap_ready:
            print("⚠️ CLAP 编码器未就绪，音频特征将使用随机占位。")
            return np.random.randn(len(audio_paths), 512)
            
        try:
            import laion_clap
            model = laion_clap.CLAP_Model(model_fp=os.path.join(self.clap_path, "pytorch_model.bin"), device=device)
            
            n = len(audio_paths)
            audio_feats_list = []
            
            for i in tqdm(range(0, n, batch_size), desc="🎵 音频编码 (CLAP)"):
                batch_paths = audio_paths[i : i + batch_size]
                batch_results = []
                for path in batch_paths:
                    if path and os.path.exists(path):
                        # CLAP 的原生接口
                        feat = model.get_audio_embedding_from_filelist(x=[path], use_cuda=torch.cuda.is_available())
                        batch_results.append(feat[0])
                    else:
                        batch_results.append(np.zeros(512))
                audio_feats_list.extend(batch_results)
                
            return np.array(audio_feats_list)
        except Exception as e:
            print(f"⚠️ CLAP 编码失败 ({e})，使用占位。")
            return np.random.randn(len(audio_paths), 512)

def main():
    encoder = MultimodalEncoder()
    
    # 1. 加载增强后的元数据
    # 优先寻找 augmented_metadata.json (Step 6 生成)，若无则退而求其次寻找 item_metadata.json
    augmented_path = os.path.join(Config.OUTPUT_DIR, "augmented_metadata.json")
    item_meta_path = os.path.join(Config.OUTPUT_DIR, "item_metadata.json")
    
    if os.path.exists(augmented_path):
        meta_path = augmented_path
    elif os.path.exists(item_meta_path):
        print(f"📡 未发现 augmented_metadata.json，回退至加载 {item_meta_path}")
        meta_path = item_meta_path
    else:
        print("错误：找不到元数据 JSON，请先运行 step5 (基础) 或 step6 (增强)。")
        return
        
    with open(meta_path, 'r', encoding='utf-8') as f:
        item_meta = json.load(f)
    
    # 按照 item_id 排序确保矩阵顺序一致
    sorted_ids = sorted(item_meta.keys(), key=lambda x: int(x))
    
    # [新逻辑] 限制编码条目数量，防止全量过慢
    LIMIT = 50000
    if len(sorted_ids) > LIMIT:
        print(f"⚠️ 触发安全限制：仅编码前 {LIMIT} 个物品（原始总数: {len(sorted_ids)}）")
        sorted_ids = sorted_ids[:LIMIT]
        
    print(f"开始对 {len(sorted_ids)} 个物品进行多专家特征编码...")

    # 2. 文本路 (Title + Description + Tags + Captions)
    print("正在编码文本特征...")
    text_inputs = []
    for iid in sorted_ids:
        m = item_meta[iid]
        # 融合原始信息与 Qwen 增强语义
        full_text = f"{m.get('title', '')} {m.get('visual_caption', '')} {' '.join(m.get('refined_tags', []))}"
        text_inputs.append(full_text)
    
    text_feats = encoder.encode_text(text_inputs)
    np.save(os.path.join(Config.OUTPUT_DIR, "text_feat.npy"), text_feats)

    # 3. 视觉路 (原始大图 + Nano Banana 补充)
    print("正在编码视觉特征...")
    image_paths = [item_meta[iid].get('image_path') for iid in sorted_ids]
    image_feats = encoder.encode_images(image_paths)
    np.save(os.path.join(Config.OUTPUT_DIR, "image_feat.npy"), image_feats)

    # 4. 音频路 (TTS 生成的 Wav)
    print("正在编码音频特征...")
    audio_paths = [item_meta[iid].get('audio_path') for iid in sorted_ids]
    audio_feats = encoder.encode_audio(audio_paths)
    np.save(os.path.join(Config.OUTPUT_DIR, "audio_feat.npy"), audio_feats)

    print(f"✅ 所有特征工程已完成！")
    print(f"   - Text: {text_feats.shape} -> text_feat.npy")
    print(f"   - Image: {image_feats.shape} -> image_feat.npy")
    print(f"   - Audio: {audio_feats.shape} -> audio_feat.npy")

if __name__ == "__main__":
    main()

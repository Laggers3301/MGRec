"""
Qwen VL 物品属性增强 (本地模型版)
使用 Qwen3-VL 从视频帧 + 标题生成结构化物品属性
需要 GPU 和本地模型权重
"""
import os
import json
import torch
import cv2
from PIL import Image
from tqdm import tqdm

PROMPT_TEMPLATE = """
你是专业的商品图谱构建专家。请基于以下商品的视频帧和标题："{title}"，为我生成结构化、标准化的增强属性。
如果信息不可见，请根据内容风格进行合理的推断。

请严格按照以下 JSON 格式返回结果：
- "style": (String) 视频风格 (例如：复古、动漫、极简、赛博朋克)
- "target_audience": (String) 目标受众群体 (例如：通勤族、学生、极客)
- "visual_features": (String) 核心视觉特征描述
- "usage_scenarios": (String) 适用场景 (例如：地铁通勤、开放式办公、户外旅行)
- "description": (String) 一个更完整、结构化的属性描述 (50字以内)

JSON:
"""


def extract_middle_frame(video_path):
    """提取视频中间帧"""
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            _, frame = cap.read()
            cap.release()
            if frame is not None:
                return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            return None

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return None
    except Exception as e:
        print(f"Error extracting frame from {video_path}: {e}")
        return None


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Qwen VL 物品属性增强 (本地模型)")
    parser.add_argument("--input_json", type=str, default="./llm_augmentation/target_items_with_titles.json")
    parser.add_argument("--output_json", type=str, default="./llm_augmentation/item_attributes_augmented.json")
    parser.add_argument("--video_dir", type=str, default="./data/MicroLens/videos/",
                        help="视频文件目录")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen3-VL-2B-Instruct",
                        help="本地模型路径或 HuggingFace ID")
    args = parser.parse_args()

    # 加载数据
    print(f"Loading data from {args.input_json}...")
    with open(args.input_json, "r", encoding="utf-8") as f:
        data_map = json.load(f)

    # 加载模型
    print(f"Loading model: {args.model_path}...")
    from transformers import AutoModelForVision2Seq, AutoProcessor
    from qwen_vl_utils import process_vision_info

    model = AutoModelForVision2Seq.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    results = {}

    # 恢复进度
    if os.path.exists(args.output_json):
        with open(args.output_json, "r", encoding="utf-8") as f:
            try:
                results = json.load(f)
                print(f"Resuming... {len(results)} items already processed.")
            except:
                pass

    items_to_process = list(data_map.items())
    print(f"Processing {len(items_to_process)} items...")

    for item_id, title in tqdm(items_to_process):
        if str(item_id) in results:
            continue

        item_id_str = str(item_id)

        # 尝试加载视频帧
        video_path = os.path.join(args.video_dir, f"{item_id}.mp4")
        image_input = None
        if os.path.exists(video_path):
            image_input = extract_middle_frame(video_path)

        # 构建输入
        user_content = []
        if image_input:
            user_content.append({"type": "image", "image": image_input})
            user_content.append({"type": "text", "text": PROMPT_TEMPLATE.format(title=title)})
        else:
            user_content.append({"type": "text", "text": f"Title: {title}\n" + PROMPT_TEMPLATE.format(title=title)})

        messages = [{"role": "user", "content": user_content}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=256)
            generated_ids = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
            output_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # 解析 JSON
        try:
            start = output_text.find("{")
            end = output_text.rfind("}") + 1
            if start != -1 and end != -1:
                results[item_id_str] = json.loads(output_text[start:end])
            else:
                results[item_id_str] = {"raw_output": output_text, "error": "json_parse_fail"}
        except Exception as e:
            results[item_id_str] = {"raw_output": output_text, "error": str(e)}

        if len(results) % 10 == 0:
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4, ensure_ascii=False)

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print("Done!")


if __name__ == "__main__":
    main()

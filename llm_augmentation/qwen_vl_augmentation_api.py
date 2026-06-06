"""
Qwen VL 物品属性增强 (API 版, 带限流重试)
使用兼容 OpenAI 的 API 端点生成结构化物品属性
"""
import os
import json
import time
import base64
import requests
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

只返回 JSON，不要其他内容。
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
    except Exception:
        return None


def image_to_base64(image):
    """将 PIL 图像转为 base64"""
    import io
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def call_api(title, image, api_key, api_url, model_id, retry=3):
    """调用兼容 OpenAI 的 VL API"""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    content = []
    if image:
        img_base64 = image_to_base64(image)
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}})
    content.append({"type": "text", "text": PROMPT_TEMPLATE.format(title=title)})

    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 512,
        "temperature": 0.7,
    }

    for attempt in range(retry):
        try:
            resp = requests.post(api_url, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            time.sleep(0.5)  # 限流保护
            return resp.json()["choices"][0]["message"]["content"]
        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code == 429:
                wait = 2 ** attempt
                print(f"Rate limit hit, waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"API call failed: {e}")
                return None
        except Exception as e:
            print(f"API call failed: {e}")
            if attempt < retry - 1:
                time.sleep(1)
            else:
                return None
    return None


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Qwen VL 物品属性增强 (API 版)")
    parser.add_argument("--input_json", type=str, default="./llm_augmentation/target_items_with_titles.json")
    parser.add_argument("--output_json", type=str, default="./llm_augmentation/item_attributes_augmented.json")
    parser.add_argument("--video_dir", type=str, default="./data/MicroLens/videos/")
    parser.add_argument("--api_key", type=str, required=True, help="API Key")
    parser.add_argument("--api_url", type=str, default="https://api.openai.com/v1/chat/completions")
    parser.add_argument("--model_id", type=str, default="qwen-vl-plus")
    args = parser.parse_args()

    with open(args.input_json, "r", encoding="utf-8") as f:
        data_map = json.load(f)

    results = {}
    if os.path.exists(args.output_json):
        with open(args.output_json, "r", encoding="utf-8") as f:
            try:
                results = json.load(f)
                print(f"Resuming... {len(results)} items already processed.")
            except:
                pass

    items_to_process = list(data_map.items())
    print(f"Processing {len(items_to_process)} items using API...")

    for item_id, title in tqdm(items_to_process):
        if str(item_id) in results:
            continue

        video_path = os.path.join(args.video_dir, f"{item_id}.mp4")
        image = extract_middle_frame(video_path) if os.path.exists(video_path) else None

        response_text = call_api(title, image, args.api_key, args.api_url, args.model_id)

        if response_text:
            try:
                start = response_text.find("{")
                end = response_text.rfind("}") + 1
                if start != -1 and end != -1:
                    results[str(item_id)] = json.loads(response_text[start:end])
                else:
                    results[str(item_id)] = {"raw_output": response_text, "error": "json_parse_fail"}
            except Exception as e:
                results[str(item_id)] = {"raw_output": response_text, "error": str(e)}
        else:
            results[str(item_id)] = {"error": "api_call_failed"}

        if len(results) % 10 == 0:
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4, ensure_ascii=False)

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print("Done!")


if __name__ == "__main__":
    main()

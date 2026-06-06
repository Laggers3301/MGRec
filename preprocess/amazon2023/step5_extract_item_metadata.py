import json
import os
import sys
from tqdm import tqdm
from config import Config

def extract_metadata():
    """
    Step 5: 提取物品原始元数据 (标题、描述、本地图片路径)
    为下一步 Qwen3-VL 的离线增强做准备。
    """
    meta_path = Config.META_JSONL
    if not os.path.exists(meta_path):
        print(f"ERROR: Cannot find metadata file: {meta_path}")
        sys.exit(1)

    print(f"开始从 {meta_path} 提取原始元数据...")
    
    # 加载交互中存在的物品 ID (确保只处理过滤后的物品)
    item_map_path = os.path.join(Config.OUTPUT_DIR, "item_map.json")
    if not os.path.exists(item_map_path):
        print("❌ 找不到 item_map.json，请先运行 step2。")
        sys.exit(1)
        
    with open(item_map_path, 'r') as f:
        item_id_map = json.load(f) # {parent_asin: int_id}
    
    existing_asins = set(item_id_map.keys())
    
    item_metadata = {}
    
    # 扫描原始 Meta 资源
    with open(meta_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="解析原始 Meta"):
            try:
                data = json.loads(line)
                asin = data.get('parent_asin')
                
                if asin in existing_asins:
                    int_id = item_id_map[asin]
                    
                    # 提取文本
                    title = data.get('title', '')
                    desc = data.get('description', [])
                    if isinstance(desc, list):
                        desc = " ".join(desc)
                    
                    # 记录图片本地路径 (假设图片已经由 step5_extra 下载)
                    img_path = os.path.join(Config.OUTPUT_DIR, "images", f"{int_id}.jpg")
                    
                    item_metadata[int_id] = {
                        "asin": asin,
                        "title": title,
                        "description": desc,
                        "image_path": img_path if os.path.exists(img_path) else None,
                        "category": data.get('main_category', 'Unknown')
                    }
            except Exception:
                continue

    # 检查是否有缺失项
    missing_count = len(existing_asins) - len(item_metadata)
    print(f"Metadata extraction complete. Extracted {len(item_metadata)} items, missing {missing_count}.")

    output_file = os.path.join(Config.OUTPUT_DIR, "item_metadata.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(item_metadata, f, ensure_ascii=False, indent=4)
    
    print(f"📦 聚合元数据已保存至: {output_file}")

if __name__ == "__main__":
    extract_metadata()

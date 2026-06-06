import json
import pandas as pd
from tqdm import tqdm
from config import Config
import os

def parse_reviews():
    print(f"解析原始评论文件: {Config.REVIEW_JSONL}")
    records = []
    
    if not os.path.exists(Config.REVIEW_JSONL):
        print(f"文件不存在: {Config.REVIEW_JSONL}")
        print("请确保已通过 download_amazon.py 下载了该数据集")
        return None

    # 计算行数以便显示进度条
    with open(Config.REVIEW_JSONL, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)

    with open(Config.REVIEW_JSONL, 'r', encoding='utf-8') as f:
        for line in tqdm(f, total=total_lines, desc="读取进度"):
            try:
                data = json.loads(line)
                # 提取核心交互字段
                user_id = data.get('user_id')
                item_id = data.get('parent_asin') # 2023版本中通常用 parent_asin 聚合商品
                rating = data.get('rating')
                timestamp = data.get('timestamp')
                
                if user_id and item_id:
                    records.append({
                        'user_id': user_id,
                        'item_id': item_id,
                        'rating': rating,
                        'timestamp': timestamp
                    })
            except json.JSONDecodeError:
                continue
                
    df = pd.DataFrame(records)
    print(f"原始交互记录数: {len(df)}")
    
    # 去重：同一用户对同一商品的多次评论，保留最后一次
    df = df.sort_values('timestamp').drop_duplicates(subset=['user_id', 'item_id'], keep='last')
    print(f"去重后交互记录数: {len(df)}")
    
    out_path = os.path.join(Config.OUTPUT_DIR, "step1_interactions.csv")
    df.to_csv(out_path, index=False)
    print(f"已保存中间文件: {out_path}")
    return df

if __name__ == "__main__":
    parse_reviews()

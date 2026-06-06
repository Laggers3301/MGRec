import pandas as pd
import json
import os
import sys
import numpy as np
from config import Config

def split_and_save():
    in_path = os.path.join(Config.OUTPUT_DIR, f"step2_{Config.K_CORE}core_interactions.csv")
    if not os.path.exists(in_path):
        print(f"找不到 {in_path}，请先运行 step2。")
        sys.exit(1)
        
    df = pd.read_csv(in_path)
    
    # [新逻辑] 仅保留前 50000 个已被编码的物品，确保模型训练不报错
    ITEM_LIMIT = 50000
    original_len = len(df)
    df = df[df['item_id_int'] < ITEM_LIMIT]
    filtered_len = len(df)
    
    if filtered_len < original_len:
        print(f"✂️ 已过滤掉 ID >= {ITEM_LIMIT} 的交互：{original_len} -> {filtered_len}")
    
    print(f"准备切分数据: 共 {len(df)} 条交互")
    
    # 按照时间戳排序，保证真正的按时间切分 (Leave-One-Out 或 全局时间划分)
    # MMHCL 论文通常采用全局按时间切分 (Global Temporal Split) 或 Per-user split。
    # 根据 MMHCL 一般的代码逻辑，这里假设使用类似 6:2:2 的划分
    # 或者对于每个用户，前面的交互作为 train，倒数第二个作为 val，最后一个作为 test (Leave-One-Out)
    # 为了简化且符合大多数对比基线，这里我们按每个用户的时间顺序切分
    
    df = df.sort_values(by=['user_id_int', 'timestamp'])
    
    train_dict = {}
    val_dict = {}
    test_dict = {}
    
    # 统计用户
    user_counts = df['user_id_int'].value_counts()
    
    print("正在按用户进行数据集切分 (Train/Val/Test)...")
    
    for user_int, group in df.groupby('user_id_int'):
        # group 已经按时间排好序
        items = group['item_id_int'].tolist()
        
        # 如果长度小于3，不满足切分条件（虽然K-core过滤应该保证了 >=5）
        if len(items) < 3:
            train_dict[str(user_int)] = items
            continue
            
        # Leave-One-Out (常用方式：倒数第一 test，倒数第二 val，其余 train)
        # 或者按比例：这里采取常用的序列推荐评测方式 (Leave-One-Out)
        train_items = items[:-2]
        val_item = items[-2:-1]  # 倒数第二个
        test_item = items[-1:]   # 最后一个
        
        train_dict[str(user_int)] = train_items
        val_dict[str(user_int)] = val_item
        test_dict[str(user_int)] = test_item

    # 保存
    target_dir = os.path.join(Config.OUTPUT_DIR, f"{Config.K_CORE}-core")
    os.makedirs(target_dir, exist_ok=True)
    
    with open(os.path.join(target_dir, "train.json"), "w") as f:
        json.dump(train_dict, f)
    with open(os.path.join(target_dir, "val.json"), "w") as f:
        json.dump(val_dict, f)
    with open(os.path.join(target_dir, "test.json"), "w") as f:
        json.dump(test_dict, f)
        
    print(f"数据切分完成，已保存至 {target_dir}")
    print(f"Train users: {len(train_dict)}")
    print(f"Val users: {len(val_dict)}")
    print(f"Test users: {len(test_dict)}")

if __name__ == "__main__":
    split_and_save()

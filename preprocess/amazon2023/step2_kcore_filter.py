import pandas as pd
import os
import json
import sys
from config import Config

def iterative_kcore_filter(df, k):
    print(f"开始 {k}-core 过滤...")
    while True:
        # 计算当前用户和物品的度数
        user_counts = df['user_id'].value_counts()
        item_counts = df['item_id'].value_counts()
        
        # 找出满足条件的 user 和 item
        valid_users = user_counts[user_counts >= k].index
        valid_items = item_counts[item_counts >= k].index
        
        # 过滤数据
        df_new = df[df['user_id'].isin(valid_users) & df['item_id'].isin(valid_items)]
        
        if len(df) == len(df_new):
            break # 如果没有被过滤的数据，说明已经收敛
        df = df_new
        print(f" -> 过滤一轮，剩余交互数: {len(df)}")
        
    return df

def reindex_ids(df):
    print("重新映射 user_id 和 item_id 为连续整数...")
    user_map = {old: new for new, old in enumerate(df['user_id'].unique())}
    item_map = {old: new for new, old in enumerate(df['item_id'].unique())}
    
    df['user_id_int'] = df['user_id'].map(user_map)
    df['item_id_int'] = df['item_id'].map(item_map)
    
    # 保存映射字典，后续提取特征或推理可能需要
    with open(os.path.join(Config.OUTPUT_DIR, "user_map.json"), "w") as f:
        json.dump(user_map, f)
    with open(os.path.join(Config.OUTPUT_DIR, "item_map.json"), "w") as f:
        json.dump(item_map, f)
        
    print(f"映射完成。用户数: {len(user_map)}, 物品数: {len(item_map)}")
    return df

def run_step2():
    in_path = os.path.join(Config.OUTPUT_DIR, "step1_interactions.csv")
    if not os.path.exists(in_path):
        print(f"找不到 {in_path}，请先运行 step1。")
        sys.exit(1)
        
    df = pd.read_csv(in_path)
    print(f"读取交互记录: {len(df)}")
    
    df_filtered = iterative_kcore_filter(df, Config.K_CORE)
    df_mapped = reindex_ids(df_filtered)
    
    out_path = os.path.join(Config.OUTPUT_DIR, f"step2_{Config.K_CORE}core_interactions.csv")
    df_mapped.to_csv(out_path, index=False)
    print(f"已保存 K-core 过滤后的文件: {out_path}")

if __name__ == "__main__":
    run_step2()

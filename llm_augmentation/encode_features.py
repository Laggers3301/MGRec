"""
特征编码: 将 LLM 生成的物品属性和用户画像编码为稠密向量
使用 Sentence-BERT (paraphrase-multilingual-MiniLM-L12-v2) 编码
"""
import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

ENCODER_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"  # 支持中文


def encode_item_attributes(input_json, output_npy):
    """将物品属性编码为向量"""
    print("加载物品属性...")
    with open(input_json, "r", encoding="utf-8") as f:
        item_attrs = json.load(f)

    print(f"加载编码器: {ENCODER_MODEL}...")
    encoder = SentenceTransformer(ENCODER_MODEL)

    item_ids = []
    item_texts = []

    for item_id, attrs in tqdm(item_attrs.items(), desc="编码物品"):
        if "error" in attrs:
            continue
        text = f"{attrs.get('style', '')} {attrs.get('target_audience', '')} {attrs.get('visual_features', '')} {attrs.get('description', '')}"
        item_ids.append(int(item_id))
        item_texts.append(text)

    print(f"编码 {len(item_texts)} 个物品...")
    embeddings = encoder.encode(item_texts, show_progress_bar=True, convert_to_numpy=True)

    sorted_pairs = sorted(zip(item_ids, embeddings), key=lambda x: x[0])
    sorted_embeddings = np.array([emb for _, emb in sorted_pairs])

    os.makedirs(os.path.dirname(output_npy), exist_ok=True)
    np.save(output_npy, sorted_embeddings)
    print(f"物品特征已保存: {output_npy}, shape={sorted_embeddings.shape}")


def encode_user_profiles(input_json, output_npy):
    """将用户画像编码为向量"""
    print("加载用户画像...")
    with open(input_json, "r", encoding="utf-8") as f:
        user_profiles = json.load(f)

    print(f"加载编码器: {ENCODER_MODEL}...")
    encoder = SentenceTransformer(ENCODER_MODEL)

    user_ids = []
    user_texts = []

    for user_id, profile in tqdm(user_profiles.items(), desc="编码用户"):
        if "error" in profile:
            continue
        interests = ", ".join(profile.get("core_interests", []))
        text = f"{profile.get('age_group', '')} {profile.get('occupation', '')} {interests} {profile.get('lifestyle', '')}"
        user_ids.append(user_id)
        user_texts.append(text)

    print(f"编码 {len(user_texts)} 个用户...")
    embeddings = encoder.encode(user_texts, show_progress_bar=True, convert_to_numpy=True)

    sorted_user_ids = sorted(user_ids, key=lambda x: int(x) if x.isdigit() else x)
    user_emb_dict = dict(zip(user_ids, embeddings))
    sorted_embeddings = np.array([user_emb_dict[uid] for uid in sorted_user_ids])

    os.makedirs(os.path.dirname(output_npy), exist_ok=True)
    np.save(output_npy, sorted_embeddings)
    print(f"用户特征已保存: {output_npy}, shape={sorted_embeddings.shape}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="LLM 增强特征编码")
    parser.add_argument("--item_attrs_json", type=str,
                        default="./llm_augmentation/item_attributes_augmented.json")
    parser.add_argument("--user_profiles_json", type=str,
                        default="./llm_augmentation/user_profiles_augmented.json")
    parser.add_argument("--item_feat_npy", type=str,
                        default="./data/MicroLens/5-core-10000items/augmented_text_feat.npy")
    parser.add_argument("--user_feat_npy", type=str,
                        default="./data/MicroLens/5-core-10000items/augmented_user_feat.npy")
    args = parser.parse_args()

    if os.path.exists(args.item_attrs_json):
        encode_item_attributes(args.item_attrs_json, args.item_feat_npy)
    else:
        print(f"跳过物品属性编码: {args.item_attrs_json} 不存在")

    if os.path.exists(args.user_profiles_json):
        encode_user_profiles(args.user_profiles_json, args.user_feat_npy)
    else:
        print(f"跳过用户画像编码: {args.user_profiles_json} 不存在")


if __name__ == "__main__":
    main()

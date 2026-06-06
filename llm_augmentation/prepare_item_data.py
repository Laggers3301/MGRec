"""
Step 0: 从 train/val/test 中提取所有物品 ID 并匹配标题
用于后续 LLM 增强脚本的输入数据准备
"""
import json
import csv
import os


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def get_unique_items(data_dir):
    items = set()
    for split in ["train.json", "val.json", "test.json"]:
        path = os.path.join(data_dir, split)
        if os.path.exists(path):
            data = load_json(path)
            for user_items in data.values():
                items.update(user_items)
    return items


def load_titles_map(csv_path):
    titles_map = {}
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            if len(row) >= 2:
                try:
                    item_id = int(row[0])
                    title = row[1]
                    titles_map[item_id] = title
                except ValueError:
                    continue
    return titles_map


def main():
    import argparse

    parser = argparse.ArgumentParser(description="准备物品标题数据")
    parser.add_argument("--data_dir", type=str, default="./data/MicroLens/5-core-10000items/",
                        help="包含 train/val/test.json 的目录")
    parser.add_argument("--titles_csv", type=str, required=True,
                        help="物品标题 CSV 文件路径 (MicroLens-50k_titles.csv)")
    parser.add_argument("--output", type=str, default="./llm_augmentation/target_items_with_titles.json",
                        help="输出 JSON 文件路径")
    args = parser.parse_args()

    print("Collecting unique items from train/val/test...")
    unique_items = get_unique_items(args.data_dir)
    print(f"Found {len(unique_items)} unique items.")

    print("Loading titles map...")
    titles_map = load_titles_map(args.titles_csv)
    print(f"Loaded {len(titles_map)} titles.")

    print("Matching items...")
    matched_data = {}
    missing_count = 0
    for item_id in unique_items:
        if item_id in titles_map:
            matched_data[item_id] = titles_map[item_id]
        else:
            missing_count += 1

    print(f"Matched {len(matched_data)} items, missing {missing_count} items.")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(matched_data, f, indent=4, ensure_ascii=False)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()

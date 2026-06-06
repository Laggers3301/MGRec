"""
LLM 交互增强: 去噪 + 边预测
使用 LLM 分析用户交互历史，去除噪音边并预测新边
"""
import os
import json
import random
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from tqdm import tqdm

DENOISE_PROMPT = """
你是推荐系统质量分析专家。以下是一位用户的核心观看历史：

{history}

该用户还观看了："{candidate_title}"

请判断这一条记录是否可能是**误触、推荐事故或噪音**（即与用户兴趣严重不符）。
回答格式：
- 如果是噪音，回复 "YES"
- 如果合理，回复 "NO"

回答（只需YES或NO）：
"""

PREDICT_PROMPT = """
你是推荐系统专家。以下是用户的观看历史：

{history}

从以下候选视频中，选择用户**最可能感兴趣**的1个：

{candidates}

只需回答视频编号（例如：3）：
"""


def main():
    import argparse

    parser = argparse.ArgumentParser(description="LLM 交互增强 (去噪 + 边预测)")
    parser.add_argument("--train_json", type=str, default="./data/MicroLens/5-core-10000items/train.json")
    parser.add_argument("--item_titles", type=str, default="./llm_augmentation/target_items_with_titles.json")
    parser.add_argument("--output_json", type=str, default="./llm_augmentation/interaction_edges_augmented.json")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen3-8B-Instruct")
    parser.add_argument("--sample_users", type=int, default=500, help="采样用户数")
    args = parser.parse_args()

    print("Loading data...")
    with open(args.train_json, "r") as f:
        train_data = json.load(f)
    with open(args.item_titles, "r") as f:
        item_titles = json.load(f)

    all_items = list(item_titles.keys())

    print(f"Loading LLM: {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float16, device_map="auto"
    )

    results = {"added_edges": [], "noisy_edges": []}

    sampled_users = random.sample(list(train_data.keys()), min(args.sample_users, len(train_data)))
    print(f"Processing {len(sampled_users)} sampled users...")

    for user_id in tqdm(sampled_users):
        item_list = train_data[user_id]

        # 1. 去噪 - 检查最后一条交互
        if len(item_list) > 5:
            last_item = str(item_list[-1])
            history_items = [str(x) for x in item_list[-6:-1]]

            if last_item not in item_titles:
                continue

            history_str = "\n".join(
                [f"- {item_titles.get(str(x), 'Unknown')}" for x in history_items if str(x) in item_titles]
            )
            prompt = DENOISE_PROMPT.format(history=history_str, candidate_title=item_titles[last_item])

            messages = [{"role": "user", "content": prompt}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([text], return_tensors="pt").to(model.device)

            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=10, temperature=0.3)
                generated_ids = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
                response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip().upper()

            if "YES" in response:
                results["noisy_edges"].append([user_id, int(last_item)])

        # 2. 边预测 - 推荐新 item
        if len(item_list) >= 3:
            history_items = [str(x) for x in item_list[-5:]]
            history_str = "\n".join(
                [f"- {item_titles.get(str(x), 'Unknown')}" for x in history_items if str(x) in item_titles]
            )

            interacted_set = set(map(str, item_list))
            candidates = random.sample(
                [x for x in all_items if x not in interacted_set],
                min(10, len(all_items) - len(interacted_set)),
            )
            candidate_str = "\n".join([f"{i + 1}. {item_titles[c]}" for i, c in enumerate(candidates)])

            prompt = PREDICT_PROMPT.format(history=history_str, candidates=candidate_str)
            messages = [{"role": "user", "content": prompt}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([text], return_tensors="pt").to(model.device)

            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=10, temperature=0.3)
                generated_ids = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
                response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

            try:
                choice_idx = int(response.split()[0]) - 1
                if 0 <= choice_idx < len(candidates):
                    results["added_edges"].append([user_id, int(candidates[choice_idx]), 0.8])
            except:
                pass

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"交互增强完成！新增边: {len(results['added_edges'])}, 噪音边: {len(results['noisy_edges'])}")


if __name__ == "__main__":
    main()

"""
LLM 用户画像增强
根据用户观看历史生成结构化用户画像 (年龄、职业、兴趣、生活方式)
"""
import os
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from tqdm import tqdm

PROMPT_TEMPLATE = """
你是一位精准的用户画像分析专家。以下是一位用户的观看历史（按时间顺序）：

{history}

请根据以上历史，分析并生成该用户的画像。严格按照以下 JSON 格式输出：
- "age_group": (String) 推测的年龄段 (例如：18-24岁, 25-34岁, 35-44岁)
- "occupation": (String) 可能的职业类型 (例如：学生, 程序员, 自由职业者)
- "core_interests": (List[String]) 核心兴趣标签，3-5个 (例如：["游戏", "科技", "二次元"])
- "lifestyle": (String) 生活方式描述 (例如：忙碌都市白领, 休闲娱乐玩家)

JSON:
"""


def main():
    import argparse

    parser = argparse.ArgumentParser(description="LLM 用户画像增强")
    parser.add_argument("--train_json", type=str, default="./data/MicroLens/5-core-10000items/train.json")
    parser.add_argument("--item_titles", type=str, default="./llm_augmentation/target_items_with_titles.json")
    parser.add_argument("--output_json", type=str, default="./llm_augmentation/user_profiles_augmented.json")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen3-8B-Instruct")
    parser.add_argument("--max_history", type=int, default=20, help="每个用户最多使用的历史物品数")
    args = parser.parse_args()

    print("Loading data...")
    with open(args.train_json, "r") as f:
        train_data = json.load(f)
    with open(args.item_titles, "r") as f:
        item_titles = json.load(f)

    print(f"Loading LLM: {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float16, device_map="auto"
    )

    results = {}

    # 恢复进度
    if os.path.exists(args.output_json):
        with open(args.output_json, "r", encoding="utf-8") as f:
            try:
                results = json.load(f)
                print(f"Resuming... {len(results)} users already processed.")
            except:
                pass

    print(f"Processing {len(train_data)} users...")

    for user_id, item_list in tqdm(train_data.items()):
        if user_id in results:
            continue

        history_titles = []
        for item_id in item_list[:args.max_history]:
            item_id_str = str(item_id)
            if item_id_str in item_titles:
                history_titles.append(item_titles[item_id_str])

        if not history_titles:
            results[user_id] = {"error": "no_history"}
            continue

        history_str = "\n".join([f"{i + 1}. {title}" for i, title in enumerate(history_titles)])
        prompt = PROMPT_TEMPLATE.format(history=history_str)

        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=256, temperature=0.7)
            generated_ids = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
            response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        try:
            start = response.find("{")
            end = response.rfind("}") + 1
            if start != -1 and end != -1:
                results[user_id] = json.loads(response[start:end])
            else:
                results[user_id] = {"raw_output": response, "error": "json_parse_fail"}
        except Exception as e:
            results[user_id] = {"raw_output": response, "error": str(e)}

        if len(results) % 50 == 0:
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4, ensure_ascii=False)

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print("用户画像增强完成！")


if __name__ == "__main__":
    main()

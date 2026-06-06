from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import random
import time
import uuid

app = FastAPI(title="Explainable Recommendation Sandbox")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

USER_SESSIONS = {}
INTERACTION_HISTORY = {}
UPLOADED_ITEMS = []

PERSONA_PROFILE = {
    "geek_new": {
        "name": "冷启动极客",
        "description": "偏好未来感、高功能密度和科技审美，愿意尝试新奇单品。",
        "interests": [92, 34, 52, 28, 76],
        "word_cloud": ["赛博朋克", "极客桌搭", "机械键盘", "未来主义", "黑银配色", "效率工具"],
    },
    "sports_active": {
        "name": "高活运动迷",
        "description": "高频消费运动内容，偏好户外、机能与强反馈体验。",
        "interests": [44, 66, 95, 52, 58],
        "word_cloud": ["户外", "机能风", "跑步", "穿戴设备", "防水", "高续航"],
    },
    "drift": {
        "name": "兴趣漂移者",
        "description": "由美妆向户外探索迁移，关注风格与实用性的平衡。",
        "interests": [56, 82, 74, 63, 61],
        "word_cloud": ["城市露营", "轻量化", "高颜值", "复古", "生活方式", "短途旅行"],
    },
}

BASE_CATALOG = [
    {
        "item_id": "ITEM-001",
        "title": "HHKB 极客复古机械键盘",
        "img_url": "https://images.unsplash.com/photo-1595225476474-87563907a212?q=80&w=900&auto=format&fit=crop",
        "tags": ["极客", "复古", "效率", "科技"],
        "modality": {"vision": 0.38, "text": 0.40, "audio": 0.22},
    },
    {
        "item_id": "ITEM-002",
        "title": "机能户外防水双肩包",
        "img_url": "https://images.unsplash.com/photo-1500530855697-b586d89ba3ee?q=80&w=900&auto=format&fit=crop",
        "tags": ["户外", "机能", "通勤", "轻量"],
        "modality": {"vision": 0.61, "text": 0.31, "audio": 0.08},
    },
    {
        "item_id": "ITEM-003",
        "title": "主动降噪耳机 Pro",
        "img_url": "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?q=80&w=900&auto=format&fit=crop",
        "tags": ["音频", "沉浸", "科技", "专注"],
        "modality": {"vision": 0.24, "text": 0.18, "audio": 0.58},
    },
    {
        "item_id": "ITEM-004",
        "title": "城市露营快开帐篷",
        "img_url": "https://images.unsplash.com/photo-1478131143081-80f7f84ca84d?q=80&w=900&auto=format&fit=crop",
        "tags": ["露营", "户外", "实用", "轻量"],
        "modality": {"vision": 0.54, "text": 0.36, "audio": 0.10},
    },
    {
        "item_id": "ITEM-005",
        "title": "复古胶片风太阳镜",
        "img_url": "https://images.unsplash.com/photo-1511499767150-a48a237f0083?q=80&w=900&auto=format&fit=crop",
        "tags": ["复古", "时尚", "个性", "穿搭"],
        "modality": {"vision": 0.79, "text": 0.21, "audio": 0.00},
    },
    {
        "item_id": "ITEM-006",
        "title": "多模态智能手表",
        "img_url": "https://images.unsplash.com/photo-1523275335684-37898b6baf30?q=80&w=900&auto=format&fit=crop",
        "tags": ["穿戴设备", "运动", "数据", "科技"],
        "modality": {"vision": 0.47, "text": 0.33, "audio": 0.20},
    },
]


def _persona_of(session_id: str):
    session = USER_SESSIONS.get(session_id, {})
    p_type = session.get("type", "geek_new")
    tags = session.get("tags", [])
    template = PERSONA_PROFILE.get(p_type, PERSONA_PROFILE["geek_new"])
    return p_type, tags, template


def _make_reasoning(item, persona_template, picked_tags):
    matched = [tag for tag in item["tags"] if tag in picked_tags or tag in persona_template["word_cloud"]]
    if not matched:
        matched = item["tags"][:2]
    return (
        f"该物品在{matched[0]}与{matched[-1]}维度与当前画像高度对齐；"
        f"同时其主导模态为{max(item['modality'], key=item['modality'].get)}，"
        "在图召回结果中具备上浮潜力。"
    ), matched


def _dominant_modality(modality):
    key = max(modality, key=modality.get)
    mapping = {"vision": "视觉", "text": "文本", "audio": "音频"}
    return mapping.get(key, key)


def _simulate_rank_jump(rng):
    original = rng.randint(12, 45)
    final = rng.randint(1, 10)
    return original, final


@app.post("/api/persona/init")
async def init_persona(request: Request):
    data = await request.json()
    persona_type = data.get("persona_type", "geek_new")
    tags = data.get("tags", [])

    session_id = str(uuid.uuid4())
    USER_SESSIONS[session_id] = {
        "type": persona_type,
        "tags": tags,
        "created_at": int(time.time()),
    }

    p_type, picked_tags, template = _persona_of(session_id)
    merged_tags = picked_tags if picked_tags else template["word_cloud"][:3]

    profile_text = (
        f"你是{template['name']}画像：{template['description']}"
        f" 当前显式偏好标签为 {', '.join(merged_tags)}，"
        "系统将优先融合语义与协同信号进行重排解释。"
    )

    return {
        "status": "success",
        "session_id": session_id,
        "profile_text": profile_text,
        "persona_panel": {
            "name": template["name"],
            "interests": template["interests"],
            "word_cloud": template["word_cloud"],
            "scene_hint": "Cold-start fallback ready" if p_type == "geek_new" else "Graph-enhanced rerank ready",
        },
    }


@app.post("/api/interact")
async def interact(request: Request):
    data = await request.json()
    session_id = data.get("session_id")
    item_id = data.get("item_id")

    if session_id not in INTERACTION_HISTORY:
        INTERACTION_HISTORY[session_id] = []
    INTERACTION_HISTORY[session_id].append(item_id)

    edge_gain = min(0.08 + 0.02 * len(INTERACTION_HISTORY[session_id]), 0.24)

    return {
        "status": "success",
        "msg": "Interaction logged, pseudo-graph updated.",
        "edge_gain": round(edge_gain, 3),
        "recent_history": INTERACTION_HISTORY[session_id][-8:],
    }


@app.post("/api/trigger_recall")
async def trigger_recall(request: Request):
    data = await request.json()
    session_id = data.get("session_id", "")
    rng = random.Random(session_id + "recall")

    time.sleep(0.45)

    recalled = [item["item_id"] for item in BASE_CATALOG]
    rng.shuffle(recalled)

    return {
        "status": "success",
        "top_50_ids": recalled[: min(50, len(recalled))],
        "recall_metrics": {
            "latency_ms": rng.randint(72, 126),
            "coverage": round(rng.uniform(0.84, 0.96), 3),
            "personalized_share": round(rng.uniform(0.58, 0.79), 3),
        },
    }


@app.post("/api/get_recommendations")
async def get_recommendations(request: Request):
    data = await request.json()
    session_id = data.get("session_id")
    scene = data.get("scene", "microlens")

    time.sleep(0.95)

    p_type, picked_tags, persona_template = _persona_of(session_id)
    all_items = BASE_CATALOG + UPLOADED_ITEMS

    rng = random.Random(f"{session_id}:{scene}:{len(INTERACTION_HISTORY.get(session_id, []))}")

    scored = []
    for item in all_items:
        overlap = len(set(item["tags"]) & set(picked_tags + persona_template["word_cloud"]))
        bonus = 0.35 if item["item_id"].startswith("ITEM-UP-") and p_type == "geek_new" else 0.0
        score = overlap * 0.32 + rng.uniform(0.05, 0.65) + bonus
        scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_items = [x[1] for x in scored[:8]]

    recommendations = []
    for rank_idx, item in enumerate(top_items, start=1):
        original_rank, final_rank = _simulate_rank_jump(rng)
        final_rank = min(rank_idx, final_rank)
        reasoning_text, matched = _make_reasoning(item, persona_template, picked_tags)
        confidence = round(min(0.62 + 0.05 * len(matched) + rng.uniform(0.0, 0.24), 0.982), 3)

        recommendations.append(
            {
                "item_id": item["item_id"],
                "metadata": {
                    "title": item["title"],
                    "img_url": item["img_url"],
                },
                "score": confidence,
                "logic_badge": {
                    "dominant": _dominant_modality(item["modality"]),
                    "percent": int(max(item["modality"].values()) * 100),
                },
                "llm_reasoning_text": reasoning_text,
                "white_box_metrics": {
                    "lightgcn_confidence_score": confidence,
                    "lightgcn_original_rank": original_rank,
                    "vlm_reranked_rank": final_rank,
                    "ismg_modality_weights": item["modality"],
                    "attribution_matched_tags": matched,
                    "graph_path": {
                        "nodes": ["User", "Neighbor-A", "Neighbor-B", item["item_id"]],
                        "edges": [
                            ["User", "Neighbor-A", round(rng.uniform(0.41, 0.78), 2)],
                            ["Neighbor-A", "Neighbor-B", round(rng.uniform(0.33, 0.69), 2)],
                            ["Neighbor-B", item["item_id"], round(rng.uniform(0.38, 0.83), 2)],
                        ],
                    },
                    "reasoning_evidence": [
                        {"source": "persona", "text": matched[0]},
                        {"source": "item", "text": item["tags"][0]},
                        {"source": "llm", "text": _dominant_modality(item["modality"]) + "主导"},
                    ],
                },
            }
        )

    return {
        "status": "success",
        "scene": scene,
        "recommendations": recommendations,
        "dashboard_metrics": {
            "recommended_items": len(recommendations),
            "personalized_ratio": round(random.uniform(0.64, 0.84), 3),
            "fallback_ratio": round(random.uniform(0.0, 0.06), 3),
            "catalog_usage": round(min(len(recommendations) / max(len(all_items), 1), 1.0), 3),
        },
    }


@app.post("/api/item_upload")
async def item_upload(request: Request):
    data = await request.json()
    title = data.get("title", "Zero-shot 新品")

    time.sleep(1.4)

    item_id = f"ITEM-UP-{len(UPLOADED_ITEMS) + 1:03d}"
    new_item = {
        "item_id": item_id,
        "title": title,
        "img_url": "https://images.unsplash.com/photo-1544244015-0df4b3ffc6b0?q=80&w=900&auto=format&fit=crop",
        "tags": ["赛博朋克", "未来主义", "金属", "极客"],
        "modality": {"vision": 0.82, "text": 0.13, "audio": 0.05},
    }
    UPLOADED_ITEMS.append(new_item)

    return {
        "status": "success",
        "msg": "Item encoded via ISMG and stored in Faiss.",
        "inserted_item": item_id,
        "ismg_simulated_weights": new_item["modality"],
        "extracted_tags": new_item["tags"],
    }


@app.post("/api/rlhf_feedback")
async def rlhf_feedback(request: Request):
    data = await request.json()
    return {
        "status": "success",
        "msg": "Preference pair logged for DPO training.",
        "item_id": data.get("item_id"),
        "signal": data.get("signal", "up"),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

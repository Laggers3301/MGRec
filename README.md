<div align="center">

# MGRec: Modality-Gated Recommendation

### 基于多模态信息融合的可解释推荐系统

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c?logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-green)
![Vue](https://img.shields.io/badge/Vue-3.4+-42b883?logo=vue.js)

**融合模态自适应门控与生成式重排的多模态推荐框架**

[系统演示](./sys/) | [数据集](./data/)

</div>

---

## 目录

- [整体架构](#整体架构)
- [核心创新](#核心创新)
- [环境安装](#环境安装)
- [数据集](#数据集)
- [三阶段训练](#三阶段训练)
- [项目结构](#项目结构)
- [实验结果](#实验结果)
- [引用](#引用)

---

## 整体架构

MGRec 采用 **三阶段训练管线**, 对应论文架构图:

```
┌──────────────────────────────────────────────────────────────────┐
│  ① Stage 1: 离线 MLLM 增强的语义交互图谱                          │
│  ┌──────────┐  ┌──────────────┐  ┌──────────────┐               │
│  │ 数据预处理 │→│ MLLM 语义增强 │→│ 多模态专家编码 │               │
│  │ K-core    │  │ Qwen3-VL    │  │ SigLIP/BGE-M3│               │
│  └──────────┘  └──────────────┘  └──────────────┘               │
├──────────────────────────────────────────────────────────────────┤
│  ② Stage 2: 模态自适应轻量化双流图协同召回                          │
│  ┌──────────┐  ┌──────────────┐  ┌──────────────┐               │
│  │ ISMG 门控 │→│ 双流 LightGCN │→│ BPR+InfoNCE  │               │
│  │ 自适应融合 │  │ ID+Semantic  │  │ 联合训练     │               │
│  └──────────┘  └──────────────┘  └──────────────┘               │
├──────────────────────────────────────────────────────────────────┤
│  ③ Stage 3: 协同感知的 DoRA 微调与 DPO 偏好生成式重排               │
│  ┌──────────┐  ┌──────────────┐  ┌──────────────┐               │
│  │ CLP 投影  │→│ DoRA SFT 微调 │→│ DPO 偏好对齐  │               │
│  │ 图→软词元 │  │ Qwen3-VL-7B │  │ 防幻觉       │               │
│  └──────────┘  └──────────────┘  └──────────────┘               │
└──────────────────────────────────────────────────────────────────┘
```

---

## 核心创新

### 1. ISMG 物品主导自适应门控融合

传统方法对所有物品使用相同的模态融合策略, 导致 "模态塌陷" 问题。ISMG 根据每个物品自身的模态分布, 通过两层 MLP + Tanh + Softmax 竞争性注意力机制, 自动学习视觉、文本、音频三种模态的最优融合权重。

```python
weights = softmax(MLP(concat(vision, text, audio)))  # [batch, 3]
fused = Σ α_m · feature_m  # 加权融合
```

**效果**: 在服装类物品上视觉权重自动提升到 ~0.65, 而书籍类以文本为主 (~0.58)。

### 2. 双流 LightGCN + InfoNCE 跨视图对比学习

构建 **ID View** (随机初始化, 捕获协同信号) 和 **Semantic View** (ISMG 输出初始化, 捕获多模态语义) 两条独立的 LightGCN 传播路径, 在同一增强二部图上并行传播, 通过 InfoNCE 对比损失对齐两路表征。

### 3. CLP 协同语言投影器

将 LightGCN 输出的图拓扑信号通过两层 MLP 投影为 LLM 可理解的 **软词元**, 注入到 Prompt 的虚拟槽位 `<user_collab>` / `<item_collab>` 中, 实现图空间与语言空间的隐式桥接。

**效果**: 不注入图特征时重排增益仅 3.2%, 注入后跃升至 11.8%。

### 4. DoRA + DPO 对齐训练

- **DoRA SFT**: 幅度-方向解耦的参数高效微调, 收敛速度比 LoRA 快 21.6%
- **DPO 对齐**: Chosen/Rejected 偏好对, 将推荐理由忠实度从 8.06 提升至 9.11

---

## 环境安装

```bash
# 克隆仓库
git clone https://github.com/Laggers3301/MGRec.git
cd MGRec

# 创建虚拟环境
conda create -n mgrec python=3.10
conda activate mgrec

# 安装核心依赖
pip install -r requirements.txt

# CUDA 12.1 + PyTorch
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121

# Faiss GPU (向量检索)
pip install faiss-gpu
```

### 硬件要求

| 组件 | 推荐配置 | 最低配置 |
|:---|:---|:---|
| GPU | 8 × NVIDIA A4000 (16GB) | 1 × NVIDIA RTX 3090 (24GB) |
| 内存 | 256GB DDR4 | 32GB |
| 存储 | 2TB NVMe SSD | 100GB SSD |

---

## 数据集

| 统计指标 | MicroLens (短视频) | Amazon Clothing (电商) |
|:---|:---:|:---:|
| 用户数 | 26,983 | 34,105 |
| 物品数 | 19,431 | 28,912 |
| 交互总数 | 438,201 | 512,109 |
| 交互稀疏度 | 99.916% | 99.948% |
| 多模态 | 视频 + 音频 + 文本 | 图像 + 文本 + 属性 |

**数据下载与预处理**: 参见 [data/README.md](./data/README.md)

---

## 三阶段训练

### 一键运行全流程

```bash
bash scripts/run_full_pipeline.sh MicroLens 0
```

### 分阶段运行

```bash
# Stage 1: 数据预处理 + MLLM 增强
bash scripts/run_stage1_preprocess.sh MicroLens

# Stage 2: 双流图协同召回训练
bash scripts/run_stage2_graph_recall.sh MicroLens 0

# Stage 3: DoRA SFT + DPO 偏好对齐
bash scripts/run_stage3_rerank.sh MicroLens Qwen/Qwen3-VL-7B-Instruct 0
```

### Stage 2 单独训练

```bash
# MicroLens (音频模态激活)
python main.py --dataset MicroLens --data_path ./data/ \
    --embed_size 128 --batch_size 256 --epoch 1000 \
    --lr 0.001 --temperature 0.3 --topk 5 \
    --UI_layers 2 --User_layers 3 --Item_layers 2 \
    --user_loss_ratio 0.3 --item_loss_ratio 0.7

# Amazon (无音频模态)
python main.py --dataset Amazon2023_Movies_and_TV --data_path ./data/ \
    --embed_size 128 --batch_size 1024 --epoch 1000 \
    --lr 0.001 --temperature 0.3 --topk 10 \
    --UI_layers 2 --User_layers 3 --Item_layers 2 \
    --user_loss_ratio 0.0 --item_loss_ratio 0.0
```

### LLM 增强模块 (可选)

```bash
bash scripts/run_llm_augmentation.sh MicroLens [API_KEY]
```

---

## 项目结构

```
MGRec-main/
├── main.py                         # Stage 2 主训练脚本 (BPR + InfoNCE)
├── configs/default.yaml            # 默认超参数配置
├── requirements.txt                # Python 依赖
│
├── models/                         # 核心模型代码
│   ├── mgrec_model.py              # MGRec 完整模型 (ISMG + Dual-Stream LightGCN)
│   ├── dora_reranker.py            # DoRA 微调重排器 (Stage 3)
│   ├── dpo_trainer.py              # DPO 偏好对齐训练器 (Stage 3)
│   └── recall_engine.py            # Faiss 向量检索引擎
│
├── data/                           # 数据加载
│   ├── data_loader.py              # 数据加载器 (邻接矩阵/多模态特征)
│   └── README.md                   # 数据集下载说明
│
├── utils/                          # 工具函数
│   ├── parser.py                   # 命令行参数解析
│   ├── batch_test.py               # 批量评估 (Recall/NDCG/Precision)
│   ├── metrics.py                  # 评估指标
│   ├── norm.py                     # 图归一化
│   └── logging.py                  # 日志工具
│
├── preprocess/                     # Stage 1: 数据预处理
│   └── amazon2023/
│       ├── step1_parse_raw.py      # 解析原始评论
│       ├── step2_kcore_filter.py   # K-core 过滤 + ID 重映射
│       ├── step3_cold_start_analysis.py
│       ├── step4_split_dataset.py  # 训练/验证/测试集切分
│       ├── step5_extract_item_metadata.py
│       ├── step6_local_qwen_orchestration.py  # Qwen3-VL 语义增强
│       └── step7_multimodal_expert_encoding.py # SigLIP/BGE-M3/CLAP 编码
│
├── llm_augmentation/               # LLM 增强模块 (可选)
│   ├── prepare_item_data.py        # 准备物品标题数据
│   ├── qwen_vl_augmentation.py     # 物品属性增强 (本地模型)
│   ├── qwen_vl_augmentation_api.py # 物品属性增强 (API 版)
│   ├── llm_interaction_aug.py      # 交互增强 (去噪+边预测)
│   ├── llm_user_profile_aug.py     # 用户画像增强
│   └── encode_features.py          # Sentence-BERT 特征编码
│
├── scripts/                        # 运行脚本
│   ├── run_full_pipeline.sh        # 一键全流程
│   ├── run_stage1_preprocess.sh    # Stage 1 脚本
│   ├── run_stage2_graph_recall.sh  # Stage 2 脚本
│   ├── run_stage3_rerank.sh        # Stage 3 脚本
│   └── run_llm_augmentation.sh     # LLM 增强脚本
│
└── sys/                            # 可解释推荐原型系统 (Vue 3)
    ├── src/
    │   ├── App.vue                 # 主应用
    │   ├── components/
    │   │   ├── LeftPersona.vue     # 用户画像面板
    │   │   └── RightInspector.vue  # 白盒检查器
    │   └── mock/                   # 模拟数据与服务
    └── package.json
```

---

## 实验结果

### 总体性能对比

| 模型 | MicroLens Recall@20 | MicroLens NDCG@20 | Amazon Recall@20 | Amazon NDCG@20 |
|:---|:---:|:---:|:---:|:---:|
| LightGCN | 0.0654 | 0.0281 | 0.0470 | 0.0215 |
| MMHCL | 0.1158 | 0.0492 | 0.0895 | 0.0394 |
| LLMRec | 0.1139 | 0.0512 | 0.0881 | 0.0402 |
| **MGRec (Ours)** | **0.1189** | **0.0547** | **0.0921** | **0.0437** |
| **提升** | +2.68% | **+6.84%** | +2.91% | **+8.71%** |

### 消融实验

| 增强设置 | MicroLens NDCG@20 | Amazon NDCG@20 |
|:---|:---:|:---:|
| 无增强 (Baseline) | 0.0498 | 0.0385 |
| 完整增强 (MGRec) | **0.0547** (+9.8%) | **0.0437** (+13.5%) |

### 推荐理由质量

| 方案 | 语义对齐度 | 内容忠实度 | 重排增益 |
|:---|:---:|:---:|:---:|
| Qwen3-VL (Zero-shot) | 6.22 | 6.70 | - |
| + DoRA SFT | 7.45 | 8.06 | +6.4% |
| + DoRA + DPO | **8.72** | **9.11** | **+11.8%** |

---

## 引用

```bibtex
@article{guo2025mgrec,
  title={MGRec: Modality-Gated Multimodal Recommendation with Graph-LLM Alignment},
  author={Guo, Yijun},
  year={2025},
  note={Bachelor's Thesis, Beijing Jiaotong University}
}
```

---

## 致谢

- 北京交通大学计算机与信息技术学院
- 指导教师: 丁丁老师
- 开源项目: [LightGCN](https://github.com/gusye1234/LightGCN), [MMHCL](https://github.com/HKUDS/MMHCL)

---

## License

MIT License - Copyright (c) 2025 Guo Yijun

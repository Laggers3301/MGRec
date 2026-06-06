<div align="center">

# MGRec: Modality-Gated Recommendation

### 基于多模态信息融合的可解释推荐系统

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c?logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-green)
![Vue](https://img.shields.io/badge/Vue-3.4+-42b883?logo=vue.js)

**融合模态自适应门控与生成式重排的多模态推荐框架**

[论文PDF](./paper.pdf) | [系统演示](./sys/) | [数据集](./data/) | [模型权重](#模型权重)

</div>

---

## 目录

- [核心创新](#核心创新)
- [整体架构](#整体架构)
- [环境安装](#环境安装)
- [数据集](#数据集)
- [模型训练](#模型训练)
- [系统部署](#系统部署)
- [项目结构](#项目结构)
- [引用](#引用)
- [致谢](#致谢)

---

## 核心创新

MGRec 提出了一种 **图拓扑信号与大语言模型语义空间深度对齐** 的新型多模态推荐框架，核心创新点如下:

### 创新点 1: ISMG 物品主导自适应门控融合

传统方法对所有物品使用相同的模态融合策略, 导致 "模态塌陷" 问题。ISMG (Item-Specific Modality Gating) 根据每个物品自身的模态分布, 通过两层 MLP + Tanh + Softmax 竞争性注意力机制, 自动学习视觉、文本、音频三种模态的最优融合权重。

```python
# ISMG 门控核心: 自动分配 α_v, α_t, α_a
weights = softmax(MLP(concat(vision, text, audio)))  # [batch, 3]
fused = Σ α_m · feature_m  # 加权融合
```

**效果**: 在服装类物品上视觉权重自动提升到 ~0.65, 而书籍类以文本为主 (~0.58)。

### 创新点 2: 双流 LightGCN + InfoNCE 跨视图对比学习

构建 **ID View** (随机初始化, 捕获协同信号) 和 **Semantic View** (ISMG 输出初始化, 捕获多模态语义) 两条独立的 LightGCN 传播路径, 在同一增强二部图 G' 上并行传播, 通过 InfoNCE 对比损失对齐两路表征。

```
ID View:     随机初始化 → L层邻居聚合 → 纯协同信号
                                           ↕ InfoNCE 对齐
Semantic View: ISMG初始化 → L层邻居聚合 → 多模态语义
```

### 创新点 3: CLP 协同语言投影器

将 LightGCN 输出的图拓扑信号通过两层 MLP 投影为 LLM 可理解的 **软词元** (Soft Tokens), 注入到 Prompt 的虚拟槽位 `<user_collab>` / `<item_collab>` 中, 实现图空间与语言空间的隐式桥接。

```python
# CLP: 图嵌入 → LLM 软词元
soft_tokens = LayerNorm(MLP_GELU(graph_embedding))  # [batch, 4096]
# 注入 Prompt: "... <user_collab> {soft_token_u} <item_collab> {soft_token_i} ..."
```

**效果**: 不注入图特征时重排增益仅 3.2%, 注入后跃升至 11.8%。

### 创新点 4: DoRA + DPO 三阶段对齐训练

- **Stage 1 - 图召回预训练**: BPR Loss + InfoNCE 对比损失, 训练双流 LightGCN
- **Stage 2 - DoRA SFT 微调**: 幅度-方向解耦的参数高效微调, 收敛速度比 LoRA 快 21.6%
- **Stage 3 - DPO 偏好对齐**: 构建 Chosen/Rejected 偏好对, 将推荐理由内容忠实度从 8.06 提升至 9.11

---

## 整体架构

```
┌─────────────────────────────────────────────────────────┐
│                    MGRec 整体架构                         │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌──────────────────────────────────────────────────┐   │
│  │           Stage 1: 图召回预训练                     │   │
│  │  ┌─────────┐  ┌──────────┐  ┌──────────────┐    │   │
│  │  │ 数据增强  │→│ ISMG 门控 │→│ 双流 LightGCN │    │   │
│  │  │ (离线)   │  │ 融合模块  │  │ + InfoNCE    │    │   │
│  │  └─────────┘  └──────────┘  └──────────────┘    │   │
│  └──────────────────────────────────────────────────┘   │
│                         ↓ Top-K 候选                     │
│  ┌──────────────────────────────────────────────────┐   │
│  │           Stage 2: DoRA SFT 微调                   │   │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────────┐   │   │
│  │  │ CLP 投影  │→│ Qwen3-VL │→│ 自然语言推荐   │   │   │
│  │  │ 图→软词元 │  │ DoRA微调  │  │ 理由生成     │   │   │
│  │  └──────────┘  └──────────┘  └──────────────┘   │   │
│  └──────────────────────────────────────────────────┘   │
│                         ↓ Chosen/Rejected                │
│  ┌──────────────────────────────────────────────────┐   │
│  │           Stage 3: DPO 偏好对齐                    │   │
│  │  ┌──────────────────────────────────────────┐    │   │
│  │  │ 防幻觉: 忠实度 8.06 → 9.11 (极优级)       │    │   │
│  │  └──────────────────────────────────────────┘    │   │
│  └──────────────────────────────────────────────────┘   │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## 环境安装

### 基础环境

```bash
# 克隆仓库
git clone https://github.com/Laggers3301/MGRec.git
cd MGRec

# 创建虚拟环境
conda create -n mgrec python=3.10
conda activate mgrec

# 安装核心依赖
pip install -r requirements.txt
```

### GPU 环境 (推荐)

```bash
# CUDA 12.1 + PyTorch
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121

# Faiss GPU (用于向量检索)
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

MGRec 在两个公开多模态推荐基准数据集上验证:

| 统计指标 | MicroLens (短视频) | Amazon Clothing (电商) |
|:---|:---:|:---:|
| 用户数 | 26,983 | 34,105 |
| 物品数 | 19,431 | 28,912 |
| 交互总数 | 438,201 | 512,109 |
| 交互稀疏度 | 99.916% | 99.948% |
| 多模态 | 视频 + 音频 + 文本 | 图像 + 文本 + 属性 |

**数据下载与预处理**: 参见 [data/README.md](./data/README.md)

---

## 模型训练

### Stage 1: 图召回预训练

```bash
# 使用默认配置训练
python train.py --config configs/default.yaml --stage graph_recall

# 自定义配置
python train.py --config configs/amazon.yaml --stage graph_recall
```

训练日志:
```
Epoch 50/200  | Loss: 0.3241 | recall@20: 0.0892, ndcg@20: 0.0371
Epoch 100/200 | Loss: 0.2187 | recall@20: 0.1056, ndcg@20: 0.0453
Epoch 150/200 | Loss: 0.1823 | recall@20: 0.1158, ndcg@20: 0.0492
Epoch 195/200 | Loss: 0.1701 | recall@20: 0.1189, ndcg@20: 0.0547 ★ Best
```

### Stage 2: DoRA SFT 微调

```bash
python train.py --config configs/default.yaml --stage dora_sft
```

### Stage 3: DPO 偏好对齐

```bash
python train.py --config configs/default.yaml --stage dpo
```

### 数据增强 (可选)

```bash
# 设置 MLLM API Key
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"

# 运行数据增强管线
python -c "
from data_augmentation import run_augmentation_pipeline
stats = run_augmentation_pipeline(...)
print(stats)
"
```

---

## 系统部署

MGRec 包含一个 **"白盒化"可解释推荐原型系统**, 将算法内部决策过程可视化展示。

```bash
cd sys

# 安装前端依赖
npm install

# 启动开发服务器
npm run dev

# 构建生产版本
npm run build
```

### 系统功能

1. **多角色冷启动支持**: 冷启动极客 / 高活运动迷 / 兴趣漂移者
2. **实时推荐流**: 图召回 → ISMG 重排 → 自然语言理由生成
3. **白盒仪表盘**: ISMG 模态权重饼图 + 协同召回置信度热力图
4. **人类反馈闭环**: 点赞/点踩理由 → DPO 在线偏好对齐

---

## 项目结构

```
MGRec-main/
├── README.md                    # 项目说明
├── requirements.txt             # Python 依赖
├── train.py                     # 三阶段训练脚本
├── data_augmentation.py         # 数据增强管线
│
├── models/                      # 核心模型代码
│   ├── __init__.py
│   ├── ismg.py                  # ISMG 物品自适应门控
│   ├── dual_stream_lightgcn.py  # 双流 LightGCN
│   ├── clp.py                   # CLP 协同语言投影器
│   ├── mgrec.py                 # MGRec 完整模型
│   └── recall_engine.py         # Faiss 向量检索引擎
│
├── configs/                     # 配置文件
│   └── default.yaml             # 默认超参数
│
├── data/                        # 数据集
│   ├── README.md                # 数据集说明与下载
│   └── processed/               # 预处理后的数据
│
└── sys/                         # 可解释推荐原型系统
    ├── package.json
    ├── index.html
    ├── vite.config.js
    └── src/
        ├── App.vue              # 主应用
        ├── components/
        │   ├── LeftPersona.vue  # 用户画像面板
        │   └── RightInspector.vue  # 白盒检查器
        └── mock/
            ├── mockDataset.js   # 模拟数据
            └── mockService.js   # 模拟服务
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

## 模型权重

训练好的模型权重可通过以下链接下载:

| 数据集 | 阶段 | 链接 |
|:---|:---|:---|
| MicroLens | 图召回预训练 | [下载](#) |
| MicroLens | DoRA SFT | [下载](#) |
| MicroLens | DPO 对齐 | [下载](#) |
| Amazon | 图召回预训练 | [下载](#) |
| Amazon | DoRA SFT | [下载](#) |
| Amazon | DPO 对齐 | [下载](#) |

> 注: 由于模型权重文件较大 (~8GB), 请通过上述链接单独下载后放置于 `checkpoints/` 目录。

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
- 开源项目: [LightGCN](https://github.com/gusye1234/LightGCN), [LATTICE](https://github.com/CRIPAC-DIG/LATTICE), [MMHCL](https://github.com/HKUDS/MMHCL)

---

## License

MIT License

```
MIT License

Copyright (c) 2025 Guo Yijun

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

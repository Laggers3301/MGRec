# 数据集

MGRec 在以下两个公开多模态推荐基准数据集上进行实验验证。

## 1. MicroLens (短视频推荐)

- **来源**: [MicroLens GitHub](https://github.com/Jingzhu0212/MicroLens)
- **规模**: 26,983 用户 / 19,431 物品 / 438,201 交互
- **稀疏度**: 99.916%
- **多模态**: 视频帧 (SigLIP) + 音频 (CLAP) + 文本描述 (BGE-M3)
- **特点**: 短视频推荐场景, 音频模态缺失率 12.8%

### 下载

```bash
# 从 GitHub 下载
git clone https://github.com/Jingzhu0212/MicroLens.git data/raw/microlens

# 或从 HuggingFace
# pip install huggingface_hub
# huggingface-cli download --repo-type dataset Jingzhu0212/MicroLens --local-dir data/raw/microlens
```

## 2. Amazon Clothing (电商服装)

- **来源**: [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/)
- **规模**: 34,105 用户 / 28,912 物品 / 512,109 交互
- **稀疏度**: 99.948%
- **多模态**: 商品图像 (SigLIP) + 文本描述 (BGE-M3) + 属性标签
- **特点**: 电商服装场景, 无音频模态, 长尾物品占比 82.1%

### 下载

```bash
# 从 UCSD 下载
wget https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/categoryFilesSmall/AMAZON_FASHION.json.gz
gunzip AMAZON_FASHION.json.gz
mv AMAZON_FASHION.json data/raw/amazon/

# 或使用 Kaggle
# kaggle datasets download -d bhadaneeraj/amazon-fashion-dataset
```

## 数据预处理

下载原始数据后, 运行预处理脚本:

```bash
python -m data.preprocess --dataset microlens --input data/raw/microlens --output data/processed/
python -m data.preprocess --dataset amazon --input data/raw/amazon --output data/processed/
```

预处理步骤:
1. 过滤交互次数 < 5 的用户和物品
2. 按 8:1:1 划分训练/验证/测试集
3. 提取多模态特征 (SigLIP / BGE-M3 / CLAP)
4. 构建标准化的邻接矩阵

## 数据格式

处理后的数据存储为以下格式:

```
data/processed/
├── {dataset}/
│   ├── interactions.npy          # [num_interactions, 3] (user, item, label)
│   ├── train.npy                 # 训练集
│   ├── val.npy                   # 验证集
│   ├── test.npy                  # 测试集
│   ├── vision_features.npy       # [num_items, 1152] SigLIP 视觉特征
│   ├── text_features.npy         # [num_items, 1024] BGE-M3 文本特征
│   ├── audio_features.npy        # [num_items, 512]  CLAP 音频特征
│   └── adj_matrix.npz            # 对称归一化邻接矩阵 (稀疏)
```

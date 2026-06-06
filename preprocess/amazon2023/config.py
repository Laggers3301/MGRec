import os

class Config:
    # 基础配置
    CATEGORY = "Movies_and_TV"  # 当前处理的类目 (或 All_Beauty 测试用)
    
    # 路径配置 (使用服务器绝对路径，防止路径解析歧义)
    BASE_DIR = "/home/geyicong/1.MMHCL/1.MMHCL-main"
    RAW_DATA_DIR = "/home/geyicong/1.MMHCL/4.Amazon_Reviews_23/data/raw"
    OUTPUT_DIR = os.path.join(BASE_DIR, "data", "Amazon2023_" + CATEGORY)
    
    # 原始文件格式为 .jsonl
    REVIEW_JSONL = os.path.join(RAW_DATA_DIR, "review_categories", f"{CATEGORY}.jsonl")
    META_JSONL = os.path.join(RAW_DATA_DIR, "meta_categories", f"meta_{CATEGORY}.jsonl")
    
    # K-core 过滤阈值
    K_CORE = 5
    
    # 冷启动定义
    TAU_COLD = 10 # 交互数低于或等于该值的为冷启动用户
    TAU_HOT = 20  # 交互数大于该值的为热用户
    
    # 数据集切分比例
    SPLIT_RATIO = [0.6, 0.2, 0.2] # train, val, test

os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(Config.OUTPUT_DIR, f"{Config.K_CORE}-core"), exist_ok=True)

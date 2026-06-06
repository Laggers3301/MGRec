import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from config import Config


def analyze_cold_start():
    in_path = os.path.join(
        Config.OUTPUT_DIR, f"step2_{Config.K_CORE}core_interactions.csv"
    )
    if not os.path.exists(in_path):
        print(f"找不到 {in_path}，请先运行 step2。")
        sys.exit(1)

    df = pd.read_csv(in_path)
    print(f"分析数据: {len(df)} 交互")

    # 统计用户度和物品度
    user_degrees = df["user_id_int"].value_counts()
    item_degrees = df["item_id_int"].value_counts()

    # 全局统计
    mu_D = user_degrees.mean()
    med_D = user_degrees.median()
    print(f"用户平均交互度 (μ_D): {mu_D:.2f}")
    print(f"用户交互度中位数: {med_D:.2f}")

    # 论文3.3.1节：启发式双路粗筛
    # 冷启动用户: D_u <= τ_cold
    cold_users = user_degrees[user_degrees <= Config.TAU_COLD]
    # 热区用户: D_u > τ_hot
    hot_users = user_degrees[user_degrees > Config.TAU_HOT]

    print(f"\n--- 论文冷启动统计 ---")
    print(f"总用户数: {len(user_degrees)}")
    print(
        f"冷启动用户 (<= {Config.TAU_COLD}): {len(cold_users)} ({len(cold_users) / len(user_degrees) * 100:.2f}%)"
    )
    print(
        f"热区用户 (> {Config.TAU_HOT}): {len(hot_users)} ({len(hot_users) / len(user_degrees) * 100:.2f}%)"
    )

    # 绘制分布图供论文使用
    plt.figure(figsize=(10, 6))
    sns.histplot(user_degrees[user_degrees <= 50], bins=50, kde=False)
    plt.axvline(
        x=Config.TAU_COLD,
        color="r",
        linestyle="--",
        label=f"Tau_cold ({Config.TAU_COLD})",
    )
    plt.axvline(
        x=Config.TAU_HOT, color="g", linestyle="--", label=f"Tau_hot ({Config.TAU_HOT})"
    )
    plt.axvline(x=mu_D, color="k", linestyle="-", label=f"Mean ({mu_D:.1f})")
    plt.title("User Interaction Degree Distribution (Truncated at 50)")
    plt.xlabel("Degree (Number of Interactions)")
    plt.ylabel("User Count")
    plt.legend()

    plot_dir = os.path.join(Config.OUTPUT_DIR, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    plt_path = os.path.join(plot_dir, "user_degree_distribution.png")
    plt.savefig(plt_path)
    print(f"分布图已保存至: {plt_path}")


if __name__ == "__main__":
    analyze_cold_start()

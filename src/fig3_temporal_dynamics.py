import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec


# ================= 1. 数据准备 =================
def prepare_data(csv_path="results_scores_new.csv"):
    df = pd.read_csv(csv_path)
    # 时间映射：将 A/B/C/D/E 映射为实际天数
    time_map = {'A': 1, 'B': 2, 'C': 3, 'D': 5, 'E': 7}
    df['Day'] = df['Timepoint'].map(time_map)
    # 统一组织名称首字母大写
    df['Tissue'] = df['Tissue'].str.capitalize()
    return df


def plot_figure_3_integrated(csv_path="results_scores_new.csv", out_prefix="Figure_3_Temporal_Dynamics_Full_new"):
    df = prepare_data(csv_path)
    tissues = sorted(df['Tissue'].unique())  # 排序确保顺序一致

    # 设置顶刊风格
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['axes.unicode_minus'] = False
    sns.set_theme(style="ticks", context="paper")

    # 创建总画布 (15x15 英寸)
    fig = plt.figure(figsize=(15, 15))
    fig.suptitle("Temporal dynamics of multi-organ proteomic perturbation",
                 fontsize=20, fontweight='bold', y=0.975)
    # 创建主网格：3行 (第一行放3A/3C, 第二行放3B, 第三行放3D)
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1, 1.5, 0.8], hspace=0.28, top=0.93)

    # ---------------------------------------------------------
    # 第一层：3A (左) 和 3B (右)
    # ---------------------------------------------------------
    gs_top = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], wspace=0.2)

    # 调色板：为9个组织分配固定颜色
    palette = sns.color_palette("husl", len(tissues))
    tissue_colors = dict(zip(tissues, palette))
    if 'Intestine' in tissue_colors: tissue_colors['Intestine'] = '#E64B35'  # 特别强调

    # 3A: Total_Score
    ax3a = fig.add_subplot(gs_top[0, 0])
    for tissue in tissues:
        data = df[df['Tissue'] == tissue].sort_values('Day')
        ax3a.plot(data['Day'], data['Total_Score'], marker='o', label=tissue,
                  color=tissue_colors[tissue], linewidth=2.5 if tissue == 'Intestine' else 1.2,
                  alpha=1.0 if tissue == 'Intestine' else 0.6)
    ax3a.set_title("A: Cumulative Perturbation Magnitude", fontsize=14, fontweight='bold', loc='left')
    ax3a.set_ylabel("Perturbation Score (log2)", fontsize=12)
    ax3a.set_xlabel("Days of Sleep Deprivation", fontsize=12)
    ax3a.grid(True, alpha=0.2)
    legend_handles, legend_labels = ax3a.get_legend_handles_labels()

    # 3B: Balance
    ax3c = fig.add_subplot(gs_top[0, 1])
    ax3c.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    for tissue in tissues:
        data = df[df['Tissue'] == tissue].sort_values('Day')
        ax3c.plot(data['Day'], data['Balance'], marker='s',
                  color=tissue_colors[tissue], linewidth=2.5 if tissue == 'Intestine' else 1.2,
                  alpha=1.0 if tissue == 'Intestine' else 0.6)
    ax3c.set_title("B: Polarization Balance (Up vs Down)", fontsize=14, fontweight='bold', loc='left')
    ax3c.set_ylabel("Balance Score", fontsize=12)
    ax3c.set_xlabel("Days of Sleep Deprivation", fontsize=12)
    ax3c.fill_between([1, 7], 0, 4, color='#E64B35', alpha=0.03)
    ax3c.fill_between([1, 7], 0, -4, color='#4DBBD5', alpha=0.03)
    ax3c.grid(True, alpha=0.2)
    ax3c.legend(legend_handles, legend_labels, ncol=3, fontsize=8, frameon=False, loc='upper right')

    # ---------------------------------------------------------
    # 第二层：3C (9个小图)
    # ---------------------------------------------------------
    # 使用独立标题行和 3x3 嵌套网格，避免标题压入第一排子图
    gs_mid = GridSpecFromSubplotSpec(
        4, 3,
        subplot_spec=gs[1],
        height_ratios=[0.16, 1, 1, 1],
        wspace=0.3,
        hspace=0.48,
    )
    ax3c_title = fig.add_subplot(gs_mid[0, :])
    ax3c_title.axis('off')
    ax3c_title.text(
        0,
        0.55,
        "C: Dynamic Balance of Up-regulated (Red) and Down-regulated (Blue) Proteins",
        ha='left',
        va='center',
        fontsize=14,
        fontweight='bold',
    )

    for i, tissue in enumerate(tissues):
        sub_ax = fig.add_subplot(gs_mid[i // 3 + 1, i % 3])
        data = df[df['Tissue'] == tissue].sort_values('Day')

        # 填充面积
        sub_ax.fill_between(data['Day'], 0, data['Up_Score'], color='#E64B35', alpha=0.7)
        sub_ax.fill_between(data['Day'], 0, -data['Down_Score'], color='#4DBBD5', alpha=0.7)

        # 绘制边界线，让图更清晰
        sub_ax.plot(data['Day'], data['Up_Score'], color='#E64B35', linewidth=1)
        sub_ax.plot(data['Day'], -data['Down_Score'], color='#4DBBD5', linewidth=1)

        sub_ax.axhline(0, color='black', linewidth=0.8)
        sub_ax.set_title(tissue, fontsize=11, fontweight='bold', color=tissue_colors[tissue])
        sub_ax.set_ylim(-4, 4)
        sub_ax.set_xticks([1, 2, 3, 5, 7])

        if i % 3 != 0: sub_ax.set_yticklabels([])
        if i < 6: sub_ax.set_xticklabels([])

    # ---------------------------------------------------------
    # 第三层：3D 热力图
    # ---------------------------------------------------------
    gs_bottom = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], width_ratios=[0.06, 1], wspace=0.0)
    ax3d_spacer = fig.add_subplot(gs_bottom[0, 0])
    ax3d_spacer.axis('off')
    ax3d = fig.add_subplot(gs_bottom[0, 1])

    # 构建透视表并对缺失值做平滑处理
    pivot_df = df.pivot(index='Tissue', columns='Day', values='Total_Score')
    pivot_df = pivot_df.interpolate(axis=1, limit_direction='both')  # 处理脑皮质缺失的Day 2

    # 按平均受损严重程度排序
    reorder_index = pivot_df.mean(axis=1).sort_values(ascending=False).index
    pivot_df = pivot_df.loc[reorder_index]

    sns.heatmap(pivot_df, cmap="rocket_r", annot=True, fmt=".2f", ax=ax3d,
                cbar_kws={'label': 'Perturbation\nScore', 'shrink': 0.8},
                linewidths=0.5, linecolor='white')

    ax3d.set_title("D: Spatiotemporal Intensity Map of Global Perturbation", fontsize=14, fontweight='bold', loc='left')
    ax3d.set_xlabel("Days of Sleep Deprivation", fontsize=12)
    ax3d.set_ylabel("")

    # ---------------------------------------------------------
    # 保存与输出
    # ---------------------------------------------------------
    # 再次调用 tight_layout 可能会与手动调整的子图冲突，这里使用较大的 pad
    # plt.tight_layout()

    plt.savefig(f"{out_prefix}.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{out_prefix}.png", dpi=300, bbox_inches='tight')

    print(f" Figure 3 已成功生成！")


if __name__ == "__main__":
    # 确保 results_scores_new.csv 存在
    plot_figure_3_integrated("results_scores_new.csv")

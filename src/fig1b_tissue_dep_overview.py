import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import median_abs_deviation
from matplotlib.transforms import ScaledTranslation

from data_preprocessing_scoring import build_dataset_registry


def format_tissue_label(tissue):
    text = str(tissue)
    return text[:1].upper() + text[1:]


def extract_tissue_summary_stats(registry, q_threshold=0.05, z_threshold=2.0):
    """
    计算每个组织的总鉴定蛋白数和差异蛋白(DEP)总数 (取所有时间点的并集)
    """
    print("\n📊 正在统计各组织全局蛋白质组学数据...")
    summary_records = []

    for tissue, timepoints_dict in registry.items():
        all_identified = set()
        all_deps = set()

        for tp, content in timepoints_dict.items():
            df = content['data']
            exp_cols = content['exp_cols']
            ctrl_cols = content['ctrl_cols']

            # 1. 提取数值
            df_vals = df[exp_cols + ctrl_cols].replace(0, np.nan).astype(float)
            df_log2 = np.log2(df_vals)

            ctrl_data = df_log2[ctrl_cols].values
            exp_data = df_log2[exp_cols].values

            # 2. 方差过滤 (保持与我们核心算法一致的质控标准)
            mad_ctrl_1d = median_abs_deviation(ctrl_data, axis=1, scale='normal', nan_policy='omit')
            valid_var_mask = (mad_ctrl_1d > 0.1) & (~np.isnan(mad_ctrl_1d))

            if not np.any(valid_var_mask): continue

            valid_df = df.loc[valid_var_mask].copy()
            valid_mad = mad_ctrl_1d[valid_var_mask][:, np.newaxis]
            valid_ctrl = ctrl_data[valid_var_mask]
            valid_exp = exp_data[valid_var_mask]

            # 3. 计算稳健 Z-score
            valid_median_ctrl = np.nanmedian(valid_ctrl, axis=1, keepdims=True)
            z_scores = (valid_exp - valid_median_ctrl) / (valid_mad + 1e-4)
            mean_z = np.nanmean(z_scores, axis=1)

            q_values = pd.to_numeric(valid_df['q-value'], errors='coerce').fillna(1.0).values

            # 4. 统计逻辑：记录该组织测到的所有有效蛋白
            all_identified.update(valid_df.index.tolist())

            # 5. 提取差异蛋白 (DEPs)
            significant_mask = (q_values < q_threshold) & (np.abs(mean_z) > z_threshold)
            deps = valid_df[significant_mask].index.tolist()
            all_deps.update(deps)

        # 汇总该组织的数据
        if len(all_identified) > 0:
            dep_ratio = (len(all_deps) / len(all_identified)) * 100
            summary_records.append({
                'Tissue': tissue,
                'Total_Proteins': len(all_identified),
                'DEPs_Count': len(all_deps),
                'DEP_Ratio_pct': dep_ratio
            })

    summary_df = pd.DataFrame(summary_records)

    # 按照差异比例降序排列 (最惨的排前面)
    summary_df = summary_df.sort_values('DEP_Ratio_pct', ascending=False).reset_index(drop=True)
    return summary_df


def plot_figure_1a_overview(summary_df, out_prefix="Figure_1B_new"):
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np

    # ================= 全局风格 =================
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 13,
        "axes.linewidth": 1.4,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13
    })

    fig, ax1 = plt.subplots(figsize=(12, 6.8))

    # ================= 颜色（恢复旧版 1B 风格） =================
    color_total = "#D9D9D9"
    color_dep = "#E64B35"
    color_line = "#4DBBD5"
    edge_total = "#8C8C8C"

    x = np.arange(len(summary_df))
    width = 0.55

    # ================= 柱状图 =================
    ax1.bar(x, summary_df['Total_Proteins'],
            width=width,
            color=color_total,
            edgecolor=edge_total,
            linewidth=1.0,
            label='Total Identified Proteins',
            zorder=1)

    ax1.bar(x, summary_df['DEPs_Count'],
            width=width * 0.55,
            color=color_dep,
            edgecolor='white',
            linewidth=1.2,
            label='Differentially Expressed Proteins (DEPs, |Z| > 2)',
            zorder=2)

    # ================= 左轴 =================
    ax1.set_ylabel("Number of Proteins", fontweight='bold')
    ax1.set_xlabel("Tissues", fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([format_tissue_label(t) for t in summary_df['Tissue']], rotation=45, ha='right')
    for tick in ax1.get_xticklabels():
        tick.set_transform(
            tick.get_transform() + ScaledTranslation(18 / 72, 0, fig.dpi_scale_trans)
        )
    ax1.set_ylim(0, max(summary_df['Total_Proteins']) * 1.18)
    ax1.grid(axis='y', color='#D0D0D0', linewidth=1.0)
    ax1.grid(axis='x', visible=False)

    for spine in ax1.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.3)

    # ================= 右轴（比例） =================
    ax2 = ax1.twinx()

    ax2.plot(x,
             summary_df['DEP_Ratio_pct'],
             color=color_line,
             linewidth=3.0,
             marker='o',
             markersize=9,
             markeredgecolor=color_line,
             markerfacecolor=color_line,
             label='DEP Ratio (%)',
             zorder=3)

    for xi, ratio in zip(x, summary_df['DEP_Ratio_pct']):
        ax2.text(
            xi, ratio + 2.2, f"{ratio:.1f}%",
            ha='center', va='bottom',
            color=color_line,
            fontsize=12,
            fontweight='bold'
        )

    ax2.set_ylabel("Perturbation Ratio (%)", color=color_line, fontweight='bold')
    ax2.tick_params(axis='y', colors=color_line)
    ax2.set_ylim(0, max(85, summary_df['DEP_Ratio_pct'].max() * 1.18))
    ax2.spines['right'].set_color(color_line)
    ax2.spines['right'].set_linewidth(1.3)
    ax2.spines['top'].set_visible(True)
    ax2.grid(False)

    # ================= Legend =================
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(handles1 + handles2,
               labels1 + labels2,
               frameon=True,
               loc='upper right',
               fontsize=12)

    # ================= 标题 =================
    ax1.set_title("B: Global Landscape of Proteomic Perturbation Across Organs",
                  loc='left',
                  fontsize=12,
                  fontweight='bold',
                  pad=18)

    plt.tight_layout()

    # ================= 保存（投稿标准） =================
    plt.savefig(f"{out_prefix}.pdf", dpi=600, bbox_inches='tight')
    plt.savefig(f"{out_prefix}.png", dpi=600, bbox_inches='tight')

    print(f"✅ Figure 1B 已生成: {out_prefix}.png/.pdf")


# ================= 执行区 =================
if __name__ == "__main__":
    # 1. 提取统计数据
    DATA_DIR = "./data/"
    omics_registry = build_dataset_registry(DATA_DIR)
    summary_df = extract_tissue_summary_stats(omics_registry, q_threshold=0.05, z_threshold=2.0)
    summary_df = summary_df.sort_values("DEP_Ratio_pct", ascending=False)

    # 2. 打印看看具体数字
    print("\n📊 统计数据一览表:")
    print(summary_df)

    # 3. 绘制并保存图片
    summary_df.to_csv("Figure_1B_summary_leftaligned_new.csv", index=False, encoding="utf-8-sig")
    plot_figure_1a_overview(summary_df, out_prefix="Figure_1B_leftaligned_new")

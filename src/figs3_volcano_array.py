import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy.stats import median_abs_deviation

from data_preprocessing_scoring import build_dataset_registry


def plot_figure_S4_volcano_grid(registry, tissues):
    print("\n🌋 正在绘制 Figure S3: 多器官时空全景火山图阵列...")

    timepoints = ['A', 'B', 'C', 'D', 'E']
    time_labels = ['Day 1', 'Day 2', 'Day 3', 'Day 5', 'Day 7']

    # 统计阈值参数 (与之前的一致)
    q_threshold = 0.05
    z_threshold = 2.0

    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['axes.unicode_minus'] = False

    # 构建 N x 5 的巨型网格 (高度自适应组织数量)
    n_rows = len(tissues)
    fig, axes = plt.subplots(n_rows, 5, figsize=(20, 3.5 * n_rows), sharex=False, sharey=False)

    # 如果只有一个组织，把 axes 变成二维数组，方便统一索引
    if n_rows == 1: axes = [axes]

    for i, tissue in enumerate(tissues):
        for j, tp in enumerate(timepoints):
            ax = axes[i][j]

            if tissue not in registry or tp not in registry[tissue]:
                ax.text(0.5, 0.5, "Data N/A", ha='center', va='center', fontsize=12, color='grey')
                ax.axis('off')
                continue

            content = registry[tissue][tp]
            df = content['data']
            exp_cols, ctrl_cols = content['exp_cols'], content['ctrl_cols']

            # --- 1. 计算 Robust Z-score (保证与前文逻辑一致) ---
            df_log2 = np.log2(df[exp_cols + ctrl_cols].replace(0, np.nan).astype(float))
            ctrl_data = df_log2[ctrl_cols].values
            exp_data = df_log2[exp_cols].values

            mad_ctrl = median_abs_deviation(ctrl_data, axis=1, scale='normal', nan_policy='omit')[:, np.newaxis]
            median_ctrl = np.nanmedian(ctrl_data, axis=1, keepdims=True)

            # 低方差过滤与计算
            valid_var_mask = (mad_ctrl.flatten() > 0.1) & (~np.isnan(mad_ctrl.flatten()))
            mad_ctrl = np.where((~np.isfinite(mad_ctrl)) | (mad_ctrl == 0), 1e-4, mad_ctrl)
            z_scores = (exp_data - median_ctrl) / mad_ctrl
            mean_z = np.nanmean(z_scores, axis=1)

            # --- 2. 提取 q-value 并处理极小值 ---
            q_values = pd.to_numeric(df['q-value'], errors='coerce').fillna(1.0).values
            # 防止 -log10(0) 产生无穷大 (Infinity)
            min_q = np.nanmin(q_values[q_values > 0]) if np.any(q_values > 0) else 1e-10
            q_values = np.where(q_values <= 0, min_q, q_values)
            log10_q = -np.log10(q_values)

            # --- 3. 生成绘图 DataFrame ---
            plot_df = pd.DataFrame({'Z_Score': mean_z, 'Log10_Q': log10_q, 'Valid': valid_var_mask})
            plot_df = plot_df[plot_df['Valid'] == True].dropna()  # 仅使用有效数据作图

            # 标记类别
            cond_up = (plot_df['Z_Score'] > z_threshold) & (plot_df['Log10_Q'] > -np.log10(q_threshold))
            cond_dn = (plot_df['Z_Score'] < -z_threshold) & (plot_df['Log10_Q'] > -np.log10(q_threshold))

            plot_df['Category'] = 'NS'
            plot_df.loc[cond_up, 'Category'] = 'Up'
            plot_df.loc[cond_dn, 'Category'] = 'Down'

            # 统计数量
            up_cnt = cond_up.sum()
            dn_cnt = cond_dn.sum()

            # --- 4. 绘制火山图散点 ---
            # 灰色背景点
            ax.scatter(plot_df[plot_df['Category'] == 'NS']['Z_Score'],
                       plot_df[plot_df['Category'] == 'NS']['Log10_Q'],
                       color='#E0E0E0', s=8, alpha=0.5, edgecolor='none')
            # 蓝色下调点
            ax.scatter(plot_df[plot_df['Category'] == 'Down']['Z_Score'],
                       plot_df[plot_df['Category'] == 'Down']['Log10_Q'],
                       color='#4DBBD5', s=12, alpha=0.8, edgecolor='none')
            # 红色上调点
            ax.scatter(plot_df[plot_df['Category'] == 'Up']['Z_Score'],
                       plot_df[plot_df['Category'] == 'Up']['Log10_Q'],
                       color='#E64B35', s=12, alpha=0.8, edgecolor='none')

            # --- 5. 辅助线与美化 ---
            ax.axvline(z_threshold, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
            ax.axvline(-z_threshold, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
            ax.axhline(-np.log10(q_threshold), color='black', linestyle='--', linewidth=0.8, alpha=0.5)

            # 打印数量标识在图角
            ax.text(0.95, 0.95, f"{up_cnt}", transform=ax.transAxes, ha='right', va='top', color='#E64B35',
                    fontweight='bold', fontsize=12)
            ax.text(0.05, 0.95, f"{dn_cnt}", transform=ax.transAxes, ha='left', va='top', color='#4DBBD5',
                    fontweight='bold', fontsize=12)

            # 设置坐标轴范围 (限制在合理范围，防止个别离群点压缩了主体数据)
            max_x = min(max(plot_df['Z_Score'].abs().max() * 1.1, 5), 20) if not plot_df.empty else 10
            max_y = min(plot_df['Log10_Q'].max() * 1.1, 20) if not plot_df.empty else 10
            ax.set_xlim(-max_x, max_x)
            ax.set_ylim(-0.2, max_y)

            # 外层图加标签
            if i == 0: ax.set_title(time_labels[j], fontsize=16, fontweight='bold', pad=15)
            if j == 0: ax.set_ylabel(f"{tissue.capitalize()}\n\n-Log10(q-value)", fontsize=14, fontweight='bold')
            if i == n_rows - 1: ax.set_xlabel("Robust Z-score", fontsize=12)

            # 美化边框
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

    plt.suptitle("Supplementary Figure 3 | Global Landscape of Proteomic Perturbations (Volcano Plots)",
                 fontsize=22, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig("Figure_S3_Volcano_Array_new.pdf", dpi=300, bbox_inches='tight')
    plt.savefig("Figure_S3_Volcano_Array_new.png", dpi=300, bbox_inches='tight')
    print(" Figure S3 全景火山图阵列已成功保存！")


# ================= 执行区 =================
if __name__ == "__main__":

    tissues_to_plot = [
        "intestine", "Hippocampus", "Cerebral cortex", "heart", "lung",
        "Brown fat", "colon", "liver", "kidney"
    ]
    DATA_DIR = "./data/"
    omics_registry = build_dataset_registry(DATA_DIR)

    plot_figure_S4_volcano_grid(omics_registry, tissues_to_plot)

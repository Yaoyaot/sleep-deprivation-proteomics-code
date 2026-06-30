import os
import re
import pickle
from collections import Counter

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import median_abs_deviation
from data_preprocessing_scoring import build_dataset_registry


# ==========================================
# 第一部分：缓存读取模块
# ==========================================
def load_all_gsea_caches(tissues, cache_dir="."):
    print("\n 正在加载 GSEA pkl 缓存数据...")
    global_results = {}
    for tissue in tissues:
        cache_file = os.path.join(cache_dir, f"gsea_results_cache_{tissue}.pkl")
        if os.path.exists(cache_file):
            with open(cache_file, 'rb') as f:
                global_results[tissue] = pickle.load(f)
            print(f"  [+] 已加载: {tissue}")
        else:
            print(f"  [!] 缺失文件: {cache_file}")
    return global_results


# ==========================================
# 第二部分：5A 跨组织分面热力图
# ==========================================
def plot_5A_faceted_heatmap(global_results, tissues):
    print("\n 正在绘制 5A: 跨组织分面热力图...")
    plt.rcParams['font.sans-serif'] = ['Arial']  # 统一使用 Arial
    plt.rcParams['axes.unicode_minus'] = False

    # 提取显著通路
    all_nes = []
    for tissue in tissues:
        if tissue not in global_results: continue
        for tp, df in global_results[tissue].items():
            if df.empty: continue
            sig_df = df[df['FDR q-val'] < 0.25]
            for _, row in sig_df.iterrows():
                all_nes.append({'Pathway': row['Term'], 'Tissue': tissue, 'Timepoint': tp, 'NES': row['NES']})

    nes_df = pd.DataFrame(all_nes)
    if nes_df.empty:
        print("️ 没有足够显著的通路画5A图。")
        return

    # 选出绝对破坏力最强的 Top 15 通路
    top_pathways = nes_df.groupby('Pathway')['NES'].apply(lambda x: x.abs().max()).sort_values(ascending=False).head(
        15).index

    fig, axes = plt.subplots(1, len(tissues), figsize=(18, 8), sharey=True, gridspec_kw={'wspace': 0.05})
    cmap = sns.color_palette("vlag", as_cmap=True)

    for i, tissue in enumerate(tissues):
        ax = axes[i] if len(tissues) > 1 else axes
        if tissue not in global_results: continue

        t_df = nes_df[nes_df['Tissue'] == tissue]
        pivot = t_df.pivot_table(index='Pathway', columns='Timepoint', values='NES', aggfunc='max')

        # 补齐时间点
        for tp in ['A', 'B', 'C', 'D', 'E']:
            if tp not in pivot.columns: pivot[tp] = np.nan
        pivot = pivot.reindex(index=top_pathways, columns=['A', 'B', 'C', 'D', 'E'])

        # 简化名字
        pivot.index = pivot.index.str.replace(r' \(GO:.*', '', regex=True).str[:45]

        sns.heatmap(pivot.fillna(0), cmap=cmap, center=0, vmin=-3, vmax=3,
                    ax=ax, cbar=(i == len(tissues) - 1),
                    cbar_kws={'label': 'NES'} if i == len(tissues) - 1 else None,
                    linewidths=0.5, linecolor='white')

        ax.set_title(tissue, fontweight='bold', fontsize=15)
        ax.set_xlabel("")
        if i > 0:
            ax.set_ylabel("")
            ax.tick_params(left=False)
        else:
            ax.set_ylabel("Top Global Pathways", fontweight='bold', fontsize=14)

        ax.set_xticklabels(['D1', 'D2', 'D3', 'D5', 'D7'])

    plt.suptitle("A: Spatiotemporal Landscape of Core Pathways Across Organs", fontsize=20, fontweight='bold', y=1.03)
    plt.savefig("Figure_5A_Faceted_Heatmap.png", dpi=300, bbox_inches='tight')



# ==========================================
# 第三部分：5B 核心通路 命运分化折线图
# ==========================================
def get_data_driven_top_pathways(global_results, top_n=4):
    """
    全自动：基于跨组织出场频率和最大破坏力，无偏提取 Top 核心通路
    """
    print("\n 正在全网扫描最具“跨器官分化潜力”的 Top 核心通路...")
    records = []

    for tissue, timepoints_dict in global_results.items():
        for tp, df in timepoints_dict.items():
            if df.empty: continue

            # 仅保留 FDR < 0.25 的显著通路
            sig_df = df[df['FDR q-val'] < 0.25]
            for _, row in sig_df.iterrows():
                records.append({
                    'Pathway': row['Term'],
                    'Tissue': tissue,
                    'NES': row['NES']
                })

    if not records:
        print(" 未找到任何显著通路！")
        return []

    df_records = pd.DataFrame(records)

    # 计算每条通路的全局统计特征
    pathway_stats = df_records.groupby('Pathway').agg(
        Tissue_Count=('Tissue', 'nunique'),  # 在几个组织中出现过
        Max_Abs_NES=('NES', lambda x: x.abs().max()),  # 达到的最大破坏力
        NES_Variance=('NES', 'var')  # 跨组织/时间的变异程度 (分化度)
    ).fillna(0)

    # 过滤：只关注在至少 2 个组织中都显著出现过的通用通路
    pathway_stats = pathway_stats[pathway_stats['Tissue_Count'] >= 2]

    # 计算全局重要性得分 (综合频率与破坏力)
    pathway_stats['Global_Score'] = (
            pathway_stats['Tissue_Count'] * 1.5
            + pathway_stats['Max_Abs_NES']
            + pathway_stats['NES_Variance'].fillna(0) * 0.2
    )

    # 按得分降序，提取 Top N
    top_pathways = pathway_stats.sort_values('Global_Score', ascending=False).head(top_n).index.tolist()

    print(f" 锁定全机体最具代表性的 Top {top_n} 核心通路：")
    for pw in top_pathways:
        stat = pathway_stats.loc[pw]
        print(f"   - [{pw[:50]}...] (跨越 {stat['Tissue_Count']} 个器官, 最大 NES: {stat['Max_Abs_NES']:.2f})")

    return top_pathways

def plot_5B_pathway_divergence(global_results, tissues):
    print("\n 正在绘制 5B: 核心通路命运分化图...")
    plt.rcParams['font.sans-serif'] = ['Arial']

    core_pathways = get_data_driven_top_pathways(global_results, top_n=4)

    plt.figure(figsize=(14, 10))
    # 为六个组织配色
    color_map = {'intestine': '#E64B35', 'Hippocampus': '#4DBBD5', 'Cerebral cortex': '#3C5488',
                 'heart': '#F39B7F', 'colon': '#CCCCCC', 'kidney': '#999999'}

    for i, pw in enumerate(core_pathways):
        ax = plt.subplot(2, 2, i + 1)

        for tissue in tissues:
            if tissue not in global_results: continue

            y_vals = []
            for tp in ['A', 'B', 'C', 'D', 'E']:
                df = global_results[tissue].get(tp, pd.DataFrame())
                if df.empty:
                    y_vals.append(np.nan)
                    continue
                match = df[df['Term'].str.contains(pw, case=False, regex=False)]
                if not match.empty:
                    # 取绝对值最大的那一条
                    val = match.loc[match['NES'].abs().idxmax()]['NES']
                    y_vals.append(val)
                else:
                    y_vals.append(np.nan)

            is_main = tissue in ['intestine', 'Hippocampus', 'heart']
            ax.plot(['D1', 'D2', 'D3', 'D5', 'D7'], y_vals, marker='o' if is_main else None,
                    linewidth=3.5 if is_main else 1.5, alpha=0.9 if is_main else 0.5,
                    color=color_map.get(tissue, '#000000'), label=tissue if i == 0 else "")

        ax.axhline(0, color='black', linestyle='--', alpha=0.5)
        ax.set_title(pw.capitalize(), fontweight='bold', fontsize=14)
        ax.set_ylabel("NES")
        ax.grid(alpha=0.3)

    fig = plt.gcf()
    fig.legend(loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=14)
    plt.suptitle("B: Divergent Organ Strategies in Core Biological Modules", fontsize=18, fontweight='bold',
                 y=1.02)
    plt.tight_layout()
    plt.savefig("Figure_5B_Divergent_Lines.png", dpi=300, bbox_inches='tight')


# ==========================================
# 第四部分：5C 核心分子的真实表达热图
# ==========================================
def find_universal_hub_genes(global_results, target_pathways, tissues, top_n=10):
    """
    全自动：跨组织扫描 GSEA 结果，提取出场频率最高的核心驱动基因
    """
    print("\n 正在全网搜捕跨器官高频出现的系统性 Hub 基因...")
    gene_pool = []

    for tissue in tissues:
        if tissue not in global_results: continue
        for tp, df in global_results[tissue].items():
            if df.empty: continue

            # 筛选显著通路 (FDR < 0.25)
            sig_df = df[df['FDR q-val'] < 0.25]
            if sig_df.empty: continue

            for pw in target_pathways:
                # 模糊匹配目标模块
                match = sig_df[sig_df['Term'].str.contains(pw, case=False, regex=False)]
                if not match.empty:
                    # 提取所有命中的 Leading-edge genes
                    for _, row in match.iterrows():
                        lead_genes_raw = str(row['Lead_genes'])
                        clean_str = lead_genes_raw.replace(';', ',').replace('/', ',').replace('|', ',')
                        genes = [g.strip().upper() for g in clean_str.split(',') if g.strip()]
                        gene_pool.extend(set(genes))

    if not gene_pool:
        print(" 未能在指定通路中找到驱动基因，请检查通路名称。")
        return []

    # 统计出场频率
    gene_counts = Counter(gene_pool)
    top_genes = [gene for gene, count in gene_counts.most_common(top_n)]

    print(f"锁定全机体出现频率最高的 Top {top_n} 驱动基因：")
    for gene, count in gene_counts.most_common(top_n):
        print(f"   - {gene}: 在显著通路中出现 {count} 次")

    return top_genes


def plot_5C_cross_tissue_protein_resolution(registry, global_results, tissues_to_plot):
    print(f"\n 正在绘制 5C: 跨组织核心 Hub 蛋白时序表达全景图...")

    hub_genes = ['RPL6', 'RPL14', 'RPL8', 'RPL24', 'RPL28', 'RPS24', 'RPL15', 'RPL18A']

    timepoints = ['A', 'B', 'C', 'D', 'E']
    records = []

    # 3. 提取它们在各器官的真实 Z-score
    for tissue in tissues_to_plot:
        if tissue not in registry: continue
        for tp in timepoints:
            if tp not in registry[tissue]: continue

            content = registry[tissue][tp]
            df = content['data']
            exp_cols, ctrl_cols = content['exp_cols'], content['ctrl_cols']

            df_log2 = np.log2(df[exp_cols + ctrl_cols].replace(0, np.nan).astype(float))
            ctrl_data = df_log2[ctrl_cols].values
            exp_data = df_log2[exp_cols].values
            valid_mask = np.isfinite(ctrl_data).any(axis=1) & np.isfinite(exp_data).any(axis=1)
            robust_z = np.full(df.shape[0], np.nan, dtype=float)

            # mad_ctrl = median_abs_deviation(ctrl_data, axis=1, scale='normal', nan_policy='omit')[:, np.newaxis]
            # median_ctrl = np.nanmedian(ctrl_data, axis=1, keepdims=True)
            # mad_ctrl = np.where(mad_ctrl == 0, 1e-4, mad_ctrl)
            #
            # z_scores = (exp_data - median_ctrl) / (mad_ctrl + 1e-4)
            # df = df.copy()
            # df['Robust_Z'] = np.nanmean(z_scores, axis=1)
            if np.any(valid_mask):
                ctrl_valid = ctrl_data[valid_mask]
                exp_valid = exp_data[valid_mask]

                mad_ctrl = median_abs_deviation(
                    ctrl_valid,
                    axis=1,
                    scale='normal',
                    nan_policy='omit'
                )[:, np.newaxis]

                median_ctrl = np.nanmedian(ctrl_valid, axis=1, keepdims=True)

                # 防止 MAD = 0
                mad_ctrl = np.where((~np.isfinite(mad_ctrl)) | (mad_ctrl == 0), 1e-4, mad_ctrl)

                z_scores = (exp_valid - median_ctrl) / (mad_ctrl + 1e-4)

                # 只对至少有一个有限值的行求均值
                row_valid = np.isfinite(z_scores).any(axis=1)
                tmp = np.full(z_scores.shape[0], np.nan, dtype=float)
                if np.any(row_valid):
                    tmp[row_valid] = np.nanmean(z_scores[row_valid], axis=1)

                robust_z[valid_mask] = tmp

            df = df.copy()
            df['Robust_Z'] = robust_z

            for gene in hub_genes:
                match = df[df['Gene Name'].astype(str).str.upper() == gene].copy()
                if not match.empty:
                    val = match.iloc[0]['Robust_Z']
                    records.append({'Tissue': tissue, 'Timepoint': tp, 'Gene': gene, 'Z_Score': np.clip(val, -4, 4)})
                else:
                    records.append({'Tissue': tissue, 'Timepoint': tp, 'Gene': gene, 'Z_Score': np.nan})

    z_df = pd.DataFrame(records)
    if z_df.empty: return

    # 4. 画图
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(1, len(tissues_to_plot), figsize=(32, 10.8), sharey=True, gridspec_kw={'wspace': 0.05})
    cmap = sns.color_palette("vlag", as_cmap=True)
    lim = 4

    tissue_labels = {
        'intestine': 'Intestine',
        'Hippocampus': 'Hippocampus',
        'Cerebral cortex': 'Cerebral cortex',
        'heart': 'Heart',
        'colon': 'Colon',
        'kidney': 'Kidney'
    }

    for i, tissue in enumerate(tissues_to_plot):
        ax = axes[i] if len(tissues_to_plot) > 1 else axes
        t_df = z_df[z_df['Tissue'] == tissue]
        if t_df.empty: continue

        pivot = t_df.pivot(index='Gene', columns='Timepoint', values='Z_Score').reindex(index=hub_genes,
                                                                                        columns=timepoints)

        sns.heatmap(pivot, cmap=cmap, center=0, vmin=-lim, vmax=lim,
                    ax=ax, cbar=(i == len(tissues_to_plot) - 1),
                    cbar_kws={'label': 'Robust Z-score'} if i == len(tissues_to_plot) - 1 else None,
                    linewidths=0.5, linecolor='white')

        ax.set_title(tissue_labels.get(tissue, tissue), fontweight='bold', fontsize=22)
        ax.set_xlabel("Days", fontsize=18)
        ax.set_xticklabels(['1', '2', '3', '5', '7'])
        if i > 0:
            ax.set_ylabel("")
            ax.tick_params(left=False)
        else:
            ax.set_ylabel("Data-driven hub biomarkers", fontweight='bold', fontsize=18)

    plt.suptitle("C: Protein-level validation of data-driven hub markers",
                 fontsize=26, fontweight='bold', y=1.02)
    plt.savefig("Figure_5C_CrossTissue_Protein_Heatmap_Auto.pdf", dpi=300, bbox_inches='tight')
    print(" 跨组织 5C 热力图已成功保存！")


# ==========================================
# 运行总控 (Main)
# ==========================================
if __name__ == "__main__":
    # 1. 确保名字与你 pkl 文件的名字完全一致！
    tissues_to_plot = ["intestine", "Hippocampus", "Cerebral cortex", "heart", "colon", "kidney"]

    # 2. 读取原始 Excel 数据 (用于 5C)
    omics_registry = build_dataset_registry("./data/")

    # 3. 读取 GSEA 缓存数据 (用于 5A, 5B)
    global_results = load_all_gsea_caches(tissues_to_plot, cache_dir=".")

    if global_results:
        # 4. 执行绘图
        plot_5A_faceted_heatmap(global_results, tissues_to_plot)
        plot_5B_pathway_divergence(global_results, tissues_to_plot)

        plot_5C_cross_tissue_protein_resolution(omics_registry,  global_results, tissues_to_plot)

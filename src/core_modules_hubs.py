import pickle

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def get_tissue_specific_top_pathways(temporal_gsea_results, top_n=4):
    """
    找出当前组织破坏力最大的 Top N 通路
    """
    nes_records = []
    fdr_records = []

    for tp, df in temporal_gsea_results.items():
        for _, row in df.iterrows():
            nes_records.append({'Timepoint': tp, 'Pathway': row['Term'], 'NES': row['NES']})
            fdr_records.append({'Timepoint': tp, 'Pathway': row['Term'], 'FDR': row['FDR q-val']})

    nes_df = pd.DataFrame(nes_records)
    fdr_df = pd.DataFrame(fdr_records)

    pivot_nes = nes_df.pivot(index='Pathway', columns='Timepoint', values='NES')
    pivot_fdr = fdr_df.pivot(index='Pathway', columns='Timepoint', values='FDR')

    # 筛选至少有一次 FDR < 0.25 的通路
    sig_mask = (pivot_fdr < 0.25).any(axis=1)
    pivot_nes_sig = pivot_nes[sig_mask].copy()

    if pivot_nes_sig.empty:
        return []

    # 剔除稀疏通路
    pivot_nes_clean = pivot_nes_sig.dropna(thresh=2).copy()

    # 计算最大绝对破坏力 (max_abs)
    pivot_nes_clean['max_abs'] = pivot_nes_clean.abs().max(axis=1)

    # 自动选出前 top_n 名的通路！
    top_pathways = pivot_nes_clean.sort_values('max_abs', ascending=False).head(top_n).index.tolist()

    return top_pathways

def plot_core_module_trajectories(temporal_gsea_results, target_pathways, tissue):
    """
    绘制严谨的核心模块时间轨迹折线图
    """
    nes_records = []
    time_order = ['A', 'B', 'C', 'D', 'E']  # 显式定义时间轴

    for tp in time_order:
        df = temporal_gsea_results.get(tp, pd.DataFrame())

        for pw in target_pathways:
            if not df.empty:
                # 模糊匹配
                matched_rows = df[df['Term'].str.contains(pw, case=False, regex=False)].copy()
            else:
                matched_rows = pd.DataFrame()

            if not matched_rows.empty:
                # 如果匹配到多条，取绝对值 (破坏力) 最大的那条
                matched_rows['abs_NES'] = matched_rows['NES'].abs()
                best_match = matched_rows.sort_values('abs_NES', ascending=False).iloc[0]
                nes_records.append({
                    'Timepoint': tp,
                    'Pathway': pw,
                    'NES': best_match['NES']
                })
            else:
                # 严格使用 NaN 代表缺失/不显著，不捏造 0
                nes_records.append({'Timepoint': tp, 'Pathway': pw, 'NES': np.nan})

    trend_df = pd.DataFrame(nes_records)

    # 将时间点转换为强制有序的分类变量
    trend_df['Timepoint'] = pd.Categorical(trend_df['Timepoint'], categories=time_order, ordered=True)
    trend_df = trend_df.sort_values(['Pathway', 'Timepoint'])

    # 绘图
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['axes.unicode_minus'] = False
    plt.figure(figsize=(10, 6))

    # Seaborn 在画线时，遇到 NaN 会自动断开线条
    sns.lineplot(data=trend_df, x='Timepoint', y='NES', hue='Pathway',
                 marker='o', linewidth=3, markersize=10, palette='Set1')  # 确保不要跨越 NaN 强行连线

    plt.axhline(0, ls='--', color='grey', alpha=0.7)
    plt.title(f"Dynamic Trajectories of Core Pathway in {tissue}", fontsize=16, fontweight='bold')
    plt.xlabel("Sleep Deprivation Timepoints (A -> E)", fontsize=14)
    plt.ylabel("Normalized Enrichment Score (NES)", fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0., title="Core Modules")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"Core_Pathway_Trajectory_{tissue}.png", dpi=300)
    print(f"\n 核心模块折线图已保存为 Core_Modules_Trajectory_{tissue}.png")


def extract_hub_candidates(temporal_gsea_results, target_pathways, target_timepoint='E'):
    """
    提取并清洗候选驱动基因
    """
    print(f"\n 正在提取 {target_timepoint} 时期的候选驱动基因 (Candidate Leading-edge Genes)...")

    if target_timepoint not in temporal_gsea_results:
        print(f" 找不到 {target_timepoint} 的数据！")
        return

    df = temporal_gsea_results[target_timepoint]
    candidate_genes_pool = set()

    for pw in target_pathways:
        matched_rows = df[df['Term'].str.contains(pw, case=False, regex=False)].copy()

        if not matched_rows.empty:
            # 同样取最显著的那条通路
            matched_rows['abs_NES'] = matched_rows['NES'].abs()
            best_match = matched_rows.sort_values('abs_NES', ascending=False).iloc[0]

            # 防止 gseapy 输出格式变动
            lead_genes_raw = str(best_match['Lead_genes'])
            # 替换掉所有可能的分隔符为统一的逗号，再分割
            clean_str = lead_genes_raw.replace(';', ',').replace('/', ',').replace('|', ',')
            genes = [g.strip().upper() for g in clean_str.split(',') if g.strip()]

            print(f"\n 核心模块: [{best_match['Term']}]")
            print(f"   NES: {best_match['NES']:.2f}, FDR: {best_match['FDR q-val']:.4f}")
            print(f"   候选驱动基因 ({len(genes)}个): {', '.join(genes[:10])} ... 等")

            candidate_genes_pool.update(genes)

    print(f"\n已提取 {len(candidate_genes_pool)} 个交集候选基因。")
    print(', '.join(candidate_genes_pool))
    return candidate_genes_pool


# ================= 执行测试 =================
if __name__ == "__main__":
    # lung, liver, Hippocampus, colon, Cerebral cortex, kidney, intestine, heart, Brown fat
    tissue = "kidney"
    CACHE_FILE = f'gsea_results_cache_{tissue}.pkl'
    with open(CACHE_FILE, 'rb') as f:
        temporal_results = pickle.load(f)
    core_modules = get_tissue_specific_top_pathways(temporal_results, top_n=4)
    # core_modules = [
    #     "collagen fibril organization",
    #     "supramolecular fiber organization",
    #     "extracellular matrix organization",
    #     "external encapsulating structure organization"
    # ]

    # plot_core_module_trajectories(temporal_results, core_modules, tissue=tissue)
    _ = extract_hub_candidates(temporal_results, core_modules, target_timepoint='E')
    print(f"\n锁定的 {tissue} Top 4 通路：")
    for m in core_modules: print(f"   - {m}")

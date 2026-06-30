import numpy as np
import pandas as pd
import seaborn as sns
import gseapy as gp
import matplotlib.pyplot as plt
import pickle
from scipy.stats import median_abs_deviation
from data_preprocessing_scoring import build_dataset_registry, run_pipeline
import mygene

mg = mygene.MyGeneInfo()

def normalize_mouse_symbols(gene_list):
    res = mg.querymany(
        gene_list,
        scopes='symbol,alias,uniprot',
        fields='symbol',
        species='mouse',
        as_dataframe=False,
        returnall=False
    )
    mapping = {}
    for r in res:
        if not r.get('notfound', False) and 'symbol' in r:
            mapping[r['query']] = r['symbol'].upper()
    return mapping


def plot_severity_heatmap(scores_df):
    """
    任务一：画出 9 个组织的时间序列受损热图
    """
    # 转换数据格式为矩阵
    plot_df = scores_df.pivot(index='Tissue', columns='Timepoint', values='Total_Score')
    time_order = ['A', 'B', 'C', 'D', 'E']
    plot_df = plot_df.reindex(columns=time_order)  # 确保时间排序
    plot_df_norm = plot_df.sub(plot_df.mean(axis=1), axis=0).div(plot_df.std(axis=1) + 1e-8, axis=0)

    plt.figure(figsize=(10, 6))
    sns.heatmap(plot_df_norm, cmap="coolwarm", center=0)
    plt.title("Spatiotemporal Perturbation Landscape (TIRP Scores)")
    plt.savefig("heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()


# ==========================================
# 第二部分：核心 GSEA 排序列表生成模块
# ==========================================
def generate_ranked_list(df, exp_cols, ctrl_cols):
    """
    计算稳健 Z-score 并生成 GSEA 所需的排序基因列表 (Ranked List)
    """
    rng = np.random.default_rng(seed=42)

    # 1. 提取数值并对数化
    df_vals = df[exp_cols + ctrl_cols].replace(0, np.nan).astype(float)
    df_log2 = np.log2(df_vals)

    ctrl_data = df_log2[ctrl_cols].values
    exp_data = df_log2[exp_cols].values

    # 2. 稳健方差过滤 (剔除低方差噪音)
    mad_ctrl_1d = median_abs_deviation(ctrl_data, axis=1, scale='normal', nan_policy='omit')
    valid_var_mask = (mad_ctrl_1d > 0.005) & (~np.isnan(mad_ctrl_1d))
    if not np.any(valid_var_mask):
        return None

    valid_df = df.loc[valid_var_mask].copy()
    valid_mad = mad_ctrl_1d[valid_var_mask][:, np.newaxis]
    valid_ctrl = ctrl_data[valid_var_mask]
    valid_exp = exp_data[valid_var_mask]

    valid_ctrl_count = np.isfinite(valid_ctrl).sum(axis=1)
    valid_exp_count = np.isfinite(valid_exp).sum(axis=1)

    row_mask = (valid_ctrl_count >= 2) & (valid_exp_count >= 1)

    valid_df = valid_df.loc[row_mask].copy()
    valid_ctrl = valid_ctrl[row_mask]
    valid_exp = valid_exp[row_mask]
    valid_mad = valid_mad[row_mask]
    print(f"After MAD: {len(valid_var_mask)} → After NaN filter: {len(valid_df)}")

    # 3. 计算稳健 Z-score
    valid_median_ctrl = np.nanmedian(valid_ctrl, axis=1, keepdims=True)
    z_scores = (valid_exp - valid_median_ctrl) / (valid_mad + 1e-4)

    valid_df['Rank_Score'] = np.nanmean(z_scores, axis=1)
    valid_df = valid_df.dropna(subset=['Rank_Score'])

    # 4. 截断极端值，防止单一蛋白拉偏整个通路
    valid_df['Rank_Score'] = np.clip(valid_df['Rank_Score'], -10, 10)
    noise = rng.normal(0, 1e-6, size=len(valid_df))
    valid_df['Rank_Score'] = valid_df['Rank_Score'] + noise

    # 5. 清洗基因名，保留最大变化的去重基因
    valid_df = valid_df.dropna(subset=['Gene Name'])
    valid_df = valid_df[~valid_df['Gene Name'].str.startswith(('GM', 'LOC'))]
    valid_df['Gene Name'] = valid_df['Gene Name'].astype(str).str.strip().str.upper()
    valid_df['Abs_Score'] = np.abs(valid_df['Rank_Score'])
    valid_df = valid_df.sort_values('Abs_Score', ascending=False).drop_duplicates(subset=['Gene Name'])

    # 返回标准的 [Gene, Score] 两列格式并降序排列
    rnk_df = valid_df[['Gene Name', 'Rank_Score']].sort_values(by='Rank_Score', ascending=False)
    return rnk_df


# ==========================================
# 第三部分：时间轨迹 GSEA 运行模块
# ==========================================
def run_temporal_gsea(registry, tissue='intestine', gene_sets='GO_Biological_Process_2021'):
    print(f"\n 正在对 [{tissue}] 执行时间动态 GSEA 分析 (数据库: {gene_sets})...")
    timepoints = ['A', 'B', 'C', 'D', 'E']  # A=1天, B=2天, C=3天, D=5天, E=7天
    all_gsea_results = {}

    for tp in timepoints:
        if tp not in registry[tissue]: continue

        print(f"  正在处理 Timepoint {tp}...")
        content = registry[tissue][tp]
        rnk_df = generate_ranked_list(content['data'], content['exp_cols'], content['ctrl_cols'])

        if rnk_df is None or len(rnk_df) < 20:
            print(f"     {tp} 组有效基因太少，跳过。")
            continue

        # mapping = normalize_mouse_symbols(rnk_df['Gene Name'].tolist())
        # rnk_df['Gene Name'] = rnk_df['Gene Name'].map(mapping)
        # rnk_df = rnk_df.dropna(subset=['Gene Name'])

        try:
            # 执行 Pre-ranked GSEA
            print("rnk_df前5行：")
            print(f"\n[{tissue}-{tp}] rnk_df 对象ID: {id(rnk_df)}")
            print(rnk_df.head(5).to_string(index=False))

            print("\n基因总数：", len(rnk_df))
            print("前20个基因：")
            print(rnk_df['Gene Name'].head(20).tolist())
            pre_res = gp.prerank(rnk=rnk_df, gene_sets=gene_sets,
                                 threads=1, min_size=3, max_size=500,
                                 permutation_num=1000, outdir=None, seed=42)

            res_df = pre_res.res2d
            if not res_df.empty:
                all_gsea_results[tp] = res_df
        except Exception as e:
            print(f"    GSEA 失败: {e}")

    return all_gsea_results


# ==========================================
# 第四部分：热图绘制模块
# ==========================================
def plot_pathway_trajectory_heatmap(temporal_gsea_results, tissue, top_n=20):
    nes_records, fdr_records = [], []

    # 1. 收集所有数据
    for tp, df in temporal_gsea_results.items():
        for _, row in df.iterrows():
            nes_records.append({'Timepoint': tp, 'Pathway': row['Term'], 'NES': row['NES']})
            fdr_records.append({'Timepoint': tp, 'Pathway': row['Term'], 'FDR': row['FDR q-val']})

    nes_df = pd.DataFrame(nes_records)
    fdr_df = pd.DataFrame(fdr_records)

    if nes_df.empty: return None

    # 2. 构建透视表 (保留 NaN)
    pivot_nes = nes_df.pivot(index='Pathway', columns='Timepoint', values='NES')
    pivot_fdr = fdr_df.pivot(index='Pathway', columns='Timepoint', values='FDR')

    # 3. 黄金门控：保留任意时间点 FDR < 0.25 的通路
    sig_mask = (pivot_fdr < 0.25).any(axis=1)
    pivot_nes_sig = pivot_nes[sig_mask].copy()

    if pivot_nes_sig.empty:
        print(" 没有通路达到 FDR < 0.25 的显著性标准。")
        return None

    # 4. 过滤极度稀疏的通路 (至少在2个时间点有数据)
    pivot_nes_clean = pivot_nes_sig.dropna(thresh=2).copy()
    if pivot_nes_clean.empty: return None

    # 5. 计算最大绝对振幅，截取 Top N
    pivot_nes_clean['max_abs'] = pivot_nes_clean.abs().max(axis=1)
    top_pathways_df = pivot_nes_clean.sort_values('max_abs', ascending=False).head(top_n)
    plot_df = top_pathways_df.drop(columns=['max_abs'])

    # 对齐时间列
    cols = [c for c in ['A', 'B', 'C', 'D', 'E'] if c in plot_df.columns]
    plot_df = plot_df[cols]

    # 清理通路名称 (去掉 GO 编号并截断超长文本)
    plot_df.index = plot_df.index.str.replace(r' \(GO:.*', '', regex=True)
    plot_df.index = plot_df.index.map(lambda x: x[:50] + '..' if len(x) > 50 else x)

    # 6. 画图前将 NaN 补为 0 (代表无偏向)
    heatmap_data = plot_df.fillna(0)

    # 7. 绘制聚类热图
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['axes.unicode_minus'] = False

    plt.figure(figsize=(12, 8))
    cg = sns.clustermap(heatmap_data, cmap="vlag", center=0,
                        col_cluster=False,  # 保持时间顺序
                        row_cluster=True,  # 聚类机制相似的通路
                        linewidths=1, linecolor='white',
                        cbar_kws={'label': 'NES (Normalized Enrichment Score)'},
                        figsize=(11, 10))

    cg.fig.suptitle(f"Temporal Pathway Dynamics in {tissue} (FDR < 0.25)", y=1.02, fontsize=16, fontweight='bold')
    plt.savefig(f"Pathway_Trajectory_Heatmap_{tissue}.png", dpi=300, bbox_inches='tight')
    print(f"\n 动态通路热图已成功保存为: Pathway_Trajectory_Heatmap_{tissue}.png")

    return plot_df


# ==========================================
# 主程序入口
# ==========================================
if __name__ == "__main__":
    # 数据文件夹路径
    DATA_DIR = "./data/"
    # lung, liver, Hippocampus, colon, Cerebral cortex, kidney, intestine, heart, Brown fat
    tissue = 'intestine'
    plt.rcParams['font.sans-serif'] = ['Arial']  # 统一使用 Arial
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

    print(" 开始加载并清洗数据矩阵...")
    omics_registry = build_dataset_registry(DATA_DIR)

    observed_results, scores_df = run_pipeline(omics_registry, shuffle=False)
    # print(scores_df)
    plot_severity_heatmap(scores_df)

    temporal_results = run_temporal_gsea(omics_registry, tissue=tissue, gene_sets='GO_Biological_Process_2021')
    with open(f'gsea_results_cache_{tissue}.pkl', 'wb') as f:
        pickle.dump(temporal_results, f)
    print(f" GSEA 结果已缓存到 gsea_results_cache_{tissue}.pkl")

    if temporal_results:
        print("\n 开始绘制通路演化热图...")
        trajectory_matrix = plot_pathway_trajectory_heatmap(temporal_results, tissue=tissue, top_n=20)

        if trajectory_matrix is not None:
            print("\n 最具破坏力的 Top 20 通路随时间的 NES 矩阵 (NaN表示不显著/未检测到):")
            print(trajectory_matrix)

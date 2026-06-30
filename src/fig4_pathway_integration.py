import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import networkx as nx
import pickle
import os
import re
import sys

from scipy.cluster.hierarchy import linkage, leaves_list, fcluster
from scipy.spatial.distance import pdist
from matplotlib.gridspec import GridSpec

from data_preprocessing_scoring import build_dataset_registry


def format_tissue_label(tissue):
    text = str(tissue)
    return text[:1].upper() + text[1:]


def patch_numpy_pickle_aliases():
    import numpy.core as npc

    sys.modules["numpy._core"] = npc
    for name in ["multiarray", "numeric", "fromnumeric", "umath", "_multiarray_umath"]:
        try:
            mod = __import__("numpy.core." + name, fromlist=["*"])
            sys.modules["numpy._core." + name] = mod
        except Exception:
            pass


def get_global_pathway_data(registry, tissues, cache_dir="."):
    """
    获取所有组织的 GSEA 结果；优先读取缓存，没有则重新计算。
    """
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)

    patch_numpy_pickle_aliases()
    global_results = {}

    for tissue in tissues:
        cache_path = os.path.join(cache_dir, f"gsea_results_cache_{tissue}.pkl")
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                global_results[tissue] = pickle.load(f)
            print(f"📦 已加载 {tissue} 缓存数据")
        else:
            print(f"🔄 正在重新计算 {tissue} 的 GSEA...")
            from landscape_functional_profiling import run_temporal_gsea
            res = run_temporal_gsea(registry, tissue=tissue, gene_sets="GO_Biological_Process_2021")
            with open(cache_path, "wb") as f:
                pickle.dump(res, f)
            global_results[tissue] = res

    return global_results


def build_pathway_tissue_matrix(global_results, top_n_per_tissue=4, fdr_threshold=0.25, max_pathways=24):
    """
    从每个组织的时间序列 GSEA 结果中：
    1) 找到显著通路；
    2) 每个组织保留 Top N 通路；
    3) 合并成 pathway × tissue 矩阵；
    4) 返回用于聚类和作图的矩阵。
    """
    tissue_profiles = {}
    selected_rows = []

    for tissue, days_dict in global_results.items():
        best_by_term = {}

        for day, df in days_dict.items():
            if df is None or df.empty:
                continue

            for _, row in df.iterrows():
                term = str(row.get("Term", "")).strip()
                nes = row.get("NES", np.nan)
                fdr = row.get("FDR q-val", np.nan)

                if term == "" or pd.isna(nes) or pd.isna(fdr):
                    continue

                if float(fdr) <= fdr_threshold:
                    nes = float(nes)
                    if (term not in best_by_term) or (abs(nes) > abs(best_by_term[term]["NES"])):
                        best_by_term[term] = {"NES": nes, "FDR": float(fdr), "Day": day}

        if len(best_by_term) == 0:
            continue

        tissue_df = pd.DataFrame(
            [{"Tissue": tissue, "Term": term, "NES": info["NES"], "AbsNES": abs(info["NES"])}
             for term, info in best_by_term.items()]
        ).sort_values("AbsNES", ascending=False).reset_index(drop=True)

        tissue_profiles[tissue] = tissue_df
        selected_rows.append(tissue_df.head(top_n_per_tissue))

    if len(selected_rows) == 0:
        raise ValueError("没有找到足够的显著通路结果，请检查 GSEA 输出或 FDR 阈值。")

    guaranteed_terms = set()
    for tissue, tissue_df in tissue_profiles.items():
        # 每个组织保送它的 Top 2 进入最终名单
        guaranteed_terms.update(tissue_df.head(2)["Term"].tolist())

    remaining_slots = max_pathways - len(guaranteed_terms)

    selected_df = pd.concat(selected_rows, ignore_index=True)

    # 全局筛选：按“跨组织出现频率 + 平均强度”排序，保留最有代表性的通路
    term_rank = (
        selected_df.groupby("Term")
        .agg(
            Tissue_Count=("Tissue", "nunique"),
            MeanAbsNES=("AbsNES", "mean"),
            MaxAbsNES=("AbsNES", "max")
        )
        .reset_index()
    )

    # term_rank["GlobalScore"] = (
    #     term_rank["Tissue_Count"] * 2.0 +
    #     term_rank["MeanAbsNES"] +
    #     0.5 * term_rank["MaxAbsNES"]
    # )
    #
    # top_terms = (
    #     term_rank.sort_values(
    #         ["Tissue_Count", "MeanAbsNES", "MaxAbsNES"],
    #         ascending=False
    #     )
    #     .head(max_pathways)["Term"]
    #     .tolist()
    # )
    other_terms_df = term_rank[~term_rank["Term"].isin(guaranteed_terms)].copy()
    other_terms_df["GlobalScore"] = (
            other_terms_df["Tissue_Count"] * 2.0 +
            other_terms_df["MeanAbsNES"]
    )

    top_other_terms = other_terms_df.sort_values("GlobalScore", ascending=False).head(remaining_slots)["Term"].tolist()

    final_top_terms = list(guaranteed_terms) + top_other_terms

    # 构建矩阵：Term × Tissue
    tissues = list(tissue_profiles.keys())
    matrix = pd.DataFrame(index=final_top_terms, columns=tissues, dtype=float)

    for tissue, tissue_df in tissue_profiles.items():
        term_to_nes = tissue_df.set_index("Term")["NES"].to_dict()
        for term in final_top_terms:
            if term in term_to_nes:
                matrix.loc[term, tissue] = term_to_nes[term]

    matrix = matrix.fillna(0.0)

    return matrix, selected_df, term_rank


def plot_figure_4_revised(matrix, selected_df, term_rank, n_modules=4,
                          top_k_edges=3, min_corr=0.30,
                          out_prefix="Figure_4_Pathway_Integration"):
    """
    重新设计的 Figure 4：
    4A: pathway × tissue 热图（按通路聚类排序）
    4B: 通路模块（cluster mean NES profile）
    4C: 组织相似性网络（基于通路谱相关性）
    """
    plt.rcParams["font.sans-serif"] = ["Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="ticks", context="paper")

    def clean_term(term):
        term = str(term)
        term = re.sub(r'\s*\(GO:\d+\)$', '', term)
        return term

    # =========================
    # 1) 通路聚类
    # =========================
    if matrix.shape[0] >= 2:
        row_mean = matrix.mean(axis=1)
        row_std = matrix.std(axis=1).replace(0, 1.0)
        matrix_for_cluster = matrix.sub(row_mean, axis=0).div(row_std, axis=0).fillna(0.0)

        row_linkage = linkage(pdist(matrix_for_cluster.values, metric="euclidean"), method="ward")
        row_order = leaves_list(row_linkage)
        ordered_matrix = matrix.iloc[row_order, :]

        cluster_ids = fcluster(row_linkage, t=min(n_modules, matrix.shape[0]), criterion="maxclust")
        cluster_series = pd.Series(cluster_ids, index=matrix.index, name="Module")

        module_mean = ordered_matrix.assign(Module=cluster_series.loc[ordered_matrix.index]).groupby("Module").mean()
        module_sizes = cluster_series.value_counts().sort_index()
    else:
        ordered_matrix = matrix.copy()
        cluster_series = pd.Series([1] * matrix.shape[0], index=matrix.index, name="Module")
        module_mean = ordered_matrix.copy()
        module_sizes = pd.Series([matrix.shape[0]], index=[1])

    # 模块按整体扰动强度排序，便于阅读
    if module_mean.shape[0] > 0:
        module_score = module_mean.abs().mean(axis=1).sort_values(ascending=False)
        module_mean = module_mean.loc[module_score.index]
        module_sizes = module_sizes.loc[module_score.index]

    module_mean_display = module_mean.copy()
    module_mean_display.index = [
        f"Module {i+1} (n={module_sizes.iloc[i]})"
        for i in range(module_mean_display.shape[0])
    ]

    # 组织顺序：按平均绝对扰动排序，便于比较
    tissue_order = matrix.abs().mean(axis=0).sort_values(ascending=False).index.tolist()
    ordered_matrix = ordered_matrix[tissue_order]
    module_mean_display = module_mean_display[tissue_order]

    module_labels = {
        1: "Module 1 | Metabolic regulation and DNA replication",
        2: "Module 2 | RNA processing and transcription",
        3: "Module 3 | Protein synthesis and cellular remodeling"
    }

    module_mean_display.index = [
        module_labels.get(i + 1, f"Module {i + 1}")
        for i in range(module_mean_display.shape[0])
    ]

    ordered_matrix = ordered_matrix.copy()
    ordered_matrix.index = [clean_term(x) for x in ordered_matrix.index]

    # =========================
    # 2) 组织相似性网络
    # =========================
    tissue_corr = ordered_matrix.corr(method="pearson").fillna(0.0)
    np.fill_diagonal(tissue_corr.values, 0.0)

    G = nx.Graph()
    print("tissue_corr shape:", tissue_corr.shape)
    print("tissue_corr index:", list(tissue_corr.index)[:5])
    for tissue in tissue_corr.index:
        G.add_node(tissue, severity=float(ordered_matrix[tissue].abs().mean()))

    edge_weights = {}
    for tissue in tissue_corr.index:
        partners = tissue_corr.loc[tissue].sort_values(ascending=False)
        partners = partners[partners > min_corr].head(top_k_edges)

        for other, w in partners.items():
            a, b = sorted([tissue, other])
            if a == b:
                continue
            if (a, b) not in edge_weights or w > edge_weights[(a, b)]:
                edge_weights[(a, b)] = float(w)

    # 如果网络过稀疏，补足每个节点的最强正相关连接
    for tissue in tissue_corr.index:
        if not any(tissue in e for e in edge_weights.keys()):
            best_other = tissue_corr.loc[tissue].sort_values(ascending=False).index[0]
            best_w = float(tissue_corr.loc[tissue, best_other])
            if best_w > 0:
                a, b = sorted([tissue, best_other])
                edge_weights[(a, b)] = best_w

    for (a, b), w in edge_weights.items():
        G.add_edge(a, b, weight=w)

    for i in range(1, 5):
        print(f"Module {i} contains:")
        print(cluster_series[cluster_series == i].index.tolist())

    # =========================
    # 3) 画图布局
    # =========================
    fig = plt.figure(figsize=(22, 14))
    gs = GridSpec(
        2, 2,
        figure=fig,
        width_ratios=[1.35, 1.0],
        height_ratios=[1.15, 0.95],
        wspace=0.28,
        hspace=0.40
    )

    ax4a = fig.add_subplot(gs[0, 0])
    ax4b = fig.add_subplot(gs[1, 0])
    ax4c = fig.add_subplot(gs[:, 1])

    # =========================
    # 4A: pathway × tissue heatmap
    # =========================
    cmap_heat = sns.color_palette("vlag", as_cmap=True)

    sns.heatmap(
        ordered_matrix,
        cmap=cmap_heat,
        center=0,
        ax=ax4a,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Max NES"}
    )
    ax4a.set_title("A: Pathway-level perturbation landscape", fontsize=15, fontweight="bold", loc="left", pad=12)
    ax4a.set_xlabel("")
    ax4a.set_ylabel("Top perturbed pathways", fontsize=12)
    ax4a.tick_params(axis="x", labelrotation=45, labelsize=10)
    ax4a.set_xticklabels([format_tissue_label(t.get_text()) for t in ax4a.get_xticklabels()])
    ax4a.tick_params(axis="y", labelsize=9)

    # =========================
    # 4B: pathway modules heatmap
    # =========================
    sns.heatmap(
        module_mean_display,
        cmap=cmap_heat,
        center=0,
        ax=ax4b,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Mean NES"}
    )
    ax4b.set_title("B: Pathway modules after hierarchical clustering", fontsize=15, fontweight="bold", loc="left", pad=18)
    ax4b.set_xlabel("Tissues", fontsize=12)
    ax4b.set_ylabel("Pathway modules", fontsize=12)
    ax4b.tick_params(axis="x", labelrotation=45, labelsize=10)
    ax4b.set_xticklabels([format_tissue_label(t.get_text()) for t in ax4b.get_xticklabels()])
    ax4b.tick_params(axis="y", labelsize=10)

    # =========================
    # 4C: tissue similarity network
    # =========================
    pos = nx.spring_layout(G, seed=42, k=1.1 / np.sqrt(max(len(G.nodes()), 1)))

    node_scores = np.array([G.nodes[n]["severity"] for n in G.nodes()])
    if len(node_scores) > 0 and node_scores.max() > node_scores.min():
        node_norm = plt.Normalize(vmin=node_scores.min(), vmax=node_scores.max())
    else:
        node_norm = plt.Normalize(vmin=0, vmax=1)

    node_sizes = []
    for n in G.nodes():
        s = G.nodes[n]["severity"]
        if node_scores.max() > node_scores.min():
            size = 900 + 1400 * (s - node_scores.min()) / (node_scores.max() - node_scores.min() + 1e-9)
        else:
            size = 1200
        node_sizes.append(size)

    edge_widths = [1.0 + 5.0 * G[u][v]["weight"] for u, v in G.edges()]
    edge_alphas = [min(0.75, 0.25 + 0.6 * G[u][v]["weight"]) for u, v in G.edges()]

    nx.draw_networkx_edges(
        G, pos,
        ax=ax4c,
        width=edge_widths,
        edge_color="grey",
        alpha=0.45
    )

    nodes = nx.draw_networkx_nodes(
        G, pos,
        ax=ax4c,
        node_size=node_sizes,
        node_color=node_scores,
        cmap="YlOrRd",
        linewidths=1.2,
        edgecolors="black"
    )

    node_labels = {node: format_tissue_label(node) for node in G.nodes()}
    nx.draw_networkx_labels(
        G, pos,
        labels=node_labels,
        ax=ax4c,
        font_size=9,
        font_color="black",
        font_weight="bold",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.15)
    )

    cbar = fig.colorbar(nodes, ax=ax4c, fraction=0.046, pad=0.04)
    cbar.set_label("Mean |NES| per tissue", fontsize=11)

    ax4c.set_title(
        "C: Tissue similarity network\n(Pearson correlation of pathway profiles)",
        fontsize=15, fontweight="bold", loc="left"
    )
    ax4c.axis("off")

    # =========================
    # 5) 总标题与保存
    # =========================
    fig.suptitle(
        "Cross-tissue pathway perturbation and functional similarity",
        fontsize=18,
        fontweight="bold",
        y=0.98
    )

    plt.tight_layout(rect=[0, 0, 1, 0.965])

    pdf_name = f"{out_prefix}.pdf"
    png_name = f"{out_prefix}.png"
    plt.savefig(pdf_name, dpi=300, bbox_inches="tight")
    plt.savefig(png_name, dpi=300, bbox_inches="tight")

    return ordered_matrix, module_mean_display, tissue_corr


# ================= 执行 =================
if __name__ == "__main__":
    tissues_to_analyze = [
        "lung", "liver", "Hippocampus", "colon", "Cerebral cortex",
        "kidney", "intestine", "heart", "Brown fat"
    ]

    DATA_DIR = "./data/"
    omics_registry = build_dataset_registry(DATA_DIR)
    all_results = get_global_pathway_data(omics_registry, tissues_to_analyze)

    pathway_matrix, selected_df, term_rank = build_pathway_tissue_matrix(
        all_results,
        top_n_per_tissue=4,
        fdr_threshold=0.25,
        max_pathways=24         # 控制图的可读性
    )

    plot_figure_4_revised(
        pathway_matrix,
        selected_df,
        term_rank,
        n_modules=3,
        top_k_edges=3,
        min_corr=0.30,
        out_prefix="Figure_4_Cross_Tissue_Pathway_Integration_2"
    )

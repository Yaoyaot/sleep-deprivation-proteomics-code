import os
from collections import Counter, defaultdict
from io import StringIO

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import requests
from matplotlib.colors import Normalize
import matplotlib.patheffects as pe



# =========================================================
# 1) Representative gene-set network: directly use the curated 6-organ gene lists.
#    Global leading-edge sharing counts are reported in Table 4, not inferred here.
# =========================================================
tissue_gene_lists = {
    "Intestine": [
        "RPS15A", "RPS2", "TPM2", "RPL35A", "RPS21", "SEH1L", "RPLP0", "RPS9",
        "SEC61A1", "SRP54", "RPSA", "GET3", "TPM4", "TMOD1", "RPL7", "RPS15",
        "RPS3", "RPLP2", "PTPA", "SRP9", "SEC61G", "SRPRA", "RPL13A", "RPL10A",
        "SPCS3", "RPL10", "RPL37", "MYL6", "RPL30", "MAD2L1", "TTN", "CLASP2",
        "CHMP4B", "SPCS1", "CLASP1", "RPS28", "RPL14", "TPM1", "PAFAH1B1",
        "RPL18A", "UBA52", "SPCS2", "RPL6", "RPS5", "MAN1A1", "RPL15", "RPS18",
        "ACTC1", "RPS16"
    ],
    "Hippocampus": [
        "RPL14", "RPL9", "RPL24", "RPL29", "RPL8", "RPL7A", "RPL28", "RPL18", "RPS24"
    ],
    "Cerebral cortex": [
        "RPL24", "RPL17", "RPL36A", "RPL13", "RPL19", "RPL28", "RPL14", "RPL8", "RPL6", "RPL4"
    ],
    "Heart": [
        "SOD1", "APOH", "COL6A1", "EMILIN1", "COL6A2", "ZNF207", "COL6A3", "COL4A2",
        "RPS27A", "COL1A1", "FBLN5", "FBN1", "SPARC", "POSTN", "COL1A2", "PSAP"
    ],
    "Colon": [
        "RPL17", "RPL23A", "RPL19", "NOP2", "RPL10", "RPS24", "RPL7", "RPL6",
        "RPS13", "RPL36", "RPL22L1", "RPS19", "RPS6", "RPL8", "RPL34", "RPL35",
        "RPL3", "RPS25", "RPL27A", "RPL38", "RPL32", "RPL26", "RPL31", "RSL1D1",
        "RPL23", "RPL14", "RPL18A", "RPL27", "RPL13", "RPL21", "RPL10A", "RPL36A",
        "RPL29", "RPS11", "RPL24", "RPL13A", "RPL28", "RPS8"
    ],
    "Kidney": [
        "DVL2", "DVL3", "CLDN3", "MAVS"
    ],
}


def clean_gene_list(genes):
    """统一大写、去空格、去重（保序）"""
    out = []
    seen = set()
    for g in genes:
        g = str(g).strip().upper()
        if not g or g in seen:
            continue
        seen.add(g)
        out.append(g)
    return out


tissue_gene_sets = {k: clean_gene_list(v) for k, v in tissue_gene_lists.items()}


# =========================================================
# 2) Figure 6B：UpSet 图
# =========================================================
def plot_upset_for_tissues(tissue_gene_sets, outpath="Figure6B_UpSet.png"):
    contents = {tissue: set(genes) for tissue, genes in tissue_gene_sets.items()}
    tissues = list(contents.keys())

    # 先输出共享统计，便于你写汇报
    gene_to_tissues = defaultdict(set)
    for tissue, genes in tissue_gene_sets.items():
        for g in genes:
            gene_to_tissues[g].add(tissue)

    shared_counter = Counter(len(v) for v in gene_to_tissues.values())
    print("\n【6B】基因被多少个组织共享的分布：")
    for n_shared in sorted(shared_counter):
        print(f"  {n_shared} 个组织共享：{shared_counter[n_shared]} 个基因")

    all_genes = sorted(set().union(*contents.values()))
    combination_counter = Counter()
    for gene in all_genes:
        combo = tuple(tissue for tissue in tissues if gene in contents[tissue])
        if combo:
            combination_counter[combo] += 1

    top_items = sorted(
        combination_counter.items(),
        key=lambda item: (-item[1], -len(item[0]), item[0])
    )
    combinations = [combo for combo, _ in top_items]
    combo_counts = [count for _, count in top_items]
    x = np.arange(len(combinations))

    palette = sns.color_palette("Set2", n_colors=len(tissues))
    tissue_colors = dict(zip(tissues, palette))
    shared_color = "#6A51A3"
    bar_colors = [
        tissue_colors[combo[0]] if len(combo) == 1 else shared_color
        for combo in combinations
    ]

    plt.rcParams["font.sans-serif"] = ["Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.25, 6.0],
        height_ratios=[3.0, 2.35],
        wspace=0.24,
        hspace=0.08
    )
    ax_intersections = fig.add_subplot(gs[0, 1])
    ax_sets = fig.add_subplot(gs[1, 0])
    ax_matrix = fig.add_subplot(gs[1, 1], sharex=ax_intersections)

    bars = ax_intersections.bar(x, combo_counts, color=bar_colors, edgecolor="white", linewidth=0.8)
    ax_intersections.set_ylabel("Intersection size", fontsize=11, fontweight="bold")
    ax_intersections.set_xlim(-0.5, len(combinations) - 0.5)
    ax_intersections.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_intersections.spines[["top", "right"]].set_visible(False)
    for bar, count in zip(bars, combo_counts):
        ax_intersections.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(combo_counts) * 0.025,
            str(count),
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold"
        )

    y = np.arange(len(tissues))
    ax_matrix.set_yticks(y)
    ax_matrix.set_yticklabels(tissues, fontsize=10)
    ax_matrix.set_ylim(-0.5, len(tissues) - 0.5)
    ax_matrix.invert_yaxis()
    ax_matrix.set_xticks([])
    ax_matrix.spines[["top", "right", "bottom", "left"]].set_visible(False)
    ax_matrix.tick_params(axis="y", length=0, pad=8)

    for xi, combo in enumerate(combinations):
        active_rows = [i for i, tissue in enumerate(tissues) if tissue in combo]
        ax_matrix.scatter(
            [xi] * len(tissues),
            y,
            s=50,
            color="#D9D9D9",
            edgecolor="white",
            linewidth=0.4,
            zorder=1
        )
        if len(active_rows) > 1:
            ax_matrix.plot(
                [xi, xi],
                [min(active_rows), max(active_rows)],
                color=shared_color,
                linewidth=2.2,
                zorder=2
            )
        for row in active_rows:
            tissue = tissues[row]
            ax_matrix.scatter(
                xi,
                row,
                s=95,
                color=tissue_colors[tissue],
                edgecolor="black",
                linewidth=0.45,
                zorder=3
            )

    set_sizes = [len(contents[tissue]) for tissue in tissues]
    ax_sets.barh(y, set_sizes, color=[tissue_colors[tissue] for tissue in tissues], edgecolor="white")
    ax_sets.set_ylim(ax_matrix.get_ylim())
    ax_sets.invert_xaxis()
    ax_sets.set_xlabel("Set size", fontsize=10, fontweight="bold")
    ax_sets.set_yticks([])
    ax_sets.spines[["top", "right", "left"]].set_visible(False)
    ax_sets.tick_params(axis="y", length=0)
    for yi, size in zip(y, set_sizes):
        text_color = "white" if size > max(set_sizes) * 0.35 else "black"
        ax_sets.text(
            size * 0.5,
            yi,
            str(size),
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=text_color
        )

    fig.suptitle(
        "B: Representative cross-tissue hub gene sharing",
        x=0.13,
        ha="left",
        fontsize=19,
        fontweight="bold"
    )
    fig.subplots_adjust(top=0.90)
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Figure 6B 已保存：{outpath}")


# =========================================================
# 3) 选出跨组织保守关键基因
# =========================================================
def get_conserved_genes(tissue_gene_sets, min_shared_tissues=3):
    """
    返回：
    - conserved_genes: 保守基因列表
    - meta: 每个基因共享了哪些组织
    """
    gene_counter = Counter()
    gene_to_tissues = defaultdict(set)

    for tissue, genes in tissue_gene_sets.items():
        for g in genes:
            gene_counter[g] += 1
            gene_to_tissues[g].add(tissue)

    conserved_genes = [g for g, c in gene_counter.items() if c >= min_shared_tissues]

    # 如果太少，就降到 2 个组织共享
    if len(conserved_genes) < 10 and min_shared_tissues > 2:
        conserved_genes = [g for g, c in gene_counter.items() if c >= 2]

    conserved_genes = sorted(conserved_genes, key=lambda g: (gene_counter[g], g), reverse=True)

    meta = {
        g: {
            "shared_tissues": gene_counter[g],
            "tissues": sorted(list(gene_to_tissues[g]))
        }
        for g in conserved_genes
    }

    return conserved_genes, meta


# =========================================================
# 4) STRING PPI 网络
# =========================================================
def query_string_network(genes, species=10090, score_threshold=700):
    genes = [g for g in genes if isinstance(g, str) and g.strip()]
    if len(genes) < 2:
        return pd.DataFrame()

    print(f"\n🌐 正在查询 STRING：基因数 = {len(genes)}")
    url = "https://string-db.org/api/tsv/network"
    params = {
        "identifiers": "%0d".join(genes),
        "species": species,
        "required_score": score_threshold
    }

    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    edges_df = pd.read_csv(StringIO(r.text), sep="\t")
    return edges_df


def build_ppi_graph(edges_df, gene_list):
    G = nx.Graph()
    for g in gene_list:
        G.add_node(g)

    if edges_df is None or edges_df.empty:
        return G

    col_a = "preferredName_A" if "preferredName_A" in edges_df.columns else edges_df.columns[0]
    col_b = "preferredName_B" if "preferredName_B" in edges_df.columns else edges_df.columns[1]
    col_score = "score" if "score" in edges_df.columns else None

    for _, row in edges_df.iterrows():
        a = str(row[col_a]).strip().upper()
        b = str(row[col_b]).strip().upper()
        if not a or not b or a == b:
            continue
        score = float(row[col_score]) if col_score and pd.notna(row[col_score]) else 0.0
        G.add_edge(a, b, weight=score)

    return G


def plot_ppi_only(conserved_genes, conserved_meta, outpath="Figure6C_PPI.png", score_threshold=700):
    """
    6C：只画 PPI 网络，不再画 GO 富集条形图
    节点颜色 = 共享组织数
    节点大小 = degree
    所有节点都标注基因名
    """
    if len(conserved_genes) < 2:
        print("⚠️ 保守基因太少，无法绘制 PPI。")
        return None, None

    edges_df = query_string_network(conserved_genes, species=10090, score_threshold=score_threshold)
    G = build_ppi_graph(edges_df, conserved_genes)

    if G.number_of_edges() == 0:
        print("⚠️ 没有得到任何 STRING 互作边。")
        return None, None

    # 只保留最大连通分量
    largest_cc = max(nx.connected_components(G), key=len)
    G = G.subgraph(largest_cc).copy()

    degree_dict = dict(G.degree())
    if len(degree_dict) == 0:
        print("⚠️ 网络为空，无法绘图。")
        return None, None

    shared_count = {g: conserved_meta.get(g, {}).get("shared_tissues", 1) for g in G.nodes()}
    node_values = [shared_count.get(n, 1) for n in G.nodes()]

    vmin = 2
    vmax = 4

    norm = Normalize(vmin=vmin, vmax=vmax)

    # 更论文风的配色（低值浅蓝 → 高值深蓝，更克制）
    cmap = plt.cm.Blues

    node_sizes = [450 + degree_dict.get(n, 0) * 220 for n in G.nodes()]
    node_colors = [cmap(norm(shared_count.get(n, 1))) for n in G.nodes()]

    # 画图
    plt.rcParams["font.sans-serif"] = ["Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(11, 9))
    pos = nx.spring_layout(G, seed=42, k=0.85)

    nodes = nx.draw_networkx_nodes(
        G, pos,
        ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="black",
        linewidths=1.8,
        alpha=0.95
    )

    nx.draw_networkx_edges(
        G, pos,
        ax=ax,
        width=[max(G[u][v].get("weight", 0) / 300, 0.6) for u, v in G.edges()],
        alpha=0.35,
        edge_color="grey"
    )

    # 所有节点都标注基因名，自动切换黑/白字体
    for gene, (x, y) in pos.items():
        rgba = cmap(norm(shared_count.get(gene, 1)))
        r, g, b, _ = rgba
        luminance = 0.299 * r + 0.587 * g + 0.114 * b

        # 深色节点用白字，浅色节点用黑字
        ax.text(
            x, y, gene,
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
            color="black",
            zorder=10,
            # path_effects=[pe.withStroke(linewidth=2.5, foreground="white")]
        )

    ax.set_title("")
    fig.suptitle(
        "C: PPI network of representative conserved hub genes",
        x=0.07,
        ha="left",
        fontsize=20,
        fontweight="bold"
    )
    ax.axis("off")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Shared tissue count", rotation=90)
    cbar.set_ticks([2, 3, 4])

    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Figure 6C 已保存：{outpath}")

    hub_table = pd.DataFrame([
        {
            "Gene": g,
            "Degree": degree_dict.get(g, 0),
            "Shared_tissues": shared_count.get(g, 1)
        }
        for g in G.nodes()
    ]).sort_values(["Degree", "Shared_tissues"], ascending=False)

    return G, hub_table


# =========================================================
# 7) 主流程
# =========================================================
if __name__ == "__main__":
    # 6B：UpSet
    plot_upset_for_tissues(tissue_gene_sets, outpath="Figure6B_UpSet_new.png")

    # 6C：保守关键基因
    conserved_genes, conserved_meta = get_conserved_genes(tissue_gene_sets, min_shared_tissues=3)

    print("\n【6C】保守关键基因列表：")
    print(conserved_genes)
    print("\n前10个基因及共享组织数：")
    for g in conserved_genes[:10]:
        print(g, conserved_meta[g])

    conserved_df = pd.DataFrame([
        {
            "Gene": g,
            "Shared_tissues": conserved_meta[g]["shared_tissues"],
            "Tissues": ";".join(conserved_meta[g]["tissues"])
        }
        for g in conserved_genes
    ])
    conserved_df.to_csv("Figure6_conserved_genes_new.csv", index=False, encoding="utf-8-sig")

    # 6C：PPI + 功能注释
    G, hub_table = plot_ppi_only(
        conserved_genes=conserved_genes,
        conserved_meta=conserved_meta,
        outpath="Figure6C_PPI_new.png",
        score_threshold=700
    )

    if hub_table is not None:
        hub_table.to_csv("Figure6C_hub_table_new.csv", index=False, encoding="utf-8-sig")
        print(hub_table.head(15).to_string(index=False))

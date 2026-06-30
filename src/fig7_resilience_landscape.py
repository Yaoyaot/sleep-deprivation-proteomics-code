import os
import re
import pickle
import sys
from io import StringIO
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import requests
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
from matplotlib.transforms import ScaledTranslation
from matplotlib.cm import ScalarMappable
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D


# =========================
# 工具函数
# =========================
def patch_numpy_pickle_aliases():
    import numpy.core as npc
    sys.modules.setdefault("numpy._core", npc)
    for name in ["multiarray", "numeric", "umath", "fromnumeric", "shape_base"]:
        mod_name = f"numpy.core.{name}"
        if mod_name in sys.modules:
            sys.modules.setdefault(f"numpy._core.{name}", sys.modules[mod_name])


def normalize_text(x):
    return re.sub(r'[^a-z0-9]+', '', str(x).strip().lower())

def strip_go_id(term):
    """
    去掉通路名后面的 GO 编号，例如：
    protein targeting to ER (GO:0045047)
    -> protein targeting to ER
    """
    s = str(term).strip()
    s = re.sub(r"\s*\(GO:\d+\)$", "", s)
    return s

def shorten_term(term, max_len=80):
    term = strip_go_id(term)
    return term if len(term) <= max_len else term[:max_len] + "..."

def load_data_and_classify(scores_csv="results_scores_new.csv", rank_csv="final_ranking_bootstrap_new.csv"):
    scores_df = pd.read_csv(scores_csv)
    rank_df = pd.read_csv(rank_csv)

    scores_df["Tissue"] = scores_df["Tissue"].astype(str).str.strip()
    rank_df["Tissue"] = rank_df["Tissue"].astype(str).str.strip()

    slope = rank_df["Trajectory_Slope"].astype(float)
    q_low = slope.quantile(0.33)
    q_high = slope.quantile(0.67)

    def categorize(x):
        if x <= q_low:
            return "Resilient"
        elif x >= q_high:
            return "Deteriorating"
        else:
            return "Stable"

    # Figure 7 intentionally uses slope tertiles, not the Figure 2D epsilon rule.
    rank_df["Category"] = rank_df["Trajectory_Slope"].apply(categorize)
    return scores_df, rank_df

def find_cache_file(cache_dir, tissue):
    target = normalize_text(tissue)
    for fn in os.listdir(cache_dir):
        if not fn.lower().endswith(".pkl"):
            continue
        if "gsea_results_cache" not in fn.lower():
            continue
        base = fn.replace("gsea_results_cache_", "").replace(".pkl", "")
        if normalize_text(base) == target:
            return os.path.join(cache_dir, fn)
    return None

def load_gsea_caches(tissues, cache_dir="."):
    global_results = {}
    for tissue in tissues:
        cache_file = find_cache_file(cache_dir, tissue)
        if cache_file and os.path.exists(cache_file):
            with open(cache_file, "rb") as f:
                global_results[tissue] = pickle.load(f)
            print(f"✅ 已加载缓存：{cache_file}")
        else:
            print(f"⚠️ 未找到缓存：{tissue}")
    return global_results


# =========================================================
# 7A. 组织间扰动同步性网络
# =========================================================
def plot_7A_synchrony_network(scores_df, rank_df, ax, sync_threshold=0.55):
    time_order = ["A", "B", "C", "D", "E"]

    pivot = scores_df.pivot_table(
        index="Timepoint",
        columns="Tissue",
        values="Total_Score",
        aggfunc="mean"
    ).reindex(time_order)

    pivot = pivot.interpolate(axis=0, limit_direction="both")

    # 只保留你指定的 6 个组织
    selected_tissues = rank_df["Tissue"].tolist()
    pivot = pivot[[t for t in selected_tissues if t in pivot.columns]]

    corr_matrix = pivot.corr(method="spearman", min_periods=3)

    G = nx.Graph()
    for tissue in pivot.columns:
        G.add_node(tissue)

    for i in range(len(pivot.columns)):
        for j in range(i + 1, len(pivot.columns)):
            t1, t2 = pivot.columns[i], pivot.columns[j]
            corr = corr_matrix.loc[t1, t2]
            if pd.notna(corr) and corr >= sync_threshold:
                G.add_edge(t1, t2, weight=float(corr))

    pos = nx.circular_layout(G, scale=0.75)

    cat_map = rank_df.set_index("Tissue")["Category"].to_dict()
    color_map = {
        "Resilient": "#00A087",
        "Stable": "#4DBBD5",
        "Deteriorating": "#E64B35"
    }
    node_colors = [color_map.get(cat_map.get(n, "Stable"), "#4DBBD5") for n in G.nodes()]
    node_sizes = [2100 for _ in G.nodes()]

    edges = list(G.edges())
    edge_widths = [max(G[u][v]["weight"] * 6, 1.0) for u, v in edges]

    nx.draw_networkx_edges(
        G, pos, ax=ax,
        width=edge_widths,
        edge_color="#666666",
        alpha=0.55,
        connectionstyle="arc3,rad=0.18"
    )

    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="white",
        linewidths=2
    )

    for tissue, (x, y) in pos.items():
        ax.text(
            x, y, tissue,
            ha="center", va="center",
            fontsize=10,
            fontweight="bold",
            color="black",
            zorder=10,
            # path_effects=[pe.withStroke(linewidth=2.5, foreground="white")]
        )

    ax.set_title(
        f"A: Inter-organ perturbation synchrony\n(Spearman correlation ≥ {sync_threshold}; slope-tertile classes)",
        fontsize=14, fontweight="bold", loc="left", x=0.07
    )
    ax.axis("off")

    legend_handles = [
        mpatches.Patch(color=color_map["Resilient"], label="Resilient"),
        mpatches.Patch(color=color_map["Stable"], label="Stable"),
        mpatches.Patch(color=color_map["Deteriorating"], label="Deteriorating")
    ]
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)


    return corr_matrix, G


# =========================================================
# 7B. 恶化型 vs 恢复型通路对比
# =========================================================
def collect_late_stage_pathway_records(global_results, rank_df, late_timepoints=("D", "E"), fdr_cutoff=0.25):
    cat_map = rank_df.set_index("Tissue")["Category"].to_dict()
    slope_map = rank_df.set_index("Tissue")["Trajectory_Slope"].to_dict()

    records = []

    for tissue, temporal_results in global_results.items():
        if tissue not in cat_map:
            continue

        category = cat_map[tissue]
        slope = float(slope_map.get(tissue, np.nan))

        for tp in late_timepoints:
            if tp not in temporal_results:
                continue

            df = temporal_results[tp].copy()
            if df is None or df.empty:
                continue

            if "FDR q-val" in df.columns:
                sig = df[df["FDR q-val"] < fdr_cutoff].copy()
            else:
                sig = pd.DataFrame()

            if sig.empty:
                tmp = df.copy()
                tmp["abs_NES"] = pd.to_numeric(tmp["NES"], errors="coerce").abs()
                sig = tmp.sort_values("abs_NES", ascending=False).head(10)

            for _, row in sig.iterrows():
                term = strip_go_id(row.get("Term", ""))
                nes = pd.to_numeric(row.get("NES", np.nan), errors="coerce")
                fdr = pd.to_numeric(row.get("FDR q-val", np.nan), errors="coerce")

                if term == "" or pd.isna(nes):
                    continue

                records.append({
                    "Tissue": tissue,
                    "Category": category,
                    "Slope": slope,
                    "Timepoint": tp,
                    "Pathway": term,
                    "NES": float(nes),
                    "FDR": float(fdr) if not pd.isna(fdr) else np.nan
                })

    return pd.DataFrame(records)

def build_pathway_contrast_table(records_df):
    if records_df.empty:
        return pd.DataFrame()

    agg = records_df.groupby(["Category", "Pathway"], as_index=False).agg(
        NES=("NES", "mean"),
        FDR=("FDR", "min"),
        n_tissues=("Tissue", "nunique")
    )

    pivot = agg.pivot(index="Pathway", columns="Category", values="NES")

    if "Deteriorating" not in pivot.columns or "Resilient" not in pivot.columns:
        return pd.DataFrame()

    pivot = pivot.dropna(subset=["Deteriorating", "Resilient"], how="any").copy()
    if pivot.empty:
        return pd.DataFrame()

    pivot["Diff"] = pivot["Deteriorating"] - pivot["Resilient"]
    return pivot.sort_values("Diff", ascending=False)

def plot_7B_tornado(contrast_df, ax, top_each_side=5):
    if contrast_df is None or contrast_df.empty:
        ax.text(0.5, 0.5, "No pathway contrast available", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return pd.DataFrame()

    top_pos = contrast_df.sort_values("Diff", ascending=False).head(top_each_side)
    top_neg = contrast_df.sort_values("Diff", ascending=True).head(top_each_side)

    plot_df = pd.concat([top_pos, top_neg], axis=0)
    plot_df = plot_df[~plot_df.index.duplicated(keep="first")].copy()
    plot_df = plot_df.sort_values("Diff", ascending=True)

    y = np.arange(len(plot_df))

    colors = np.where(plot_df["Diff"] >= 0, "#E64B35", "#00A087")
    ax.barh(y, plot_df["Diff"], color=colors, height=0.58)
    ax.axvline(0, color="black", linewidth=1)

    labels = [shorten_term(p, max_len=48) for p in plot_df.index.tolist()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Mean NES difference (Deteriorating - Resilient)")
    ax.set_title(
        "B: Pathway contrast between slope-tertile classes",
        fontsize=14,
        fontweight="bold",
        loc="left",
        pad=18
    )
    max_abs = np.nanmax(np.abs(plot_df["Diff"])) if len(plot_df) else 1
    ax.set_xlim(-max_abs * 1.18, max_abs * 1.18)
    legend_handles = [
        mpatches.Patch(color="#E64B35", label="Higher in Deteriorating"),
        mpatches.Patch(color="#00A087", label="Higher in Resilient")
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=False, fontsize=9)

    return plot_df


# =========================================================
# 7C. 抗扰动能力与通路关系
# =========================================================
def build_7c_dotplot_dataframe(records_df, rank_df, selected_pathways):
    if records_df.empty or not selected_pathways:
        return pd.DataFrame()

    rank_order = rank_df.sort_values("Trajectory_Slope")["Tissue"].tolist()
    sub = records_df[records_df["Pathway"].isin(selected_pathways)].copy()
    if sub.empty:
        return pd.DataFrame()

    agg = sub.groupby(["Tissue", "Category", "Slope", "Pathway"], as_index=False).agg(
        NES=("NES", "mean"),
        FDR=("FDR", "min"),
        n_tp=("Timepoint", "nunique")
    )

    agg["Tissue"] = pd.Categorical(agg["Tissue"], categories=rank_order, ordered=True)
    agg = agg.sort_values(["Pathway", "Tissue"]).copy()
    return agg

def size_transform(fdr):
    score = -np.log10(fdr + 1e-10)
    if score < 1:
        return 2
    elif score < 2:
        return 4
    elif score < 3:
        return 6
    else:
        return 8

def plot_7C_resilience_pathway_dotplot(dot_df, rank_df, ax, tissue_order):
    if dot_df is None or dot_df.empty:
        ax.text(0.5, 0.5, "No resilience-pathway dotplot available",
                ha="center", va="center", fontsize=12)
        ax.axis("off")
        return

    plot_df = dot_df.copy()

    # 去掉 GO 编号
    plot_df["Pathway"] = plot_df["Pathway"].astype(str).apply(strip_go_id)

    # 固定组织顺序
    plot_df["Tissue"] = pd.Categorical(plot_df["Tissue"], categories=tissue_order, ordered=True)

    # 排路径顺序
    pathway_order = plot_df.groupby("Pathway")["NES"].mean().sort_values().index.tolist()
    plot_df["Pathway"] = pd.Categorical(plot_df["Pathway"], categories=pathway_order, ordered=True)
    plot_df = plot_df.sort_values(["Pathway", "Tissue"]).copy()

    # x 轴改成数值位置，并压缩组织点阵的视觉展开，使 7C 与上方 7A+7B 的宽度更协调。
    x_step = 1.0
    tissue_to_x = {t: i * x_step for i, t in enumerate(tissue_order)}
    plot_df["x_pos"] = plot_df["Tissue"].map(tissue_to_x)

    # 颜色映射：NES
    vmax = np.nanmax(np.abs(plot_df["NES"])) if not plot_df.empty else 1
    if vmax == 0:
        vmax = 1
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cmap = sns.color_palette("vlag", as_cmap=True)

    # 大小映射：FDR -> 3档或连续拉伸都行，这里用连续但拉开范围
    size_raw = -np.log10(plot_df["FDR"].astype(float).clip(lower=1e-300))
    plot_df["size_score"] = np.interp(size_raw, (size_raw.min(), size_raw.max() + 1e-9), (40, 220))

    # 画点：不要让 seaborn 自动生成混合图例
    sns.scatterplot(
        data=plot_df,
        x="x_pos",
        y="Pathway",
        size="size_score",
        hue="NES",
        palette=cmap,
        hue_norm=norm,
        sizes=(40, 220),
        edgecolor="black",
        linewidth=0.8,
        ax=ax,
        legend=False
    )

    # 固定 x 轴：所有纳入组织都显示出来，标签统一黑色
    tick_positions = [i * x_step for i in range(len(tissue_order))]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tissue_order, rotation=25, ha="right", fontsize=9)
    ax.set_xlim(-0.22 * x_step, (len(tissue_order) - 1 + 0.22) * x_step)

    for tick in ax.get_xticklabels():
        tick.set_color("black")
        tick.set_transform(
            tick.get_transform() + ScaledTranslation(18 / 72, 0, ax.figure.dpi_scale_trans)
        )

    ax.set_title(
        "C: Pathway activity across tissues ordered by trajectory slope",
        fontsize=14,
        fontweight="bold",
        loc="left",
        pad=12
    )
    ax.set_xlabel("Tissues ordered from resilient to deteriorating")
    ax.set_ylabel("")

    # 颜色图例：单独 colorbar
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.025, pad=0.015)
    cbar.set_label("NES", rotation=90)

    # 大小图例：手工做 3 档，避免重叠
    size_handles = [
        Line2D([0], [0], marker='o', color='w', label='Low FDR',
               markerfacecolor='gray', markersize=6, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='Medium FDR',
               markerfacecolor='gray', markersize=10, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='High FDR',
               markerfacecolor='gray', markersize=14, markeredgecolor='black'),
    ]
    ax.legend(
        handles=size_handles,
        title="FDR strength",
        bbox_to_anchor=(1.055, 1),
        loc="upper left",
        frameon=False
    )

    # Slightly narrow the dotplot panel so tissue columns are visually less spread out,
    # while keeping the in-panel side padding tight.
    pos = ax.get_position()
    new_width = pos.width * 0.65
    new_left = pos.x0 + (pos.width - new_width) / 2 + 0.045
    ax.set_position([new_left, pos.y0, new_width, pos.height])

    cbar_pos = cbar.ax.get_position()
    cbar_gap = 0.008
    cbar.ax.set_position([new_left + new_width + cbar_gap, cbar_pos.y0, cbar_pos.width, cbar_pos.height])

# =========================================================
# 主流程
# =========================================================
def plot_figure7(
    scores_csv="results_scores_new.csv",
    rank_csv="final_ranking_bootstrap_new.csv",
    out_prefix="Figure_7_Resilience_Landscape_bootstrap_new",
    table_suffix="_bootstrap_new"
):
    print("正在构建 Figure 7 ...")
    patch_numpy_pickle_aliases()

    scores_df, rank_df = load_data_and_classify(scores_csv=scores_csv, rank_csv=rank_csv)

    # 全局分析纳入全部 9 个组织；Figure 7 仍按 Trajectory_Slope 三分位定义响应类别。
    selected_tissues = [
        "Intestine", "Hippocampus", "Cerebral cortex", "Heart", "Lung",
        "Brown fat", "Colon", "Liver", "Kidney"
    ]

    # 统一名称并筛选
    scores_df["Tissue_norm"] = scores_df["Tissue"].astype(str).apply(normalize_text)
    rank_df["Tissue_norm"] = rank_df["Tissue"].astype(str).apply(normalize_text)
    selected_norm = {normalize_text(t) for t in selected_tissues}

    scores_df = scores_df[scores_df["Tissue_norm"].isin(selected_norm)].copy()
    rank_df = rank_df[rank_df["Tissue_norm"].isin(selected_norm)].copy()

    # 按你指定的顺序重排
    canonical_map = {normalize_text(t): t for t in selected_tissues}
    scores_df["Tissue"] = scores_df["Tissue"].map(lambda x: canonical_map.get(normalize_text(x), x))
    rank_df["Tissue"] = rank_df["Tissue"].map(lambda x: canonical_map.get(normalize_text(x), x))

    rank_df = rank_df.set_index("Tissue").loc[selected_tissues].reset_index()

    # 加载全部 9 个组织的 GSEA 缓存
    global_results = load_gsea_caches(selected_tissues, cache_dir=".")
    if len(global_results) == 0:
        raise RuntimeError("没有加载到任何 GSEA 缓存，请检查 gsea_results_cache_{tissue}.pkl 文件名。")

    records_df = collect_late_stage_pathway_records(
        global_results=global_results,
        rank_df=rank_df,
        late_timepoints=("D", "E"),
        fdr_cutoff=0.25
    )
    records_df.to_csv(f"Figure7_late_stage_pathway_records{table_suffix}.csv", index=False, encoding="utf-8-sig")

    contrast_df = build_pathway_contrast_table(records_df)
    contrast_df.to_csv(f"Figure7B_pathway_contrast_table{table_suffix}.csv", encoding="utf-8-sig")

    selected_pathways = []
    if not contrast_df.empty:
        top_each_side = 5
        top_pos = contrast_df.sort_values("Diff", ascending=False).head(top_each_side)
        top_neg = contrast_df.sort_values("Diff", ascending=True).head(top_each_side)
        selected_pathways = list(pd.Index(top_pos.index.tolist() + top_neg.index.tolist()).unique())

    dot_df = build_7c_dotplot_dataframe(records_df, rank_df, selected_pathways)
    if not dot_df.empty:
        dot_df.to_csv(f"Figure7C_dotplot_data{table_suffix}.csv", index=False, encoding="utf-8-sig")

    tissue_order_by_slope = rank_df.sort_values("Trajectory_Slope")["Tissue"].tolist()

    # 画图版式：上排 A/B 保持适度间距，下排 C 通过组织间距匹配整体横向宽度。
    plt.rcParams["font.sans-serif"] = ["Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(24, 14.5))
    gs = GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.08, 1.0],
        height_ratios=[1.0, 1.15],
        wspace=0.64,
        hspace=0.42
    )
    fig.subplots_adjust(left=0.08, right=0.92, top=0.94, bottom=0.09, wspace=0.64, hspace=0.42)

    ax7a = fig.add_subplot(gs[0, 0])
    plot_7A_synchrony_network(scores_df, rank_df, ax7a, sync_threshold=0.4)

    ax7b = fig.add_subplot(gs[0, 1])
    plot_df_7b = plot_7B_tornado(contrast_df, ax7b, top_each_side=5)

    ax7c = fig.add_subplot(gs[1, :])
    plot_7C_resilience_pathway_dotplot(dot_df, rank_df, ax7c, tissue_order=tissue_order_by_slope)

    fig.suptitle("Tissue trajectory-slope landscape and pathway divergence",
                 fontsize=20, fontweight="bold", y=0.995)
    plt.savefig(f"{out_prefix}.pdf", dpi=300, bbox_inches="tight")
    plt.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight")

    print("Figure 7 已成功保存。")


if __name__ == "__main__":
    plot_figure7()

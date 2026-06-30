import math

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import pdist


def _format_tissue_names(series):
    return series.astype(str).str.capitalize()


def draw_panel_a(ax, ranking_df):
    df = ranking_df.sort_values("Comprehensive_Severity_Score", ascending=False).reset_index(drop=True)
    df["Tissue"] = _format_tissue_names(df["Tissue"])

    cmap = plt.get_cmap("coolwarm")
    norm = mcolors.TwoSlopeNorm(
        vmin=df["Comprehensive_Severity_Score"].min() * 0.8,
        vcenter=0.3,
        vmax=df["Comprehensive_Severity_Score"].max() * 1.05,
    )
    colors = [cmap(norm(v)) for v in df["Comprehensive_Severity_Score"]]

    bars = ax.bar(
        df["Tissue"],
        df["Comprehensive_Severity_Score"],
        color=colors,
        edgecolor="black",
        linewidth=1.0,
        width=0.62,
    )
    ax.set_title("A: Global Proteomic Perturbation Ranking by EWM-TOPSIS", loc="left", fontsize=15, fontweight="bold")
    ax.set_ylabel("Comprehensive Severity Score", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylim(0, df["Comprehensive_Severity_Score"].max() * 1.22)
    ax.tick_params(axis="x", rotation=42, labelsize=12)
    ax.tick_params(axis="y", labelsize=10)
    sns.despine(ax=ax)


def draw_panel_b(fig, subplot_spec, ranking_df):
    df = ranking_df.sort_values("Comprehensive_Severity_Score", ascending=False).reset_index(drop=True)
    df["Tissue"] = _format_tissue_names(df["Tissue"])

    metrics = ["TIRP_Score", "Trajectory_Slope", "Abs_Balance", "Comprehensive_Severity_Score"]
    display_names = ["TIRP", "Slope", "Balance", "Severity"]
    df_norm = df.copy()
    for metric in metrics:
        min_val = df[metric].min()
        max_val = df[metric].max()
        df_norm[metric] = 0.05 + 0.95 * (df[metric] - min_val) / (max_val - min_val + 1e-8)

    cmap = plt.get_cmap("coolwarm")
    norm_color = mcolors.TwoSlopeNorm(
        vmin=df["Comprehensive_Severity_Score"].min() * 0.8,
        vcenter=0.3,
        vmax=df["Comprehensive_Severity_Score"].max() * 1.05,
    )
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    sub = GridSpecFromSubplotSpec(4, 3, subplot_spec=subplot_spec, height_ratios=[0.2, 1, 1, 1], hspace=1.5, wspace=0.38)
    title_ax = fig.add_subplot(sub[0, :])
    title_ax.axis("off")
    title_ax.text(
        0,
        2.35,
        "B: Multi-dimensional Perturbation Signatures by Organ",
        fontsize=15,
        fontweight="bold",
        va="top",
        clip_on=False,
    )

    for i, row in df_norm.iterrows():
        ax = fig.add_subplot(sub[i // 3 + 1, i % 3], polar=True)
        values = row[metrics].tolist()
        values += values[:1]
        color = cmap(norm_color(df.loc[i, "Comprehensive_Severity_Score"]))

        ax.plot(angles, values, color=color, linewidth=1.6)
        ax.fill(angles, values, color=color, alpha=0.35)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(display_names, fontsize=7.5, fontweight="bold")
        ax.set_yticklabels([])
        ax.set_ylim(0, 1.1)
        ax.grid(color="#E0E0E0", linestyle="--", linewidth=0.7)
        ax.spines["polar"].set_color("#CCCCCC")
        ax.set_title(row["Tissue"], fontsize=10, fontweight="bold", pad=10)


def draw_panel_c(fig, subplot_spec, scores_df):
    pivot = scores_df.pivot(index="Tissue", columns="Timepoint", values="Total_Score")
    time_order = ["A", "B", "C", "D", "E"]
    time_labels = ["Day 1", "Day 2", "Day 3", "Day 5", "Day 7"]
    pivot = pivot.reindex(columns=time_order)
    pivot_clean = pivot.interpolate(axis=1).fillna(pivot.mean().mean())
    pivot_clean.index = pivot_clean.index.astype(str).str.capitalize()

    row_linkage = linkage(pdist(pivot_clean.values), method="average")
    row_order = leaves_list(row_linkage)
    ordered = pivot_clean.iloc[row_order]

    sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=subplot_spec, width_ratios=[0.3, 1], wspace=0.02)
    ax_den = fig.add_subplot(sub[0, 0])
    ax_heat = fig.add_subplot(sub[0, 1])

    dendrogram(row_linkage, orientation="left", ax=ax_den, no_labels=True, color_threshold=0, above_threshold_color="#555555")
    ax_den.invert_yaxis()
    x0, x1 = ax_den.get_xlim()
    x_span = x1 - x0
    label_x = x1 + x_span * 0.02
    organ_x = x0 - x_span * 0.02
    ax_den.text(organ_x, 45, "Organ", rotation=90, ha="center", va="center", fontweight="bold", fontsize=12)
    for y_pos, tissue in zip(np.arange(len(ordered)) * 10 + 5, ordered.index):
        ax_den.text(
            label_x,
            y_pos,
            tissue,
            ha="right",
            va="center",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.95, "pad": 2.8},
            clip_on=False,
            zorder=10,
        )
    ax_den.axis("off")

    sns.heatmap(
        ordered,
        cmap=sns.color_palette("rocket_r", as_cmap=True),
        linewidths=1.0,
        linecolor="white",
        ax=ax_heat,
        cbar_kws={"label": "Total Perturbation Score (log2)", "shrink": 0.8},
    )
    ax_heat.set_title("C: Spatiotemporal Clustering of Systemic Perturbation", loc="left", fontsize=15, fontweight="bold", pad=12)
    ax_heat.set_xticklabels(time_labels, rotation=0, fontsize=10)
    ax_heat.set_yticks([])
    ax_heat.tick_params(axis="y", left=False, labelleft=False, length=0)
    ax_heat.set_xlabel("Time under Sleep Deprivation", fontweight="bold", fontsize=12)
    ax_heat.set_ylabel("")


def draw_panel_d(ax, ranking_df):
    df = ranking_df.copy()
    df["Tissue"] = _format_tissue_names(df["Tissue"])
    epsilon = df["Trajectory_Slope"].std() * 0.2
    severity_threshold = df["Comprehensive_Severity_Score"].median()

    def categorize(row):
        if abs(row["Trajectory_Slope"]) <= epsilon:
            return "Stable"
        if row["Trajectory_Slope"] > epsilon:
            return "Deteriorating"
        return "Resilient"

    df["Category"] = df.apply(categorize, axis=1)
    palette = {"Deteriorating": "#E64B35", "Resilient": "#00A087", "Stable": "#3C5488"}
    x_max = df["Comprehensive_Severity_Score"].max() * 1.16
    y_limit = max(abs(df["Trajectory_Slope"].min()), abs(df["Trajectory_Slope"].max())) * 1.42

    ax.axhspan(epsilon, y_limit, color="#FEE0D2", alpha=0.18)
    ax.axhspan(-y_limit, -epsilon, color="#E5F5E0", alpha=0.18)
    ax.axhspan(-epsilon, epsilon, color="#F7F7F7", alpha=0.65)
    sns.scatterplot(
        data=df,
        x="Comprehensive_Severity_Score",
        y="Trajectory_Slope",
        hue="Category",
        palette=palette,
        size="TIRP_Score",
        sizes=(90, 520),
        alpha=0.88,
        edgecolor="black",
        linewidth=1.0,
        ax=ax,
        legend=False,
        zorder=5,
    )
    ax.axvline(severity_threshold, color="grey", linestyle="--", linewidth=1.0, alpha=0.6, zorder=1)
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8, alpha=0.35, zorder=1)
    ax.text(severity_threshold, y_limit * 0.88, " Median Severity", fontsize=8, color="grey")

    for _, row in df.iterrows():
        ax.text(
            row["Comprehensive_Severity_Score"],
            row["Trajectory_Slope"] + y_limit * 0.055,
            row["Tissue"],
            fontsize=8.5,
            fontweight="bold",
            ha="center",
        )

    legend_elements = [
        Line2D([0], [0], marker="o", color="w", label="Deteriorating", markerfacecolor=palette["Deteriorating"], markersize=8, markeredgecolor="black"),
        Line2D([0], [0], marker="o", color="w", label="Resilient", markerfacecolor=palette["Resilient"], markersize=8, markeredgecolor="black"),
        Line2D([0], [0], marker="o", color="w", label="Stable", markerfacecolor=palette["Stable"], markersize=8, markeredgecolor="black"),
        Patch(facecolor="#D3D3D3", edgecolor="none", alpha=0.6, label="Stable Transition Zone"),
    ]
    ax.legend(handles=legend_elements, title="Response Phenotypes", loc="upper right", fontsize=8, title_fontsize=9, frameon=True)
    ax.set_title("D: Slope-threshold Archetypes of Organ-specific Responses", loc="left", fontsize=15, fontweight="bold", pad=11)
    ax.set_xlabel("Comprehensive Severity Score (Magnitude)", fontweight="bold", fontsize=12)
    ax.set_ylabel("Trajectory Slope (Temporal Directionality)", fontweight="bold", fontsize=12)
    ax.set_xlim(0, x_max)
    ax.set_ylim(-y_limit, y_limit)
    sns.despine(ax=ax)


def plot_figure2_combined(rank_csv="final_ranking_bootstrap_new.csv", scores_csv="results_scores_new.csv",
                          out_prefix="Figure_2_combined_bootstrap_new"):
    plt.rcParams["font.sans-serif"] = ["Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="white", context="paper")

    ranking_df = pd.read_csv(rank_csv)
    scores_df = pd.read_csv(scores_csv)

    fig = plt.figure(figsize=(18, 16), dpi=300)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.08], height_ratios=[1.0, 1.0], wspace=0.24, hspace=0.34)

    ax_a = fig.add_subplot(gs[0, 0])
    draw_panel_a(ax_a, ranking_df)
    draw_panel_b(fig, gs[0, 1], ranking_df)
    draw_panel_c(fig, gs[1, 0], scores_df)
    ax_d = fig.add_subplot(gs[1, 1])
    draw_panel_d(ax_d, ranking_df)

    fig.suptitle("Multi-dimensional ranking and response archetypes of organ perturbation", fontsize=20, fontweight="bold", y=0.995)
    fig.subplots_adjust(top=0.94, bottom=0.05, left=0.06, right=0.96)
    fig.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_prefix}.pdf", dpi=300, bbox_inches="tight")
    print(f"Figure 2 combined saved: {out_prefix}.png/.pdf")


if __name__ == "__main__":
    plot_figure2_combined()

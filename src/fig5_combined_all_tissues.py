import os
import pickle
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.stats import median_abs_deviation

from data_preprocessing_scoring import build_dataset_registry
from fig5_component_plots import get_data_driven_top_pathways


def patch_numpy_pickle_aliases():
    import numpy.core as npc

    sys.modules["numpy._core"] = npc
    for name in ["multiarray", "numeric", "fromnumeric", "umath", "_multiarray_umath"]:
        try:
            mod = __import__("numpy.core." + name, fromlist=["*"])
            sys.modules["numpy._core." + name] = mod
        except Exception:
            pass


def load_gsea_caches(tissues, cache_dir="."):
    patch_numpy_pickle_aliases()
    results = {}
    for tissue in tissues:
        path = os.path.join(cache_dir, f"gsea_results_cache_{tissue}.pkl")
        with open(path, "rb") as handle:
            results[tissue] = pickle.load(handle)
        for _, df in results[tissue].items():
            if "NES" in df.columns:
                df["NES"] = pd.to_numeric(df["NES"], errors="coerce")
            if "FDR q-val" in df.columns:
                df["FDR q-val"] = pd.to_numeric(df["FDR q-val"], errors="coerce")
    return results


def short_pathway(term, max_len=42):
    text = re.sub(r"\s*\(GO:\d+\)\s*$", "", str(term))
    return text[:max_len] + ("..." if len(text) > max_len else "")


def full_pathway_title(term):
    return str(term)


def format_tissue_label(tissue):
    text = str(tissue)
    return text[:1].upper() + text[1:]


def collect_5a_data(global_results, tissues, top_n=15):
    records = []
    for tissue in tissues:
        for tp, df in global_results.get(tissue, {}).items():
            sig_df = df[df["FDR q-val"] < 0.25]
            for _, row in sig_df.iterrows():
                records.append({"Pathway": row["Term"], "Tissue": tissue, "Timepoint": tp, "NES": row["NES"]})
    nes_df = pd.DataFrame(records)
    top_pathways = nes_df.groupby("Pathway")["NES"].apply(lambda x: x.abs().max()).sort_values(ascending=False).head(top_n).index
    return nes_df, top_pathways


def draw_5a(fig, subplot_spec, global_results, tissues):
    nes_df, top_pathways = collect_5a_data(global_results, tissues)
    sub = GridSpecFromSubplotSpec(2, len(tissues), subplot_spec=subplot_spec, height_ratios=[0.16, 1], hspace=0.03, wspace=0.04)
    title_ax = fig.add_subplot(sub[0, :])
    title_ax.axis("off")
    title_ax.text(0, 0.25, "A: Spatiotemporal Landscape of Core Pathways Across Organs", fontsize=16, fontweight="bold")

    cmap = sns.color_palette("vlag", as_cmap=True)
    for i, tissue in enumerate(tissues):
        ax = fig.add_subplot(sub[1, i])
        t_df = nes_df[nes_df["Tissue"] == tissue]
        pivot = t_df.pivot_table(index="Pathway", columns="Timepoint", values="NES", aggfunc="max")
        for tp in ["A", "B", "C", "D", "E"]:
            if tp not in pivot.columns:
                pivot[tp] = np.nan
        pivot = pivot.reindex(index=top_pathways, columns=["A", "B", "C", "D", "E"]).fillna(0)
        pivot.index = [short_pathway(p, 38) for p in pivot.index]
        sns.heatmap(
            pivot,
            cmap=cmap,
            center=0,
            vmin=-3,
            vmax=3,
            ax=ax,
            cbar=(i == len(tissues) - 1),
            cbar_kws={"label": "NES", "shrink": 0.7} if i == len(tissues) - 1 else None,
            linewidths=0.45,
            linecolor="white",
        )
        if i == len(tissues) - 1 and ax.collections and ax.collections[0].colorbar:
            cbar = ax.collections[0].colorbar
            cbar.ax.tick_params(labelsize=12)
            cbar.set_label("NES", fontsize=14)
        ax.set_title(format_tissue_label(tissue), fontsize=11, fontweight="bold")
        ax.set_xticklabels(["D1", "D2", "D3", "D5", "D7"], rotation=0, fontsize=12)
        ax.tick_params(axis="y", labelsize=11)
        ax.set_xlabel("")
        if i == 0:
            ax.set_ylabel("Top Global Pathways", fontsize=14, fontweight="bold")
        else:
            ax.set_ylabel("")
            ax.tick_params(left=False, labelleft=False)


def draw_5b(fig, subplot_spec, global_results, tissues):
    core_pathways = get_data_driven_top_pathways(global_results, top_n=4)
    sub = GridSpecFromSubplotSpec(4, 2, subplot_spec=subplot_spec, height_ratios=[0.14, 0.12, 1, 1], hspace=0.45, wspace=0.14)
    title_ax = fig.add_subplot(sub[0, :])
    title_ax.axis("off")
    title_ax.text(0, 0.25, "B: Divergent Organ Strategies in Core Biological Modules", fontsize=16, fontweight="bold")
    legend_ax = fig.add_subplot(sub[1, :])
    legend_ax.axis("off")

    color_map = {
        "intestine": "#E64B35",
        "Hippocampus": "#4DBBD5",
        "Cerebral cortex": "#3C5488",
        "heart": "#F39B7F",
        "lung": "#91D1C2",
        "Brown fat": "#8491B4",
        "colon": "#777777",
        "liver": "#B09C85",
        "kidney": "#BBBBBB",
    }
    legend_handles = None
    legend_labels = None
    for i, pathway in enumerate(core_pathways):
        ax = fig.add_subplot(sub[i // 2 + 2, i % 2])
        for tissue in tissues:
            y_vals = []
            for tp in ["A", "B", "C", "D", "E"]:
                df = global_results.get(tissue, {}).get(tp, pd.DataFrame())
                if df.empty:
                    y_vals.append(np.nan)
                    continue
                match = df[df["Term"].str.contains(pathway, case=False, regex=False)]
                if match.empty:
                    y_vals.append(np.nan)
                else:
                    y_vals.append(match.loc[match["NES"].abs().idxmax(), "NES"])
            is_main = tissue in ["intestine", "Hippocampus", "Cerebral cortex"]
            ax.plot(
                ["D1", "D2", "D3", "D5", "D7"],
                y_vals,
                marker="o" if is_main else None,
                linewidth=2.2 if is_main else 1.0,
                alpha=0.9 if is_main else 0.55,
                color=color_map.get(tissue, "black"),
                label=format_tissue_label(tissue) if i == 0 else None,
            )
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_title(full_pathway_title(pathway), fontsize=12.5, fontweight="bold", pad=10)
        ax.set_ylabel("NES", fontsize=13)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=12)
        if i == 0:
            legend_handles, legend_labels = ax.get_legend_handles_labels()
    if legend_handles:
        legend_ax.legend(legend_handles, legend_labels, loc="center right", ncol=5, frameon=False, fontsize=12.5)


def collect_5c_data(registry, tissues):
    hub_genes = ["RPL6", "RPL14", "RPL8", "RPL24", "RPL28", "RPS24", "RPL15", "RPL18A"]
    records = []
    for tissue in tissues:
        for tp in ["A", "B", "C", "D", "E"]:
            if tissue not in registry or tp not in registry[tissue]:
                continue
            content = registry[tissue][tp]
            df = content["data"]
            exp_cols, ctrl_cols = content["exp_cols"], content["ctrl_cols"]
            df_log2 = np.log2(df[exp_cols + ctrl_cols].replace(0, np.nan).astype(float))
            ctrl_data = df_log2[ctrl_cols].values
            exp_data = df_log2[exp_cols].values
            valid_mask = np.isfinite(ctrl_data).any(axis=1) & np.isfinite(exp_data).any(axis=1)
            robust_z = np.full(df.shape[0], np.nan, dtype=float)
            if np.any(valid_mask):
                ctrl_valid = ctrl_data[valid_mask]
                exp_valid = exp_data[valid_mask]
                mad_ctrl = median_abs_deviation(ctrl_valid, axis=1, scale="normal", nan_policy="omit")[:, np.newaxis]
                median_ctrl = np.nanmedian(ctrl_valid, axis=1, keepdims=True)
                mad_ctrl = np.where((~np.isfinite(mad_ctrl)) | (mad_ctrl == 0), 1e-4, mad_ctrl)
                z_scores = (exp_valid - median_ctrl) / (mad_ctrl + 1e-4)
                row_valid = np.isfinite(z_scores).any(axis=1)
                tmp = np.full(z_scores.shape[0], np.nan, dtype=float)
                if np.any(row_valid):
                    tmp[row_valid] = np.nanmean(z_scores[row_valid], axis=1)
                robust_z[valid_mask] = tmp
            df = df.copy()
            df["Robust_Z"] = robust_z
            for gene in hub_genes:
                match = df[df["Gene Name"].astype(str).str.upper() == gene]
                val = np.clip(match.iloc[0]["Robust_Z"], -4, 4) if not match.empty else np.nan
                records.append({"Tissue": tissue, "Timepoint": tp, "Gene": gene, "Z_Score": val})
    return pd.DataFrame(records), hub_genes


def draw_5c(fig, subplot_spec, registry, tissues):
    z_df, hub_genes = collect_5c_data(registry, tissues)
    sub = GridSpecFromSubplotSpec(2, len(tissues), subplot_spec=subplot_spec, height_ratios=[0.18, 1], hspace=0.03, wspace=0.04)
    title_ax = fig.add_subplot(sub[0, :])
    title_ax.axis("off")
    title_ax.text(0, 0.2, "C: Protein-level validation of data-driven hub markers", fontsize=16, fontweight="bold")

    cmap = sns.color_palette("vlag", as_cmap=True)
    for i, tissue in enumerate(tissues):
        ax = fig.add_subplot(sub[1, i])
        t_df = z_df[z_df["Tissue"] == tissue]
        pivot = t_df.pivot(index="Gene", columns="Timepoint", values="Z_Score").reindex(index=hub_genes, columns=["A", "B", "C", "D", "E"]).fillna(0)
        sns.heatmap(
            pivot,
            cmap=cmap,
            center=0,
            vmin=-4,
            vmax=4,
            ax=ax,
            cbar=(i == len(tissues) - 1),
            cbar_kws={"label": "Robust Z-score", "shrink": 0.8} if i == len(tissues) - 1 else None,
            linewidths=0.45,
            linecolor="white",
        )
        if i == len(tissues) - 1 and ax.collections and ax.collections[0].colorbar:
            cbar = ax.collections[0].colorbar
            cbar.ax.tick_params(labelsize=12)
            cbar.set_label("Robust Z-score", fontsize=14)
        ax.set_title(format_tissue_label(tissue), fontsize=11, fontweight="bold")
        ax.set_xticklabels(["1", "2", "3", "5", "7"], rotation=0, fontsize=12)
        ax.set_xlabel("Days", fontsize=13)
        ax.tick_params(axis="y", labelsize=12)
        if i == 0:
            ax.set_ylabel("Data-driven hub biomarkers", fontsize=14, fontweight="bold")
        else:
            ax.set_ylabel("")
            ax.tick_params(left=False, labelleft=False)


def plot_figure5_combined(out_prefix="Figure_5_combined_all_tissues_new"):
    plt.rcParams["font.sans-serif"] = ["Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="white", context="paper")

    tissues = ["intestine", "Hippocampus", "Cerebral cortex", "heart", "lung", "Brown fat", "colon", "liver", "kidney"]
    global_results = load_gsea_caches(tissues)
    registry = build_dataset_registry("./data/")

    fig = plt.figure(figsize=(24, 25), dpi=300)
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.25, 1.1, 0.82], hspace=0.09, top=0.955)
    draw_5a(fig, gs[0], global_results, tissues)
    draw_5b(fig, gs[1], global_results, tissues)
    draw_5c(fig, gs[2], registry, tissues)

    fig.suptitle("Spatiotemporal functional modules and hub protein validation", fontsize=20, fontweight="bold", y=0.982)
    fig.subplots_adjust(top=0.955, bottom=0.035, left=0.06, right=0.965)
    fig.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_prefix}.pdf", dpi=300, bbox_inches="tight")
    print("Figure 5 combined saved.")


if __name__ == "__main__":
    plot_figure5_combined()

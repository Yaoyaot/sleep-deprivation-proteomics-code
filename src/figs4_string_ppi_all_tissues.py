import os
import pickle
import re
import sys
from io import StringIO

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import requests


TISSUES = [
    "intestine", "Hippocampus", "Cerebral cortex",
    "heart", "lung", "Brown fat",
    "colon", "liver", "kidney"
]
TIME_ORDER = ["A", "B", "C", "D", "E"]
STRING_SCORE_THRESHOLD = 400
TOP_PATHWAYS_PER_TISSUE = 4
MAX_GENES_PER_TISSUE = 80
MAX_NODES_PER_PANEL = 45
OUT_PREFIX = "Figure_S4_STRING_PPI_All_Tissues_new"


def patch_numpy_pickle_aliases():
    import numpy.core as npc
    sys.modules.setdefault("numpy._core", npc)
    for name in ["multiarray", "numeric", "umath", "fromnumeric", "shape_base"]:
        mod_name = f"numpy.core.{name}"
        if mod_name in sys.modules:
            sys.modules.setdefault(f"numpy._core.{name}", sys.modules[mod_name])


def strip_go_id(term):
    return re.sub(r"\s*\(GO:\d+\)\s*$", "", str(term)).strip()


def parse_leading_edge_genes(value):
    text = str(value)
    text = text.replace(";", ",").replace("/", ",").replace("|", ",")
    genes = []
    seen = set()
    for gene in text.split(","):
        gene = gene.strip().upper()
        if not gene or gene in seen:
            continue
        seen.add(gene)
        genes.append(gene)
    return genes


def load_gsea_cache(tissue, cache_dir="."):
    cache_file = os.path.join(cache_dir, f"gsea_results_cache_{tissue}.pkl")
    with open(cache_file, "rb") as handle:
        results = pickle.load(handle)
    for df in results.values():
        if "NES" in df.columns:
            df["NES"] = pd.to_numeric(df["NES"], errors="coerce")
        if "FDR q-val" in df.columns:
            df["FDR q-val"] = pd.to_numeric(df["FDR q-val"], errors="coerce")
    return results


def extract_tissue_genes(temporal_results, top_n=TOP_PATHWAYS_PER_TISSUE, max_genes=MAX_GENES_PER_TISSUE):
    records = []
    for timepoint in TIME_ORDER:
        df = temporal_results.get(timepoint)
        if df is None or df.empty:
            continue
        sig = df[df["FDR q-val"] < 0.25].copy()
        if sig.empty:
            continue
        sig["abs_NES"] = sig["NES"].abs()
        for _, row in sig.iterrows():
            records.append({
                "Timepoint": timepoint,
                "Pathway": row["Term"],
                "NES": row["NES"],
                "FDR": row["FDR q-val"],
                "abs_NES": row["abs_NES"],
                "Lead_genes": row.get("Lead_genes", "")
            })

    if not records:
        return [], pd.DataFrame()

    records_df = pd.DataFrame(records)
    peak_rows = (
        records_df.sort_values("abs_NES", ascending=False)
        .drop_duplicates("Pathway", keep="first")
        .head(top_n)
        .copy()
    )

    gene_counter = {}
    for _, row in peak_rows.iterrows():
        for gene in parse_leading_edge_genes(row["Lead_genes"]):
            gene_counter[gene] = gene_counter.get(gene, 0) + 1

    genes = sorted(gene_counter, key=lambda g: (-gene_counter[g], g))[:max_genes]
    peak_rows["Pathway"] = peak_rows["Pathway"].map(strip_go_id)
    return genes, peak_rows


def query_string_network(genes, species=10090, score_threshold=STRING_SCORE_THRESHOLD):
    if len(genes) < 2:
        return pd.DataFrame()
    url = "https://string-db.org/api/tsv/network"
    params = {
        "identifiers": "%0d".join(genes),
        "species": species,
        "required_score": score_threshold
    }
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    if not response.text.strip():
        return pd.DataFrame()
    return pd.read_csv(StringIO(response.text), sep="\t")


def build_graph(edges_df, genes):
    G = nx.Graph()
    for gene in genes:
        G.add_node(gene)
    if edges_df is None or edges_df.empty:
        return G

    for _, row in edges_df.iterrows():
        a = str(row.get("preferredName_A", "")).strip().upper()
        b = str(row.get("preferredName_B", "")).strip().upper()
        if not a or not b or a == b:
            continue
        score = float(row.get("score", 0.0))
        G.add_edge(a, b, weight=score)
    return G


def trim_graph_for_panel(G, max_nodes=MAX_NODES_PER_PANEL):
    if G.number_of_nodes() <= max_nodes:
        return G.copy()
    degree = dict(G.degree())
    keep = sorted(G.nodes(), key=lambda n: degree.get(n, 0), reverse=True)[:max_nodes]
    return G.subgraph(keep).copy()


def draw_network_panel(ax, G, tissue, n_input_genes, n_pathways):
    if G.number_of_edges() == 0:
        ax.text(0.5, 0.52, "No STRING edges", ha="center", va="center", fontsize=11, color="#666666")
        ax.text(0.5, 0.40, f"{n_input_genes} input genes", ha="center", va="center", fontsize=9, color="#888888")
        ax.set_title(tissue, fontsize=12, fontweight="bold")
        ax.axis("off")
        return

    if not nx.is_connected(G):
        largest = max(nx.connected_components(G), key=len)
        G_plot = G.subgraph(largest).copy()
    else:
        G_plot = G.copy()
    G_plot = trim_graph_for_panel(G_plot)

    degree = dict(G_plot.degree())
    betweenness = nx.betweenness_centrality(G_plot, weight="weight") if G_plot.number_of_edges() else {}
    node_sizes = [90 + degree[n] * 55 for n in G_plot.nodes()]
    node_values = [betweenness.get(n, 0.0) for n in G_plot.nodes()]

    if max(node_values) > min(node_values):
        node_colors = node_values
    else:
        node_colors = "#9ECAE1"

    pos = nx.spring_layout(G_plot, seed=42, k=0.9)
    edge_widths = [max(G_plot[u][v].get("weight", 0.0) * 1.8, 0.4) for u, v in G_plot.edges()]

    nx.draw_networkx_edges(G_plot, pos, ax=ax, width=edge_widths, alpha=0.24, edge_color="#666666")
    nx.draw_networkx_nodes(
        G_plot, pos, ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        cmap=plt.cm.viridis,
        edgecolors="white",
        linewidths=0.8,
        alpha=0.96
    )

    top_labels = sorted(G_plot.nodes(), key=lambda n: degree[n], reverse=True)[:8]
    nx.draw_networkx_labels(
        G_plot,
        {n: pos[n] for n in top_labels},
        labels={n: n for n in top_labels},
        font_size=7,
        font_weight="bold",
        ax=ax
    )

    ax.set_title(
        f"{tissue}\n{G_plot.number_of_nodes()} nodes, {G_plot.number_of_edges()} edges",
        fontsize=11,
        fontweight="bold"
    )
    ax.axis("off")


def build_all_tissue_networks():
    patch_numpy_pickle_aliases()
    os.makedirs("Tables", exist_ok=True)

    network_data = {}
    hub_rows = []
    pathway_rows = []

    for tissue in TISSUES:
        print(f"\nProcessing {tissue} ...")
        temporal_results = load_gsea_cache(tissue)
        genes, pathway_df = extract_tissue_genes(temporal_results)
        if pathway_df is not None and not pathway_df.empty:
            pathway_df = pathway_df.copy()
            pathway_df.insert(0, "Tissue", tissue)
            pathway_rows.append(pathway_df[["Tissue", "Timepoint", "Pathway", "NES", "FDR", "Lead_genes"]])

        try:
            edges_df = query_string_network(genes)
        except Exception as exc:
            print(f"  STRING query failed for {tissue}: {exc}")
            edges_df = pd.DataFrame()

        G = build_graph(edges_df, genes)
        network_data[tissue] = {
            "genes": genes,
            "pathways": pathway_df,
            "edges": edges_df,
            "graph": G
        }

        degree = dict(G.degree())
        betweenness = nx.betweenness_centrality(G, weight="weight") if G.number_of_edges() else {}
        for gene in G.nodes():
            hub_rows.append({
                "Tissue": tissue,
                "Gene": gene,
                "Degree": degree.get(gene, 0),
                "Betweenness": betweenness.get(gene, 0.0),
                "Input_Gene_Count": len(genes),
                "Network_Node_Count": G.number_of_nodes(),
                "Network_Edge_Count": G.number_of_edges()
            })

        print(f"  genes={len(genes)}, nodes={G.number_of_nodes()}, edges={G.number_of_edges()}")

    hub_df = pd.DataFrame(hub_rows).sort_values(["Tissue", "Degree", "Betweenness"], ascending=[True, False, False])
    hub_df.to_csv("Tables/FigureS4_STRING_PPI_hub_metrics_new.csv", index=False, encoding="utf-8-sig")

    if pathway_rows:
        pathway_table = pd.concat(pathway_rows, ignore_index=True)
        pathway_table.to_csv("Tables/FigureS4_STRING_PPI_input_pathways_new.csv", index=False, encoding="utf-8-sig")

    return network_data


def plot_all_tissue_networks(network_data, out_prefix=OUT_PREFIX):
    plt.rcParams["font.sans-serif"] = ["Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(3, 3, figsize=(18, 16), dpi=300)
    for ax, tissue in zip(axes.flat, TISSUES):
        item = network_data[tissue]
        draw_network_panel(
            ax,
            item["graph"],
            tissue,
            n_input_genes=len(item["genes"]),
            n_pathways=0 if item["pathways"] is None else len(item["pathways"])
        )

    fig.suptitle(
        "Supplementary Figure 4 | Tissue-specific STRING PPI networks from leading-edge genes",
        fontsize=20,
        fontweight="bold",
        y=0.995
    )
    fig.text(
        0.5, 0.02,
        f"Input genes were collected from the top {TOP_PATHWAYS_PER_TISSUE} tissue-specific GSEA pathways; STRING required score >= {STRING_SCORE_THRESHOLD}. Top-degree nodes are labeled.",
        ha="center",
        fontsize=10
    )
    fig.subplots_adjust(top=0.93, bottom=0.06, left=0.03, right=0.98, hspace=0.22, wspace=0.08)
    fig.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_prefix}.pdf", dpi=300, bbox_inches="tight")
    print(f"\nSaved {out_prefix}.png/.pdf")


if __name__ == "__main__":
    data = build_all_tissue_networks()
    plot_all_tissue_networks(data)

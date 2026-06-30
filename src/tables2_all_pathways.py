import os
import pickle

import pandas as pd
import numpy as np
import re
import sys

from data_preprocessing_scoring import build_dataset_registry
from landscape_functional_profiling import run_temporal_gsea


def patch_numpy_pickle_aliases():
    import numpy.core as npc
    sys.modules.setdefault("numpy._core", npc)
    for name in ["multiarray", "numeric", "umath", "fromnumeric", "shape_base"]:
        mod_name = f"numpy.core.{name}"
        if mod_name in sys.modules:
            sys.modules.setdefault(f"numpy._core.{name}", sys.modules[mod_name])


def get_global_pathway_data(registry, tissues, cache_dir="."):
    """
    获取所有组织的 GSEA 结果；优先读取缓存，没有则重新计算。
    """
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)

    global_results = {}

    for tissue in tissues:
        cache_path = os.path.join(cache_dir, f"gsea_results_cache_{tissue}.pkl")
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                global_results[tissue] = pickle.load(f)
            print(f" 已加载 {tissue} 缓存数据")
        else:
            print(f" 正在重新计算 {tissue} 的 GSEA...")
            res = run_temporal_gsea(registry, tissue=tissue, gene_sets="GO_Biological_Process_2021")
            with open(cache_path, "wb") as f:
                pickle.dump(res, f)
            global_results[tissue] = res

    return global_results

def generate_table_s2_all_pathways(global_results, fdr_threshold=0.25,
                                   out_file="Tables/TableS2_new.xlsx"):
    print(f"\n🗄️ 正在全网扫描并提取 Table S2 (全景富集通路汇总表)...")
    print(f"   [过滤标准] FDR q-val < {fdr_threshold} (GSEA 官方探索性标准)")

    all_pathways_records = []
    time_labels = {'A': 'Day 1', 'B': 'Day 2', 'C': 'Day 3', 'D': 'Day 5', 'E': 'Day 7'}

    for tissue, timepoints_dict in global_results.items():
        for tp, df in timepoints_dict.items():
            if df is None or df.empty:
                continue

            # 严格筛选满足 FDR 的通路
            sig_df = df[df['FDR q-val'] < fdr_threshold].copy()
            if sig_df.empty:
                continue

            for _, row in sig_df.iterrows():
                term_raw = str(row['Term']).strip()

                # 1. 优雅解包：提取 GO ID (或 KEGG/Reactome ID) 和纯净的通路名
                # 识别括号里的 ID，如 "protein targeting to ER (GO:0045047)"
                id_match = re.search(r'\(([^)]+)\)$', term_raw)
                pathway_id = id_match.group(1) if id_match else "-"
                pathway_name = re.sub(r'\s*\([^)]+\)$', '', term_raw).capitalize()

                # 2. 提取统计指标
                nes = float(row['NES'])
                p_val = float(row['NOM p-val'])
                fdr = float(row['FDR q-val'])

                # 3. 提取并清洗驱动基因 (Leading-edge genes)
                lead_genes_raw = str(row.get('Lead_genes', ''))
                clean_str = lead_genes_raw.replace(';', ',').replace('/', ',').replace('|', ',')
                genes = [g.strip().upper() for g in clean_str.split(',') if g.strip()]

                # 判断该通路是被系统性“激活”还是“抑制”
                regulation = 'Activated (Up)' if nes > 0 else 'Suppressed (Down)'

                all_pathways_records.append({
                    'Tissue': tissue.capitalize(),
                    'Timepoint': time_labels.get(tp, tp),
                    'Pathway Name': pathway_name,
                    'Database ID': pathway_id,
                    'Regulation': regulation,
                    'NES (Normalized Enrichment Score)': round(nes, 4),
                    'Nominal P-value': "{:.2e}".format(p_val) if p_val < 0.001 else round(p_val, 4),
                    'FDR q-value': "{:.2e}".format(fdr) if fdr < 0.001 else round(fdr, 4),
                    'Leading-edge Gene Count': len(genes),
                    'Leading-edge Genes': ", ".join(genes)
                })

    if not all_pathways_records:
        print("⚠️ 未发现任何符合条件的富集通路。")
        return pd.DataFrame()

    # 4. 生成 DataFrame
    s2_df = pd.DataFrame(all_pathways_records)

    # 5. 学术级排序：按 组织 -> 时间点 -> 绝对破坏力(|NES|) 降序排列
    # 这样读者查看某一天的数据时，排在最上面的一定是破坏力最强的通路
    s2_df['Abs_NES'] = s2_df['NES (Normalized Enrichment Score)'].abs()
    s2_df = s2_df.sort_values(by=['Tissue', 'Timepoint', 'Abs_NES'], ascending=[True, True, False]).drop(
        columns=['Abs_NES'])

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    s2_df.to_excel(out_file, index=False)

    print(f"✅ 完美！Table S2 已成功生成并保存为: {out_file}")
    print(f"   [统计] 总共提取了 {len(s2_df)} 条显著富集的通路记录！")
    print("\n👀 表格预览 (前 5 行):")
    print(s2_df.head(5).to_string(index=False))

    return s2_df


# ================= 执行区 =================
if __name__ == "__main__":
    patch_numpy_pickle_aliases()
    tissues_to_analyze = [
        "lung", "liver", "Hippocampus", "colon", "Cerebral cortex",
        "kidney", "intestine", "heart", "Brown fat"
    ]

    DATA_DIR = "./data/"
    omics_registry = build_dataset_registry(DATA_DIR)
    all_results = get_global_pathway_data(omics_registry, tissues_to_analyze)
    df_table_s2 = generate_table_s2_all_pathways(all_results, fdr_threshold=0.25)

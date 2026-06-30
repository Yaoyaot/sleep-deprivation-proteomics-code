import pandas as pd
import numpy as np
import pickle
import os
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

def generate_table_3_top_pathways(global_results, top_n=5, fdr_threshold=0.25,
                                  out_file="Tables/Table3_new.xlsx"):
    print(f"\n 正在数据，提取 Table 3 (各组织 Top {top_n} 核心通路)...")

    table_records = []
    time_labels = {'A': 'Day 1', 'B': 'Day 2', 'C': 'Day 3', 'D': 'Day 5', 'E': 'Day 7'}

    for tissue, timepoints_dict in global_results.items():
        # 1. 建立一个临时字典，用来记录每个组织中每条通路的“巅峰时刻”
        pathway_peak_tracker = {}

        for tp, df in timepoints_dict.items():
            if df.empty: continue

            # 筛选显著通路
            sig_df = df[df['FDR q-val'] < fdr_threshold]
            for _, row in sig_df.iterrows():
                term = str(row['Term']).strip()
                nes = float(row['NES'])
                fdr = float(row['FDR q-val'])
                lead_genes = str(row['Lead_genes'])

                # 如果这个通路还没记录过，或者这次的绝对 NES 比之前记录的还要大（破坏力更强）
                if term not in pathway_peak_tracker or abs(nes) > abs(pathway_peak_tracker[term]['NES']):
                    pathway_peak_tracker[term] = {
                        'Timepoint': time_labels.get(tp, tp),
                        'NES': nes,
                        'FDR': fdr,
                        'Lead_genes': lead_genes
                    }

        # 如果这个组织没有任何显著通路，跳过
        if not pathway_peak_tracker:
            print(f"  [!] {tissue} 无显著通路 (FDR < {fdr_threshold})。")
            continue

        # 2. 对该组织的所有入围通路按 |NES| (绝对破坏力) 进行降序排列，取 Top N
        sorted_pathways = sorted(pathway_peak_tracker.items(), key=lambda x: abs(x[1]['NES']), reverse=True)[:top_n]

        # 3. 数据“解包”与清洗，格式化为最终表格
        for rank, (term, info) in enumerate(sorted_pathways, start=1):
            # (1) 提取 GO ID 和 纯净的 Pathway Name
            # 例如从 "protein targeting to ER (GO:0045047)" 中提取
            go_match = re.search(r'\(GO:(\d+)\)', term)
            go_id = f"GO:{go_match.group(1)}" if go_match else "-"
            pathway_name = re.sub(r'\s*\(GO:\d+\)\s*', '', term).capitalize()  # 去掉括号并首字母大写

            # (2) 计算核心蛋白数量
            # 处理分隔符 (gseapy 可能用 ';' 或 ',')
            clean_str = info['Lead_genes'].replace(';', ',').replace('/', ',').replace('|', ',')
            genes = [g.strip() for g in clean_str.split(',') if g.strip()]
            protein_count = len(genes)

            # 存入记录
            table_records.append({
                'Tissue': tissue.capitalize(),
                'Rank': rank,
                'Pathway Name': pathway_name,
                'GO ID': go_id,
                'Peak Timepoint': info['Timepoint'],
                'NES': round(info['NES'], 3),
                'FDR': "< 0.001" if info['FDR'] < 0.001 else round(info['FDR'], 4),
                'Core Proteins (n)': protein_count,
                'Leading-edge Genes': ", ".join(genes[:5]) + "..." if protein_count > 5 else ", ".join(genes)
                # 附带前5个核心基因方便查阅
            })

    # 4. 生成 DataFrame 并输出
    table3_df = pd.DataFrame(table_records)

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    table3_df.to_excel(out_file, index=False)

    print(f" 完美！Table 3 已生成并保存为: {out_file}")
    print("\n 表格预览 (前 5 行):")
    print(table3_df.head(5).to_string(index=False))

    return table3_df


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
    df_table3 = generate_table_3_top_pathways(all_results, top_n=5)

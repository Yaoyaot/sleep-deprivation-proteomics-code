import pickle

import pandas as pd
import numpy as np
import re
import os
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


def build_gene_function_dict(data_dir="./data/"):
    """
    【修正版】：绕过 registry，直接从原始 Excel 文件中抓取底层生物学功能描述
    """
    print("\n📚 正在直接从原始 Excel 文件中扫描并提取基因功能注释（请稍候）...")
    gene_func_dict = {}

    for filename in os.listdir(data_dir):
        if not filename.endswith('.xlsx') or filename.startswith('~$'):
            continue

        file_path = os.path.join(data_dir, filename)
        try:
            # 读取 Excel，只关注是否有我们需要的那几列
            df = pd.read_excel(file_path)

            if 'Gene Name' not in df.columns:
                continue

            for _, row in df.iterrows():
                gene = str(row['Gene Name']).strip().upper()
                if gene == 'NAN' or not gene:
                    continue
                # 如果这个基因已经有注释了，就跳过，加快速度
                if gene in gene_func_dict and gene_func_dict[gene] != "-":
                    continue

                func_desc = "-"
                # 优先抓取 Product 列
                if 'Product' in df.columns and pd.notna(row['Product']):
                    func_desc = str(row['Product']).strip()
                # 如果没有 Product，退而求其次抓 eggNOG_description
                elif 'eggNOG_description' in df.columns and pd.notna(row['eggNOG_description']):
                    func_desc = str(row['eggNOG_description']).strip()

                if func_desc and func_desc != "-":
                    gene_func_dict[gene] = func_desc

        except Exception as e:
            print(f"⚠️ 读取 {filename} 注释时出错: {e}")

    print(f"✅ 成功从原始库中提取到 {len(gene_func_dict)} 个基因的详细功能描述！")
    return gene_func_dict


def generate_table_4_conserved_genes(global_results, data_dir="./data/", min_tissues=3, fdr_threshold=0.25,
                                     out_file="Tables/Table4_new.xlsx"):
    print(f"\n🧬 正在跨组织追踪保守核心基因 (要求至少在 {min_tissues} 个组织中作为驱动基因出现)...")

    gene_tissue_map = {}
    gene_pathway_map = {}

    # 1. 遍历所有组织和时间点，提取 Leading-edge genes
    for tissue, timepoints_dict in global_results.items():
        for tp, df in timepoints_dict.items():
            if df.empty: continue

            sig_df = df[df['FDR q-val'] < fdr_threshold]
            for _, row in sig_df.iterrows():
                # 清洗通路名
                term = re.sub(r'\s*\(GO:\d+\)\s*', '', str(row['Term'])).capitalize()

                # 清洗提取基因
                lead_genes_raw = str(row['Lead_genes'])
                clean_str = lead_genes_raw.replace(';', ',').replace('/', ',').replace('|', ',')
                genes = [g.strip().upper() for g in clean_str.split(',') if g.strip()]

                for g in genes:
                    if g not in gene_tissue_map:
                        gene_tissue_map[g] = set()
                        gene_pathway_map[g] = set()

                    gene_tissue_map[g].add(tissue.capitalize())
                    gene_pathway_map[g].add(term)

    # 2. 从原始数据构建功能描述字典
    gene_func_dict = build_gene_function_dict(data_dir)

    # 3. 筛选保守基因并组装 Table 4
    table_records = []

    for gene, tissues in gene_tissue_map.items():
        n_tissues = len(tissues)
        if n_tissues >= min_tissues:
            # 获取该基因参与的通路 (限制前3个，避免表格撑爆)
            pathways = list(gene_pathway_map[gene])
            pathways_str = "; ".join(pathways[:3]) + ("..." if len(pathways) > 3 else "")

            # 提取器官名单
            tissues_str = ", ".join(sorted(list(tissues)))

            # 提取生物学功能
            func = gene_func_dict.get(gene, "Function uncharacterized")

            table_records.append({
                'Gene Symbol': gene,
                'N_Tissues_Shared': n_tissues,
                'Tissues Detected': tissues_str,
                'Associated Core Pathways': pathways_str,
                'Biological Function': func
            })

    # 4. 生成 DataFrame 并按影响组织的广度降序排列
    table4_df = pd.DataFrame(table_records)

    if table4_df.empty:
        print(f"没有找到在 >= {min_tissues} 个组织中保守的基因。可以尝试调低 min_tissues。")
        return pd.DataFrame()

    table4_df = table4_df.sort_values(by='N_Tissues_Shared', ascending=False).reset_index(drop=True)

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    table4_df.to_excel(out_file, index=False)

    print(f"Table 4 已生成并保存为: {out_file} (共鉴定到 {len(table4_df)} 个保守基因)")
    print("\n表格预览 (前 5 个最强系统性 Biomarkers):")
    print(table4_df.head(5).to_string(index=False))

    return table4_df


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
    df_table4 = generate_table_4_conserved_genes(all_results, data_dir="./data/", min_tissues=3)

import pandas as pd
import numpy as np
import warnings
import os
from scipy.stats import median_abs_deviation

from data_preprocessing_scoring import build_dataset_registry


def build_gene_desc_dict_from_raw(data_dir="./data/"):
    """
    【核心升级】：以 Gene Name (基因名) 为核心建立知识图谱，彻底解决同工型无注释问题！
    """
    print("\n📚 正在跨时空扫描原始 Excel，以基因名为核心重构功能注释字典...")
    gene_func_dict = {}

    for filename in os.listdir(data_dir):
        if not filename.endswith('.xlsx') or filename.startswith('~$'):
            continue

        file_path = os.path.join(data_dir, filename)
        try:
            # 读取必须的列
            df = pd.read_excel(file_path, usecols=lambda c: c in ['Gene Name', 'Product', 'eggNOG_description'])

            if 'Gene Name' not in df.columns:
                continue

            for _, row in df.iterrows():
                # 提取大写的 Gene Name
                gene = str(row['Gene Name']).strip().upper()
                if gene == 'NAN' or not gene or gene == '-': continue

                # 【神级逻辑】：如果这个基因已经拥有了完美的注释，不再覆盖，直接跳过！
                if gene in gene_func_dict and gene_func_dict[gene] != "-":
                    continue

                    # 寻找注释
                func_desc = "-"
                if 'Product' in df.columns and pd.notna(row['Product']):
                    func_desc = str(row['Product']).strip()
                elif 'eggNOG_description' in df.columns and pd.notna(row['eggNOG_description']):
                    func_desc = str(row['eggNOG_description']).strip()

                # 只有非空注释才会被收录
                if func_desc and func_desc != "-" and func_desc.lower() != 'nan':
                    gene_func_dict[gene] = func_desc

        except Exception as e:
            pass

    print(f"✅ 提取成功！共收录了 {len(gene_func_dict)} 个核心基因的标准注释！")
    return gene_func_dict


def generate_table_s1_all_deps(registry, data_dir="./data/", q_threshold=0.05, z_threshold=2.0):
    print("\n🗄️ 正在全网扫描并提取 Table S1 (全景差异蛋白汇总表)...")

    # 1. 调用新的基因名字典
    desc_dict = build_gene_desc_dict_from_raw(data_dir)

    all_deps_records = []
    time_labels = {'A': 'Day 1', 'B': 'Day 2', 'C': 'Day 3', 'D': 'Day 5', 'E': 'Day 7'}

    for tissue, timepoints_dict in registry.items():
        for tp in ['A', 'B', 'C', 'D', 'E']:
            if tp not in timepoints_dict: continue

            content = timepoints_dict[tp]
            df = content['data'].copy()
            exp_cols, ctrl_cols = content['exp_cols'], content['ctrl_cols']

            # --- Z-score 计算 ---
            df_log2 = np.log2(df[exp_cols + ctrl_cols].replace(0, np.nan).astype(float))
            ctrl_data = df_log2[ctrl_cols].values
            exp_data = df_log2[exp_cols].values

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mad_ctrl = median_abs_deviation(ctrl_data, axis=1, scale='normal', nan_policy='omit')[:, np.newaxis]
                median_ctrl = np.nanmedian(ctrl_data, axis=1, keepdims=True)
                valid_var_mask = (mad_ctrl.flatten() > 0.1) & (~np.isnan(mad_ctrl.flatten()))
                mad_ctrl = np.where((~np.isfinite(mad_ctrl)) | (mad_ctrl == 0), 1e-4, mad_ctrl)
                z_scores = (exp_data - median_ctrl) / mad_ctrl
                mean_z = np.nanmean(z_scores, axis=1)

            q_values = pd.to_numeric(df['q-value'], errors='coerce').fillna(1.0).values
            sig_mask = (q_values < q_threshold) & (np.abs(mean_z) > z_threshold) & valid_var_mask
            if not sig_mask.any(): continue

            sig_df = df[sig_mask].copy()
            sig_z = mean_z[sig_mask]
            sig_q = q_values[sig_mask]

            for idx, (acc, row) in enumerate(sig_df.iterrows()):
                z_val = sig_z[idx]
                regulation = 'Up' if z_val > 0 else 'Down'

                # 【核心修复】：提取大写的基因名，用基因名去字典里找注释！
                gene_name = str(row.get('Gene Name', '-')).strip().upper()

                # 只有找得到基因名，才去拿注释，否则显示 Uncharacterized
                if gene_name and gene_name != '-':
                    product = desc_dict.get(gene_name, "Function uncharacterized")
                else:
                    product = "Function uncharacterized"

                all_deps_records.append({
                    'Tissue': tissue.capitalize(),
                    'Timepoint': time_labels[tp],
                    'Accession': acc,
                    'Gene Name': gene_name,
                    'Robust Z-score': round(z_val, 4),
                    'q-value': "{:.2e}".format(sig_q[idx]) if sig_q[idx] < 0.001 else round(sig_q[idx], 4),
                    'Regulation': regulation,
                    'Protein Description': product
                })

    if not all_deps_records:
        return pd.DataFrame()

    s1_df = pd.DataFrame(all_deps_records)
    s1_df['Abs_Z'] = s1_df['Robust Z-score'].abs()
    s1_df = s1_df.sort_values(by=['Tissue', 'Timepoint', 'Abs_Z'], ascending=[True, True, False]).drop(
        columns=['Abs_Z'])

    out_file = "Table_S1_All_Differentially_Expressed_Proteins.xlsx"
    s1_df.to_excel(out_file, index=False)

    print(f"✅ 震撼！Table S1 已成功生成并保存为: {out_file}")
    print("\n👀 表格预览 (前 5 行):")
    print(s1_df.head(5).to_string(index=False))


# ================= 执行区 =================
if __name__ == "__main__":
    DATA_DIR = "./data/"
    omics_registry = build_dataset_registry(DATA_DIR)
    generate_table_s1_all_deps(omics_registry, data_dir="./data/")
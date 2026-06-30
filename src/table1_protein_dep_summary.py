import pandas as pd
import numpy as np
import os
import warnings
from scipy.stats import median_abs_deviation

from data_preprocessing_scoring import build_dataset_registry


def generate_table_1(registry, q_threshold=0.05, z_threshold=2.0, valid_ratio=0.5,
                     out_file="Tables/Table1_new.xlsx"):
    """
    生成顶刊级 Table 1
    包含：时间匹配的对照组统计、基于 50% 规则的鉴定蛋白统计、严谨的差异蛋白统计
    """
    print("\n 正在执行统计算法，生成 Table 1...")

    table_records = []
    time_labels = {'A': 'Day 1', 'B': 'Day 2', 'C': 'Day 3', 'D': 'Day 5', 'E': 'Day 7'}

    for tissue, timepoints_dict in registry.items():
        tissue_cap = tissue.capitalize()

        # 遍历该组织的所有时间点 (现在每一行将同时展示该时间点的 Exp 和 Ctrl)
        for tp in ['A', 'B', 'C', 'D', 'E']:
            if tp not in timepoints_dict:
                continue

            content = timepoints_dict[tp]
            df = content['data']
            exp_cols, ctrl_cols = content['exp_cols'], content['ctrl_cols']

            n_exp = len(exp_cols)
            n_ctrl = len(ctrl_cols)

            # ---------------------------------------------------------
            # 【专家修复 1】：严谨的“鉴定蛋白数”定义 (Rule of 50%)
            # 只有在该组 >= 50% 的样本中表达量 > 0，才算作有效鉴定！
            # ---------------------------------------------------------
            valid_exp_mask = (df[exp_cols].replace(0, np.nan).notna().sum(axis=1)) >= (n_exp * valid_ratio)
            valid_ctrl_mask = (df[ctrl_cols].replace(0, np.nan).notna().sum(axis=1)) >= (n_ctrl * valid_ratio)

            ident_exp_count = valid_exp_mask.sum()
            ident_ctrl_count = valid_ctrl_mask.sum()

            # ---------------------------------------------------------
            # 【专家修复 2】：独立的时间匹配 Control 计算
            # 直接使用当前 tp 下的 ctrl_cols 进行 Z-score 基线校准
            # ---------------------------------------------------------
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

            # ---------------------------------------------------------
            # 计算 DEPs (确保只有在实验组或对照组中属于“有效鉴定”的蛋白才参与差异统计)
            # ---------------------------------------------------------
            # 双重门控 + 方差过滤 + 50%表达过滤
            base_mask = (q_values < q_threshold) & valid_var_mask & (valid_exp_mask | valid_ctrl_mask)

            cond_up = (mean_z > z_threshold) & base_mask
            cond_dn = (mean_z < -z_threshold) & base_mask

            up_count = cond_up.sum()
            dn_count = cond_dn.sum()

            table_records.append({
                'Tissue': tissue_cap,
                'Timepoint': time_labels[tp],
                'N (Ctrl/Exp)': f"{n_ctrl} / {n_exp}",
                'Identified Proteins (Ctrl)': ident_ctrl_count,
                'Identified Proteins (Exp)': ident_exp_count,
                'DEPs (Up)': up_count,
                'DEPs (Down)': dn_count,
                'DEPs (Total)': up_count + dn_count
            })

    table_df = pd.DataFrame(table_records)

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    table_df.to_excel(out_file, index=False)

    print(f" Table 1 已生成并保存为: {out_file}")
    print("\n 表格预览 (前 5 行):")
    print(table_df.head(5).to_string(index=False))

    return table_df


# ================= 执行区 =================
if __name__ == "__main__":
    DATA_DIR = "./data/"
    omics_registry = build_dataset_registry(DATA_DIR)
    # valid_ratio=0.5 代表“至少在 50% 样本中测到”才算鉴定成功
    table1_df = generate_table_1(omics_registry, q_threshold=0.05, z_threshold=2.0, valid_ratio=0.5)

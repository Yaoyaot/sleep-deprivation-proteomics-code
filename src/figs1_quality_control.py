import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from data_preprocessing_scoring import build_dataset_registry


def generate_qc_metrics(registry):
    print("\n🔬 正在全网扫描质控指标 (Protein Counts, CV%, Dynamic Range)...")

    id_counts = []
    cv_records = []
    abundance_records = {}

    for tissue, timepoints_dict in registry.items():
        for tp, content in timepoints_dict.items():
            df = content['data']
            exp_cols, ctrl_cols = content['exp_cols'], content['ctrl_cols']

            # 1. 蛋白鉴定数统计 (每个样本中丰度 > 0 的蛋白数)
            for col in exp_cols + ctrl_cols:
                valid_count = (df[col] > 0).sum()
                group = 'Sleep Deprivation' if col in exp_cols else 'Control'
                id_counts.append({'Tissue': tissue, 'Sample': col, 'Group': group, 'ID_Count': valid_count})

            # 2. 计算变异系数 CV (Coefficient of Variation) = std / mean
            # 注意：CV 必须用原始强度计算，不能用 Log2 后的值！
            # 计算对照组 CV
            ctrl_raw = df[ctrl_cols].replace(0, np.nan)
            ctrl_cv = (ctrl_raw.std(axis=1) / ctrl_raw.mean(axis=1)) * 100
            for val in ctrl_cv.dropna():
                cv_records.append({'Tissue': tissue, 'Timepoint': tp, 'Group': 'Control', 'CV_pct': val})

            # 计算实验组 CV
            exp_raw = df[exp_cols].replace(0, np.nan)
            exp_cv = (exp_raw.std(axis=1) / exp_raw.mean(axis=1)) * 100
            for val in exp_cv.dropna():
                cv_records.append({'Tissue': tissue, 'Timepoint': tp, 'Group': 'Sleep Deprivation', 'CV_pct': val})

            # 3. 提取丰度动态范围 (取 Control 组均值作为基线)
            if tissue not in abundance_records:
                abundance_records[tissue] = ctrl_raw.mean(axis=1).dropna().tolist()

    df_ids = pd.DataFrame(id_counts)
    df_cv = pd.DataFrame(cv_records)

    # 清洗异常极端 CV 值 (限制在 0-100% 之间以便画图)
    df_cv = df_cv[(df_cv['CV_pct'] > 0) & (df_cv['CV_pct'] < 100)]

    return df_ids, df_cv, abundance_records


def summarize_cv_metrics(df_cv, out_file="FigureS1_CV_summary_new.csv"):
    summary = (
        df_cv.groupby(["Tissue", "Timepoint", "Group"], as_index=False)
        .agg(
            Median_CV_pct=("CV_pct", "median"),
            Mean_CV_pct=("CV_pct", "mean"),
            Proteins_Counted=("CV_pct", "size"),
            Fraction_Above_20pct=("CV_pct", lambda x: (x > 20).mean())
        )
    )
    summary.to_csv(out_file, index=False, encoding="utf-8-sig")
    print(f" Figure S1 CV 汇总已保存: {out_file}")
    return summary


def plot_figure_S1(df_ids, df_cv, abundance_records, out_prefix="Figure_S1_Quality_Control_Optimized_new"):
    print("\n🎨 正在绘制 Figure S1 (组学质量控制概览)...")

    plt.rcParams['font.sans-serif'] = ['Arial']  # 统一使用 Arial
    plt.rcParams['axes.unicode_minus'] = False

    fig = plt.figure(figsize=(18, 5))
    sns.set_theme(style="ticks", context="paper")

    # 颜色设置
    color_ctrl = '#BDBDBD'  # 灰色
    color_exp = '#E64B35'  # 红色

    # ==========================================
    # S1A: 蛋白鉴定数箱线图 (Protein IDs per sample)
    # ==========================================
    ax1 = plt.subplot(1, 3, 1)
    sns.boxplot(data=df_ids, x='Tissue', y='ID_Count', hue='Group',
                palette={'Control': color_ctrl, 'Sleep Deprivation': color_exp},
                linewidth=1.2, fliersize=2, ax=ax1)

    ax1.set_title("A: Protein Identifications per Sample", fontsize=14, fontweight='bold', pad=10)
    ax1.set_ylabel("Number of Identified Proteins", fontsize=12)
    ax1.set_xlabel("")
    ax1.tick_params(axis='x', rotation=45, labelsize=11)

    # 【修复点】：图例移到左上角，并加上白底和边框防止遮挡
    ax1.legend(title="", loc='upper left', frameon=True, framealpha=0.9, edgecolor='black')
    sns.despine(ax=ax1)

    # ==========================================
    # S1B: 变异系数分布 (CV Distribution) 小提琴图
    # ==========================================
    ax2 = plt.subplot(1, 3, 2)
    sns.violinplot(data=df_cv, x='Tissue', y='CV_pct', hue='Group', split=True,
                   palette={'Control': color_ctrl, 'Sleep Deprivation': color_exp},
                   inner="quartile", linewidth=1, ax=ax2)

    # 绘制 20% 的黄金及格线
    ax2.axhline(20, color='black', linestyle='--', linewidth=1, alpha=0.5)
    # 调整提示文字的位置，避免出界
    ax2.text(len(df_cv['Tissue'].unique()) - 1.2, 22, '20% Threshold', color='black', fontsize=10, ha='right')

    ax2.set_title("B: Coefficient of Variation (CV) Distribution", fontsize=14, fontweight='bold', pad=10)
    ax2.set_ylabel("Coefficient of Variation (%)", fontsize=12)
    ax2.set_xlabel("")
    ax2.tick_params(axis='x', rotation=45, labelsize=11)
    ax2.legend(title="", loc='upper left', frameon=True, framealpha=0.9, edgecolor='black')
    sns.despine(ax=ax2)

    # ==========================================
    # S1C: 蛋白质丰度动态范围 (Dynamic Range)
    # ==========================================
    ax3 = plt.subplot(1, 3, 3)
    # 选受损最重的小肠，或者画全部组织
    target_tissue = '小肠' if '小肠' in abundance_records else list(abundance_records.keys())[0]

    abundances = sorted(abundance_records[target_tissue], reverse=True)
    ranks = np.arange(1, len(abundances) + 1)

    # 转换为 Log10 展示数量级跨度
    log10_abundances = np.log10(abundances)

    ax3.scatter(ranks, log10_abundances, s=8, color='#3C5488', alpha=0.7, edgecolor='none')

    # 计算跨了几个数量级 (Orders of magnitude)
    dynamic_range = max(log10_abundances) - min(log10_abundances)

    ax3.set_title(f"C: Dynamic Range of Protein Abundance ({target_tissue})", fontsize=14, fontweight='bold', pad=10)
    ax3.set_ylabel("Log10(Intensity)", fontsize=12)
    ax3.set_xlabel("Protein Rank", fontsize=12)

    # 【美化点】：让红色提示字在图中居中偏上，更美观
    ax3.text(0.5, 0.85, f"Dynamic Range: ~{dynamic_range:.1f} orders of magnitude",
             transform=ax3.transAxes, fontsize=12, fontweight='bold', color='#E64B35', ha='center')
    sns.despine(ax=ax3)

    # ==========================================
    fig.suptitle("Supplementary Figure 1 | Proteomics data quality control",
                 fontsize=18, fontweight='bold', y=1.04)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f"{out_prefix}.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{out_prefix}.png", dpi=300, bbox_inches='tight')
    print(" Figure S1 样本质控图已重新生成！")


# ================= 执行区 =================
if __name__ == "__main__":
    DATA_DIR = "./data/"
    omics_registry = build_dataset_registry(DATA_DIR)
    df_ids, df_cv, abundance_records = generate_qc_metrics(omics_registry)
    summarize_cv_metrics(df_cv)
    plot_figure_S1(df_ids, df_cv, abundance_records)

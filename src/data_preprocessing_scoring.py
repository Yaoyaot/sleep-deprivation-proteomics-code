import os
import pandas as pd
import numpy as np
import re
from scipy.stats import median_abs_deviation, linregress
import scipy.integrate as integrate

DATA_DIR = "./data/"
TIMEPOINT_ORDER = ['A', 'B', 'C', 'D', 'E']
N_PERMUTATIONS = 5000
N_BOOTSTRAPS = 1000
BOOTSTRAP_SEED = 24

def load_and_clean_data(file_path):
    """
    读取单个CSV文件，只保留计算所需的极简特征
    """
    # 1. 读取数据
    df = pd.read_excel(file_path)

    # 2. 挑选核心列

    # 找出所有表达量列
    exp_cols = [col for col in df.columns if re.match(r'^[A-E]\d+$', col)]  # A1, A2... A6
    ctrl_cols = [col for col in df.columns if re.match(r'^Control\d+$', col)]  # Control1... Control6

    essential_cols = ['Accession', 'Gene Name', 'q-value', 'pathway_description'] + exp_cols + ctrl_cols

    # 提取子集
    df_clean = df[essential_cols].copy()

    # 用 Accession 作为主键
    df_clean.set_index('Accession', inplace=True)

    return df_clean, exp_cols, ctrl_cols


def build_dataset_registry(data_dir):
    """
    遍历目录，构建全局数据注册表
    返回格式: registry['lung']['A'] = DataFrame
    """
    registry = {}

    for filename in os.listdir(data_dir):
        if not filename.endswith('.xlsx'):
            continue

        # 解析文件名获取 Tissue 和 Timepoint
        basename = filename.replace('.xlsx', '')
        parts = basename.split('_')
        tissue = parts[0]  # 比如 'intestine'
        timepoint = parts[1]  # 比如 'A'

        # 初始化字典结构
        if tissue not in registry:
            registry[tissue] = {}

        file_path = os.path.join(data_dir, filename)

        # 调用上面的清洗函数
        df_clean, exp_cols, ctrl_cols = load_and_clean_data(file_path)

        # 把数据存入字典，顺便把列名信息存下来备用
        registry[tissue][timepoint] = {
            'data': df_clean,
            'exp_cols': exp_cols,
            'ctrl_cols': ctrl_cols
        }

        print(f"Loaded {tissue} - {timepoint}: shape {df_clean.shape}")

    return registry


def build_scoring_inputs(omics_registry):
    """
    将 registry 转成 numpy 缓存，避免 permutation 时重复构造 pandas 对象。
    """
    scoring_inputs = []
    for tissue, timepoints_dict in omics_registry.items():
        for timepoint, content in timepoints_dict.items():
            df = content['data']
            exp_cols = content['exp_cols']
            ctrl_cols = content['ctrl_cols']
            all_cols = exp_cols + ctrl_cols

            values = df[all_cols].replace(0, np.nan).astype(float).to_numpy()
            log2_values = np.log2(values)
            q_values = pd.to_numeric(df['q-value'], errors='coerce').fillna(1.0).to_numpy()

            col_stats = []
            has_missing = False
            for col_idx in range(log2_values.shape[1]):
                col = log2_values[:, col_idx]
                missing_mask = np.isnan(col)
                has_missing = has_missing or bool(missing_mask.any())
                valid_data = col[~missing_mask]
                if len(valid_data) == 0:
                    mu, sigma = 0.0, 0.0
                else:
                    mu = float(np.mean(valid_data))
                    sigma = float(np.std(valid_data, ddof=1)) if len(valid_data) > 1 else 0.0
                col_stats.append((missing_mask, mu, sigma))

            scoring_inputs.append({
                'Tissue': tissue,
                'Timepoint': timepoint,
                'log2_values': log2_values,
                'exp_idx': np.arange(len(exp_cols)),
                'ctrl_idx': np.arange(len(exp_cols), len(exp_cols) + len(ctrl_cols)),
                'n_exp': len(exp_cols),
                'n_ctrl': len(ctrl_cols),
                'q_values': q_values,
                'col_stats': col_stats,
                'has_missing': has_missing
            })
    return scoring_inputs


def process_cached_score(scoring_input, q_threshold=0.05, shuffle_labels=False, rng=None):
    if rng is None:
        rng = np.random.default_rng(seed=42)

    if shuffle_labels:
        shuffled = rng.permutation(scoring_input['n_exp'] + scoring_input['n_ctrl'])
        exp_idx = shuffled[:scoring_input['n_exp']]
        ctrl_idx = shuffled[scoring_input['n_exp']:]
    else:
        exp_idx = scoring_input['exp_idx']
        ctrl_idx = scoring_input['ctrl_idx']

    if scoring_input['has_missing']:
        df_log2 = scoring_input['log2_values'].copy()
        for col_idx, (missing_mask, mu, sigma) in enumerate(scoring_input['col_stats']):
            if not missing_mask.any():
                continue
            if sigma == 0 or not np.isfinite(sigma):
                fill_values = np.full(missing_mask.sum(), mu)
            else:
                fill_values = rng.normal(loc=mu - 1.8 * sigma, scale=0.3 * sigma, size=missing_mask.sum())
            df_log2[missing_mask, col_idx] = fill_values
    else:
        df_log2 = scoring_input['log2_values']

    ctrl_data = df_log2[:, ctrl_idx]
    exp_data = df_log2[:, exp_idx]

    mad_ctrl_1d = median_abs_deviation(ctrl_data, axis=1, scale='normal')
    valid_var_mask = mad_ctrl_1d > 0.1
    if not np.any(valid_var_mask):
        return {'Total_Score': 0, 'Up_Score': 0, 'Down_Score': 0, 'Balance': 0}

    ctrl_data = ctrl_data[valid_var_mask]
    exp_data = exp_data[valid_var_mask]
    mad_ctrl = mad_ctrl_1d[valid_var_mask][:, np.newaxis]
    median_ctrl = np.median(ctrl_data, axis=1, keepdims=True)

    z_scores = (exp_data - median_ctrl) / (mad_ctrl + 1e-4)
    mean_z = np.mean(z_scores, axis=1)
    mean_z_clipped = np.clip(mean_z, -15, 15)

    q_values = scoring_input['q_values'][valid_var_mask]
    significant_mask = (q_values < q_threshold)
    total_valid_proteins = len(mean_z)

    mask_up = (mean_z_clipped > 0) & significant_mask
    mask_dn = (mean_z_clipped < 0) & significant_mask

    up_intensity = np.sum(np.abs(mean_z_clipped[mask_up])) / total_valid_proteins
    dn_intensity = np.sum(np.abs(mean_z_clipped[mask_dn])) / total_valid_proteins

    up_score = np.log2(up_intensity + 1)
    dn_score = np.log2(dn_intensity + 1)
    total_score = np.log2(up_intensity + dn_intensity + 1)

    return {
        'Total_Score': total_score,
        'Up_Score': up_score,
        'Down_Score': dn_score,
        'Balance': up_score - dn_score
    }


def process_and_score(df, exp_cols, ctrl_cols, q_threshold=0.05, shuffle_labels=False, rng=None):
    """
    对单个 DataFrame 进行插补、稳健Z-score计算，并返回该条件的扰动总分
    """
    if rng is None:
        rng = np.random.default_rng(seed=42)

    # Permutation 打乱实验组和对照组标签
    if shuffle_labels:
        all_cols = exp_cols + ctrl_cols
        rng.shuffle(all_cols)
        exp_cols = all_cols[:len(exp_cols)]
        ctrl_cols = all_cols[len(exp_cols):]

    df_vals = df[exp_cols + ctrl_cols].replace(0, np.nan).astype(float)
    df_log2 = np.log2(df_vals)

    # left-shifted Gaussian 缺失值插补
    for col in df_log2.columns:
        valid_data = df_log2[col].dropna()
        if len(valid_data) == 0: continue
        mu, sigma = valid_data.mean(), valid_data.std()
        missing_mask = df_log2[col].isna()
        if missing_mask.sum() > 0:
            imputed = rng.normal(loc=mu - 1.8 * sigma, scale=0.3 * sigma, size=missing_mask.sum())
            df_log2.loc[missing_mask, col] = imputed

    ctrl_data = df_log2[ctrl_cols].values
    exp_data = df_log2[exp_cols].values

    # 计算 MAD
    mad_ctrl_1d = median_abs_deviation(ctrl_data, axis=1, scale='normal')

    # 低方差过滤，防止低本底蛋白的 Z-score 爆炸
    valid_var_mask = mad_ctrl_1d > 0.1
    if not np.any(valid_var_mask):
        return {'Total_Score': 0, 'Up_Score': 0, 'Down_Score': 0, 'Balance': 0}

    ctrl_data = ctrl_data[valid_var_mask]
    exp_data = exp_data[valid_var_mask]
    mad_ctrl = mad_ctrl_1d[valid_var_mask][:, np.newaxis]
    median_ctrl = np.median(ctrl_data, axis=1, keepdims=True)

    # 计算 Z-score 并截断
    z_scores = (exp_data - median_ctrl) / (mad_ctrl + 1e-4)
    mean_z = np.mean(z_scores, axis=1)
    mean_z_clipped = np.clip(mean_z, -15, 15)

    # 获取对应的 q-value
    q_values = pd.to_numeric(df['q-value'], errors='coerce').fillna(1.0).values
    q_values = q_values[valid_var_mask]
    significant_mask = (q_values < q_threshold)

    total_valid_proteins = len(mean_z)

    # 方向性打分
    mask_up = (mean_z_clipped > 0) & significant_mask
    mask_dn = (mean_z_clipped < 0) & significant_mask

    up_intensity = np.sum(np.abs(mean_z_clipped[mask_up])) / total_valid_proteins
    dn_intensity = np.sum(np.abs(mean_z_clipped[mask_dn])) / total_valid_proteins

    # 对数平滑
    up_score = np.log2(up_intensity + 1)
    dn_score = np.log2(dn_intensity + 1)
    total_score = np.log2(up_intensity + dn_intensity + 1)

    return {
        'Total_Score': total_score,
        'Up_Score': up_score,
        'Down_Score': dn_score,
        'Balance': up_score - dn_score
    }


# ================= 2. 轨迹提取与 EWM-TOPSIS 融合 =================
def bootstrap_scoring_inputs(scoring_inputs, rng):
    """
    在每个组织-时间点内分别对实验组和对照组样本列有放回重采样。
    组别标签保持不变，用于评估综合排名对样本重复选择的稳定性。
    """
    boot_inputs = []
    for scoring_input in scoring_inputs:
        boot_input = scoring_input.copy()
        boot_input['exp_idx'] = rng.choice(
            scoring_input['exp_idx'],
            size=scoring_input['n_exp'],
            replace=True
        )
        boot_input['ctrl_idx'] = rng.choice(
            scoring_input['ctrl_idx'],
            size=scoring_input['n_ctrl'],
            replace=True
        )
        boot_inputs.append(boot_input)
    return boot_inputs


def run_pipeline(omics_registry, shuffle=False, rng=None, use_rng_for_scoring=False):
    """
    运行全流程，返回各组织的综合评价矩阵
    """
    if rng is None:
        rng = np.random.default_rng(seed=42)

    scoring_inputs = build_scoring_inputs(omics_registry) if isinstance(omics_registry, dict) else omics_registry

    score_records = []
    for scoring_input in scoring_inputs:
        try:
            score_rng = rng if (shuffle or use_rng_for_scoring) else np.random.default_rng(seed=42)
            scores = process_cached_score(scoring_input, shuffle_labels=shuffle, rng=score_rng)
            scores.update({'Tissue': scoring_input['Tissue'], 'Timepoint': scoring_input['Timepoint']})
            score_records.append(scores)
        except Exception as exc:
            print(f"⚠️ 跳过 {scoring_input['Tissue']}-{scoring_input['Timepoint']}: {exc}")
            continue

    df_scores = pd.DataFrame(score_records)
    time_mapping = {'A': 1, 'B': 2, 'C': 3, 'D': 5, 'E': 7}

    analysis_records = []
    for tissue, group in df_scores.groupby('Tissue'):
        group = group.copy()
        group['Day'] = group['Timepoint'].map(time_mapping)
        group = group.sort_values('Day').dropna(subset=['Total_Score', 'Day'])

        valid_times, valid_scores = group['Day'].values, group['Total_Score'].values
        if len(valid_scores) < 2: continue

        # 计算 TIRP AUC 和 趋势 Slope
        raw_auc = integrate.trapezoid(valid_scores, valid_times)
        time_span = valid_times[-1] - valid_times[0]
        tirp_score = raw_auc / time_span if time_span > 0 else 0
        slope, _, _, _, _ = linregress(valid_times, valid_scores)

        analysis_records.append({
            'Tissue': tissue,
            'TIRP_Score': tirp_score,
            'Trajectory_Slope': slope,
            'Abs_Balance': np.abs(group['Balance'].mean())  # 取绝对值：无论极端上调还是极端下调，都代表失衡
        })

    features_df = pd.DataFrame(analysis_records).set_index('Tissue')

    # EWM-TOPSIS 融合
    # 1. 极小型标准化 (全为正向指标：越大越严重)
    X = features_df.values
    X_min, X_max = X.min(axis=0), X.max(axis=0)
    # 避免除以0
    Z = (X - X_min) / (X_max - X_min + 1e-8)

    # 2. 熵权法 (EWM)
    P = Z / (Z.sum(axis=0) + 1e-8)
    E = -np.nansum(P * np.log(P + 1e-8), axis=0) / np.log(len(Z))
    W = (1 - E) / (1 - E).sum()

    # 3. TOPSIS
    V = Z * W
    D_plus = np.sqrt(np.sum((V - V.max(axis=0)) ** 2, axis=1))
    D_minus = np.sqrt(np.sum((V - V.min(axis=0)) ** 2, axis=1))

    topsis_score = D_minus / (D_plus + D_minus + 1e-8)
    features_df['Comprehensive_Severity_Score'] = topsis_score

    return features_df, df_scores


def summarize_bootstrap_stability(observed_df, bootstrap_df):
    observed_ranked = observed_df.sort_values('Comprehensive_Severity_Score', ascending=False).copy()
    observed_ranked['Observed_Rank'] = np.arange(1, len(observed_ranked) + 1)

    summary_records = []
    for tissue, group in bootstrap_df.groupby('Tissue'):
        scores = group['Comprehensive_Severity_Score']
        ranks = group['Bootstrap_Rank']
        top3_probability = float((ranks <= 3).mean())

        if top3_probability >= 0.8:
            stability_label = 'Highly stable'
        elif top3_probability >= 0.5:
            stability_label = 'Moderately stable'
        else:
            stability_label = 'Variable'

        summary_records.append({
            'Tissue': tissue,
            'Bootstrap_Mean_Score': float(scores.mean()),
            'Bootstrap_Score_CI_Low': float(scores.quantile(0.025)),
            'Bootstrap_Score_CI_High': float(scores.quantile(0.975)),
            'Bootstrap_Mean_Rank': float(ranks.mean()),
            'Bootstrap_Rank_CI_Low': float(ranks.quantile(0.025)),
            'Bootstrap_Rank_CI_High': float(ranks.quantile(0.975)),
            'Top1_Probability': float((ranks == 1).mean()),
            'Top3_Probability': top3_probability,
            'Rank_Stability_Label': stability_label
        })

    summary_df = pd.DataFrame(summary_records).set_index('Tissue')
    final_df = observed_ranked.join(summary_df, how='left')
    return final_df.sort_values('Observed_Rank')


def run_bootstrap_stability(omics_registry, observed_df, n_bootstraps=N_BOOTSTRAPS, seed=BOOTSTRAP_SEED):
    """
    通过样本列有放回重采样评估 EWM-TOPSIS 综合严重度排名的稳定性。
    """
    print(f"\n 正在执行 {n_bootstraps} 次 bootstrap 稳定性分析")

    scoring_inputs = build_scoring_inputs(omics_registry) if isinstance(omics_registry, dict) else omics_registry
    master_rng = np.random.default_rng(seed=seed)
    bootstrap_records = []

    for i in range(n_bootstraps):
        if (i + 1) % 100 == 0 or i == 0:
            print(f"   [+] 进度: {i + 1}/{n_bootstraps}")

        bootstrap_rng = np.random.default_rng(master_rng.integers(0, 2**32 - 1))
        boot_inputs = bootstrap_scoring_inputs(scoring_inputs, bootstrap_rng)
        boot_df, _ = run_pipeline(boot_inputs, shuffle=False, rng=bootstrap_rng, use_rng_for_scoring=True)
        boot_ranked = boot_df.sort_values('Comprehensive_Severity_Score', ascending=False).copy()
        boot_ranked['Bootstrap_Rank'] = np.arange(1, len(boot_ranked) + 1)
        boot_ranked['Bootstrap_Iteration'] = i + 1

        bootstrap_records.append(boot_ranked.reset_index())

    bootstrap_df = pd.concat(bootstrap_records, ignore_index=True)
    final_df = summarize_bootstrap_stability(observed_df, bootstrap_df)

    return final_df, bootstrap_df


# ================= 3. 统计显著性：Permutation Test =================
def run_permutation_test(omics_registry, observed_df, n_permutations=N_PERMUTATIONS, seed=20240624):
    """
    通过随机打乱样本标签，检验 Comprehensive_Severity_Score 的统计显著性
    """
    print(f"\n 正在执行 {n_permutations} 次置换检验 (Permutation Test)")

    # 记录随机置换过程中，每个组织的随机得分
    null_distributions = {tissue: [] for tissue in observed_df.index}

    scoring_inputs = build_scoring_inputs(omics_registry) if isinstance(omics_registry, dict) else omics_registry
    master_rng = np.random.default_rng(seed=seed)

    for i in range(n_permutations):
        if (i + 1) % 100 == 0 or i == 0:
            print(f"   [+] 进度: {i + 1}/{n_permutations}")

        # shuffle=True 时，标签被打乱
        permutation_rng = np.random.default_rng(master_rng.integers(0, 2**32 - 1))
        random_df, _ = run_pipeline(scoring_inputs, shuffle=True, rng=permutation_rng)

        for tissue in observed_df.index:
            if tissue in random_df.index:
                null_distributions[tissue].append(random_df.loc[tissue, 'Comprehensive_Severity_Score'])

    # 计算 p-value：随机得分 >= 观测得分的概率
    p_values = []
    for tissue in observed_df.index:
        obs_score = observed_df.loc[tissue, 'Comprehensive_Severity_Score']
        null_scores = np.array(null_distributions[tissue])
        # P-value 计算公式：(极端情况次数 + 1) / (置换总数 + 1)
        p_val = (np.sum(null_scores >= obs_score) + 1) / (n_permutations + 1)
        p_values.append(p_val)

    observed_df['P_Value'] = p_values
    observed_df['Significance'] = ['***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else 'ns' for p in
                                   p_values]

    return observed_df.sort_values('Comprehensive_Severity_Score', ascending=False)


def generate_missing_timepoints_report(omics_registry, out_file="Tables/missing_timepoints_report_new.csv"):
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    records = []
    for tissue in sorted(omics_registry.keys(), key=str.lower):
        available = set(omics_registry[tissue].keys())
        for tp in TIMEPOINT_ORDER:
            records.append({
                'Tissue': tissue,
                'Timepoint': tp,
                'Available': tp in available
            })
    report_df = pd.DataFrame(records)
    missing_df = report_df[~report_df['Available']]
    missing_df.to_csv(out_file, index=False, encoding='utf_8_sig')
    print(f"- 缺失时间点报告已保存至: {out_file}")
    return missing_df


# ================= 运行 =================
if __name__ == "__main__":
    omics_registry = build_dataset_registry(DATA_DIR)
    generate_missing_timepoints_report(omics_registry)
    scoring_inputs = build_scoring_inputs(omics_registry)

    observed_results, scores_df = run_pipeline(scoring_inputs, shuffle=False)
    final_bootstrap_ranking, bootstrap_scores = run_bootstrap_stability(
        scoring_inputs,
        observed_results,
        n_bootstraps=N_BOOTSTRAPS,
        seed=BOOTSTRAP_SEED
    )

    os.makedirs("Tables", exist_ok=True)
    bootstrap_scores.to_csv("bootstrap_scores_new.csv", index=False, encoding='utf_8_sig')
    final_bootstrap_ranking.reset_index().to_csv("final_ranking_bootstrap_new.csv", index=False, encoding='utf_8_sig')
    final_bootstrap_ranking.reset_index().to_csv("Tables/Table2_bootstrap_new.csv", index=False, encoding='utf_8_sig')
    print("- Bootstrap 逐轮得分已保存至: bootstrap_scores_new.csv")
    print("- Bootstrap 稳定性排名已保存至: final_ranking_bootstrap_new.csv")
    print("- Bootstrap Table 2 已保存至: Tables/Table2_bootstrap_new.csv")

    print("\n 最终结果：时空扰动多维融合排名 (bootstrap 稳定性):")
    print(final_bootstrap_ranking[[
        'Comprehensive_Severity_Score',
        'Observed_Rank',
        'Bootstrap_Mean_Rank',
        'Top1_Probability',
        'Top3_Probability',
        'Rank_Stability_Label'
    ]])

import os
import pandas as pd
import numpy as np
import re

DATA_DIR = "./data/"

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

    essential_cols = ['Accession', 'Gene Name', 'q-value'] + exp_cols + ctrl_cols

    # 提取子集
    df_clean = df[essential_cols].copy()

    # 3. 将 Accession 或 Gene Name 设为 Index，方便后续矩阵对齐
    # 用 Accession 作为主键，因为 Gene Name 可能有重复
    df_clean.set_index('Accession', inplace=True)

    return df_clean, exp_cols, ctrl_cols


def build_dataset_registry(data_dir):
    """
    遍历目录，构建全局数据注册表
    返回格式: registry['肺']['A'] = DataFrame
    """
    registry = {}

    for filename in os.listdir(data_dir):
        if not filename.endswith('.xlsx'):
            continue

        # 解析文件名获取 Tissue 和 Timepoint
        basename = filename.replace('.xlsx', '')
        parts = basename.split('_')
        tissue = parts[0]  # 比如 '肺'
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


# ================= 运行测试 =================
if __name__ == "__main__":
    # 运行你的 Loader
    omics_registry = build_dataset_registry(DATA_DIR)

    # 测试打印其中一个看看对不对
    print(omics_registry['肺']['A']['data'].head())
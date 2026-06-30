import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
import math

from data_preprocessing_scoring import build_dataset_registry


def format_tissue_label(tissue):
    text = str(tissue)
    return text[:1].upper() + text[1:]


def orient_pca_axes(pca_df, pca, anchor_start='Control', anchor_end='Day 7'):
    """Fix arbitrary PCA axis signs so reruns do not mirror the trajectory plots."""
    oriented = pca_df.copy()
    centroids = oriented.groupby('Condition')[['PC1', 'PC2']].mean()

    if {anchor_start, anchor_end}.issubset(centroids.index):
        delta_pc1 = centroids.loc[anchor_end, 'PC1'] - centroids.loc[anchor_start, 'PC1']
        pc1_sign = 1 if delta_pc1 >= 0 else -1
    else:
        pc1_loadings = pca.components_[0]
        pc1_anchor = pc1_loadings[np.argmax(np.abs(pc1_loadings))]
        pc1_sign = 1 if pc1_anchor >= 0 else -1

    pc2_loadings = pca.components_[1]
    pc2_anchor = pc2_loadings[np.argmax(np.abs(pc2_loadings))]
    pc2_sign = 1 if pc2_anchor >= 0 else -1

    oriented['PC1'] *= pc1_sign
    oriented['PC2'] *= pc2_sign
    return oriented


def plot_global_pca_grid(registry):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import KNNImputer
    import math

    print("\n🌐 构建优化版 3×3 PCA 全景图...")

    tissues = list(registry.keys())
    n_cols = 3
    n_rows = math.ceil(len(tissues) / n_cols)

    sns.set_style("white")
    plt.rcParams['font.sans-serif'] = ['Arial']

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4.5 * n_rows))
    axes = axes.flatten()

    palette = {
        'Control': '#9E9E9E',
        'Day 1': '#4C72B0',
        'Day 2': '#6BAED6',
        'Day 3': '#FDAE6B',
        'Day 5': '#F16913',
        'Day 7': '#A50F15'
    }

    time_labels = {'A': 'Day 1', 'B': 'Day 2', 'C': 'Day 3', 'D': 'Day 5', 'E': 'Day 7'}

    trajectory_strength = {}

    for i, tissue in enumerate(tissues):
        ax = axes[i]

        merged_df = pd.DataFrame()
        labels = []

        # ===== 数据整合 =====
        if 'A' in registry[tissue]:
            ctrl_cols = registry[tissue]['A']['ctrl_cols']
            df_ctrl = np.log2(registry[tissue]['A']['data'][ctrl_cols].replace(0, np.nan))
            merged_df = df_ctrl
            labels += ['Control'] * len(ctrl_cols)

        for tp in ['A', 'B', 'C', 'D', 'E']:
            if tp in registry[tissue]:
                exp_cols = registry[tissue][tp]['exp_cols']
                df_exp = np.log2(registry[tissue][tp]['data'][exp_cols].replace(0, np.nan))
                merged_df = merged_df.join(df_exp, how='outer')
                labels += [time_labels[tp]] * len(exp_cols)

        if merged_df.empty:
            ax.set_visible(False)
            continue

        # ===== 预处理 =====
        merged_df = merged_df.dropna(thresh=int(merged_df.shape[1] * 0.5))
        data = KNNImputer(n_neighbors=5).fit_transform(merged_df.T).T

        X = StandardScaler().fit_transform(data.T)

        # ===== PCA =====
        pca = PCA(n_components=2)  # 第一步：先实例化并赋值给 pca 变量
        pcs = pca.fit_transform(X)  # 第二步：再进行拟合降维

        pca_df = pd.DataFrame(pcs, columns=['PC1', 'PC2'])
        pca_df['Condition'] = labels
        pca_df = orient_pca_axes(pca_df, pca)

        # ===== 样本点（弱化）=====
        sns.scatterplot(
            data=pca_df,
            x='PC1', y='PC2',
            hue='Condition',
            palette=palette,
            s=35,
            alpha=0.5,
            edgecolor=None,
            legend=False,
            ax=ax
        )

        # ===== centroid =====
        centroids = pca_df.groupby('Condition')[['PC1', 'PC2']].mean()
        order = ['Control', 'Day 1', 'Day 2', 'Day 3', 'Day 5', 'Day 7']
        centroids = centroids.loc[[c for c in order if c in centroids.index]]

        # ===== trajectory =====
        ax.plot(
            centroids['PC1'],
            centroids['PC2'],
            color='black',
            linewidth=1.5,
            zorder=3
        )

        # ===== centroid 点 =====
        ax.scatter(
            centroids['PC1'],
            centroids['PC2'],
            s=70,
            color=[palette[c] for c in centroids.index],
            edgecolor='black',
            zorder=4
        )

        # ===== 计算轨迹长度（用于高亮）=====
        dist = np.sum(np.sqrt(np.diff(centroids['PC1'])**2 + np.diff(centroids['PC2'])**2))
        trajectory_strength[tissue] = dist

        # ===== 美化 =====
        ax.axhline(0, linestyle='--', color='grey', linewidth=0.8)
        ax.axvline(0, linestyle='--', color='grey', linewidth=0.8)

        ax.set_title(format_tissue_label(tissue), fontsize=12, fontweight='bold')
        var_pc1 = pca.explained_variance_ratio_[0] * 100
        var_pc2 = pca.explained_variance_ratio_[1] * 100
        ax.set_xlabel(f"PC1 ({var_pc1:.1f}%)", fontsize=10)
        ax.set_ylabel(f"PC2 ({var_pc2:.1f}%)", fontsize=10)

        sns.despine(ax=ax)

    # ===== 高亮最强扰动组织 =====
    strongest = max(trajectory_strength, key=trajectory_strength.get)
    weakest = min(trajectory_strength, key=trajectory_strength.get)

    for ax in axes:
        if ax.get_title() == format_tissue_label(strongest):
            for spine in ax.spines.values():
                spine.set_edgecolor('red')
                spine.set_linewidth(2)
        elif ax.get_title() == format_tissue_label(weakest):
            for spine in ax.spines.values():
                spine.set_edgecolor('blue')
                spine.set_linewidth(2)

    # ===== 统一 legend =====
    handles = [plt.Line2D([0], [0], marker='o', color='w',
                         markerfacecolor=palette[k], markersize=6, label=k)
               for k in palette]

    fig.legend(handles=handles,
               loc='lower center',
               bbox_to_anchor=(0.5, 0.015),
               ncol=6,
               frameon=False)

    plt.suptitle("C: Tissue-specific proteomic state trajectories",
                 fontsize=16,
                 fontweight='bold',
                 x=0.055,
                 y=0.985,
                 ha='left')

    plt.tight_layout(rect=[0, 0.08, 1, 0.965])

    plt.savefig("Figure_1C_PCA_leftaligned_new.png", dpi=600, bbox_inches='tight')
    plt.savefig("Figure_1C_PCA_leftaligned_new.pdf", dpi=600, bbox_inches='tight')


    print(f"✅ 已高亮：最强扰动 = {strongest}，最稳定 = {weakest}")


# ================= 执行区 =================
if __name__ == "__main__":
    # 直接传入你之前加载好的 omics_registry 即可
    DATA_DIR = "./data/"
    omics_registry = build_dataset_registry(DATA_DIR)
    plot_global_pca_grid(omics_registry)

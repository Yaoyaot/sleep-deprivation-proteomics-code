import pickle

import requests
import networkx as nx
import pandas as pd
from core_modules_hubs import get_tissue_specific_top_pathways, extract_hub_candidates


def identify_hub_biomarkers(gene_list, species_id=10090, score_threshold=0.4, top_n=3):
    """
    通过调用 STRING API 构建 PPI 网络，并计算图论拓扑特征寻找 Hub 蛋白。
    :param gene_list: 候选基因列表
    :param species_id: 10090 是小鼠 (Mus musculus) 的 NCBI Taxonomy ID
    :param score_threshold: PPI 互作置信度阈值 (0.4为中等置信，0.7为高置信)
    """
    if not gene_list:
        print("基因列表为空，无法进行网络分析。")
        return None

    print(f"\n 正在向 STRING 数据库发起 API 请求 (包含 {len(gene_list)} 个基因)...")

    # 1. 设置 STRING API 参数
    string_api_url = "https://version-12-0.string-db.org/api/json/network"
    params = {
        "identifiers": "%0d".join(gene_list),  # 基因名用回车符拼接
        "species": species_id,
        "required_score": int(score_threshold * 1000)  # STRING 要求 0-1000 的整数
    }

    # 2. 发起请求获取网络边 (Edges)
    try:
        response = requests.post(string_api_url, data=params)
        response.raise_for_status()
        interactions = response.json()
    except Exception as e:
        print(f" STRING API 请求失败: {e}")
        return None

    if not interactions:
        print(" 这些基因在 STRING 数据库中没有发现满足阈值的相互作用。")
        return None

    # 3. 使用 NetworkX 构建无向图 (Undirected Graph)
    print(" 正在本地构建蛋白质相互作用 (PPI) 网络拓扑图...")
    G = nx.Graph()

    for edge in interactions:
        node_A = edge['preferredName_A']
        node_B = edge['preferredName_B']
        score = edge['score']
        # 添加边，并附带置信度权重
        G.add_edge(node_A, node_B, weight=score)

    print(f"   [+] 网络构建完成: 共包含 {G.number_of_nodes()} 个节点，{G.number_of_edges()} 条连线。")

    # 4. 计算图论核心指标：度中心性 (Degree Centrality)
    # 度中心性：与该节点直接相连的节点数比例，数值越高说明该蛋白在网络中越处于“交通枢纽”位置
    degree_dict = nx.degree_centrality(G)

    # 可选补充计算：中介中心性 (Betweenness Centrality) - 衡量它是多少条最短路径的必经之路
    betweenness_dict = nx.betweenness_centrality(G, weight='weight')

    # 5. 汇总结果
    hub_records = []
    for node in G.nodes():
        hub_records.append({
            'Gene': node,
            'Degree_Centrality': degree_dict[node],
            'Betweenness_Centrality': betweenness_dict[node],
            'Degree_Count': G.degree(node)  # 实际相连的边数
        })

    hub_df = pd.DataFrame(hub_records)

    # 按照度中心性降序排列，抓出真正的 Hubs!
    hub_df = hub_df.sort_values(by=['Degree_Centrality', 'Betweenness_Centrality'], ascending=False).reset_index(
        drop=True)

    print(f"\n 基于图论计算出的 Top {top_n} 核心标志物 (Hub Biomarkers):")
    print(hub_df.head(top_n).to_string(index=False))

    return hub_df


# ================= 测试运行 =================
if __name__ == "__main__":
    # lung, liver, Hippocampus, colon, Cerebral cortex, kidney, intestine, heart, Brown fat
    tissue = "intestine"
    CACHE_FILE = f'gsea_results_cache_{tissue}.pkl'
    with open(CACHE_FILE, 'rb') as f:
        temporal_results = pickle.load(f)
    core_modules = get_tissue_specific_top_pathways(temporal_results, top_n=4)
    test_genes = extract_hub_candidates(temporal_results, core_modules, target_timepoint='D')

    hubs_df = identify_hub_biomarkers(test_genes)

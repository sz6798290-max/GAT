import numpy as np
import networkx as nx
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_networkx, to_undirected, remove_self_loops

# 加载Cora
data = Planetoid(root='/tmp/Cora', name='Cora')[0]
data.edge_index = to_undirected(data.edge_index)
data.edge_index, _ = remove_self_loops(data.edge_index)
G = to_networkx(data, to_undirected=True)

# 模拟不同深度L下的感受野
for L in [1, 2, 3, 4]:
    receptive_fields = {}
    for node in G.nodes():
        # 获取L-hop邻域（包括自身）
        rf = set(nx.single_source_shortest_path_length(G, node, cutoff=L).keys())
        receptive_fields[node] = rf
    
    # 随机采样一些节点对，计算重叠系数和它们在原始特征空间中的余弦相似度
    nodes = list(G.nodes())
    np.random.seed(0)
    sample_pairs = [(np.random.choice(nodes), np.random.choice(nodes)) for _ in range(500)]
    
    overlaps, similarities = [], []
    for u, v in sample_pairs:
        if u == v: continue
        rf_u, rf_v = receptive_fields[u], receptive_fields[v]
        overlap = len(rf_u & rf_v) / min(len(rf_u), len(rf_v))
        # 原始特征余弦相似度（作为“嵌入趋同”的代理）
        feat_u = data.x[u].numpy()
        feat_v = data.x[v].numpy()
        sim = np.dot(feat_u, feat_v) / (np.linalg.norm(feat_u) * np.linalg.norm(feat_v) + 1e-8)
        overlaps.append(overlap)
        similarities.append(sim)
    
    # 计算重叠系数与特征相似度的相关性
    corr = np.corrcoef(overlaps, similarities)[0, 1]
    print(f"L={L}-hop: 感受野重叠系数 vs. 特征相似度的相关系数 = {corr:.4f}")

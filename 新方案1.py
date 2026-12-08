import numpy as np
import networkx as nx

def association_profile(G, node, max_dist=4):
    """计算一个节点在关联方案下的关系剖面：每个距离上有多少个节点"""
    dist = nx.single_source_shortest_path_length(G, node, cutoff=max_dist)
    profile = np.zeros(max_dist + 1, dtype=int)
    for d in dist.values():
        profile[d] += 1
    return profile

def compare_profiles(G, nodes):
    """比较不同节点的关联方案剖面和标准邻域平均的区分度"""
    profiles = {n: association_profile(G, n) for n in nodes}
    # 标准邻域平均：只看距离1的邻居数
    standard = {n: np.array([len(list(G.neighbors(n)))]) for n in nodes}
    
    print(f"{'Node':>6} {'Association Profile':>30} {'Standard (deg)':>15}")
    print("-" * 55)
    for n in nodes:
        print(f"{n:>6} {str(profiles[n]):>30} {str(standard[n]):>15}")
    
    # 计算剖面之间的区分度：两两距离的平均
    prof_matrix = np.array([profiles[n] for n in nodes], dtype=float)
    std_matrix = np.array([standard[n] for n in nodes], dtype=float)
    
    # 标准化后计算平均欧氏距离
    prof_norm = prof_matrix / (prof_matrix.sum(axis=1, keepdims=True) + 1e-8)
    std_norm = std_matrix / (std_matrix.sum(axis=1, keepdims=True) + 1e-8)
    
    def avg_pairwise_dist(mat):
        n = mat.shape[0]
        dists = []
        for i in range(n):
            for j in range(i+1, n):
                dists.append(np.linalg.norm(mat[i] - mat[j]))
        return np.mean(dists)
    
    prof_sep = avg_pairwise_dist(prof_norm)
    std_sep = avg_pairwise_dist(std_norm)
    
    print(f"\n平均两两区分度 (越高越好):")
    print(f"  关联方案剖面: {prof_sep:.4f}")
    print(f"  标准邻居数  : {std_sep:.4f}")
    print(f"  比值        : {prof_sep / (std_sep + 1e-8):.2f}x")

# 测试：5节点路径图
G = nx.path_graph(5)
print("=" * 55)
print("5节点路径图 (1-2-3-4-5)")
print("=" * 55)
compare_profiles(G, list(G.nodes()))

print("\n" + "=" * 55)
print("同一个图，但标准GNN在深层会把节点3和节点1混在一起")
print("关联方案剖面显示它们在距离2/3/4上完全不同")
print("=" * 55)

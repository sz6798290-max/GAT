import numpy as np
import networkx as nx
import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_networkx, to_undirected, remove_self_loops
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ============================================================
# 加载 Cora，转成 NetworkX
# ============================================================
data = Planetoid(root='/tmp/Cora', name='Cora')[0]
data.edge_index = to_undirected(data.edge_index)
data.edge_index, _ = remove_self_loops(data.edge_index)
G = to_networkx(data, to_undirected=True)
labels = data.y.numpy()
N = len(labels)

# ============================================================
# 关联方案剖面：每个节点在距离 0..K 上的节点数
# ============================================================
K = 4
profiles = np.zeros((N, K + 1), dtype=float)
for n in range(N):
    dist = nx.single_source_shortest_path_length(G, n, cutoff=K)
    for d in dist.values():
        profiles[n, d] += 1

# 归一化：除以总节点数，得到每个距离上的比例
profiles = profiles / N

print(f'Cora: {N} nodes, profile shape = {profiles.shape}')
print(f'平均剖面（前5个节点）:\n{profiles[:5]}')

# ============================================================
# 用剖面特征做逻辑回归分类
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    profiles, labels, test_size=0.3, random_state=0, stratify=labels
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

clf = LogisticRegression(max_iter=1000, multi_class='multinomial')
clf.fit(X_train_s, y_train)
acc = clf.score(X_test_s, y_test)
print(f'\n关联方案剖面 + 逻辑回归 测试准确率: {acc:.4f}')
print(f'随机猜测基线 (1/7): {1/7:.4f}')

# ============================================================
# 对照：只用度数（标准 GCN 能直接看到的信息）
# ============================================================
degrees = np.array([G.degree(n) for n in range(N)]).reshape(-1, 1)
X_train_d, X_test_d, _, _ = train_test_split(
    degrees, labels, test_size=0.3, random_state=0, stratify=labels
)
scaler_d = StandardScaler()
clf_d = LogisticRegression(max_iter=1000, multi_class='multinomial')
clf_d.fit(scaler_d.fit_transform(X_train_d), y_train)
acc_d = clf_d.score(scaler_d.transform(X_test_d), y_test)
print(f'\n仅用度数 + 逻辑回归 测试准确率: {acc_d:.4f}')

# ============================================================
# 对照：随机噪声特征
# ============================================================
noise = np.random.randn(N, K + 1)
X_train_n, X_test_n, _, _ = train_test_split(
    noise, labels, test_size=0.3, random_state=0, stratify=labels
)
clf_n = LogisticRegression(max_iter=1000, multi_class='multinomial')
clf_n.fit(X_train_n, y_train)
acc_n = clf_n.score(X_test_n, y_test)
print(f'\n随机噪声特征 + 逻辑回归 测试准确率: {acc_n:.4f}')

print('\n' + '='*50)
print('判断标准：')
print(f'  关联方案剖面 ({acc:.4f}) 是否明显高于随机噪声 ({acc_n:.4f})？')
print(f'  如果是，说明剖面携带了任务相关结构信息。')
print('='*50)

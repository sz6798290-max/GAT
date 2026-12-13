import numpy as np
import torch
import networkx as nx
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops
from sklearn.metrics import mutual_info_score
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# 加载数据
# ============================================================
def load_dataset(name):
    if name == 'Cora':
        data = Planetoid(root='/tmp/Cora', name='Cora')[0]
    elif name == 'Chameleon':
        data = WikipediaNetwork(root='/tmp/Wiki', name='chameleon')[0]
    data.edge_index = to_undirected(data.edge_index)
    data.edge_index, _ = remove_self_loops(data.edge_index)
    if data.x.is_sparse: data.x = data.x.to_dense()
    data.x = torch.nan_to_num(data.x).float()
    data.y = data.y.long()
    if data.train_mask.dim() > 1:
        data.train_mask = data.train_mask[:, 0]
        data.val_mask = data.val_mask[:, 0]
        data.test_mask = data.test_mask[:, 0]
    return data

def to_nx(edge_index, num_nodes):
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    row, col = edge_index.cpu().numpy()
    G.add_edges_from(zip(row.tolist(), col.tolist()))
    return G

# ============================================================
# 四种候选结构信号
# ============================================================
def signal_degree(G):
    return np.array([G.degree(n) for n in G.nodes()], dtype=float)

def signal_clustering(G):
    cc = nx.clustering(G)
    return np.array([cc[n] for n in G.nodes()], dtype=float)

def signal_kcore(G):
    kc = nx.core_number(G)
    return np.array([kc[n] for n in G.nodes()], dtype=float)

def signal_qwalk_fingerprint(edge_index, num_nodes, time_scales=[0.5, 1.0, 2.0, 4.0]):
    """量子行走指纹（多尺度返回概率），返回每个节点的指纹向量"""
    row, col = edge_index.cpu().numpy()
    A = torch.zeros(num_nodes, num_nodes)
    A[row, col] = 1.0
    A = (A + A.T).clamp(max=1.0)
    deg = A.sum(1).clamp(min=1.0)
    D_inv_sqrt = torch.diag(deg.pow(-0.5))
    L = torch.eye(num_nodes) - D_inv_sqrt @ A @ D_inv_sqrt
    L = (L + L.T) / 2
    eigvals, eigvecs = torch.linalg.eigh(L)
    V_sq = eigvecs ** 2
    fps = []
    for t in time_scales:
        cos_part = V_sq @ torch.cos(eigvals * t)
        sin_part = V_sq @ torch.sin(eigvals * t)
        fps.append(cos_part ** 2 + sin_part ** 2)
    return torch.stack(fps, dim=1).numpy()  # (N, K)

# ============================================================
# 互信息估计：先离散化，再算 MI
# ============================================================
def discretize(signal, n_bins=10):
    """把连续信号按分位数分成 n_bins 个桶"""
    if signal.ndim == 1:
        signal = signal.reshape(-1, 1)
    discretized = np.zeros_like(signal, dtype=int)
    for j in range(signal.shape[1]):
        col = signal[:, j]
        if np.std(col) < 1e-8:
            discretized[:, j] = 0
            continue
        bins = np.quantile(col, np.linspace(0, 1, n_bins + 1))
        bins = np.unique(bins)
        if len(bins) < 2:
            discretized[:, j] = 0
        else:
            discretized[:, j] = np.digitize(col, bins[1:-1])
    return discretized

def signal_label_mi(signal, labels, n_bins=10):
    """离散化后计算信号与标签的互信息。
    对多列信号，每列单独算 MI，取平均和最大值。"""
    disc = discretize(signal, n_bins)
    if disc.ndim == 1:
        disc = disc.reshape(-1, 1)
    mis = [mutual_info_score(disc[:, j], labels) for j in range(disc.shape[1])]
    return np.mean(mis), np.max(mis), mis

# ============================================================
# 主实验
# ============================================================
for ds_name in ['Cora', 'Chameleon']:
    print(f'\n{"="*70}\n{ds_name}\n{"="*70}')
    data = load_dataset(ds_name)
    y = data.y.numpy()
    train_mask = data.train_mask.numpy()
    G = to_nx(data.edge_index, data.num_nodes)
    print(f'  nodes={data.num_nodes}, edges={data.num_edges}, '
          f'classes={int(y.max())+1}, train_nodes={train_mask.sum()}')

    # 只在训练节点上算 MI（避免用测试标签）
    y_train = y[train_mask]

    signals = {
        'Degree': signal_degree(G)[train_mask],
        'Clustering Coef': signal_clustering(G)[train_mask],
        'k-Core': signal_kcore(G)[train_mask],
    }

    # 量子行走指纹：每个时间尺度单独算 MI
    print('  计算量子行走指纹...')
    t0 = time.time()
    qw = signal_qwalk_fingerprint(data.edge_index, data.num_nodes)
    print(f'  指纹计算耗时: {time.time()-t0:.1f}s')
    qw_train = qw[train_mask]
    signals['QW FP (多尺度)'] = qw_train

    # 计算每个信号的 MI
    print(f'\n  {"Signal":>22} {"MI_mean":>10} {"MI_max":>10} {"MI_per_dim":>30}')
    print('  ' + '-' * 78)
    results = {}
    for name, sig in signals.items():
        if sig.ndim == 1:
            sig = sig.reshape(-1, 1)
        mi_mean, mi_max, mi_all = signal_label_mi(sig, y_train)
        results[name] = (mi_mean, mi_max)
        per_dim = ', '.join([f'{m:.4f}' for m in mi_all[:8]])
        if len(mi_all) > 8:
            per_dim += '...'
        print(f'  {name:>22} {mi_mean:>10.4f} {mi_max:>10.4f}   [{per_dim}]')

    # 对照：随机信号
    np.random.seed(0)
    random_sig = np.random.randn(train_mask.sum(), 5)
    mi_mean_rand, mi_max_rand, _ = signal_label_mi(random_sig, y_train)
    print(f'  {"Random (baseline)":>22} {mi_mean_rand:>10.4f} {mi_max_rand:>10.4f}')

    # 对照：原始特征的前几个维度的 MI（作为“强信号”参考）
    x_train = data.x[train_mask].numpy()
    mi_mean_x, mi_max_x, _ = signal_label_mi(x_train, y_train)
    print(f'  {"Original Features":>22} {mi_mean_x:>10.4f} {mi_max_x:>10.4f}  (参考上限)')

    # 排序
    print(f'\n  信号按 MI_mean 排序:')
    sorted_results = sorted(results.items(), key=lambda kv: -kv[1][0])
    for name, (mi_m, mi_x) in sorted_results:
        print(f'    {name:>22}: MI_mean={mi_m:.4f}, MI_max={mi_x:.4f}')
    print(f'    {"(random)":>22}: MI_mean={mi_mean_rand:.4f}')

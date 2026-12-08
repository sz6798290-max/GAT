import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.cluster.hierarchy import linkage, cophenet
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from torch_geometric.datasets import Planetoid
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected, remove_self_loops

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# p-adic 风格层次权重：对特征做层次聚类，用 cophenetic 距离
# ============================================================
def compute_hierarchical_weights(X, edge_index, method='average', max_dim=128):
    """对节点特征做层次聚类，用 cophenetic 距离转为边权重：
       共享祖先越深（cophenetic 距离越小）=> 权重越大。"""
    X_np = X.detach().cpu().numpy()
    if X_np.shape[1] > max_dim:
        X_np = PCA(n_components=max_dim, random_state=0).fit_transform(X_np)
    Z = linkage(X_np, method=method)
    _, coph_condensed = cophenet(Z)
    coph = squareform(coph_condensed)
    max_coph = coph.max() + 1e-8
    row, col = edge_index.cpu().numpy()
    d = coph[row, col]
    w = 1.0 - d / max_coph
    w = np.clip(w, 1e-3, 1.0)
    return torch.tensor(w, dtype=torch.float, device=edge_index.device)

# ============================================================
# GCN 与 MLP
# ============================================================
class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_dim, hidden))
        for _ in range(n_layers - 2):
            self.convs.append(GCNConv(hidden, hidden))
        self.convs.append(GCNConv(hidden, out_dim))
    def forward(self, x, edge_index, edge_weight=None):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_weight=edge_weight)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x

class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.fc2(x)

def train_eval_gcn(data, use_weight, seed=0, epochs=200, lr=0.01, wd=5e-4):
    torch.manual_seed(seed); np.random.seed(seed)
    model = GCN(data.x.shape[1], 64, int(data.y.max())+1, n_layers=2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    ew = compute_hierarchical_weights(data.x, data.edge_index) if use_weight else None
    best_val, best_test = 0, 0
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index, edge_weight=ew)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index, edge_weight=ew)
            val = (out[data.val_mask].argmax(1) == data.y[data.val_mask]).float().mean().item()
            if val > best_val:
                best_val = val
                best_test = (out[data.test_mask].argmax(1) == data.y[data.test_mask]).float().mean().item()
    return best_test

def train_eval_mlp(data, seed=0, epochs=200, lr=0.01, wd=5e-4):
    torch.manual_seed(seed)
    model = MLP(data.x.shape[1], 64, int(data.y.max())+1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best_val, best_test = 0, 0
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out = model(data.x)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(data.x)
            val = (out[data.val_mask].argmax(1) == data.y[data.val_mask]).float().mean().item()
            if val > best_val:
                best_val = val
                best_test = (out[data.test_mask].argmax(1) == data.y[data.test_mask]).float().mean().item()
    return best_test

# ============================================================
# 合成图：嵌套随机块模型（严格层次结构）
# ============================================================
def lcp_bits(a, b, levels):
    if a == b:
        return levels
    for k in range(1, levels + 1):
        if (a >> k) == (b >> k):
            return levels - k
    return 0

def make_nested_sbm(levels=3, fanout=2, n_per_leaf=20,
                    p_within=0.3, p_between=0.005,
                    noise=1.5, feat_dim=16, seed=0):
    rng = np.random.default_rng(seed)
    n_leaves = fanout ** levels
    N = n_leaves * n_per_leaf
    leaf_of = np.repeat(np.arange(n_leaves), n_per_leaf)

    # 特征：按层级生成（共享父节点的叶子特征更相似）
    feat = np.zeros((n_leaves, feat_dim))
    for level in range(levels):
        step = fanout ** (levels - level - 1)
        n_anc = n_leaves // step
        anc_mean = rng.normal(0, 1.0, (n_anc, feat_dim))
        for l in range(n_leaves):
            feat[l] += anc_mean[l // step]
    feat = feat / levels
    X = feat[leaf_of] + noise * rng.normal(0, 1, (N, feat_dim))

    # 边：概率由共享祖先深度决定
    edges = []
    for i in range(N):
        for j in range(i+1, N):
            depth = lcp_bits(leaf_of[i], leaf_of[j], levels)
            p = p_between + (p_within - p_between) * (depth / levels)
            if rng.random() < p:
                edges.append((i, j)); edges.append((j, i))
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.zeros((2,0), dtype=torch.long)

    labels = torch.tensor(leaf_of, dtype=torch.long)
    X_t = torch.tensor(X, dtype=torch.float)

    perm = torch.randperm(N)
    n_train = int(0.6 * N); n_val = int(0.2 * N)
    train_mask = torch.zeros(N, dtype=torch.bool); train_mask[perm[:n_train]] = True
    val_mask = torch.zeros(N, dtype=torch.bool); val_mask[perm[n_train:n_train+n_val]] = True
    test_mask = torch.zeros(N, dtype=torch.bool); test_mask[perm[n_train+n_val:]] = True

    return Data(x=X_t, edge_index=edge_index, y=labels,
                train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)

# ============================================================
# 实验 1：Cora
# ============================================================
print('\n' + '='*60)
print('Cora（标准节点分类）')
print('='*60)
cora = Planetoid(root='/tmp/Cora', name='Cora')[0].to(device)
cora.edge_index = to_undirected(cora.edge_index)
cora.edge_index, _ = remove_self_loops(cora.edge_index)
if cora.x.is_sparse:
    cora.x = cora.x.to_dense()
cora.x = torch.nan_to_num(cora.x).float()
print(f'  nodes={cora.num_nodes}, edges={cora.num_edges}, classes={int(cora.y.max())+1}')

cora_mlp = np.mean([train_eval_mlp(cora, seed=s) for s in [0,1,2]])
cora_std = np.mean([train_eval_gcn(cora, use_weight=False, seed=s) for s in [0,1,2]])
cora_wgt = np.mean([train_eval_gcn(cora, use_weight=True,  seed=s) for s in [0,1,2]])
print(f'  MLP           : {cora_mlp:.4f}')
print(f'  GCN (uniform) : {cora_std:.4f}')
print(f'  GCN (p-adic w): {cora_wgt:.4f}')
print(f'  Δ (weighted - uniform): {cora_wgt - cora_std:+.4f}')

# ============================================================
# 实验 2：嵌套随机块模型
# ============================================================
print('\n' + '='*60)
print('嵌套随机块模型（严格层次结构）')
print('='*60)
sbm = make_nested_sbm().to(device)
print(f'  nodes={sbm.num_nodes}, edges={sbm.num_edges}, classes={int(sbm.y.max())+1}')

sbm_mlp = np.mean([train_eval_mlp(sbm, seed=s) for s in [0,1,2]])
sbm_std = np.mean([train_eval_gcn(sbm, use_weight=False, seed=s) for s in [0,1,2]])
sbm_wgt = np.mean([train_eval_gcn(sbm, use_weight=True,  seed=s) for s in [0,1,2]])
print(f'  MLP           : {sbm_mlp:.4f}')
print(f'  GCN (uniform) : {sbm_std:.4f}')
print(f'  GCN (p-adic w): {sbm_wgt:.4f}')
print(f'  Δ (weighted - uniform): {sbm_wgt - sbm_std:+.4f}')

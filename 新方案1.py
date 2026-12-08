import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.cluster.hierarchy import linkage, cophenet
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# p-adic 层次权重
# ============================================================
def compute_hierarchical_weights(X, edge_index, method='average', max_dim=128):
    X_np = X.detach().cpu().numpy()
    if X_np.shape[1] > max_dim:
        X_np = PCA(n_components=max_dim, random_state=0).fit_transform(X_np)
    Z = linkage(X_np, method=method)
    result = cophenet(Z)
    coph_condensed = result[1] if isinstance(result, tuple) else result
    coph = squareform(coph_condensed)
    max_coph = coph.max() + 1e-8
    row, col = edge_index.cpu().numpy()
    d = coph[row, col]
    w = 1.0 - d / max_coph
    w = np.clip(w, 1e-3, 1.0)
    return torch.tensor(w, dtype=torch.float, device=edge_index.device)

# ============================================================
# GCN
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

# ============================================================
# 嵌套 SBM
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
    feat = np.zeros((n_leaves, feat_dim))
    for level in range(levels):
        step = fanout ** (levels - level - 1)
        n_anc = n_leaves // step
        anc_mean = rng.normal(0, 1.0, (n_anc, feat_dim))
        for l in range(n_leaves):
            feat[l] += anc_mean[l // step]
    feat = feat / levels
    X = feat[leaf_of] + noise * rng.normal(0, 1, (N, feat_dim))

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
# 实验一：多种子稳定性（默认层次设定）
# ============================================================
print('\n' + '='*60)
print('实验一：嵌套SBM 多种子稳定性 (5 seeds)')
print('='*60)

SEEDS = [0, 1, 2, 3, 4]
sbm = make_nested_sbm().to(device)
print(f'  nodes={sbm.num_nodes}, edges={sbm.num_edges}, classes={int(sbm.y.max())+1}')

std_accs, wgt_accs = [], []
for s in SEEDS:
    std_acc = train_eval_gcn(sbm, use_weight=False, seed=s)
    wgt_acc = train_eval_gcn(sbm, use_weight=True,  seed=s)
    std_accs.append(std_acc); wgt_accs.append(wgt_acc)
    print(f'  seed={s}: uniform={std_acc:.4f}, p-adic={wgt_acc:.4f}, Δ={wgt_acc - std_acc:+.4f}')

std_mean, std_std = np.mean(std_accs), np.std(std_accs)
wgt_mean, wgt_std = np.mean(wgt_accs), np.std(wgt_accs)
print(f'\n  GCN (uniform): {std_mean:.4f} ± {std_std:.4f}')
print(f'  GCN (p-adic) : {wgt_mean:.4f} ± {wgt_std:.4f}')
print(f'  Δ mean       : {wgt_mean - std_mean:+.4f}')

# ============================================================
# 实验二：层次强度扫描
# ============================================================
print('\n' + '='*60)
print('实验二：层次强度扫描 (p_between 越小 = 层次越强)')
print('='*60)

# 固定 p_within=0.3，让 p_between 从 0.001（极强层次）到 0.05（弱层次）
P_BETWEEN_LIST = [0.001, 0.01, 0.05]
SCAN_SEEDS = [0, 1, 2]

scan_results = []
for pb in P_BETWEEN_LIST:
    sbm_scan = make_nested_sbm(p_between=pb, seed=0).to(device)
    n_edges = sbm_scan.num_edges
    std_list, wgt_list = [], []
    for s in SCAN_SEEDS:
        std_list.append(train_eval_gcn(sbm_scan, use_weight=False, seed=s))
        wgt_list.append(train_eval_gcn(sbm_scan, use_weight=True,  seed=s))
    std_m = np.mean(std_list); wgt_m = np.mean(wgt_list)
    scan_results.append((pb, n_edges, std_m, wgt_m, wgt_m - std_m))
    print(f'  p_between={pb:.3f} | edges={n_edges:>4} | '
          f'uniform={std_m:.4f} | p-adic={wgt_m:.4f} | Δ={wgt_m - std_m:+.4f}')

# ============================================================
# 汇总
# ============================================================
print('\n\n================ 汇总 ================')
print('\n[实验一：多种子稳定性]')
print(f'  uniform: {std_mean:.4f} ± {std_std:.4f}')
print(f'  p-adic : {wgt_mean:.4f} ± {wgt_std:.4f}')
print(f'  Δ      : {wgt_mean - std_mean:+.4f}')

print('\n[实验二：层次强度扫描]')
print(f"{'p_between':>12} {'#edges':>8} {'uniform':>10} {'p-adic':>10} {'Δ':>10}")
for pb, ne, sm, wm, d in scan_results:
    print(f"{pb:>12.3f} {ne:>8} {sm:>10.4f} {wm:>10.4f} {d:>+10.4f}")

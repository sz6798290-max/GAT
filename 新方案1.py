# ============================================================
# 预实验：Fiedler 值能否预判 GCN 在节点分类上的相对增益？
# 说明：torch_geometric 已安装，无需再 pip install
# 如果在 notebook cell 里首次运行，可先执行：!pip install torch_geometric -q
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
import time

from torch_geometric.datasets import Planetoid, Amazon, WikipediaNetwork, HeterophilousGraphDataset
from torch_geometric.utils import to_undirected, remove_self_loops

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 工具函数：计算 Fiedler 值
# ============================================================
def compute_fiedler(edge_index, num_nodes, dense_threshold=10000):
    """归一化拉普拉斯 L = I - Â 的 Fiedler 值（第二小特征值）。
    小图用稠密分解（绝对稳定），大图用 lobpcg。
    Fiedler 越大 => 传播越均匀 => GCN 相对增益预期越大。
    """
    row, col = edge_index.cpu().numpy()
    A = sp.coo_matrix((np.ones(len(row)), (row, col)), shape=(num_nodes, num_nodes))
    A = A + A.T
    A = (A > 0).astype(np.float64) + sp.eye(num_nodes)
    deg = np.array(A.sum(1)).flatten()
    D_inv_sqrt = sp.diags(1.0 / np.sqrt(deg))
    L = sp.eye(num_nodes) - D_inv_sqrt @ A @ D_inv_sqrt
    L = (L + L.T) / 2  # 强制对称

    t0 = time.time()
    if num_nodes <= dense_threshold:
        vals = np.linalg.eigvalsh(L.toarray())
        vals = np.sort(vals)
        fiedler = float(vals[1])
    else:
        from scipy.sparse.linalg import lobpcg
        X = np.random.randn(num_nodes, 4)
        vals, _ = lobpcg(L.tocsr(), X, largest=False, maxiter=1000, tol=1e-6)
        vals = np.sort(vals)
        fiedler = float(vals[1])
    elapsed = time.time() - t0
    print(f"  Fiedler 计算耗时: {elapsed:.2f}s")
    return fiedler


def get_adj_norm_torch(edge_index, num_nodes, device):
    """构建 torch 稀疏归一化邻接矩阵"""
    row, col = edge_index
    mask = row != col
    row, col = row[mask], col[mask]
    A = torch.sparse_coo_tensor(
        torch.stack([row, col]), torch.ones(len(row), device=device), (num_nodes, num_nodes)
    ).coalesce()
    A = A + A.t()
    A = (A > 0).float()
    idx = torch.arange(num_nodes, device=device)
    self_loop = torch.sparse_coo_tensor(
        torch.stack([idx, idx]), torch.ones(num_nodes, device=device), (num_nodes, num_nodes)
    )
    A = (A + self_loop).coalesce()
    deg = torch.sparse.sum(A, dim=1).to_dense()
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0
    D = torch.sparse_coo_tensor(torch.stack([idx, idx]), deg_inv_sqrt, (num_nodes, num_nodes))
    return torch.sparse.mm(torch.sparse.mm(D, A), D).coalesce()


# ============================================================
# 模型
# ============================================================
class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
    def forward(self, x, adj):
        return torch.sparse.mm(adj, self.linear(x))

class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.conv1 = GCNLayer(in_dim, hidden)
        self.conv2 = GCNLayer(hidden, out_dim)
    def forward(self, x, adj):
        x = F.relu(self.conv1(x, adj))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.conv2(x, adj)

class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.fc2(x)


def get_masks(data):
    """统一取单 split 的 mask；若数据集自带多个 split，取第一个"""
    if hasattr(data, 'train_mask') and data.train_mask is not None:
        tm, vm, te = data.train_mask, data.val_mask, data.test_mask
        if tm.dim() > 1: tm = tm[:, 0]
        if vm.dim() > 1: vm = vm[:, 0]
        if te.dim() > 1: te = te[:, 0]
        return tm, vm, te
    n = data.num_nodes
    idx = torch.randperm(n)
    a, b = int(0.6 * n), int(0.8 * n)
    tm = torch.zeros(n, dtype=torch.bool); tm[idx[:a]] = True
    vm = torch.zeros(n, dtype=torch.bool); vm[idx[a:b]] = True
    te = torch.zeros(n, dtype=torch.bool); te[idx[b:]] = True
    return tm, vm, te


def train_eval(model_type, data, adj_norm, masks, num_classes, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    tm, vm, te = masks
    in_dim = data.x.shape[1]
    hidden = 64
    if model_type == 'gcn':
        model = GCN(in_dim, hidden, num_classes).to(device)
    else:
        model = MLP(in_dim, hidden, num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    x, y = data.x, data.y
    best_val, best_test = 0.0, 0.0
    for epoch in range(200):
        model.train(); opt.zero_grad()
        out = model(x, adj_norm) if model_type == 'gcn' else model(x)
        loss = F.cross_entropy(out[tm], y[tm])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(x, adj_norm) if model_type == 'gcn' else model(x)
            val_acc = (out[vm].argmax(1) == y[vm]).float().mean().item()
            if val_acc > best_val:
                best_val = val_acc
                best_test = (out[te].argmax(1) == y[te]).float().mean().item()
    return best_test


# ============================================================
# 加载数据集
# ============================================================
print("\n加载数据集...")
datasets = {}
datasets['Cora'] = Planetoid(root='/tmp/Cora', name='Cora')[0]
datasets['Amazon-Photo'] = Amazon(root='/tmp/Amazon', name='Photo')[0]
datasets['Chameleon'] = WikipediaNetwork(root='/tmp/Wiki', name='chameleon')[0]
datasets['Roman-Empire'] = HeterophilousGraphDataset(root='/tmp/Hetero', name='Roman-empire')[0]
# 如果 Roman-Empire 的 Fiedler 计算太慢，注释掉上面这行，换成下面这行：
# datasets['Texas'] = HeterophilousGraphDataset(root='/tmp/Hetero', name='Texas')[0]

# ============================================================
# 主循环
# ============================================================
results = []
for name, data in datasets.items():
    print(f"\n{'='*50}\n{name}\n{'='*50}")
    data = data.to(device)

    data.edge_index = to_undirected(data.edge_index)
    data.edge_index, _ = remove_self_loops(data.edge_index)

    if data.x.is_sparse:
        data.x = data.x.to_dense()
    data.x = data.x.float()
    data.x = torch.nan_to_num(data.x)

    num_classes = int(data.y.max().item()) + 1
    num_nodes = data.num_nodes

    print("计算 Fiedler 值...")
    fiedler = compute_fiedler(data.edge_index, num_nodes)
    print(f"  Fiedler = {fiedler:.6f}")

    adj_norm = get_adj_norm_torch(data.edge_index, num_nodes, device)

    tm, vm, te = get_masks(data)
    tm, vm, te = tm.to(device), vm.to(device), te.to(device)

    gcn_accs, mlp_accs = [], []
    for seed in [0, 1, 2]:
        gcn_acc = train_eval('gcn', data, adj_norm, (tm, vm, te), num_classes, seed)
        mlp_acc = train_eval('mlp', data, adj_norm, (tm, vm, te), num_classes, seed)
        gcn_accs.append(gcn_acc); mlp_accs.append(mlp_acc)
        print(f"  seed={seed}: GCN={gcn_acc:.4f}, MLP={mlp_acc:.4f}")

    gcn_mean = float(np.mean(gcn_accs))
    mlp_mean = float(np.mean(mlp_accs))
    gain = gcn_mean - mlp_mean
    results.append((name, fiedler, gcn_mean, mlp_mean, gain))
    print(f"  GCN mean={gcn_mean:.4f}, MLP mean={mlp_mean:.4f}, Gain={gain:+.4f}")

# ============================================================
# 画散点图
# ============================================================
fig, ax = plt.subplots(figsize=(8, 6))
for name, fiedler, gcn, mlp, gain in results:
    ax.scatter(fiedler, gain, s=120)
    ax.annotate(name, (fiedler, gain), textcoords="offset points", xytext=(6, 6), fontsize=10)
ax.axhline(0, color='gray', linestyle='--', alpha=0.6)
ax.set_xlabel('Fiedler value of normalized Laplacian')
ax.set_ylabel('GCN − MLP (test accuracy gain)')
ax.set_title('Pre-experiment: Fiedler Value vs. GCN Relative Gain')
plt.tight_layout()
plt.savefig('/tmp/pre_exp_fiedler.png', dpi=150)
plt.show()

# ============================================================
# 汇总表
# ============================================================
print("\n\n=== 结果汇总 ===")
print(f"{'Dataset':15s} {'Fiedler':>10s} {'GCN':>8s} {'MLP':>8s} {'Gain':>10s}")
for name, fiedler, gcn, mlp, gain in results:
    print(f"{name:15s} {fiedler:10.6f} {gcn:8.4f} {mlp:8.4f} {gain:+10.4f}")

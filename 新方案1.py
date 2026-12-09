
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from torch_geometric.datasets import Planetoid
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected, remove_self_loops

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 排队利用率 ρ：用两端度数的几何平均作为"到达率"代理
# ============================================================
def compute_queue_rho(edge_index, num_nodes, hidden_dim=64):
    """ρ(u,v) = sqrt(deg_u * deg_v) / (sqrt(deg_u * deg_v) + hidden_dim)
    归一化到 [0,1]。高 ρ = 高负载边（容易拥塞）。"""
    deg = torch.bincount(edge_index[0], minlength=num_nodes).float()
    deg = deg.clamp(min=1)
    row, col = edge_index
    load = torch.sqrt(deg[row] * deg[col])
    rho = load / (load + hidden_dim)
    return rho

# ============================================================
# 标准 GCN
# ============================================================
class StandardGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_dim, hidden))
        for _ in range(n_layers - 2):
            self.convs.append(GCNConv(hidden, hidden))
        self.convs.append(GCNConv(hidden, out_dim))
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x

# ============================================================
# 排队感知 GCN：对高 ρ 边降权
# ============================================================
class QueueAwareGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2, rho_init=0.1):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_dim, hidden))
        for _ in range(n_layers - 2):
            self.convs.append(GCNConv(hidden, hidden))
        self.convs.append(GCNConv(hidden, out_dim))
        # 可学习缩放系数，初始很小 => 接近均匀权重，不会崩
        self.alpha = nn.Parameter(torch.tensor(rho_init))

    def forward(self, x, edge_index, rho):
        # 门控：w = exp(-alpha * rho)。alpha=0 时退化为均匀权重。
        w = torch.exp(-self.alpha * rho)
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_weight=w)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x

# ============================================================
# 训练
# ============================================================
def train_eval(model, data, use_rho=False, rho=None, seed=0, epochs=200, lr=0.01, wd=5e-4):
    torch.manual_seed(seed); np.random.seed(seed)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tm, vm, te = data.train_mask, data.val_mask, data.test_mask
    best_val, best_test = 0, 0
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index, rho) if use_rho else model(data.x, data.edge_index)
        loss = F.cross_entropy(out[tm], data.y[tm])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index, rho) if use_rho else model(data.x, data.edge_index)
            val = (out[vm].argmax(1) == data.y[vm]).float().mean().item()
            if val > best_val:
                best_val = val
                best_test = (out[te].argmax(1) == data.y[te]).float().mean().item()
    return best_test

# ============================================================
# 合成瓶颈图：两个稠密社区 + 少量桥接边
# ============================================================
def make_bottleneck_graph(n_per_comm=40, n_bridges=2, feat_dim=16, noise=0.5, seed=0):
    """两个社区内部稠密，社区之间只有 n_bridges 条边（瓶颈）。
    任务：二分类（节点属于哪个社区）。需要跨瓶颈传播信息。"""
    rng = np.random.default_rng(seed)
    N = 2 * n_per_comm
    labels = np.array([0]*n_per_comm + [1]*n_per_comm)
    edges = []
    # 社区内边
    for c in range(2):
        s = c * n_per_comm
        for i in range(n_per_comm):
            for j in range(i+1, n_per_comm):
                if rng.random() < 0.3:
                    edges.append((s+i, s+j)); edges.append((s+j, s+i))
    # 桥接边（瓶颈）
    bridges = []
    for _ in range(n_bridges):
        u = rng.integers(0, n_per_comm)
        v = rng.integers(n_per_comm, N)
        edges.append((u, v)); edges.append((v, u))
        bridges.append((u, v))
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    # 特征：每个社区一个均值 + 噪声
    X = np.zeros((N, feat_dim))
    X[:n_per_comm] = rng.normal(1.0, noise, (n_per_comm, feat_dim))
    X[n_per_comm:] = rng.normal(-1.0, noise, (n_per_comm, feat_dim))

    perm = rng.permutation(N)
    n_train = int(0.5 * N); n_val = int(0.2 * N)
    train_mask = torch.zeros(N, dtype=torch.bool); train_mask[perm[:n_train]] = True
    val_mask = torch.zeros(N, dtype=torch.bool); val_mask[perm[n_train:n_train+n_val]] = True
    test_mask = torch.zeros(N, dtype=torch.bool); test_mask[perm[n_train+n_val:]] = True

    data = Data(x=torch.tensor(X, dtype=torch.float),
                edge_index=edge_index,
                y=torch.tensor(labels, dtype=torch.long),
                train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)
    return data, bridges

# ============================================================
# 实验
# ============================================================
SEEDS = [0, 1, 2]
results = {}

# --- 合成瓶颈图 ---
print('\n' + '='*60)
print('合成瓶颈图（2社区 + 2桥接边）')
print('='*60)
sbm, bridges = make_bottleneck_graph()
sbm = sbm.to(device)
print(f'  nodes={sbm.num_nodes}, edges={sbm.num_edges}, bridges={bridges}')
rho_sbm = compute_queue_rho(sbm.edge_index, sbm.num_nodes, hidden_dim=64)

for name, model_cls, use_rho in [('Standard', StandardGCN, False), ('QueueAware', QueueAwareGCN, True)]:
    accs = []
    for s in SEEDS:
        m = model_cls(sbm.x.shape[1], 64, 2, 2)
        accs.append(train_eval(m, sbm, use_rho=use_rho, rho=rho_sbm, seed=s))
    results[('SBM', name)] = (np.mean(accs), np.std(accs))
    print(f'  {name:>12}: {np.mean(accs):.4f} ± {np.std(accs):.4f}')

# --- Cora ---
print('\n' + '='*60)
print('Cora')
print('='*60)
cora = Planetoid(root='/tmp/Cora', name='Cora')[0].to(device)
cora.edge_index = to_undirected(cora.edge_index)
cora.edge_index, _ = remove_self_loops(cora.edge_index)
if cora.x.is_sparse: cora.x = cora.x.to_dense()
cora.x = torch.nan_to_num(cora.x).float()
print(f'  nodes={cora.num_nodes}, edges={cora.num_edges}, classes={int(cora.y.max())+1}')
rho_cora = compute_queue_rho(cora.edge_index, cora.num_nodes, hidden_dim=64)

for name, model_cls, use_rho in [('Standard', StandardGCN, False), ('QueueAware', QueueAwareGCN, True)]:
    accs = []
    for s in SEEDS:
        m = model_cls(cora.x.shape[1], 64, int(cora.y.max())+1, 2)
        accs.append(train_eval(m, cora, use_rho=use_rho, rho=rho_cora, seed=s))
    results[('Cora', name)] = (np.mean(accs), np.std(accs))
    print(f'  {name:>12}: {np.mean(accs):.4f} ± {np.std(accs):.4f}')

# --- 学到的 alpha ---
print('\n' + '='*60)
print('学到的 alpha（越大 = 对高负载边降权越狠）')
print('='*60)
for ds_name, data, rho in [('SBM', sbm, rho_sbm), ('Cora', cora, rho_cora)]:
    m = QueueAwareGCN(data.x.shape[1], 64, int(data.y.max())+1, 2).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(200):
        m.train(); opt.zero_grad()
        out = m(data.x, data.edge_index, rho)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward(); opt.step()
    print(f'  {ds_name}: alpha = {m.alpha.item():.4f}')

# ============================================================
# 汇总
# ============================================================
print('\n\n================ 汇总 ================')
print(f"{'Dataset':>8} {'Model':>12} {'TestAcc':>18}")
for (ds, name), (m, s) in results.items():
    print(f"{ds:>8} {name:>12} {m:.4f} ± {s:.4f}")

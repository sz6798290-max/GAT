import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected, remove_self_loops

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# McDiarmid 停止阈值
# ============================================================
def mcdiarmid_threshold(num_nodes, delta=0.05, c=3.0):
    """从 McDiarmid 集中不等式推导。
    改变一个节点的特征，输出变化约为 O(1/N)。N 个节点平均后，
    典型波动上界约为 sqrt(log(2/δ)/(2N))。c 是安全系数。
    N 越大，阈值越小（数据越多，估计越稳，可以走得更深）。"""
    return c * np.sqrt(np.log(2.0 / delta) / (2.0 * num_nodes))

# ============================================================
# 固定深度 GCN
# ============================================================
class FixedGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers):
        super().__init__()
        self.input_lin = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([GCNConv(hidden, hidden) for _ in range(n_layers - 2)])
        self.out = nn.Linear(hidden, out_dim)

    def forward(self, x, edge_index):
        h = F.relu(self.input_lin(x))
        for conv in self.convs:
            h = F.relu(conv(h, edge_index))
            h = F.dropout(h, p=0.5, training=self.training)
        return self.out(h), len(self.convs) + 2

# ============================================================
# 自适应深度 GCN（McDiarmid 停止准则）
# ============================================================
class AdaptiveGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, max_layers, threshold):
        super().__init__()
        self.max_layers = max_layers
        self.threshold = threshold
        self.input_lin = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([GCNConv(hidden, hidden) for _ in range(max_layers - 2)])
        self.out = nn.Linear(hidden, out_dim)

    def forward(self, x, edge_index, record_deltas=False):
        h = F.relu(self.input_lin(x))
        h0_norm = h.norm().item() + 1e-8
        actual_depth = 2
        deltas = []
        for i, conv in enumerate(self.convs):
            h_new = F.relu(conv(h, edge_index))
            delta = (h_new - h).norm().item() / h0_norm
            deltas.append(delta)
            actual_depth = i + 2
            if delta < self.threshold:
                h = h_new
                break
            h = F.dropout(h_new, p=0.5, training=self.training)
        out = self.out(h)
        if record_deltas:
            return out, actual_depth, deltas
        return out, actual_depth

# ============================================================
# 训练与评估
# ============================================================
def train_eval(model, data, epochs=200, lr=0.01, wd=5e-4, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tm, vm, te = data.train_mask, data.val_mask, data.test_mask
    best_val, best_test, best_depth = 0, 0, 0
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out, depth = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[tm], data.y[tm])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out, depth = model(data.x, data.edge_index)
            val = (out[vm].argmax(1) == data.y[vm]).float().mean().item()
            if val > best_val:
                best_val = val
                best_test = (out[te].argmax(1) == data.y[te]).float().mean().item()
                best_depth = depth
    return best_test, best_depth

def load_dataset(name):
    if name == 'Cora':
        data = Planetoid(root='/tmp/Cora', name='Cora')[0]
    elif name == 'Chameleon':
        data = WikipediaNetwork(root='/tmp/Wiki', name='chameleon')[0]
    data = data.to(device)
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

# ============================================================
# 实验
# ============================================================
SEEDS = [0, 1, 2]
all_results = {}

for ds_name in ['Cora', 'Chameleon']:
    data = load_dataset(ds_name)
    N = data.num_nodes
    num_classes = int(data.y.max()) + 1
    tau = mcdiarmid_threshold(N, delta=0.05, c=3.0)
    print(f'\n{"="*70}\n{ds_name}: N={N}, classes={num_classes}, τ={tau:.4f}\n{"="*70}')

    # 固定深度
    for L in [2, 4, 8]:
        accs = []
        for s in SEEDS:
            acc, _ = train_eval(FixedGCN(data.x.shape[1], 64, num_classes, L), data, seed=s)
            accs.append(acc)
        all_results[(ds_name, f'Fixed L={L}')] = (np.mean(accs), np.std(accs), L)
        print(f'  Fixed L={L}: test={np.mean(accs):.4f} ± {np.std(accs):.4f}')

    # 自适应深度
    for max_L in [8, 16]:
        accs, depths = [], []
        for s in SEEDS:
            acc, depth = train_eval(AdaptiveGCN(data.x.shape[1], 64, num_classes, max_L, tau), data, seed=s)
            accs.append(acc); depths.append(depth)
        all_results[(ds_name, f'Adaptive max_L={max_L}')] = (np.mean(accs), np.std(accs), np.mean(depths))
        print(f'  Adaptive max_L={max_L}: test={np.mean(accs):.4f} ± {np.std(accs):.4f}, '
              f'avg_depth={np.mean(depths):.1f} ({depths})')

# ============================================================
# 逐层 delta 诊断：跑一个训练好的模型，看每层的 delta 和阈值的关系
# ============================================================
print('\n\n================ 逐层 delta 诊断 ================')
for ds_name in ['Cora', 'Chameleon']:
    data = load_dataset(ds_name)
    N = data.num_nodes
    num_classes = int(data.y.max()) + 1
    tau = mcdiarmid_threshold(N, delta=0.05, c=3.0)
    torch.manual_seed(0); np.random.seed(0)
    model = AdaptiveGCN(data.x.shape[1], 64, num_classes, max_layers=16, threshold=tau).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(200):
        model.train(); opt.zero_grad()
        out, _ = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        _, depth, deltas = model(data.x, data.edge_index, record_deltas=True)
    print(f'\n{ds_name}: τ={tau:.4f}, 实际停止于第 {depth} 层')
    for i, d in enumerate(deltas):
        marker = ' <-- STOP' if d < tau and i == len(deltas) - 1 else ''
        print(f'  layer {i+2:>2}: delta={d:.4f}{marker}')

# ============================================================
# 汇总
# ============================================================
print('\n\n================ 汇总 ================')
print(f"{'Dataset':>10} {'Model':>22} {'TestAcc':>18} {'Depth':>8}")
for (ds, model_name), (m, s, d) in all_results.items():
    print(f"{ds:>10} {model_name:>22} {m:.4f} ± {s:.4f} {d:>8.1f}")

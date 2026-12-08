import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected, remove_self_loops, add_self_loops, degree

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 标准 GCN
# ============================================================
class StandardGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers):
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
# 热带 GCN（logsumexp 平滑 max 聚合）
# ============================================================
class TropicalConv(nn.Module):
    """用 logsumexp 替代 sum 的聚合层。tau 可学习：
       tau→0 趋近硬 max，tau 大趋近平滑。"""
    def __init__(self, in_dim, out_dim, tau_init=1.0):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.tau_raw = nn.Parameter(torch.tensor(float(tau_init)))
    def forward(self, x, edge_index):
        N = x.size(0)
        h = self.linear(x)
        # 加自环，保证每节点至少一条边
        edge_index_, _ = add_self_loops(edge_index, num_nodes=N)
        row, col = edge_index_
        deg = degree(row, N, dtype=x.dtype).clamp(min=1)
        norm = deg.pow(-0.5)
        # 消息：h[col] 经度归一化后送往 row
        messages = h[col] * (norm[row] * norm[col]).unsqueeze(-1)
        tau = F.softplus(self.tau_raw) + 0.5   # 正温度，下限 0.5
        # 稳定 logsumexp：先求每节点 max，再 log(sum(exp((x-max)/tau)))
        max_per_node = torch.full((N, messages.size(1)), float('-inf'),
                                  device=x.device, dtype=x.dtype)
        max_per_node.scatter_reduce_(0, row.unsqueeze(-1).expand_as(messages),
                                     messages, reduce='amax', include_self=True)
        max_safe = max_per_node.clone()
        max_safe[~torch.isfinite(max_safe)] = 0.0
        shifted = torch.exp((messages - max_safe[row]) / tau)
        sum_per_node = torch.zeros(N, messages.size(1), device=x.device, dtype=x.dtype)
        sum_per_node.index_add_(0, row, shifted)
        agg = tau * (torch.log(sum_per_node + 1e-10) + max_safe)
        return agg

class TropicalGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(TropicalConv(in_dim, hidden))
        for _ in range(n_layers - 2):
            self.convs.append(TropicalConv(hidden, hidden))
        self.convs.append(TropicalConv(hidden, out_dim))
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x

# ============================================================
# 训练/评估
# ============================================================
def train_and_eval(model, data, epochs=300, lr=0.01, wd=5e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tm, vm, te = data.train_mask, data.val_mask, data.test_mask
    best_val, best_test = 0.0, 0.0
    for epoch in range(epochs):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[tm], data.y[tm])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
            val_acc = (out[vm].argmax(1) == data.y[vm]).float().mean().item()
            if val_acc > best_val:
                best_val = val_acc
                best_test = (out[te].argmax(1) == data.y[te]).float().mean().item()
    return best_test

def load_dataset(name):
    if name == 'Cora':
        data = Planetoid(root='/tmp/Cora', name='Cora')[0]
    elif name == 'Chameleon':
        data = WikipediaNetwork(root='/tmp/Wiki', name='chameleon')[0]
    data = data.to(device)
    data.edge_index = to_undirected(data.edge_index)
    data.edge_index, _ = remove_self_loops(data.edge_index)
    if data.x.is_sparse:
        data.x = data.x.to_dense()
    data.x = torch.nan_to_num(data.x).float()
    data.y = data.y.long()
    if data.train_mask.dim() > 1:
        data.train_mask = data.train_mask[:, 0]
        data.val_mask = data.val_mask[:, 0]
        data.test_mask = data.test_mask[:, 0]
    return data

# ============================================================
# 跑实验
# ============================================================
DATASETS = ['Cora', 'Chameleon']
DEPTHS = [2, 4]
SEEDS = [0, 1, 2]
results = {}

for ds_name in DATASETS:
    data = load_dataset(ds_name)
    num_classes = int(data.y.max()) + 1
    print(f'\n{"="*60}\n{ds_name}: {data.num_nodes} nodes, '
          f'{data.num_edges} edges, {num_classes} classes\n{"="*60}')
    for depth in DEPTHS:
        for model_name, model_cls in [('Standard', StandardGCN), ('Tropical', TropicalGCN)]:
            accs = []
            for seed in SEEDS:
                torch.manual_seed(seed); np.random.seed(seed)
                model = model_cls(data.x.shape[1], 64, num_classes, depth).to(device)
                lr = 0.01 if depth <= 2 else 0.005
                acc = train_and_eval(model, data, epochs=300, lr=lr)
                accs.append(acc)
            mean_acc = np.mean(accs)
            std_acc = np.std(accs)
            results[(ds_name, depth, model_name)] = (mean_acc, std_acc)
            print(f'  depth={depth} {model_name:>10}: '
                  f'{mean_acc:.4f} ± {std_acc:.4f}')

# ============================================================
# 汇总表
# ============================================================
print('\n\n================ 汇总（Test Acc） ================')
print(f"{'Dataset':>10} {'Depth':>6} {'Standard':>18} {'Tropical':>18} {'Δ':>10}")
for ds_name in DATASETS:
    for depth in DEPTHS:
        s_mean, s_std = results[(ds_name, depth, 'Standard')]
        t_mean, t_std = results[(ds_name, depth, 'Tropical')]
        delta = t_mean - s_mean
        print(f"{ds_name:>10} {depth:>6} {s_mean:>9.4f} ± {s_std:.4f} "
              f"{t_mean:>9.4f} ± {t_std:.4f} {delta:>+10.4f}")

# ============================================================
# 柱状图
# ============================================================
fig, axes = plt.subplots(1, len(DATASETS), figsize=(14, 5), sharey=False)
for ax_idx, ds_name in enumerate(DATASETS):
    ax = axes[ax_idx]
    x = np.arange(len(DEPTHS))
    width = 0.35
    s_means = [results[(ds_name, d, 'Standard')][0] for d in DEPTHS]
    s_stds  = [results[(ds_name, d, 'Standard')][1] for d in DEPTHS]
    t_means = [results[(ds_name, d, 'Tropical')][0] for d in DEPTHS]
    t_stds  = [results[(ds_name, d, 'Tropical')][1] for d in DEPTHS]
    ax.bar(x - width/2, s_means, width, yerr=s_stds, capsize=4, label='Standard GCN')
    ax.bar(x + width/2, t_means, width, yerr=t_stds, capsize=4, label='Tropical GCN')
    ax.set_xticks(x); ax.set_xticklabels([f'{d}L' for d in DEPTHS])
    ax.set_xlabel('Depth'); ax.set_ylabel('Test Accuracy')
    ax.set_title(ds_name)
    ax.legend(); ax.grid(alpha=0.3)
    # 标注数值
    for i, d in enumerate(DEPTHS):
        ax.text(i - width/2, s_means[i] + s_stds[i] + 0.01, f'{s_means[i]:.3f}',
                ha='center', fontsize=8)
        ax.text(i + width/2, t_means[i] + t_stds[i] + 0.01, f'{t_means[i]:.3f}',
                ha='center', fontsize=8)
plt.tight_layout()
plt.savefig('/tmp/tropical_vs_standard.png', dpi=150)
plt.show()
print('\n图已保存到 /tmp/tropical_vs_standard.png')

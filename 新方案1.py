import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops, degree

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 标准 GCN
# ============================================================
class StandardGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
    def forward(self, x, edge_index):
        row, col = edge_index
        h = self.lin(x)
        deg = degree(row, x.size(0), dtype=x.dtype).clamp(min=1)
        norm = deg.pow(-0.5)
        msg = h[col] * norm[row].unsqueeze(-1) * norm[col].unsqueeze(-1)
        out = torch.zeros_like(h)
        out.index_add_(0, row, msg)
        return out

class StandardGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers):
        super().__init__()
        dims = [in_dim] + [hidden] * (n_layers - 1) + [out_dim]
        self.layers = nn.ModuleList([StandardGCNLayer(dims[i], dims[i+1]) for i in range(n_layers)])
    def forward(self, x, edge_index):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x

# ============================================================
# Sheaf-GCN：带限制映射的消息传递
# ============================================================
class SheafGCNLayer(nn.Module):
    """每个节点学习一个 d×d 的限制映射，消息先对齐再聚合"""
    def __init__(self, dim):
        super().__init__()
        self.lin = nn.Linear(dim, dim, bias=False)
        # 为每个节点生成一个 d×d 映射：用低秩分解控制参数量
        self.map_gen = nn.Linear(dim, dim * 2, bias=False)  # 生成两个向量，外积得映射
    def forward(self, x, edge_index):
        row, col = edge_index
        h = self.lin(x)
        # 为每个节点生成限制映射的两个因子 (u_i, v_i)，映射 = u_i v_i^T
        uv = self.map_gen(h)  # [N, 2*dim]
        u, v = uv.chunk(2, dim=-1)  # 各 [N, dim]
        # 对每条边 (col -> row)，把 h[col] 用 row 的限制映射翻译
        # 映射作用：h[col] -> u[row] * (v[row]^T h[col])，标量再乘 u[row]
        scalar = (v[row] * h[col]).sum(dim=-1, keepdim=True)  # [E, 1]
        msg = u[row] * scalar  # [E, dim]
        deg = degree(row, x.size(0), dtype=x.dtype).clamp(min=1)
        norm = deg.pow(-0.5)
        msg = msg * norm[row].unsqueeze(-1) * norm[col].unsqueeze(-1)
        out = torch.zeros_like(h)
        out.index_add_(0, row, msg)
        return out

class SheafGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden) if in_dim != hidden else nn.Identity()
        self.layers = nn.ModuleList([SheafGCNLayer(hidden) for _ in range(n_layers - 1)])
        self.out_proj = nn.Linear(hidden, out_dim)
    def forward(self, x, edge_index):
        x = self.input_proj(x)
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return self.out_proj(x)

# ============================================================
# 训练/评估
# ============================================================
def train_and_eval(model, data, epochs=300, lr=0.01, wd=5e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tm, vm, te = data.train_mask, data.val_mask, data.test_mask
    best_val, best_test = 0.0, 0.0
    for _ in range(epochs):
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
    if data.x.is_sparse: data.x = data.x.to_dense()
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
    print(f'\n{"="*60}\n{ds_name}: {data.num_nodes} nodes, {num_classes} classes\n{"="*60}')
    for depth in DEPTHS:
        for model_name, model_cls in [('Standard', StandardGCN), ('Sheaf', SheafGCN)]:
            accs = []
            for seed in SEEDS:
                torch.manual_seed(seed); np.random.seed(seed)
                model = model_cls(data.x.shape[1], 64, num_classes, depth).to(device)
                lr = 0.01 if depth <= 2 else 0.005
                acc = train_and_eval(model, data, epochs=300, lr=lr)
                accs.append(acc)
            mean_acc, std_acc = np.mean(accs), np.std(accs)
            results[(ds_name, depth, model_name)] = (mean_acc, std_acc)
            print(f'  depth={depth} {model_name:>9}: {mean_acc:.4f} ± {std_acc:.4f}')

# 汇总
print('\n\n================ 汇总（Test Acc） ================')
print(f"{'Dataset':>10} {'Depth':>6} {'Standard':>18} {'Sheaf':>18} {'Δ':>10}")
for ds_name in DATASETS:
    for depth in DEPTHS:
        s, s_std = results[(ds_name, depth, 'Standard')]
        f, f_std = results[(ds_name, depth, 'Sheaf')]
        print(f"{ds_name:>10} {depth:>6} {s:>9.4f} ± {s_std:.4f} {f:>9.4f} ± {f_std:.4f} {f-s:>+10.4f}")

# 柱状图
fig, axes = plt.subplots(1, len(DATASETS), figsize=(12, 4))
for ax_idx, ds_name in enumerate(DATASETS):
    ax = axes[ax_idx]
    x = np.arange(len(DEPTHS)); w = 0.35
    s_means = [results[(ds_name, d, 'Standard')][0] for d in DEPTHS]
    f_means = [results[(ds_name, d, 'Sheaf')][0] for d in DEPTHS]
    s_stds = [results[(ds_name, d, 'Standard')][1] for d in DEPTHS]
    f_stds = [results[(ds_name, d, 'Sheaf')][1] for d in DEPTHS]
    ax.bar(x - w/2, s_means, w, yerr=s_stds, capsize=3, label='Standard GCN')
    ax.bar(x + w/2, f_means, w, yerr=f_stds, capsize=3, label='Sheaf-GCN')
    ax.set_xticks(x); ax.set_xticklabels([f'{d}L' for d in DEPTHS])
    ax.set_title(ds_name); ax.set_ylabel('Test Acc'); ax.legend(); ax.grid(alpha=0.3)
    for i in range(len(DEPTHS)):
        ax.text(i - w/2, s_means[i] + s_stds[i] + 0.01, f'{s_means[i]:.3f}', ha='center', fontsize=8)
        ax.text(i + w/2, f_means[i] + f_stds[i] + 0.01, f'{f_means[i]:.3f}', ha='center', fontsize=8)
plt.tight_layout()
plt.savefig('/tmp/sheaf_vs_standard.png', dpi=150)
plt.show()
print('\n图已保存到 /tmp/sheaf_vs_standard.png')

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
                x = F.relu(x); x = F.dropout(x, p=0.5, training=self.training)
        return x

# ============================================================
# 正交传播 GCN (Ortho-GCN)
# ============================================================
class OrthoPropagation(nn.Module):
    """用 Cayley 变换 + Neumann 级数实现的正交传播"""
    def __init__(self, dim, K=3):
        super().__init__()
        self.W = nn.Linear(dim, dim, bias=False)
        self.K = K
    def forward(self, x):
        # 构造斜对称矩阵的作用：Sx = Wx - W^T x
        # 注意：这里为了效率，直接用 W(x) - W^T(x)
        # 但 W 是一个线性层，W^T 相当于转置权重。
        # 在 PyTorch 中，我们可以直接算两次。
        # 简化起见，直接算 Sx 和 S^2x ... 
        # 我们让 S 作用于 x，但为了保持 O(N * d^2)，通常 S 作用于特征。
        # 这里我们使用一个简化且极度稳定的版本：
        # P(x) ≈ x - 2Sx + 2S^2x - 2S^3x
        # 其中 S 由 W 定义。
        Wx = self.W(x)
        # 为了得到 Sx = Wx - W^T x，我们需要 W 的转置作用于 x。
        # 因为 W 是方阵，我们可以用 weight 的转置。
        Wt_x = F.linear(x, self.W.weight.t())
        Sx = Wx - Wt_x
        
        out = x.clone()
        term = Sx
        sign = -2.0
        for k in range(1, self.K + 1):
            out = out + sign * term
            # 下一项 term = S(term)
            W_term = self.W(term)
            Wt_term = F.linear(term, self.W.weight.t())
            term = W_term - Wt_term
            sign = -sign
        return out

class OrthoGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, K=3):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.prop = OrthoPropagation(out_dim, K=K)
    def forward(self, x, edge_index):
        h = self.lin(x)
        h = self.prop(h)
        return h

class OrthoGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers):
        super().__init__()
        dims = [in_dim] + [hidden] * (n_layers - 1) + [out_dim]
        self.layers = nn.ModuleList([OrthoGCNLayer(dims[i], dims[i+1]) for i in range(n_layers)])
    def forward(self, x, edge_index):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.layers) - 1:
                x = F.relu(x); x = F.dropout(x, p=0.5, training=self.training)
        return x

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
        for model_name, model_cls in [('Standard', StandardGCN), ('Ortho', OrthoGCN)]:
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
print(f"{'Dataset':>10} {'Depth':>6} {'Standard':>18} {'Ortho':>18} {'Δ':>10}")
for ds_name in DATASETS:
    for depth in DEPTHS:
        s, s_std = results[(ds_name, depth, 'Standard')]
        o, o_std = results[(ds_name, depth, 'Ortho')]
        print(f"{ds_name:>10} {depth:>6} {s:>9.4f} ± {s_std:.4f} {o:>9.4f} ± {o_std:.4f} {o-s:>+10.4f}")

# 柱状图
fig, axes = plt.subplots(1, len(DATASETS), figsize=(12, 4))
for ax_idx, ds_name in enumerate(DATASETS):
    ax = axes[ax_idx]
    x = np.arange(len(DEPTHS)); w = 0.35
    s_means = [results[(ds_name, d, 'Standard')][0] for d in DEPTHS]
    o_means = [results[(ds_name, d, 'Ortho')][0] for d in DEPTHS]
    s_stds = [results[(ds_name, d, 'Standard')][1] for d in DEPTHS]
    o_stds = [results[(ds_name, d, 'Ortho')][1] for d in DEPTHS]
    ax.bar(x - w/2, s_means, w, yerr=s_stds, capsize=3, label='Standard GCN')
    ax.bar(x + w/2, o_means, w, yerr=o_stds, capsize=3, label='Ortho-GCN')
    ax.set_xticks(x); ax.set_xticklabels([f'{d}L' for d in DEPTHS])
    ax.set_title(ds_name); ax.set_ylabel('Test Acc'); ax.legend(); ax.grid(alpha=0.3)
    for i in range(len(DEPTHS)):
        ax.text(i - w/2, s_means[i] + s_stds[i] + 0.01, f'{s_means[i]:.3f}', ha='center', fontsize=8)
        ax.text(i + w/2, o_means[i] + o_stds[i] + 0.01, f'{o_means[i]:.3f}', ha='center', fontsize=8)
plt.tight_layout()
plt.savefig('/tmp/ortho_vs_standard.png', dpi=150)
plt.show()
print('\n图已保存到 /tmp/ortho_vs_standard.png')

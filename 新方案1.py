import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected, remove_self_loops

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 加载 Cora
# ============================================================
data = Planetoid(root='/tmp/Cora', name='Cora')[0].to(device)
data.edge_index = to_undirected(data.edge_index)
data.edge_index, _ = remove_self_loops(data.edge_index)
if data.x.is_sparse:
    data.x = data.x.to_dense()
data.x = data.x.float()
num_classes = int(data.y.max()) + 1
print(f'Cora: {data.num_nodes} nodes, {data.num_edges} edges, {num_classes} classes')

# ============================================================
# 两个模型
# ============================================================
class StandardResidualGCN(torch.nn.Module):
    """标准残差：每一层加回上一层的表示 h = h + f(h)"""
    def __init__(self, in_dim, hidden, out_dim, n_layers):
        super().__init__()
        self.input_proj = torch.nn.Linear(in_dim, hidden)
        self.convs = torch.nn.ModuleList([GCNConv(hidden, hidden) for _ in range(n_layers - 1)])
        self.out_proj = torch.nn.Linear(hidden, out_dim)
    def forward(self, x, edge_index, return_layers=False):
        h = self.input_proj(x)
        layers = [h.detach().cpu()]
        for conv in self.convs:
            h_new = F.relu(conv(h, edge_index))
            h = h + h_new
            layers.append(h.detach().cpu())
        out = self.out_proj(h)
        return (out, layers) if return_layers else out

class InitialResidualGCN(torch.nn.Module):
    """初始残差：每一层都混合回最初的表示 h = (1-α)·f(h) + α·h0"""
    def __init__(self, in_dim, hidden, out_dim, n_layers, alpha=0.1):
        super().__init__()
        self.alpha = alpha
        self.input_proj = torch.nn.Linear(in_dim, hidden)
        self.convs = torch.nn.ModuleList([GCNConv(hidden, hidden) for _ in range(n_layers - 1)])
        self.out_proj = torch.nn.Linear(hidden, out_dim)
    def forward(self, x, edge_index, return_layers=False):
        h0 = self.input_proj(x)
        h = h0
        layers = [h.detach().cpu()]
        for conv in self.convs:
            h_agg = conv(h, edge_index)
            h = F.relu((1 - self.alpha) * h_agg + self.alpha * h0)
            layers.append(h.detach().cpu())
        out = self.out_proj(h)
        return (out, layers) if return_layers else out

# ============================================================
# 指标
# ============================================================
def row_normalize(H):
    norm = H.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return H / norm

def compute_deltas(layers):
    layers = [row_normalize(h) for h in layers]
    H0_norm = layers[0].norm().item() + 1e-12
    deltas = []
    for l in range(1, len(layers)):
        diff = (layers[l] - layers[l-1]).norm().item()
        deltas.append(diff / H0_norm)
    return np.array(deltas)

def linear_cka(X, Y):
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    XtX = X.T @ X
    YtY = Y.T @ Y
    XtY = X.T @ Y
    num = (XtY ** 2).sum()
    denom = (XtX ** 2).sum().sqrt() * (YtY ** 2).sum().sqrt() + 1e-12
    return (num / denom).item()

# ============================================================
# 训练
# ============================================================
def train_model(model, data, epochs=200, lr=0.01, wd=5e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tm = data.train_mask
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[tm], data.y[tm])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        train_acc = (out[tm].argmax(1) == data.y[tm]).float().mean().item()
        test_acc = (out[data.test_mask].argmax(1) == data.y[data.test_mask]).float().mean().item()
    return train_acc, test_acc

# ============================================================
# 跑对照实验
# ============================================================
DEPTHS = [32, 64]
results = {}

for model_name, model_cls in [('Standard', StandardResidualGCN), ('Initial', InitialResidualGCN)]:
    for depth in DEPTHS:
        print(f'\n===== {model_name} Residual, {depth} layers =====')
        torch.manual_seed(0)
        np.random.seed(0)
        model = model_cls(data.x.shape[1], 64, num_classes, depth).to(device)
        lr = 0.01 if depth <= 32 else 0.005
        train_acc, test_acc = train_model(model, data, epochs=200, lr=lr)
        with torch.no_grad():
            _, layers = model(data.x, data.edge_index, return_layers=True)
        deltas = compute_deltas(layers)
        cka = [linear_cka(layers[l], layers[l-1]) for l in range(1, len(layers))]
        results[(model_name, depth)] = {
            'deltas': deltas, 'cka': cka,
            'train_acc': train_acc, 'test_acc': test_acc
        }
        print(f'  train_acc={train_acc:.4f}, test_acc={test_acc:.4f}')
        print(f'  delta: first5={deltas[:5].mean():.4f}, last5={deltas[-5:].mean():.4f}')
        print(f'  CKA: first5={np.mean(cka[:5]):.4f}, last5={np.mean(cka[-5:]):.4f}, max={max(cka):.4f}')

# ============================================================
# 画图：2x2 子图
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for idx, depth in enumerate(DEPTHS):
    # 左列：逐层 δ_l
    ax = axes[idx, 0]
    for model_name, color in [('Standard', 'tab:blue'), ('Initial', 'tab:orange')]:
        r = results[(model_name, depth)]
        x = np.arange(1, len(r['deltas']) + 1)
        ax.plot(x, r['deltas'], '-o', color=color, label=model_name, markersize=3, alpha=0.8)
    ax.set_xlabel('Layer')
    ax.set_ylabel('$\\delta_l$ (per-layer direction change)')
    ax.set_title(f'Per-layer $\\delta_l$, depth={depth}')
    ax.legend()
    ax.grid(alpha=0.3)

    # 右列：逐层 CKA
    ax = axes[idx, 1]
    for model_name, color in [('Standard', 'tab:blue'), ('Initial', 'tab:orange')]:
        r = results[(model_name, depth)]
        x = np.arange(1, len(r['cka']) + 1)
        ax.plot(x, r['cka'], '-o', color=color, label=model_name, markersize=3, alpha=0.8)
    ax.axhline(0.95, color='gray', linestyle='--', alpha=0.5, label='0.95')
    ax.set_xlabel('Layer')
    ax.set_ylabel('CKA(H_l, H_{l-1})')
    ax.set_title(f'Adjacent-layer CKA, depth={depth}')
    ax.set_ylim(0.5, 1.01)
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/residual_comparison.png', dpi=150)
plt.show()
print('\n图已保存到 /tmp/residual_comparison.png')

# ============================================================
# 汇总表
# ============================================================
print('\n\n===== 汇总 =====')
print(f"{'Model':>10} {'Depth':>6} {'Train Acc':>10} {'Test Acc':>10} {'δ last5':>10} {'CKA last5':>10}")
for (mn, d), r in results.items():
    print(f"{mn:>10} {d:>6} {r['train_acc']:>10.4f} {r['test_acc']:>10.4f} "
          f"{r['deltas'][-5:].mean():>10.4f} {np.mean(r['cka'][-5:]):>10.4f}")

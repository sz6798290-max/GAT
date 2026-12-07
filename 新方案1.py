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
# 模型
# ============================================================
class ResidualGCN(torch.nn.Module):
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

# ============================================================
# 指标
# ============================================================
def row_normalize(H):
    norm = H.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return H / norm

def compute_d_eff(layers):
    layers = [row_normalize(h) for h in layers]
    H0_norm = layers[0].norm().item() + 1e-12
    deltas = []
    for l in range(1, len(layers)):
        diff = (layers[l] - layers[l-1]).norm().item()
        deltas.append(diff / H0_norm)
    return np.array(deltas), np.cumsum(deltas)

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
# 深度扫描
# ============================================================
DEPTHS = [4, 8, 16, 32, 64]
results = {}

for depth in DEPTHS:
    print(f'\n===== 训练 {depth} 层残差 GCN =====')
    torch.manual_seed(0)
    np.random.seed(0)
    model = ResidualGCN(data.x.shape[1], 64, num_classes, depth).to(device)
    # 深模型稍微降低学习率，避免发散
    lr = 0.01 if depth <= 16 else 0.005
    train_acc, test_acc = train_model(model, data, epochs=200, lr=lr)
    print(f'  train_acc={train_acc:.4f}, test_acc={test_acc:.4f}')

    with torch.no_grad():
        _, layers = model(data.x, data.edge_index, return_layers=True)
    deltas, deff = compute_d_eff(layers)
    cka = [linear_cka(layers[l], layers[l-1]) for l in range(1, len(layers))]

    results[depth] = {
        'deltas': deltas,
        'deff': deff,
        'cka': cka,
        'train_acc': train_acc,
        'test_acc': test_acc,
    }
    print(f'  Final D_eff = {deff[-1]:.4f}, mean delta = {deltas.mean():.4f}, '
          f'last5 mean delta = {deltas[-5:].mean():.4f}')
    print(f'  CKA: min={min(cka):.3f}, mean={np.mean(cka):.3f}, max={max(cka):.3f}')

# ============================================================
# 汇总
# ============================================================
print('\n\n===== 深度扫描汇总 =====')
print(f"{'Depth':>6} {'Final D_eff':>14} {'mean δ':>10} {'last5 mean δ':>14} {'CKA mean':>10} {'Test Acc':>10}")
for depth in DEPTHS:
    r = results[depth]
    deltas = r['deltas']
    print(f"{depth:>6} {r['deff'][-1]:>14.4f} {deltas.mean():>10.4f} "
          f"{deltas[-5:].mean():>14.4f} {np.mean(r['cka']):>10.4f} {r['test_acc']:>10.4f}")

# ============================================================
# 画图
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 左图：每个深度的最终 D_eff vs 深度
final_deffs = [results[d]['deff'][-1] for d in DEPTHS]
axes[0].plot(DEPTHS, final_deffs, 'b-o', markersize=8, linewidth=2)
axes[0].set_xlabel('Nominal Depth')
axes[0].set_ylabel('Final $D_{eff}$')
axes[0].set_title('Final $D_{eff}$ vs Nominal Depth')
axes[0].set_xscale('log', base=2)
axes[0].grid(alpha=0.3)
axes[0].set_xticks(DEPTHS)
axes[0].set_xticklabels([str(d) for d in DEPTHS])

# 中图：每个深度的逐层 δ_l
colors = plt.cm.viridis(np.linspace(0, 1, len(DEPTHS)))
for i, depth in enumerate(DEPTHS):
    deltas = results[depth]['deltas']
    x = np.arange(1, len(deltas) + 1)
    axes[1].plot(x, deltas, '-o', color=colors[i], label=f'{depth}L', markersize=3, alpha=0.8)
axes[1].set_xlabel('Layer')
axes[1].set_ylabel('$\\delta_l$ (per-layer direction change)')
axes[1].set_title('Per-layer $\\delta_l$ for each depth')
axes[1].legend(fontsize=8, ncol=2)
axes[1].grid(alpha=0.3)

# 右图：每个深度的累积 D_eff 曲线（按层数归一化到相同长度不好比，就直接画各自累积）
for i, depth in enumerate(DEPTHS):
    deff = results[depth]['deff']
    x = np.arange(1, len(deff) + 1) / len(deff)  # 归一化到 [0,1] 便于比较形状
    axes[2].plot(x, deff / deff[-1], '-o', color=colors[i], label=f'{depth}L', markersize=3, alpha=0.8)
axes[2].set_xlabel('Relative layer position (l / L)')
axes[2].set_ylabel('$D_{eff}(l) / D_{eff}(L)$ (normalized)')
axes[2].set_title('Shape of cumulative $D_{eff}$ (normalized)')
axes[2].legend(fontsize=8, ncol=2)
axes[2].grid(alpha=0.3)
# 对角线参考：线性增长
axes[2].plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Linear (no saturation)')

plt.tight_layout()
plt.savefig('/tmp/deff_depth_scan.png', dpi=150)
plt.show()
print('\n图已保存到 /tmp/deff_depth_scan.png')

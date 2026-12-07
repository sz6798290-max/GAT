import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.datasets import WikipediaNetwork
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected, remove_self_loops

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 加载 Chameleon（异配图）
# ============================================================
data = WikipediaNetwork(root='/tmp/Wiki', name='chameleon')[0].to(device)
data.edge_index = to_undirected(data.edge_index)
data.edge_index, _ = remove_self_loops(data.edge_index)
if data.x.is_sparse:
    data.x = data.x.to_dense()
data.x = data.x.float()
data.x = torch.nan_to_num(data.x)
data.y = data.y.long()

# WikipediaNetwork 默认带多个 split，取第一个
if data.train_mask.dim() > 1:
    data.train_mask = data.train_mask[:, 0]
    data.val_mask = data.val_mask[:, 0]
    data.test_mask = data.test_mask[:, 0]

num_classes = int(data.y.max()) + 1
print(f'Chameleon: {data.num_nodes} nodes, {data.num_edges} edges, '
      f'{num_classes} classes, feat_dim={data.x.shape[1]}')
print(f'  train={data.train_mask.sum().item()}, val={data.val_mask.sum().item()}, '
      f'test={data.test_mask.sum().item()}')

# ============================================================
# 初始残差 GCN
# ============================================================
class InitialResidualGCN(torch.nn.Module):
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
# RRC 指标：去中心化 + 行归一化后的相邻层变化量
# ============================================================
def compute_rrc(layers):
    centered_normed = []
    for H in layers:
        mu = H.mean(dim=0, keepdim=True)
        Hc = H - mu
        norm = Hc.norm(dim=1, keepdim=True).clamp(min=1e-12)
        centered_normed.append(Hc / norm)
    H0_norm = centered_normed[0].norm().item() + 1e-12
    deltas = []
    for l in range(1, len(centered_normed)):
        diff = (centered_normed[l] - centered_normed[l-1]).norm().item()
        deltas.append(diff / H0_norm)
    return np.array(deltas), np.cumsum(deltas)

# ============================================================
# 训练
# ============================================================
def train_model(model, data, epochs=300, lr=0.01, wd=5e-4):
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
    print(f'\n===== Initial Residual, {depth} layers =====')
    torch.manual_seed(0)
    np.random.seed(0)
    model = InitialResidualGCN(data.x.shape[1], 64, num_classes, depth).to(device)
    lr = 0.01 if depth <= 16 else 0.005
    train_acc, test_acc = train_model(model, data, epochs=300, lr=lr)

    with torch.no_grad():
        _, layers = model(data.x, data.edge_index, return_layers=True)

    rrc_deltas, rrc_cum = compute_rrc(layers)
    results[depth] = {
        'rrc_deltas': rrc_deltas,
        'rrc_cum': rrc_cum,
        'train_acc': train_acc,
        'test_acc': test_acc
    }
    print(f'  train_acc={train_acc:.4f}, test_acc={test_acc:.4f}')
    print(f'  RRC final={rrc_cum[-1]:.4f}, last5 mean delta={rrc_deltas[-5:].mean():.4f}')

# ============================================================
# 汇总
# ============================================================
print('\n\n===== Chameleon 初始残差深度扫描汇总 =====')
print(f"{'Depth':>6} {'RRC final':>12} {'last5 mean δ':>14} {'Test Acc':>10}")
for d in DEPTHS:
    r = results[d]
    print(f"{d:>6} {r['rrc_cum'][-1]:>12.4f} {r['rrc_deltas'][-5:].mean():>14.4f} {r['test_acc']:>10.4f}")

# ============================================================
# 画图
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左图：每个深度的 RRC 累积曲线
for d in DEPTHS:
    cum = results[d]['rrc_cum']
    x = np.arange(1, len(cum) + 1)
    axes[0].plot(x, cum, '-o', label=f'{d}L', markersize=3, alpha=0.8)
axes[0].set_xlabel('Layer')
axes[0].set_ylabel('Cumulative RRC')
axes[0].set_title('RRC cumulative per depth (Initial Residual, Chameleon)')
axes[0].legend()
axes[0].grid(alpha=0.3)

# 右图：最终 RRC 和测试准确率 vs 深度
final_rrc = [results[d]['rrc_cum'][-1] for d in DEPTHS]
test_accs = [results[d]['test_acc'] for d in DEPTHS]

ax2 = axes[1]
ax2.plot(DEPTHS, final_rrc, 'b-o', label='Final RRC', markersize=8)
ax2.set_xlabel('Depth')
ax2.set_ylabel('Final RRC', color='b')
ax2.tick_params(axis='y', labelcolor='b')
ax2.set_xscale('log', base=2)
ax2.set_xticks(DEPTHS)
ax2.set_xticklabels([str(d) for d in DEPTHS])
ax2.grid(alpha=0.3)

ax3 = ax2.twinx()
ax3.plot(DEPTHS, test_accs, 'r-s', label='Test Acc', markersize=8)
ax3.set_ylabel('Test Accuracy', color='r')
ax3.tick_params(axis='y', labelcolor='r')

lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax3.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc='center left')

plt.tight_layout()
plt.savefig('/tmp/chameleon_initial_rrc_scan.png', dpi=150)
plt.show()
print('\n图已保存到 /tmp/chameleon_initial_rrc_scan.png')

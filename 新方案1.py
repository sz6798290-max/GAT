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
# 模型定义
# ============================================================
class ResidualGCN(torch.nn.Module):
    """残差 GCN: h = h + ReLU(GCNConv(h))"""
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

class PlainGCN(torch.nn.Module):
    """无残差 GCN: h = ReLU(GCNConv(h))"""
    def __init__(self, in_dim, hidden, out_dim, n_layers):
        super().__init__()
        self.input_proj = torch.nn.Linear(in_dim, hidden)
        self.convs = torch.nn.ModuleList([GCNConv(hidden, hidden) for _ in range(n_layers - 1)])
        self.out_proj = torch.nn.Linear(hidden, out_dim)
    def forward(self, x, edge_index, return_layers=False):
        h = self.input_proj(x)
        layers = [h.detach().cpu()]
        for conv in self.convs:
            h = F.relu(conv(h, edge_index))
            layers.append(h.detach().cpu())
        out = self.out_proj(h)
        return (out, layers) if return_layers else out

# ============================================================
# 指标计算
# ============================================================
def compute_d_eff(layers):
    """D_eff = 累积 sum(||H_l - H_{l-1}||_F / ||H_0||_F)"""
    H0_norm = layers[0].norm().item() + 1e-12
    deltas = []
    for l in range(1, len(layers)):
        diff = (layers[l] - layers[l-1]).norm().item()
        deltas.append(diff / H0_norm)
    return np.array(deltas), np.cumsum(deltas)

def linear_cka(X, Y):
    """线性 CKA，X,Y 为 (N, d) 的 CPU tensor"""
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    XtX = X.T @ X
    YtY = Y.T @ Y
    XtY = X.T @ Y
    num = (XtY ** 2).sum()
    denom = (XtX ** 2).sum().sqrt() * (YtY ** 2).sum().sqrt() + 1e-12
    return (num / denom).item()

# ============================================================
# 训练函数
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
        tm = data.train_mask
        te = data.test_mask
        train_acc = (out[tm].argmax(1) == data.y[tm]).float().mean().item()
        test_acc = (out[te].argmax(1) == data.y[te]).float().mean().item()
    return train_acc, test_acc

# ============================================================
# 跑实验
# ============================================================
N_LAYERS = 16

print('\n训练 16 层残差 GCN ...')
torch.manual_seed(0)
res_model = ResidualGCN(data.x.shape[1], 64, num_classes, N_LAYERS).to(device)
res_train_acc, res_test_acc = train_model(res_model, data)
print(f'  残差 GCN: train_acc={res_train_acc:.4f}, test_acc={res_test_acc:.4f}')

with torch.no_grad():
    _, res_layers = res_model(data.x, data.edge_index, return_layers=True)
res_deltas, res_deff = compute_d_eff(res_layers)
res_cka = [linear_cka(res_layers[l], res_layers[l-1]) for l in range(1, len(res_layers))]

print('\n训练 16 层无残差 GCN ...')
torch.manual_seed(0)
plain_model = PlainGCN(data.x.shape[1], 64, num_classes, N_LAYERS).to(device)
plain_train_acc, plain_test_acc = train_model(plain_model, data)
print(f'  无残差 GCN: train_acc={plain_train_acc:.4f}, test_acc={plain_test_acc:.4f}')

with torch.no_grad():
    _, plain_layers = plain_model(data.x, data.edge_index, return_layers=True)
plain_deltas, plain_deff = compute_d_eff(plain_layers)
plain_cka = [linear_cka(plain_layers[l], plain_layers[l-1]) for l in range(1, len(plain_layers))]

# ============================================================
# 打印逐层数值
# ============================================================
print('\n=== 残差 GCN 逐层 ===')
print(f"{'Layer':>6} {'delta_l':>10} {'D_eff':>10} {'CKA':>10}")
for l in range(len(res_deltas)):
    cka_l = res_cka[l-1] if l > 0 else float('nan')
    print(f"{l+1:>6} {res_deltas[l]:>10.4f} {res_deff[l]:>10.4f} {cka_l:>10.4f}")

# ============================================================
# 画图
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

layers_x = range(1, N_LAYERS + 1)

axes[0].plot(layers_x, res_deff, 'b-o', label='Residual GCN', markersize=5)
axes[0].plot(layers_x, plain_deff, 'r-s', label='Plain GCN', markersize=5)
axes[0].set_xlabel('Layer')
axes[0].set_ylabel('$D_{eff}$ (cumulative)')
axes[0].set_title('$D_{eff}$: Residual vs Plain')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].bar([l - 0.2 for l in layers_x], res_deltas, width=0.4, color='b', alpha=0.7, label='Residual')
axes[1].bar([l + 0.2 for l in layers_x], plain_deltas, width=0.4, color='r', alpha=0.7, label='Plain')
axes[1].set_xlabel('Layer')
axes[1].set_ylabel('$\\delta_l$ (per-layer change)')
axes[1].set_title('Per-layer change $\\delta_l$')
axes[1].legend()
axes[1].grid(alpha=0.3)

axes[2].plot(layers_x[1:], res_cka, 'b-o', label='Residual GCN', markersize=5)
axes[2].plot(layers_x[1:], plain_cka, 'r-s', label='Plain GCN', markersize=5)
axes[2].set_xlabel('Layer')
axes[2].set_ylabel('CKA(H_l, H_{l-1})')
axes[2].set_title('Adjacent-layer CKA')
axes[2].legend()
axes[2].grid(alpha=0.3)
axes[2].axhline(0.95, color='gray', linestyle='--', alpha=0.5, label='0.95 threshold')

plt.tight_layout()
plt.savefig('/tmp/deff_minimal_test.png', dpi=150)
plt.show()

print('\n图已保存到 /tmp/deff_minimal_test.png')

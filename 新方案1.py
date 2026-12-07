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

class PlainGCN(torch.nn.Module):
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
# 指标：方向归一化后的 D_eff
# ============================================================
def row_normalize(H):
    """每行（每个节点）L2 归一化"""
    norm = H.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return H / norm

def compute_d_eff(layers, use_normalize=True):
    """D_eff = 累积 sum(||H_l - H_{l-1}||_F / ||H_0||_F)
    若 use_normalize=True，先对每层做行归一化，消除幅度膨胀。"""
    if use_normalize:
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

# 原始（未归一化）和修正（行归一化）两版
res_deltas_raw, res_deff_raw = compute_d_eff(res_layers, use_normalize=False)
res_deltas, res_deff = compute_d_eff(res_layers, use_normalize=True)
res_cka = [linear_cka(res_layers[l], res_layers[l-1]) for l in range(1, len(res_layers))]

print('\n训练 16 层无残差 GCN ...')
torch.manual_seed(0)
plain_model = PlainGCN(data.x.shape[1], 64, num_classes, N_LAYERS).to(device)
plain_train_acc, plain_test_acc = train_model(plain_model, data)
print(f'  无残差 GCN: train_acc={plain_train_acc:.4f}, test_acc={plain_test_acc:.4f}')
with torch.no_grad():
    _, plain_layers = plain_model(data.x, data.edge_index, return_layers=True)

plain_deltas_raw, plain_deff_raw = compute_d_eff(plain_layers, use_normalize=False)
plain_deltas, plain_deff = compute_d_eff(plain_layers, use_normalize=True)
plain_cka = [linear_cka(plain_layers[l], plain_layers[l-1]) for l in range(1, len(plain_layers))]

# ============================================================
# 打印
# ============================================================
print('\n=== 残差 GCN 逐层（修正版：行归一化） ===')
print(f"{'Layer':>6} {'delta_l':>10} {'D_eff':>10} {'CKA':>10}")
for l in range(len(res_deltas)):
    cka_l = res_cka[l-1] if l > 0 else float('nan')
    print(f"{l+1:>6} {res_deltas[l]:>10.4f} {res_deff[l]:>10.4f} {cka_l:>10.4f}")

# ============================================================
# 画图（x 轴从 1 开始，长度对齐：deltas 有 15 个，对应层 1..15 的变化，累积也是 15 个）
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
layers_x = np.arange(1, len(res_deltas) + 1)  # 15 个点，对应 δ_1..δ_15

axes[0].plot(layers_x, res_deff, 'b-o', label='Residual GCN (normalized)', markersize=5)
axes[0].plot(layers_x, plain_deff, 'r-s', label='Plain GCN (normalized)', markersize=5)
axes[0].plot(layers_x, res_deff_raw, 'b--o', alpha=0.4, label='Residual (raw, magnitude-driven)', markersize=4)
axes[0].set_xlabel('Layer')
axes[0].set_ylabel('$D_{eff}$ (cumulative)')
axes[0].set_title('$D_{eff}$: normalized (direction) vs raw (magnitude)')
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].bar(layers_x - 0.2, res_deltas, width=0.4, color='b', alpha=0.7, label='Residual (norm.)')
axes[1].bar(layers_x + 0.2, plain_deltas, width=0.4, color='r', alpha=0.7, label='Plain (norm.)')
axes[1].set_xlabel('Layer')
axes[1].set_ylabel('$\\delta_l$ (normalized per-layer change)')
axes[1].set_title('Per-layer direction change $\\delta_l$')
axes[1].legend()
axes[1].grid(alpha=0.3)

axes[2].plot(layers_x, res_cka, 'b-o', label='Residual GCN', markersize=5)
axes[2].plot(layers_x, plain_cka, 'r-s', label='Plain GCN', markersize=5)
axes[2].axhline(0.95, color='gray', linestyle='--', alpha=0.5)
axes[2].set_xlabel('Layer')
axes[2].set_ylabel('CKA(H_l, H_{l-1})')
axes[2].set_title('Adjacent-layer CKA')
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/deff_minimal_test.png', dpi=150)
plt.show()
print('\n图已保存到 /tmp/deff_minimal_test.png')

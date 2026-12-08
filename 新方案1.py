import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected, remove_self_loops

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')
torch.manual_seed(0); np.random.seed(0)

# ============================================================
# Bergman 编码器 + Calabi diastasis
# ============================================================
class BergmanEncoder(nn.Module):
    """把节点特征映射到复单位球（Bergman球）。输出 (N,2d)，实部+虚部。"""
    def __init__(self, in_dim, d_dim=16):
        super().__init__()
        self.d_dim = d_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_dim * 2), nn.ReLU(),
            nn.Linear(d_dim * 2, d_dim * 2), nn.Tanh()
        )
    def forward(self, x):
        z = self.mlp(x) * 0.9
        return z[:, :self.d_dim], z[:, self.d_dim:]

def calabi_diastasis(z_re, z_im, edge_index, eps=1e-6):
    """D(u,v) = 0.5*log((1-|z_u|^2)(1-|z_v|^2) / |1-<z_u,z_v>|^2)"""
    row, col = edge_index
    zu_re, zu_im = z_re[row], z_im[row]
    zv_re, zv_im = z_re[col], z_im[col]
    norm_u = (zu_re**2 + zu_im**2).sum(-1).clamp(max=1-eps)
    norm_v = (zv_re**2 + zv_im**2).sum(-1).clamp(max=1-eps)
    # Hermitian 内积 <z_u, z_v>
    re = (zu_re*zv_re + zu_im*zv_im).sum(-1)
    im = (zu_re*zv_im - zu_im*zv_re).sum(-1)
    denom = ((1-re)**2 + im**2).clamp(min=eps)
    num = (1-norm_u) * (1-norm_v)
    return (0.5 * torch.log(num/denom)).clamp(min=0)

def bergman_weights(z_re, z_im, edge_index):
    return torch.exp(-calabi_diastasis(z_re, z_im, edge_index))

# ============================================================
# 三种 GCN
# ============================================================
class GCNUniform(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2):
        super().__init__()
        self.convs = nn.ModuleList([GCNConv(in_dim, hidden)])
        for _ in range(n_layers-2):
            self.convs.append(GCNConv(hidden, hidden))
        self.convs.append(GCNConv(hidden, out_dim))
    def forward(self, x, edge_index):
        for i, c in enumerate(self.convs):
            x = c(x, edge_index)
            if i < len(self.convs)-1:
                x = F.relu(x); x = F.dropout(x, p=0.5, training=self.training)
        return x

class GCNEuclidean(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2, d_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, d_dim*2), nn.ReLU(), nn.Linear(d_dim*2, d_dim))
        self.convs = nn.ModuleList([GCNConv(in_dim, hidden)])
        for _ in range(n_layers-2):
            self.convs.append(GCNConv(hidden, hidden))
        self.convs.append(GCNConv(hidden, out_dim))
    def forward(self, x, edge_index):
        z = self.encoder(x)
        row, col = edge_index
        w = torch.exp(-(z[row]-z[col]).norm(dim=-1))
        for i, c in enumerate(self.convs):
            x = c(x, edge_index, edge_weight=w)
            if i < len(self.convs)-1:
                x = F.relu(x); x = F.dropout(x, p=0.5, training=self.training)
        return x

class GCNBergman(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2, d_dim=16):
        super().__init__()
        self.encoder = BergmanEncoder(in_dim, d_dim)
        self.convs = nn.ModuleList([GCNConv(in_dim, hidden)])
        for _ in range(n_layers-2):
            self.convs.append(GCNConv(hidden, hidden))
        self.convs.append(GCNConv(hidden, out_dim))
    def forward(self, x, edge_index):
        z_re, z_im = self.encoder(x)
        w = bergman_weights(z_re, z_im, edge_index)
        for i, c in enumerate(self.convs):
            x = c(x, edge_index, edge_weight=w)
            if i < len(self.convs)-1:
                x = F.relu(x); x = F.dropout(x, p=0.5, training=self.training)
        return x

# ============================================================
# 训练
# ============================================================
def train_eval(model, data, epochs=200, lr=0.01, wd=5e-4, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tm, vm, te = data.train_mask, data.val_mask, data.test_mask
    best_val, best_test = 0, 0
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[tm], data.y[tm])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
            val = (out[vm].argmax(1) == data.y[vm]).float().mean().item()
            if val > best_val:
                best_val = val
                best_test = (out[te].argmax(1) == data.y[te]).float().mean().item()
    return best_test

# ============================================================
# 合成枢纽图
# ============================================================
def make_hub_graph(n_comm=5, n_per_comm=50, n_hub=5, seed=0):
    rng = np.random.default_rng(seed)
    N = n_comm * n_per_comm + n_hub
    labels = np.zeros(N, dtype=int)
    for c in range(n_comm):
        labels[c*n_per_comm:(c+1)*n_per_comm] = c
    labels[-n_hub:] = n_comm  # hub 作为额外类别

    edges = []
    # 社区内边
    for c in range(n_comm):
        s = c * n_per_comm
        for i in range(n_per_comm):
            for j in range(i+1, n_per_comm):
                if rng.random() < 0.15:
                    edges.append((s+i, s+j)); edges.append((s+j, s+i))
    # hub 连接所有社区节点
    for h in range(n_hub):
        hub_id = n_comm * n_per_comm + h
        for c in range(n_comm):
            for i in range(n_per_comm):
                if rng.random() < 0.05:
                    edges.append((hub_id, c*n_per_comm+i))
                    edges.append((c*n_per_comm+i, hub_id))
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    # 特征：类别 one-hot + 噪声
    feat_dim = n_comm + n_hub + 20
    X = np.zeros((N, feat_dim))
    for i in range(N):
        X[i, labels[i]] = 1.0
    X += rng.normal(0, 0.1, X.shape)

    perm = rng.permutation(N)
    n_train = int(0.5 * N); n_val = int(0.2 * N)
    train_mask = torch.zeros(N, dtype=torch.bool); train_mask[perm[:n_train]] = True
    val_mask = torch.zeros(N, dtype=torch.bool); val_mask[perm[n_train:n_train+n_val]] = True
    test_mask = torch.zeros(N, dtype=torch.bool); test_mask[perm[n_train+n_val:]] = True

    return Data(x=torch.tensor(X, dtype=torch.float),
                edge_index=edge_index,
                y=torch.tensor(labels, dtype=torch.long),
                train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)

# ============================================================
# 实验
# ============================================================
SEEDS = [0, 1, 2]
MODELS = {
    'GCN-Uniform': GCNUniform,
    'GCN-Euclidean': GCNEuclidean,
    'GCN-Bergman': GCNBergman,
}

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

cora_results = {}
for name, cls in MODELS.items():
    accs = [train_eval(cls(cora.x.shape[1], 64, int(cora.y.max())+1, 2), cora, seed=s) for s in SEEDS]
    cora_results[name] = (np.mean(accs), np.std(accs))
    print(f'  {name:>14}: {np.mean(accs):.4f} ± {np.std(accs):.4f}')

# --- 合成枢纽图 ---
print('\n' + '='*60)
print('合成枢纽图（5社区 + 5枢纽）')
print('='*60)
hub = make_hub_graph().to(device)
print(f'  nodes={hub.num_nodes}, edges={hub.num_edges}, classes={int(hub.y.max())+1}')

hub_results = {}
for name, cls in MODELS.items():
    accs = [train_eval(cls(hub.x.shape[1], 64, int(hub.y.max())+1, 2), hub, seed=s) for s in SEEDS]
    hub_results[name] = (np.mean(accs), np.std(accs))
    print(f'  {name:>14}: {np.mean(accs):.4f} ± {np.std(accs):.4f}')

# ============================================================
# 汇总 + 柱状图
# ============================================================
print('\n\n================ 汇总 ================')
print(f"{'Dataset':>14} {'Model':>14} {'Test Acc':>18}")
for ds_name, res in [('Cora', cora_results), ('HubGraph', hub_results)]:
    for name in MODELS:
        m, s = res[name]
        print(f"{ds_name:>14} {name:>14} {m:.4f} ± {s:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (ds_name, res) in zip(axes, [('Cora', cora_results), ('Hub Graph', hub_results)]):
    names = list(MODELS.keys())
    means = [res[n][0] for n in names]
    stds = [res[n][1] for n in names]
    colors = ['tab:blue', 'tab:green', 'tab:orange']
    bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors)
    ax.set_ylabel('Test Accuracy')
    ax.set_title(ds_name)
    ax.set_ylim(0, 1)
    for b, m in zip(bars, means):
        ax.text(b.get_x()+b.get_width()/2, m+0.02, f'{m:.3f}', ha='center', fontsize=9)
plt.tight_layout()
plt.savefig('/tmp/bergman_vs_baselines.png', dpi=150)
plt.show()
print('\n图已保存到 /tmp/bergman_vs_baselines.png')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops
from torch_geometric.nn import GCNConv

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 随机探测特征
# ============================================================
def random_probe(edge_index, n, p=16, k=3):
    Z = torch.randn(n, p)
    Z0 = Z.clone()
    row, col = edge_index
    deg = torch.bincount(row, minlength=n).clamp(min=1).float()
    norm = deg.pow(-0.5)
    for _ in range(k):
        msg = Z[col] * (norm[row] * norm[col]).unsqueeze(-1)
        Z_new = torch.zeros_like(Z)
        Z_new.index_add_(0, row, msg)
        Z = Z_new + Z
    return Z0 * Z

# ============================================================
# GCN
# ============================================================
class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2):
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

def train_eval(x, edge_index, y, masks, seed=0, epochs=200, lr=0.01):
    torch.manual_seed(seed); np.random.seed(seed)
    tm, vm, te = masks
    model = GCN(x.shape[1], 64, int(y.max())+1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    best_val, best_test = 0, 0
    x, edge_index, y = x.to(device), edge_index.to(device), y.to(device)
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out = model(x, edge_index)
        loss = F.cross_entropy(out[tm], y[tm])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(x, edge_index)
            val = (out[vm].argmax(1) == y[vm]).float().mean().item()
            if val > best_val:
                best_val = val
                best_test = (out[te].argmax(1) == y[te]).float().mean().item()
    return best_test

def load_dataset(name):
    if name == 'Cora':
        data = Planetoid(root='/tmp/Cora', name='Cora')[0]
    elif name == 'Chameleon':
        data = WikipediaNetwork(root='/tmp/Wiki', name='chameleon')[0]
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
PROBE_CONFIGS = [(8, 3), (16, 3), (32, 3), (16, 4)]

for ds_name in ['Cora', 'Chameleon']:
    print(f'\n{"="*70}\n{ds_name}\n{"="*70}')
    data = load_dataset(ds_name)
    n = data.num_nodes
    masks = (data.train_mask, data.val_mask, data.test_mask)
    print(f'  nodes={n}, edges={data.edge_index.shape[1]//2}, '
          f'classes={int(data.y.max())+1}, feat_dim={data.x.shape[1]}')

    # 基线
    accs_base = [train_eval(data.x, data.edge_index, data.y, masks, seed=s) for s in SEEDS]
    print(f'\n  GCN baseline: {np.mean(accs_base):.4f} ± {np.std(accs_base):.4f}')

    # 不同探测配置
    for p, k in PROBE_CONFIGS:
        # 探测特征需要多种子平均（探针本身是随机的）
        accs_aug = []
        for s in SEEDS:
            torch.manual_seed(s)
            probe = random_probe(data.edge_index, n, p=p, k=k)
            x_aug = torch.cat([data.x, probe], dim=1)
            acc = train_eval(x_aug, data.edge_index, data.y, masks, seed=s)
            accs_aug.append(acc)
        print(f'  GCN + probe (p={p:>2}, k={k}): '
              f'{np.mean(accs_aug):.4f} ± {np.std(accs_aug):.4f}  '
              f'Δ={np.mean(accs_aug)-np.mean(accs_base):+.4f}')

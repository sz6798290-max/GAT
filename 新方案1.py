import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops
from torch_geometric.nn import GCNConv
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 量子行走结构指纹
# 核心：U(t) = exp(-i L t)，返回概率 P_u(t) = |U_uu|^2
# 用谱分解加速：U(t) = V diag(e^{-i λ_k t}) V^T
# 则 U_uu = sum_k V_uk^2 e^{-i λ_k t}
# |U_uu|^2 = |sum_k V_uk^2 cos(λ_k t) - i sum_k V_uk^2 sin(λ_k t)|^2
# ============================================================
def quantum_walk_fingerprint(edge_index, num_nodes, time_scales=[0.5, 1.0, 2.0, 4.0, 8.0]):
    """用归一化拉普拉斯矩阵作哈密顿量，计算多尺度返回概率指纹"""
    # 构建归一化拉普拉斯矩阵
    row, col = edge_index.cpu().numpy()
    A = torch.zeros(num_nodes, num_nodes)
    A[row, col] = 1.0
    A = (A + A.T).clamp(max=1.0)
    deg = A.sum(1).clamp(min=1.0)
    D_inv_sqrt = torch.diag(deg.pow(-0.5))
    L_sym = torch.eye(num_nodes) - D_inv_sqrt @ A @ D_inv_sqrt
    L_sym = (L_sym + L_sym.T) / 2

    t0 = time.time()
    # 谱分解：L_sym = V diag(λ) V^T
    eigvals, eigvecs = torch.linalg.eigh(L_sym)
    print(f'  特征分解耗时: {time.time()-t0:.1f}s')

    V_sq = eigvecs ** 2  # (N, N)，V_uk^2
    fingerprints = []
    t0 = time.time()
    for t in time_scales:
        # sum_k V_uk^2 e^{-i λ_k t}
        cos_part = V_sq @ torch.cos(eigvals * t)  # (N,)
        sin_part = V_sq @ torch.sin(eigvals * t)  # (N,)
        P = cos_part ** 2 + sin_part ** 2  # (N,) 返回概率
        fingerprints.append(P)
    print(f'  {len(time_scales)} 个时间尺度的指纹计算耗时: {time.time()-t0:.1f}s')

    fp = torch.stack(fingerprints, dim=1)  # (N, K)
    # 标准化
    fp = (fp - fp.mean(0, keepdim=True)) / (fp.std(0, keepdim=True) + 1e-8)
    return fp

# ============================================================
# GCN
# ============================================================
class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2):
        super().__init__()
        self.convs = torch.nn.ModuleList()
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
    x, edge_index, y = x.to(device), edge_index.to(device), y.to(device)
    best_val, best_test = 0, 0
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
# 实验 1：真实图（Cora / Chameleon）
# ============================================================
SEEDS = [0, 1, 2]

for ds_name in ['Cora', 'Chameleon']:
    print(f'\n{"="*70}\n{ds_name}\n{"="*70}')
    data = load_dataset(ds_name)
    n = data.num_nodes
    masks = (data.train_mask, data.val_mask, data.test_mask)
    print(f'  nodes={n}, edges={data.edge_index.shape[1]//2}, '
          f'classes={int(data.y.max())+1}, feat_dim={data.x.shape[1]}')

    print('  计算量子行走指纹...')
    fp = quantum_walk_fingerprint(data.edge_index, n).cpu()
    print(f'  指纹 shape: {fp.shape}, 均值范围: [{fp.min():.2f}, {fp.max():.2f}]')

    # 基线
    accs_base = [train_eval(data.x, data.edge_index, data.y, masks, seed=s) for s in SEEDS]
    print(f'\n  GCN baseline:        {np.mean(accs_base):.4f} ± {np.std(accs_base):.4f}')

    # GCN + QW 指纹
    x_aug = torch.cat([data.x, fp], dim=1)
    accs_qw = [train_eval(x_aug, data.edge_index, data.y, masks, seed=s) for s in SEEDS]
    print(f'  GCN + QWalk FP:      {np.mean(accs_qw):.4f} ± {np.std(accs_qw):.4f}  '
          f'Δ={np.mean(accs_qw)-np.mean(accs_base):+.4f}')

# ============================================================
# 实验 2：合成图（K4 vs K_{3,3}）—— 验证机制
# ============================================================
print(f'\n{"="*70}\n合成图：K4 vs K_(3,3)\n{"="*70}')
edges = []
labels = []
node_id = 0
for _ in range(10):
    for i in range(4):
        for j in range(i+1, 4):
            edges.append((node_id+i, node_id+j))
    for i in range(4): labels.append(0)
    node_id += 4
for _ in range(10):
    for i in range(3):
        for j in range(3):
            edges.append((node_id+i, node_id+3+j))
    for i in range(6): labels.append(1)
    node_id += 6

n_syn = len(labels)
ei = torch.tensor(edges, dtype=torch.long).t().contiguous()
ei = torch.cat([ei, ei.flip(0)], dim=1)
y_syn = torch.tensor(labels)
x_syn = torch.ones(n_syn, 1)

print(f'  nodes={n_syn}, classes=2')
print('  计算量子行走指纹...')
fp_syn = quantum_walk_fingerprint(ei, n_syn, time_scales=[0.5, 1.0, 2.0, 4.0]).cpu()
print(f'  K4 节点指纹均值:     {fp_syn[y_syn==0].mean(0).numpy().round(3)}')
print(f'  K_(3,3) 节点指纹均值: {fp_syn[y_syn==1].mean(0).numpy().round(3)}')

n_train = n_syn // 2
perm = torch.randperm(n_syn)
tm = torch.zeros(n_syn, dtype=torch.bool); tm[perm[:n_train]] = True
vm = torch.zeros(n_syn, dtype=torch.bool); vm[perm[:n_train//4]] = True
te = torch.zeros(n_syn, dtype=torch.bool); te[perm[n_train:]] = True
masks_syn = (tm, vm, te)

accs_syn_base = [train_eval(x_syn, ei, y_syn, masks_syn, seed=s) for s in SEEDS]
accs_syn_qw = [train_eval(torch.cat([x_syn, fp_syn], 1), ei, y_syn, masks_syn, seed=s) for s in SEEDS]
print(f'\n  GCN baseline:   {np.mean(accs_syn_base):.4f}')
print(f'  GCN + QWalk FP: {np.mean(accs_syn_qw):.4f}  '
      f'Δ={np.mean(accs_syn_qw)-np.mean(accs_syn_base):+.4f}')

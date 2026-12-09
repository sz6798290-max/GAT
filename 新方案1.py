import numpy as np
import torch
import torch.nn.functional as F
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops
from torch_geometric.nn import GCNConv

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 1. 计算归一化拉普拉斯矩阵的谱位置编码
# ============================================================
def spectral_positional_encoding(edge_index, num_nodes, k=8):
    """返回前 k 个非平凡特征向量，按行 L2 归一化"""
    row, col = edge_index.cpu().numpy()
    A = sp.coo_matrix((np.ones(len(row)), (row, col)), shape=(num_nodes, num_nodes))
    A = A + A.T
    A = (A > 0).astype(np.float64) + sp.eye(num_nodes)
    deg = np.array(A.sum(1)).flatten()
    D_inv_sqrt = sp.diags(1.0 / np.sqrt(deg))
    L_sym = sp.eye(num_nodes) - D_inv_sqrt @ A @ D_inv_sqrt

    # 求最小的 k+1 个特征值（跳过第一个平凡特征值 0）
    vals, vecs = eigsh(L_sym, k=k+1, which='SM', maxiter=5000)
    # 按特征值升序排列，跳过第一个
    idx = np.argsort(vals)[1:k+1]
    pos_enc = vecs[:, idx]  # (N, k)

    # 行归一化，避免数值尺度问题
    norms = np.linalg.norm(pos_enc, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    pos_enc = pos_enc / norms
    return torch.tensor(pos_enc, dtype=torch.float, device=device)

# ============================================================
# 2. GCN 模型（可选择是否拼接谱编码）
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

# ============================================================
# 3. 训练与评估
# ============================================================
def train_eval(model, data, seed=0, epochs=200, lr=0.01, wd=5e-4):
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
# 4. 数据加载与实验
# ============================================================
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

SEEDS = [0, 1, 2]
K = 8  # 谱编码维度，可调

for ds_name in ['Cora', 'Chameleon']:
    print(f'\n{"="*70}\n{ds_name}\n{"="*70}')
    data = load_dataset(ds_name)
    num_classes = int(data.y.max()) + 1
    print(f'  nodes={data.num_nodes}, edges={data.num_edges}, classes={num_classes}')

    # 计算谱编码
    print('  计算谱位置编码...')
    pos_enc = spectral_positional_encoding(data.edge_index, data.num_nodes, k=K)
    print(f'  pos_enc shape: {pos_enc.shape}')

    # 方法1: 标准 GCN
    accs_base = []
    for s in SEEDS:
        m = GCN(data.x.shape[1], 64, num_classes, 2)
        accs_base.append(train_eval(m, data, seed=s))
    print(f'  GCN (baseline): {np.mean(accs_base):.4f} ± {np.std(accs_base):.4f}')

    # 方法2: GCN + 谱编码拼接
    data_aug = data.clone()
    data_aug.x = torch.cat([data.x, pos_enc], dim=1)  # 拼接
    accs_aug = []
    for s in SEEDS:
        m = GCN(data_aug.x.shape[1], 64, num_classes, 2)
        accs_aug.append(train_eval(m, data_aug, seed=s))
    print(f'  GCN + Spectral PE: {np.mean(accs_aug):.4f} ± {np.std(accs_aug):.4f}')
    print(f'  Δ: {np.mean(accs_aug) - np.mean(accs_base):+.4f}')

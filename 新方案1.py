import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops, degree

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 模糊相似度（高斯核，只在边上计算）
# ============================================================
def compute_fuzzy_similarity(x, edge_index, sigma=None):
    """R(u,v) = exp(-||x_u - x_v||^2 / (2*sigma^2))，只对边上的对计算"""
    row, col = edge_index
    diff = x[row] - x[col]
    dist_sq = (diff ** 2).sum(dim=-1)
    if sigma is None:
        # 自动取距离的中位数作为 sigma
        sigma = dist_sq.median().clamp(min=1e-6).sqrt()
    R = torch.exp(-dist_sq / (2 * sigma ** 2))
    return R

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
        msg = h[col] * (norm[row] * norm[col]).unsqueeze(-1)
        out = torch.zeros_like(h)
        out.index_add_(0, row, msg)
        return out

class StandardGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2):
        super().__init__()
        dims = [in_dim] + [hidden] * (n_layers - 1) + [out_dim]
        self.layers = nn.ModuleList([StandardGCNLayer(dims[i], dims[i+1]) for i in range(n_layers)])
    def forward(self, x, edge_index):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x

# ============================================================
# 模糊粗糙 GCN（双通道聚合）
# ============================================================
class FRSGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, lambda_thresh=0.5):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.lambda_thresh = lambda_thresh
        # 可学习平衡参数 alpha，初始化为 0.5
        self.alpha_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, edge_index, R):
        """
        x: (N, d) 节点特征
        edge_index: (2, E) 边
        R: (E,) 每条边的模糊相似度
        """
        row, col = edge_index
        h = self.lin(x)

        # 度归一化
        deg = degree(row, x.size(0), dtype=x.dtype).clamp(min=1)
        norm = deg.pow(-0.5)
        norm_factor = (norm[row] * norm[col]).unsqueeze(-1)

        # 下近似权重：高相似度保留，低相似度置零
        w_lower = torch.where(R >= self.lambda_thresh, R, torch.zeros_like(R))
        # 上近似权重：所有相似度都保留（温和变换）
        w_upper = torch.sqrt(R.clamp(min=1e-8))

        # 两个通道的聚合
        msg_lower = h[col] * norm_factor * w_lower.unsqueeze(-1)
        msg_upper = h[col] * norm_factor * w_upper.unsqueeze(-1)
        agg_lower = torch.zeros_like(h)
        agg_upper = torch.zeros_like(h)
        agg_lower.index_add_(0, row, msg_lower)
        agg_upper.index_add_(0, row, msg_upper)

        # 可学习平衡
        alpha = torch.sigmoid(self.alpha_raw)
        out = alpha * agg_lower + (1 - alpha) * agg_upper
        return out, alpha

class FRSGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2, lambda_thresh=0.5):
        super().__init__()
        dims = [in_dim] + [hidden] * (n_layers - 1) + [out_dim]
        self.layers = nn.ModuleList([FRSGCNLayer(dims[i], dims[i+1], lambda_thresh) for i in range(n_layers)])

    def forward(self, x, edge_index, R, return_alpha=False):
        alphas = []
        for i, layer in enumerate(self.layers):
            x, a = layer(x, edge_index, R)
            alphas.append(a.item())
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return (x, alphas) if return_alpha else x

# ============================================================
# 训练
# ============================================================
def train_eval_standard(data, seed=0, epochs=200, lr=0.01, wd=5e-4):
    torch.manual_seed(seed); np.random.seed(seed)
    model = StandardGCN(data.x.shape[1], 64, int(data.y.max())+1, 2).to(device)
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

def train_eval_frs(data, R, seed=0, epochs=200, lr=0.01, wd=5e-4, lambda_thresh=0.5):
    torch.manual_seed(seed); np.random.seed(seed)
    model = FRSGCN(data.x.shape[1], 64, int(data.y.max())+1, 2, lambda_thresh).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tm, vm, te = data.train_mask, data.val_mask, data.test_mask
    best_val, best_test, best_alpha = 0, 0, None
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out, alphas = model(data.x, data.edge_index, R, return_alpha=True)
        loss = F.cross_entropy(out[tm], data.y[tm])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out, alphas = model(data.x, data.edge_index, R, return_alpha=True)
            val = (out[vm].argmax(1) == data.y[vm]).float().mean().item()
            if val > best_val:
                best_val = val
                best_test = (out[te].argmax(1) == data.y[te]).float().mean().item()
                best_alpha = alphas
    return best_test, best_alpha

# ============================================================
# 加载数据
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

# ============================================================
# 实验
# ============================================================
SEEDS = [0, 1, 2]
LAMBDA = 0.5

for ds_name in ['Cora', 'Chameleon']:
    print(f'\n{"="*70}\n{ds_name}\n{"="*70}')
    data = load_dataset(ds_name)
    num_classes = int(data.y.max()) + 1
    print(f'  nodes={data.num_nodes}, edges={data.num_edges}, classes={num_classes}')

    # 计算边上的模糊相似度
    R = compute_fuzzy_similarity(data.x, data.edge_index)
    print(f'  模糊相似度: mean={R.mean().item():.3f}, std={R.std().item():.3f}, '
          f'>lambda 比例={(R >= LAMBDA).float().mean().item():.3f}')

    # 标准 GCN
    accs_std = []
    for s in SEEDS:
        accs_std.append(train_eval_standard(data, seed=s))
    print(f'  Standard GCN:   {np.mean(accs_std):.4f} ± {np.std(accs_std):.4f}')

    # FRS-GCN
    accs_frs = []
    alphas_all = []
    for s in SEEDS:
        acc, alphas = train_eval_frs(data, R, seed=s, lambda_thresh=LAMBDA)
        accs_frs.append(acc)
        alphas_all.append(alphas)
    print(f'  FRS-GCN:        {np.mean(accs_frs):.4f} ± {np.std(accs_frs):.4f}')
    print(f'  Δ:              {np.mean(accs_frs) - np.mean(accs_std):+.4f}')
    print(f'  学到的 alpha (下近似权重): {alphas_all[0]}')

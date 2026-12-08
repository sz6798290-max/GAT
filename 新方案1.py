import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops
from scipy.sparse import csr_matrix, diags
import networkx as nx

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 构建分层传播矩阵：M_0, M_1, ..., M_K
# M_k[i,j] = 1/sqrt(deg_k(i) * deg_k(j)) 当 dist(i,j)=k
# ============================================================
def build_distance_matrices(edge_index, num_nodes, K=3):
    """返回 K+1 个稀疏归一化传播矩阵（torch sparse）"""
    row, col = edge_index.cpu().numpy()
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(zip(row, col))

    mats = []
    for k in range(K + 1):
        if k == 0:
            # 距离0：自己
            idx = np.arange(num_nodes)
            M = csr_matrix((np.ones(num_nodes), (idx, idx)), shape=(num_nodes, num_nodes))
        else:
            # BFS 找精确距离 k 的邻居
            rows, cols = [], []
            for u in range(num_nodes):
                dist = nx.single_source_shortest_path_length(G, u, cutoff=k)
                neighbors = [v for v, d in dist.items() if d == k]
                for v in neighbors:
                    rows.append(u); cols.append(v)
            if len(rows) == 0:
                M = csr_matrix((num_nodes, num_nodes))
            else:
                M = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(num_nodes, num_nodes))
        # 对称归一化
        deg = np.array(M.sum(1)).flatten()
        deg_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
        D = diags(deg_inv_sqrt)
        M_norm = D @ M @ D
        coo = M_norm.tocoo()
        indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
        values = torch.tensor(coo.data, dtype=torch.float)
        mats.append(torch.sparse_coo_tensor(indices, values, (num_nodes, num_nodes)).coalesce().to(device))
    return mats

# ============================================================
# 分层聚合层
# ============================================================
class LayeredAggLayer(nn.Module):
    def __init__(self, in_dim, out_dim, K=3):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        # 每个距离一个可学习权重，初始化均匀
        self.dist_weights = nn.Parameter(torch.ones(K + 1))

    def forward(self, x, dist_mats):
        h = self.linear(x)
        w = F.softmax(self.dist_weights, dim=0)
        out = torch.zeros_like(h)
        for k, M in enumerate(dist_mats):
            out = out + w[k] * torch.sparse.mm(M, h)
        return out

class LayeredGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2, K=3):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(LayeredAggLayer(in_dim, hidden, K))
        for _ in range(n_layers - 2):
            self.layers.append(LayeredAggLayer(hidden, hidden, K))
        self.layers.append(LayeredAggLayer(hidden, out_dim, K))

    def forward(self, x, dist_mats):
        for i, layer in enumerate(self.layers):
            x = layer(x, dist_mats)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x

# ============================================================
# 标准 GCN（对照）
# ============================================================
class StandardGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(in_dim, hidden, bias=False))
        for _ in range(n_layers - 2):
            self.layers.append(nn.Linear(hidden, hidden, bias=False))
        self.layers.append(nn.Linear(hidden, out_dim, bias=False))

    def forward(self, x, adj):
        for i, lin in enumerate(self.layers):
            x = torch.sparse.mm(adj, lin(x))
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x

def build_adj(edge_index, num_nodes, device):
    row, col = edge_index.cpu()
    mask = row != col
    row, col = row[mask], col[mask]
    A = torch.sparse_coo_tensor(torch.stack([row, col]), torch.ones(len(row)), (num_nodes, num_nodes)).coalesce()
    A = A + A.t()
    idx = torch.arange(num_nodes)
    self_loop = torch.sparse_coo_tensor(torch.stack([idx, idx]), torch.ones(num_nodes), (num_nodes, num_nodes))
    A = (A + self_loop).coalesce()
    deg = torch.sparse.sum(A, dim=1).to_dense()
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0
    D = torch.sparse_coo_tensor(torch.stack([idx, idx]), deg_inv_sqrt, (num_nodes, num_nodes))
    return torch.sparse.mm(torch.sparse.mm(D, A), D).coalesce().to(device)

# ============================================================
# 训练
# ============================================================
def train_eval(model, data, dist_mats_or_adj, is_layered, seed=0, epochs=200, lr=0.01, wd=5e-4):
    torch.manual_seed(seed); np.random.seed(seed)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tm, vm, te = data.train_mask, data.val_mask, data.test_mask
    best_val, best_test = 0, 0
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out = model(data.x, dist_mats_or_adj)
        loss = F.cross_entropy(out[tm], data.y[tm])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(data.x, dist_mats_or_adj)
            val = (out[vm].argmax(1) == data.y[vm]).float().mean().item()
            if val > best_val:
                best_val = val
                best_test = (out[te].argmax(1) == data.y[te]).float().mean().item()
    return best_test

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
K = 3
LAYERS = [2, 4]

for ds_name in ['Cora', 'Chameleon']:
    data = load_dataset(ds_name)
    num_classes = int(data.y.max()) + 1
    print(f'\n{"="*70}\n{ds_name}: {data.num_nodes} nodes, {data.num_edges} edges, {num_classes} classes\n{"="*70}')

    print('  构建距离矩阵...')
    dist_mats = build_distance_matrices(data.edge_index, data.num_nodes, K=K)
    adj = build_adj(data.edge_index, data.num_nodes, device)

    for L in LAYERS:
        # 标准 GCN
        std_accs = [train_eval(StandardGCN(data.x.shape[1], 64, num_classes, L),
                               data, adj, False, seed=s) for s in SEEDS]
        # 分层 GCN
        lay_accs = [train_eval(LayeredGCN(data.x.shape[1], 64, num_classes, L, K),
                               data, dist_mats, True, seed=s) for s in SEEDS]
        print(f'  L={L} | Standard: {np.mean(std_accs):.4f} ± {np.std(std_accs):.4f} | '
              f'Layered: {np.mean(lay_accs):.4f} ± {np.std(lay_accs):.4f} | '
              f'Δ={np.mean(lay_accs)-np.mean(std_accs):+.4f}')

    # 打印学到的距离权重（取一个训练好的 LayeredGCN）
    torch.manual_seed(0); np.random.seed(0)
    m = LayeredGCN(data.x.shape[1], 64, num_classes, 2, K).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(200):
        m.train(); opt.zero_grad()
        out = m(data.x, dist_mats)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward(); opt.step()
    print(f'  学到的距离权重 (L=2): {F.softmax(m.layers[0].dist_weights, dim=0).detach().cpu().numpy().round(3)}')

print('\n\n完成。')

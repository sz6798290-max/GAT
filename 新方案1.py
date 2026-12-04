import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid, Amazon, WikipediaNetwork, WebKB
from torch_geometric.utils import to_undirected, remove_self_loops

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 1. 度分布熵（纯计数，零风险）
# ============================================================
def degree_entropy(edge_index, num_nodes):
    row, _ = edge_index.cpu()
    deg = np.bincount(row.numpy(), minlength=num_nodes)
    counts = np.bincount(deg)
    probs = counts[counts > 0] / num_nodes
    return float(-np.sum(probs * np.log(probs)))

# ============================================================
# 2. 极简 GCN
# ============================================================
class SimpleGCN(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.lin1 = torch.nn.Linear(in_dim, hidden)
        self.lin2 = torch.nn.Linear(hidden, out_dim)
    def forward(self, x, adj):
        x = F.relu(torch.sparse.mm(adj, self.lin1(x)))
        x = F.dropout(x, p=0.5, training=self.training)
        return torch.sparse.mm(adj, self.lin2(x))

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

def ensure_masks(data):
    """如果没有 train_mask，就随机生成 60/20/20 的划分"""
    if hasattr(data, 'train_mask') and data.train_mask is not None:
        return
    n = data.num_nodes
    perm = torch.randperm(n)
    train_end = int(0.6 * n)
    val_end = int(0.8 * n)
    data.train_mask = torch.zeros(n, dtype=torch.bool)
    data.val_mask = torch.zeros(n, dtype=torch.bool)
    data.test_mask = torch.zeros(n, dtype=torch.bool)
    data.train_mask[perm[:train_end]] = True
    data.val_mask[perm[train_end:val_end]] = True
    data.test_mask[perm[val_end:]] = True

def train_gcn(data, adj, num_classes, seed):
    torch.manual_seed(seed)
    model = SimpleGCN(data.x.shape[1], 64, num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    tm, vm, te = data.train_mask, data.val_mask, data.test_mask
    if tm.dim() > 1: tm, vm, te = tm[:, 0], vm[:, 0], te[:, 0]
    best_val, best_test = 0, 0
    for _ in range(200):
        model.train(); opt.zero_grad()
        out = model(data.x, adj)
        F.cross_entropy(out[tm], data.y[tm]).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            out = model(data.x, adj)
            val_acc = (out[vm].argmax(1) == data.y[vm]).float().mean().item()
            if val_acc > best_val:
                best_val = val_acc
                best_test = (out[te].argmax(1) == data.y[te]).float().mean().item()
    return best_test

# ============================================================
# 3. 加载数据集
# ============================================================
datasets_dict = {
    'Cora': Planetoid(root='/tmp/Cora', name='Cora')[0],
    'CiteSeer': Planetoid(root='/tmp/CiteSeer', name='CiteSeer')[0],
    'Amazon-Photo': Amazon(root='/tmp/Amazon', name='Photo')[0],
    'Chameleon': WikipediaNetwork(root='/tmp/Wiki', name='chameleon')[0],
    'Squirrel': WikipediaNetwork(root='/tmp/Wiki', name='squirrel')[0],
    'Texas': WebKB(root='/tmp/WebKB', name='Texas')[0],
}

results = []
for name, data in datasets_dict.items():
    print(f"\n{name}...")
    data = data.to(device)
    data.edge_index = to_undirected(data.edge_index)
    data.edge_index, _ = remove_self_loops(data.edge_index)
    if data.x.is_sparse: data.x = data.x.to_dense()
    data.x = torch.nan_to_num(data.x).float()

    ensure_masks(data)  # Amazon-Photo 会在这里补上 mask

    H_deg = degree_entropy(data.edge_index, data.num_nodes)
    adj = build_adj(data.edge_index, data.num_nodes, device)
    acc = np.mean([train_gcn(data, adj, int(data.y.max())+1, s) for s in [0,1,2]])

    results.append((name, H_deg, acc))
    print(f"  H_deg={H_deg:.4f}, Acc={acc:.4f}")

# ============================================================
# 4. 散点图
# ============================================================
fig, ax = plt.subplots(figsize=(8, 6))
for name, H, acc in results:
    ax.scatter(H, acc, s=120)
    ax.annotate(name, (H, acc), textcoords="offset points", xytext=(6, 6), fontsize=10)
ax.set_xlabel('Degree Distribution Entropy')
ax.set_ylabel('GCN Test Accuracy')
ax.set_title('Degree Entropy vs. GCN Accuracy')
plt.tight_layout()
plt.show()

print("\n=== 结果汇总 ===")
print(f"{'Dataset':15s} {'H_deg':>10s} {'GCN Acc':>10s}")
for name, H, acc in results:
    print(f"{name:15s} {H:10.4f} {acc:10.4f}")

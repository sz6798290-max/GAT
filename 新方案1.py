import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid, Amazon, WikipediaNetwork, HeterophilousGraphDataset
from torch_geometric.utils import to_undirected, remove_self_loops

# 设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 1. 定义度分布熵计算函数（计算量极小）
# ============================================================
def degree_entropy(edge_index, num_nodes):
    """计算度分布的香农熵"""
    row, col = edge_index.cpu().numpy()
    deg = np.bincount(row, minlength=num_nodes)
    # 统计度分布
    counts = np.bincount(deg)
    probs = counts[counts > 0] / num_nodes
    entropy = -np.sum(probs * np.log(probs))
    return float(entropy)

# ============================================================
# 2. 定义极简 GCN（只有两层，绝对稳定）
# ============================================================
class SimpleGCN(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.lin1 = torch.nn.Linear(in_dim, hidden)
        self.lin2 = torch.nn.Linear(hidden, out_dim)
    def forward(self, x, adj):
        x = self.lin1(x)
        x = torch.sparse.mm(adj, x)  # 消息传递
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.lin2(x)
        x = torch.sparse.mm(adj, x)
        return x

def build_adj(edge_index, num_nodes, device):
    """构建归一化邻接矩阵（在 CPU 上构建，避免 CUDA 稀疏算子问题）"""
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
    adj = torch.sparse.mm(torch.sparse.mm(D, A), D).coalesce()
    return adj.to(device)

def train_gcn(data, adj, num_classes, seed):
    torch.manual_seed(seed)
    model = SimpleGCN(data.x.shape[1], 64, num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    # 获取 mask
    tm = data.train_mask
    vm = data.val_mask
    te = data.test_mask
    if tm.dim() > 1: tm, vm, te = tm[:, 0], vm[:, 0], te[:, 0]
    best_val, best_test = 0, 0
    for _ in range(200):
        model.train(); opt.zero_grad()
        out = model(data.x, adj)
        loss = F.cross_entropy(out[tm], data.y[tm])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(data.x, adj)
            val_acc = (out[vm].argmax(1) == data.y[vm]).float().mean().item()
            if val_acc > best_val:
                best_val = val_acc
                best_test = (out[te].argmax(1) == data.y[te]).float().mean().item()
    return best_test

# ============================================================
# 3. 加载数据集并实验
# ============================================================
datasets_dict = {
    'Cora': Planetoid(root='/tmp/Cora', name='Cora')[0],
    'CiteSeer': Planetoid(root='/tmp/CiteSeer', name='CiteSeer')[0],
    'Amazon-Photo': Amazon(root='/tmp/Amazon', name='Photo')[0],
    'Chameleon': WikipediaNetwork(root='/tmp/Wiki', name='chameleon')[0],
    'Squirrel': WikipediaNetwork(root='/tmp/Wiki', name='squirrel')[0],
    'Texas': HeterophilousGraphDataset(root='/tmp/Hetero', name='Texas')[0],
}

results = []
for name, data in datasets_dict.items():
    print(f"\n处理 {name}...")
    data = data.to(device)
    data.edge_index = to_undirected(data.edge_index)
    data.edge_index, _ = remove_self_loops(data.edge_index)
    if data.x.is_sparse: data.x = data.x.to_dense()
    data.x = torch.nan_to_num(data.x).float()
    
    num_nodes = data.num_nodes
    num_classes = int(data.y.max().item()) + 1
    
    # 1. 计算度分布熵（几乎不耗时）
    H_deg = degree_entropy(data.edge_index, num_nodes)
    
    # 2. 构建邻接矩阵
    adj = build_adj(data.edge_index, num_nodes, device)
    
    # 3. 训练 GCN（3个种子取平均）
    accs = [train_gcn(data, adj, num_classes, seed) for seed in [0, 1, 2]]
    acc_mean = np.mean(accs)
    
    results.append((name, H_deg, acc_mean))
    print(f"  H_deg = {H_deg:.4f}, GCN Acc = {acc_mean:.4f}")

# ============================================================
# 4. 画散点图
# ============================================================
fig, ax = plt.subplots(figsize=(8, 6))
for name, H, acc in results:
    ax.scatter(H, acc, s=120)
    ax.annotate(name, (H, acc), textcoords="offset points", xytext=(6, 6), fontsize=10)
ax.set_xlabel('Degree Distribution Entropy')
ax.set_ylabel('GCN Test Accuracy')
ax.set_title('Pre-experiment: Degree Entropy vs. GCN Accuracy')
plt.tight_layout()
plt.savefig('/tmp/degree_entropy_vs_gcn.png', dpi=150)
plt.show()

print("\n=== 结果汇总 ===")
print(f"{'Dataset':15s} {'H_deg':>10s} {'GCN Acc':>10s}")
for name, H, acc in results:
    print(f"{name:15s} {H:10.4f} {acc:10.4f}")

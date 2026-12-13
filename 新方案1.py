import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

torch.manual_seed(0)
np.random.seed(0)

# ============================================================
# 构造合成图：10个K4（有三角形） + 10个K_{3,3}（无三角形），度数相同
# ============================================================
edges = []
labels = []
node_id = 0
# 10个K4，每个4节点，度数3
for _ in range(10):
    for i in range(4):
        for j in range(i+1, 4):
            edges.append((node_id+i, node_id+j))
    for i in range(4):
        labels.append(0)
    node_id += 4
# 10个K_{3,3}，每个6节点，度数3，无三角形
for _ in range(10):
    for i in range(3):
        for j in range(3):
            edges.append((node_id+i, node_id+3+j))
    for i in range(6):
        labels.append(1)
    node_id += 6

n = len(labels)
edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)  # 无向
y = torch.tensor(labels)
x = torch.ones(n, 1)  # 全1特征，无信息

print(f"Nodes: {n}, 双向边数: {edge_index.shape[1]}, 类别数: 2")
print(f"Class 0 (K4，有三角形): {(y==0).sum().item()}")
print(f"Class 1 (K_{{3,3}}，无三角形): {(y==1).sum().item()}")

# ============================================================
# 随机探测：p个随机探针，k步传播，返回 Z0 * Z_k
# 返回信号的期望正比于长度为k的闭合游走数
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
        Z = Z_new + Z  # 含自环传播（等价于 GCN 的 (A+I) 归一化传播）
    return Z0 * Z

probe_feat = random_probe(edge_index, n, p=16, k=3)
print(f"Probe feature shape: {probe_feat.shape}")

# 打印两类节点的探针信号均值，确认信号存在
print(f"\n探测特征均值（前3维）：")
print(f"  K4节点:      {probe_feat[y==0].mean(dim=0)[:3].numpy().round(3)}")
print(f"  K_{{3,3}}节点: {probe_feat[y==1].mean(dim=0)[:3].numpy().round(3)}")

# ============================================================
# GCN
# ============================================================
class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden=64, out_dim=2):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, out_dim)
    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.conv2(x, edge_index)

def train_eval(x, edge_index, y, seed=0, epochs=200):
    torch.manual_seed(seed)
    model = GCN(x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    n = x.shape[0]
    perm = torch.randperm(n)
    train_idx = perm[:n//2]
    test_idx = perm[n//2:]
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(x, edge_index)
        loss = F.cross_entropy(out[train_idx], y[train_idx])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index)
        acc = (out[test_idx].argmax(1) == y[test_idx]).float().mean().item()
    return acc

# ============================================================
# 对比
# ============================================================
seeds = [0, 1, 2]

acc_std = np.mean([train_eval(x, edge_index, y, seed=s) for s in seeds])
x_aug = torch.cat([x, probe_feat], dim=1)
acc_aug = np.mean([train_eval(x_aug, edge_index, y, seed=s) for s in seeds])

print(f"\n{'='*50}")
print(f"GCN baseline (全1特征):       {acc_std:.4f}")
print(f"GCN + random probe:           {acc_aug:.4f}")
print(f"Delta:                        {acc_aug - acc_std:+.4f}")
print(f"{'='*50}")

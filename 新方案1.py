import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool

torch.manual_seed(0)
np.random.seed(0)

# ============================================================
# 1. 数据生成：6节点全部有信号，边缘分布相同，类别由联合依赖决定
# ============================================================
def gen_data(n_per_class=200, N=6, d=20):
    """每个样本的6个节点特征都从 N(0,1) 采样。
    选一对节点 (i,j)，根据类别设置 x_j 对 x_i 的依赖：
      Class 0: 独立（无依赖）
      Class 1: x_j = x_i^2 - 1（二次，二阶相关为0，四阶非零）
      Class 2: x_j = |x_i| - 0.8（绝对值，二阶相关为0，四阶非零）
      Class 3: x_j = -x_i（线性负相关，二阶相关非零）
    其余节点保持独立。"""
    X_list, y_list = [], []
    for c in range(4):
        for _ in range(n_per_class):
            X = np.random.randn(N, d)
            if c > 0:
                pair = np.random.choice(N, 2, replace=False)
                i, j = pair[0], pair[1]
                if c == 1:
                    X[j] = X[i] ** 2 - 1.0 + 0.1 * np.random.randn(d)
                elif c == 2:
                    X[j] = np.abs(X[i]) - 0.8 + 0.1 * np.random.randn(d)
                elif c == 3:
                    X[j] = -X[i] + 0.1 * np.random.randn(d)
            X_list.append(X)
            y_list.append(c)
    return X_list, y_list

# ============================================================
# 2. 两种亲和矩阵
# ============================================================
def corr_affinity(X):
    Xc = X - X.mean(axis=1, keepdims=True)
    cov = Xc @ Xc.T / X.shape[1]
    std = np.sqrt(np.diag(cov)) + 1e-8
    return np.abs(cov / np.outer(std, std))

def cumulant_affinity(X):
    """四阶交叉累积量 κ(i,i,j,j) = E[x_i²x_j²] - E[x_i²]E[x_j²] - 2E[x_i x_j]²"""
    Xc = X - X.mean(axis=1, keepdims=True)
    d = Xc.shape[1]
    cov = Xc @ Xc.T / d
    X2 = Xc ** 2
    m22 = X2 @ X2.T / d
    diag = np.diag(cov)
    kappa = m22 - np.outer(diag, diag) - 2 * cov ** 2
    return np.abs(kappa)

def build_edge_index(A, k=3):
    N = A.shape[0]
    A = A.copy()
    np.fill_diagonal(A, 0)
    edges = []
    for i in range(N):
        idx = np.argsort(A[i])[-k:]
        for j in idx:
            if A[i, j] > 1e-4:
                edges.append((i, int(j)))
    if not edges:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()

# ============================================================
# 3. 构建数据集
# ============================================================
X_list, y_list = gen_data(n_per_class=200)
data_rel, data_cum = [], []
for X, y in zip(X_list, y_list):
    X_t = torch.tensor(X, dtype=torch.float)
    y_t = torch.tensor([y], dtype=torch.long)
    data_rel.append(Data(x=X_t, edge_index=build_edge_index(corr_affinity(X), k=3), y=y_t))
    data_cum.append(Data(x=X_t, edge_index=build_edge_index(cumulant_affinity(X), k=3), y=y_t))

n = len(data_rel)
n_train = int(0.8 * n)
train_idx = list(range(n_train))
test_idx = list(range(n_train, n))

# ============================================================
# 4. 模型
# ============================================================
class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, out_dim)
    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.conv2(x, edge_index)
        return global_mean_pool(x, batch)

class MLP(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_dim, hidden)
        self.fc2 = torch.nn.Linear(hidden, out_dim)
    def forward(self, x, batch):
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.fc2(x)
        return global_mean_pool(x, batch)

# ============================================================
# 5. 训练
# ============================================================
def train_eval(model, data_list, use_graph=True, epochs=150, lr=0.005):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    train_loader = DataLoader([data_list[i] for i in train_idx], batch_size=32, shuffle=True)
    test_loader = DataLoader([data_list[i] for i in test_idx], batch_size=32, shuffle=False)
    best_acc = 0
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            opt.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch) if use_graph else model(batch.x, batch.batch)
            loss = F.cross_entropy(out, batch.y.squeeze(-1))
            loss.backward()
            opt.step()
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in test_loader:
                out = model(batch.x, batch.edge_index, batch.batch) if use_graph else model(batch.x, batch.batch)
                pred = out.argmax(1)
                correct += (pred == batch.y.squeeze(-1)).sum().item()
                total += batch.y.size(0)
        best_acc = max(best_acc, correct / total)
    return best_acc

def eval_per_class(model, data_list, use_graph=True):
    loader = DataLoader([data_list[i] for i in test_idx], batch_size=32, shuffle=False)
    model.eval()
    correct = {c: 0 for c in range(4)}
    total = {c: 0 for c in range(4)}
    with torch.no_grad():
        for batch in loader:
            out = model(batch.x, batch.edge_index, batch.batch) if use_graph else model(batch.x, batch.batch)
            pred = out.argmax(1)
            y = batch.y.squeeze(-1)
            for c in range(4):
                m = (y == c)
                correct[c] += (pred[m] == y[m]).sum().item()
                total[c] += m.sum().item()
    return {c: correct[c] / max(total[c], 1) for c in range(4)}

# ============================================================
# 6. 跑三个模型
# ============================================================
in_dim, hidden, out_dim = 20, 32, 4
results = {}

print('\n===== MLP (无图结构) =====')
model = MLP(in_dim, hidden, out_dim)
acc = train_eval(model, data_rel, use_graph=False)
pc = eval_per_class(model, data_rel, use_graph=False)
results['MLP'] = (acc, pc)
print(f'  Overall: {acc:.4f}')
print(f'  Per-class: {pc}')

print('\n===== GCN + 相关性图 (二阶) =====')
model = GCN(in_dim, hidden, out_dim)
acc = train_eval(model, data_rel, use_graph=True)
pc = eval_per_class(model, data_rel, use_graph=True)
results['GCN+Corr'] = (acc, pc)
print(f'  Overall: {acc:.4f}')
print(f'  Per-class: {pc}')

print('\n===== GCN + 累积量图 (四阶) =====')
model = GCN(in_dim, hidden, out_dim)
acc = train_eval(model, data_cum, use_graph=True)
pc = eval_per_class(model, data_cum, use_graph=True)
results['GCN+Cum'] = (acc, pc)
print(f'  Overall: {acc:.4f}')
print(f'  Per-class: {pc}')

# ============================================================
# 7. 汇总
# ============================================================
print('\n\n================ 汇总 ================')
print(f"{'Model':>12} {'Overall':>10} {'Class 0':>10} {'Class 1':>10} {'Class 2':>10} {'Class 3':>10}")
for name, (acc, pc) in results.items():
    print(f"{name:>12} {acc:>10.4f} {pc[0]:>10.4f} {pc[1]:>10.4f} {pc[2]:>10.4f} {pc[3]:>10.4f}")

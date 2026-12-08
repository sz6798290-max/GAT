import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool

torch.manual_seed(0)
np.random.seed(0)

# ============================================================
# 1. 合成数据生成
# ============================================================
def gen_data(n_per_class=100, N=10, d=100):
    """每个样本是一个 N 节点、d 维特征的图。
    类别由随机选中的一对节点的关系类型决定：
      0: 线性 (s, s)
      1: 二次 (s, s^2)      -- 二阶协方差为 0，四阶不为 0
      2: 绝对值 (s, |s|)    -- 二阶协方差为 0，四阶不为 0
      3: 纯噪声 (无关系)
    其余 8 个节点均为纯高斯噪声。"""
    X_list, y_list = [], []
    for c in range(4):
        for _ in range(n_per_class):
            X = np.random.randn(N, d) * 0.5
            pair = np.random.choice(N, 2, replace=False)
            s = np.random.uniform(-1, 1, d)
            if c == 0:
                X[pair[0]] = s + 0.1 * np.random.randn(d)
                X[pair[1]] = s + 0.1 * np.random.randn(d)
            elif c == 1:
                X[pair[0]] = s + 0.1 * np.random.randn(d)
                X[pair[1]] = s ** 2 + 0.1 * np.random.randn(d)
            elif c == 2:
                X[pair[0]] = s + 0.1 * np.random.randn(d)
                X[pair[1]] = np.abs(s) + 0.1 * np.random.randn(d)
            X_list.append(X)
            y_list.append(c)
    return X_list, y_list

# ============================================================
# 2. 两种亲和矩阵与建图
# ============================================================
def corr_affinity(X):
    """二阶：皮尔逊相关系数绝对值"""
    Xc = X - X.mean(axis=1, keepdims=True)
    cov = Xc @ Xc.T / X.shape[1]
    std = np.sqrt(np.diag(cov)) + 1e-8
    return np.abs(cov / np.outer(std, std))

def cumulant_affinity(X):
    """四阶交叉累积量 κ(i,i,j,j) 的绝对值：
       E[x_i^2 x_j^2] - E[x_i^2]E[x_j^2] - 2E[x_i x_j]^2"""
    Xc = X - X.mean(axis=1, keepdims=True)
    d = Xc.shape[1]
    cov = Xc @ Xc.T / d
    X2 = Xc ** 2
    m22 = X2 @ X2.T / d
    diag = np.diag(cov)
    kappa = m22 - np.outer(diag, diag) - 2 * cov ** 2
    return np.abs(kappa)

def build_edge_index(A, k=3):
    """每个节点保留亲和度最强的 k 个邻居"""
    N = A.shape[0]
    A = A.copy()
    np.fill_diagonal(A, 0)
    edges = []
    for i in range(N):
        idx = np.argsort(A[i])[-k:]
        for j in idx:
            if A[i, j] > 1e-6:
                edges.append((i, int(j)))
    if not edges:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()

# ============================================================
# 3. 构建两个数据集（相同特征，不同图）
# ============================================================
X_list, y_list = gen_data(n_per_class=100)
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
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return global_mean_pool(x, batch)

class MLP(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_dim, hidden)
        self.fc2 = torch.nn.Linear(hidden, out_dim)
    def forward(self, x, batch):
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.fc2(x)
        return global_mean_pool(x, batch)

# ============================================================
# 5. 训练与评估
# ============================================================
def train_eval(model, data_list, train_idx, test_idx, use_graph=True, epochs=80, lr=0.01):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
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

def eval_per_class(model, data_list, test_idx, use_graph=True):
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
# 6. 运行三个模型
# ============================================================
in_dim, hidden, out_dim = 100, 64, 4
results = {}

print('\n===== MLP (无图结构) =====')
model = MLP(in_dim, hidden, out_dim)
acc = train_eval(model, data_rel, train_idx, test_idx, use_graph=False)
per_class = eval_per_class(model, data_rel, test_idx, use_graph=False)
results['MLP'] = (acc, per_class)
print(f'  Overall: {acc:.4f}')
print(f'  Per-class: {per_class}')

print('\n===== GCN + 相关性图 (二阶) =====')
model = GCN(in_dim, hidden, out_dim)
acc = train_eval(model, data_rel, train_idx, test_idx, use_graph=True)
per_class = eval_per_class(model, data_rel, test_idx, use_graph=True)
results['GCN+Corr'] = (acc, per_class)
print(f'  Overall: {acc:.4f}')
print(f'  Per-class: {per_class}')

print('\n===== GCN + 累积量图 (四阶, CUNE) =====')
model = GCN(in_dim, hidden, out_dim)
acc = train_eval(model, data_cum, train_idx, test_idx, use_graph=True)
per_class = eval_per_class(model, data_cum, test_idx, use_graph=True)
results['GCN+Cum'] = (acc, per_class)
print(f'  Overall: {acc:.4f}')
print(f'  Per-class: {per_class}')

# ============================================================
# 7. 汇总
# ============================================================
print('\n\n================ 汇总 ================')
print(f"{'Model':>12} {'Overall':>10} {'Class 0':>10} {'Class 1':>10} {'Class 2':>10} {'Class 3':>10}")
for name, (acc, pc) in results.items():
    print(f"{name:>12} {acc:>10.4f} {pc[0]:>10.4f} {pc[1]:>10.4f} {pc[2]:>10.4f} {pc[3]:>10.4f}")

import torch
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, GCNConv, GATConv, global_add_pool, global_mean_pool
import numpy as np
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
np.random.seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 三个架构
# ============================================================
class GIN(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=3):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()
        for i in range(n_layers):
            dim_in = in_dim if i == 0 else hidden
            mlp = torch.nn.Sequential(
                torch.nn.Linear(dim_in, hidden), torch.nn.ReLU(),
                torch.nn.Linear(hidden, hidden))
            self.convs.append(GINConv(mlp))
            self.bns.append(torch.nn.BatchNorm1d(hidden))
        self.fc = torch.nn.Linear(hidden, out_dim)
    def forward(self, x, edge_index, batch):
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x, edge_index)))
        return self.fc(global_add_pool(x, batch))

class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=3):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()
        for i in range(n_layers):
            dim_in = in_dim if i == 0 else hidden
            self.convs.append(GCNConv(dim_in, hidden))
            self.bns.append(torch.nn.BatchNorm1d(hidden))
        self.fc = torch.nn.Linear(hidden, out_dim)
    def forward(self, x, edge_index, batch):
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x, edge_index)))
        return self.fc(global_add_pool(x, batch))

class GAT(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=3, heads=4):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()
        for i in range(n_layers):
            dim_in = in_dim if i == 0 else hidden * heads
            self.convs.append(GATConv(dim_in, hidden, heads=heads, concat=True))
            self.bns.append(torch.nn.BatchNorm1d(hidden * heads))
        self.fc = torch.nn.Linear(hidden * heads, out_dim)
    def forward(self, x, edge_index, batch):
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x, edge_index)))
        return self.fc(global_mean_pool(x, batch))

# ============================================================
# 训练与评估
# ============================================================
def train_model(model, train_loader, epochs=80, lr=0.01):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    model.train()
    for _ in range(epochs):
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = F.cross_entropy(out, batch.y)
            loss.backward()
            opt.step()

def predict_single(model, data):
    model.eval()
    with torch.no_grad():
        batch = torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device)
        return model(data.x, data.edge_index, batch).argmax(1).item()

def eval_accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch.x, batch.edge_index, batch.batch).argmax(1)
            correct += (pred == batch.y).sum().item()
            total += batch.y.size(0)
    return correct / total

# ============================================================
# 置换
# ============================================================
def permute_features(data, seed):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(data.x.size(0), generator=g)
    new = data.clone()
    new.x = data.x[perm]
    return new

def permute_structure(data, seed):
    g = torch.Generator().manual_seed(seed)
    n = data.x.size(0)
    num_edges = data.edge_index.size(1) // 2
    if num_edges == 0:
        return data.clone()
    src = torch.randint(0, n, (num_edges,), generator=g)
    dst = torch.randint(0, n, (num_edges,), generator=g)
    mask = src != dst
    src, dst = src[mask], dst[mask]
    edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
    new = data.clone()
    new.edge_index = edge_index
    return new

def flip_rate(model, data_list, permute_fn, n_perm=5):
    flips, total = 0, 0
    for data in data_list:
        data = data.to(device)
        orig = predict_single(model, data)
        for k in range(n_perm):
            pd = permute_fn(data, seed=1000 * k + 7).to(device)
            if predict_single(model, pd) != orig:
                flips += 1
            total += 1
    return flips / total

# ============================================================
# 主流程
# ============================================================
DATASETS = ['MUTAG', 'PROTEINS', 'IMDB-BINARY', 'NCI1']
MODELS = {'GIN': GIN, 'GCN': GCN, 'GAT': GAT}
all_results = []

for ds_name in DATASETS:
    print(f'\n{"="*70}\n{ds_name}\n{"="*70}')
    dataset = TUDataset(root='/tmp/TU', name=ds_name)
    num_classes = dataset.num_classes

    # 关键修复：x 为 None 时，用 num_nodes 补全 1 维常数特征
    if dataset.num_node_features == 0:
        print(f'  [无节点特征，补 1 维全 1 常数特征]')
        for i in range(len(dataset)):
            data = dataset[i]
            n = data.num_nodes
            data.x = torch.ones(n, 1, dtype=torch.float)
        in_dim = 1
    else:
        in_dim = dataset.num_node_features

    print(f'  {len(dataset)} graphs, {num_classes} classes, feat_dim={in_dim}')

    indices = list(range(len(dataset)))
    labels = [dataset[i].y.item() for i in indices]
    train_idx, test_idx = train_test_split(indices, test_size=0.2, stratify=labels, random_state=0)
    train_set = [dataset[i] for i in train_idx]
    test_set = [dataset[i] for i in test_idx]
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

    for model_name, model_cls in MODELS.items():
        print(f'\n  --- {model_name} ---')
        torch.manual_seed(0); np.random.seed(0)
        model = model_cls(in_dim, 64, num_classes).to(device)
        train_model(model, train_loader, epochs=80, lr=0.01)
        acc = eval_accuracy(model, test_loader)
        feat_flip = flip_rate(model, test_set, permute_features, n_perm=5)
        struct_flip = flip_rate(model, test_set, permute_structure, n_perm=5)
        print(f'    Test Acc = {acc:.4f} | Feat Flip = {feat_flip:.4f} | Struct Flip = {struct_flip:.4f}')
        all_results.append((ds_name, model_name, in_dim, acc, feat_flip, struct_flip))

# ============================================================
# 汇总表
# ============================================================
print('\n\n' + '=' * 90)
print('汇总：图级别 GNN 的信息源依赖（Feat Flip vs Struct Flip）')
print('=' * 90)
print(f"{'Dataset':>14} {'Model':>6} {'FeatDim':>8} {'TestAcc':>9} {'FeatFlip':>10} {'StructFlip':>12} {'主导':>10}")
print('-' * 90)
for ds, m, fd, acc, ff, sf in all_results:
    if ff > sf + 0.1:
        dom = '特征'
    elif sf > ff + 0.1:
        dom = '结构'
    else:
        dom = '相当'
    print(f"{ds:>14} {m:>6} {fd:>8} {acc:>9.4f} {ff:>10.4f} {sf:>12.4f} {dom:>10}")

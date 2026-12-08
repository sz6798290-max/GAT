import torch
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_add_pool
import numpy as np
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
np.random.seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# GIN 模型
# ============================================================
class GIN(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=3):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()
        for i in range(n_layers):
            dim_in = in_dim if i == 0 else hidden
            mlp = torch.nn.Sequential(
                torch.nn.Linear(dim_in, hidden),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden, hidden)
            )
            self.convs.append(GINConv(mlp))
            self.bns.append(torch.nn.BatchNorm1d(hidden))
        self.fc = torch.nn.Linear(hidden, out_dim)

    def forward(self, x, edge_index, batch):
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
        x = global_add_pool(x, batch)
        return self.fc(x)

# ============================================================
# 训练与单图推理
# ============================================================
def train_model(model, train_loader, epochs=100, lr=0.01):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    model.train()
    for epoch in range(epochs):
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
        out = model(data.x, data.edge_index, batch)
        return out.argmax(1).item()

def eval_accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.batch)
            pred = out.argmax(1)
            correct += (pred == batch.y).sum().item()
            total += batch.y.size(0)
    return correct / total

# ============================================================
# 两种置换
# ============================================================
def permute_features(data, seed):
    """结构不变，节点特征在节点之间随机重排"""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(data.x.size(0), generator=g)
    new_data = data.clone()
    new_data.x = data.x[perm]
    return new_data

def permute_structure(data, seed):
    """特征不变，边随机重连（保持节点数、边数）"""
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
    new_data = data.clone()
    new_data.edge_index = edge_index
    return new_data

def flip_rate(model, data_list, permute_fn, n_perm=10):
    """对每个图做 n_perm 次置换，统计预测类别改变的比例"""
    flips, total = 0, 0
    for data in data_list:
        data = data.to(device)
        orig_pred = predict_single(model, data)
        for k in range(n_perm):
            perm_data = permute_fn(data, seed=1000 * k + hash(data.edge_index.sum().item()) % 10000)
            perm_data = perm_data.to(device)
            new_pred = predict_single(model, perm_data)
            if new_pred != orig_pred:
                flips += 1
            total += 1
    return flips / total

# ============================================================
# 主流程
# ============================================================
DATASETS = ['MUTAG', 'PROTEINS']

for ds_name in DATASETS:
    print(f'\n{"="*60}\n{ds_name}\n{"="*60}')
    dataset = TUDataset(root='/tmp/TU', name=ds_name)
    num_classes = dataset.num_classes
    in_dim = dataset.num_node_features
    print(f'  {len(dataset)} graphs, {num_classes} classes, feat_dim={in_dim}')

    # 固定 80/20 划分，保证可复现
    indices = list(range(len(dataset)))
    labels = [dataset[i].y.item() for i in indices]
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, stratify=labels, random_state=0
    )
    train_set = [dataset[i] for i in train_idx]
    test_set = [dataset[i] for i in test_idx]

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

    torch.manual_seed(0)
    model = GIN(in_dim, 64, num_classes, n_layers=3).to(device)
    train_model(model, train_loader, epochs=100, lr=0.01)

    acc = eval_accuracy(model, test_loader)
    print(f'  Test accuracy: {acc:.4f}')

    feat_flip = flip_rate(model, test_set, permute_features, n_perm=10)
    struct_flip = flip_rate(model, test_set, permute_structure, n_perm=10)

    print(f'  特征置换翻转率: {feat_flip:.4f}')
    print(f'  结构置换翻转率: {struct_flip:.4f}')

    # 汇总
    print(f'\n  --- {ds_name} 汇总 ---')
    print(f'  Test Acc          : {acc:.4f}')
    print(f'  Feature Flip Rate : {feat_flip:.4f}')
    print(f'  Structure Flip Rate: {struct_flip:.4f}')
    if feat_flip > struct_flip + 0.1:
        print(f'  => 模型更依赖"特征-结构对应"')
    elif struct_flip > feat_flip + 0.1:
        print(f'  => 模型更依赖"具体结构"')
    else:
        print(f'  => 两种依赖大致相当')

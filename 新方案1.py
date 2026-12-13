import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops
from torch_geometric.nn import GCNConv

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 有效秩
# ============================================================
def effective_rank(H):
    if H.shape[0] < 2:
        return float('nan')
    H = H - H.mean(dim=0, keepdim=True)
    try:
        s = torch.linalg.svdvals(H)
    except Exception:
        return float('nan')
    s = s[s > 1e-8]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    entropy = -(p * torch.log(p)).sum()
    return float(torch.exp(entropy).item())

def within_class_effective_rank(H, y, num_classes):
    results = {}
    for c in range(num_classes):
        mask = (y == c)
        if mask.sum() < 2:
            results[c] = float('nan')
            continue
        H_c = H[mask]
        H_c_centered = H_c - H_c.mean(dim=0, keepdim=True)
        results[c] = effective_rank(H_c_centered)
    return results

# ============================================================
# GCN
# ============================================================
class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_dim, hidden))
        for _ in range(n_layers - 2):
            self.convs.append(GCNConv(hidden, hidden))
        self.convs.append(GCNConv(hidden, out_dim))
    def forward(self, x, edge_index, return_layers=False):
        reps = [x.detach().cpu()]
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
            reps.append(x.detach().cpu())
        return (x, reps) if return_layers else x

# ============================================================
# 数据加载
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
# 训练 + 诊断
# ============================================================
def train_and_diagnose(data, n_layers, seed=0, epochs=200):
    torch.manual_seed(seed); np.random.seed(seed)
    num_classes = int(data.y.max()) + 1
    model = GCN(data.x.shape[1], 64, num_classes, n_layers).to(device)
    # 深层用更小的学习率，避免梯度爆炸
    lr = 0.01 if n_layers <= 8 else 0.005
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        out, reps = model(data.x, data.edge_index, return_layers=True)
        test_acc = (out[data.test_mask].argmax(1) == data.y[data.test_mask]).float().mean().item()

    y_cpu = data.y.cpu()
    results = []
    for l in range(len(reps)):
        H = reps[l]
        global_er = effective_rank(H)
        within = within_class_effective_rank(H, y_cpu, num_classes)
        within_vals = [v for v in within.values() if not np.isnan(v)]
        results.append({
            'layer': l,
            'global_er': global_er,
            'within_mean': np.mean(within_vals) if within_vals else float('nan'),
            'within_min': np.min(within_vals) if within_vals else float('nan'),
            'within_max': np.max(within_vals) if within_vals else float('nan'),
            'per_class': within,
        })
    return results, test_acc

# ============================================================
# 主实验
# ============================================================
SEEDS = [0, 1, 2]
DEPTHS = [2, 4, 8, 16, 32]

for ds_name in ['Cora', 'Chameleon']:
    print(f'\n{"="*70}\n{ds_name}\n{"="*70}')
    data = load_dataset(ds_name)
    num_classes = int(data.y.max()) + 1
    print(f'  nodes={data.num_nodes}, edges={data.num_edges}, classes={num_classes}')

    for n_layers in DEPTHS:
        print(f'\n  --- {n_layers} 层 GCN ---')
        all_results = []
        accs = []
        for s in SEEDS:
            res, acc = train_and_diagnose(data, n_layers, seed=s)
            all_results.append(res)
            accs.append(acc)

        print(f'  测试准确率: {np.mean(accs):.4f} ± {np.std(accs):.4f}')
        print(f'  {"Layer":>6} {"GlobalER":>10} {"Within_mean":>12} {"Within_min":>11} {"Within_max":>11}')
        print('  ' + '-' * 54)

        for l in range(len(all_results[0])):
            g = np.mean([r[l]['global_er'] for r in all_results])
            wm = np.mean([r[l]['within_mean'] for r in all_results])
            wmin = np.mean([r[l]['within_min'] for r in all_results])
            wmax = np.mean([r[l]['within_max'] for r in all_results])
            print(f'  {l:>6} {g:>10.2f} {wm:>12.2f} {wmin:>11.2f} {wmax:>11.2f}')

# ============================================================
# 画图：每个深度一张，GlobalER vs Within_min
# ============================================================
fig, axes = plt.subplots(len(DEPTHS), 2, figsize=(14, 4 * len(DEPTHS)))

for ds_idx, ds_name in enumerate(['Cora', 'Chameleon']):
    data = load_dataset(ds_name)
    num_classes = int(data.y.max()) + 1

    for d_idx, n_layers in enumerate(DEPTHS):
        all_results = []
        for s in SEEDS:
            res, _ = train_and_diagnose(data, n_layers, seed=s)
            all_results.append(res)

        layers = list(range(len(all_results[0])))
        global_curve = [np.mean([r[l]['global_er'] for r in all_results]) for l in layers]
        within_min_curve = [np.mean([r[l]['within_min'] for r in all_results]) for l in layers]
        within_mean_curve = [np.mean([r[l]['within_mean'] for r in all_results]) for l in layers]

        ax = axes[d_idx, ds_idx]
        ax.plot(layers, global_curve, 'b-o', label='Global ER', markersize=5)
        ax.plot(layers, within_mean_curve, 'g-s', label='Within-class ER (mean)', markersize=5)
        ax.plot(layers, within_min_curve, 'r-^', label='Within-class ER (min)', markersize=5)
        ax.set_xlabel('Layer')
        ax.set_ylabel('Effective Rank')
        ax.set_title(f'{ds_name}, {n_layers} layers')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/within_class_er_deep.png', dpi=120)
plt.show()
print('\n图已保存到 /tmp/within_class_er_deep.png')

# ============================================================
# 打印最深层（32 层）的逐类别有效秩
# ============================================================
print(f'\n{"="*70}\n32 层时各类别有效秩（seed 0）\n{"="*70}')
for ds_name in ['Cora', 'Chameleon']:
    data = load_dataset(ds_name)
    num_classes = int(data.y.max()) + 1
    res, acc = train_and_diagnose(data, 32, seed=0)
    print(f'\n  {ds_name} (test acc = {acc:.4f}):')
    header = f'  {"Layer":>6}' + ''.join([f'{"Class "+str(c):>10}' for c in range(num_classes)])
    print(header)
    print('  ' + '-' * len(header))
    for l in range(len(res)):
        row = f'  {l:>6}'
        for c in range(num_classes):
            v = res[l]['per_class'][c]
            row += f'{v:>10.2f}' if not np.isnan(v) else f'{"nan":>10}'
        print(row)

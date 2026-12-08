import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 自定义 GCN 层（手动初始化，两种方案）
# ============================================================
class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, init_type='glorot', depth=1):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.reset_parameters(init_type, depth)

    def reset_parameters(self, init_type, depth):
        fan_in, fan_out = self.weight.shape
        if init_type == 'glorot':
            # 标准 Glorot: var = 2 / (fan_in + fan_out)
            std = np.sqrt(2.0 / (fan_in + fan_out))
        elif init_type == 'fp':
            # 自由概率论启发: 方差随深度衰减（补偿多层连乘的谱坍缩）
            # 基于 MP 定律，L 层连乘后谱会收缩，用 1/sqrt(L) 缩放补偿
            std = np.sqrt(2.0 / (fan_in + fan_out)) / (depth ** 0.5)
        else:
            raise ValueError(init_type)
        nn.init.normal_(self.weight, mean=0.0, std=std)
        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index):
        row, col = edge_index
        deg = torch.bincount(row, minlength=x.size(0)).clamp(min=1).float()
        norm = deg.pow(-0.5)
        h = x @ self.weight + self.bias
        msg = h[col] * norm[row].unsqueeze(-1) * norm[col].unsqueeze(-1)
        out = torch.zeros_like(h)
        out.index_add_(0, row, msg)
        return out

class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers, init_type='glorot'):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(GCNLayer(in_dim, hidden, init_type, depth=n_layers))
        for _ in range(n_layers - 2):
            self.layers.append(GCNLayer(hidden, hidden, init_type, depth=n_layers))
        self.layers.append(GCNLayer(hidden, out_dim, init_type, depth=n_layers))

    def forward(self, x, edge_index, return_layers=False):
        reps = [x.detach().cpu()]
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
            reps.append(x.detach().cpu())
        return (x, reps) if return_layers else x

# ============================================================
# 谱熵：衡量表示矩阵的谱分布宽度
# ============================================================
def spectral_entropy(H):
    """对 H (N×d) 做 SVD，用奇异值平方的归一化分布算熵。
       熵高 = 谱宽 = 未坍缩；熵低 = 谱集中 = 坍缩。"""
    H = H - H.mean(dim=0, keepdim=True)
    try:
        s = torch.linalg.svdvals(H)
    except Exception:
        return float('nan')
    s2 = s ** 2
    s2 = s2 / (s2.sum() + 1e-12)
    s2 = s2[s2 > 1e-12]
    return float(-(s2 * torch.log(s2)).sum().item())

# ============================================================
# 训练与评估
# ============================================================
def train_model(model, data, epochs=200, lr=0.01, wd=5e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tm = data.train_mask
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[tm], data.y[tm])
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        val = (out[data.val_mask].argmax(1) == data.y[data.val_mask]).float().mean().item()
        test = (out[data.test_mask].argmax(1) == data.y[data.test_mask]).float().mean().item()
    return val, test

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
# 跑实验：两个数据集 × 两种初始化 × 多个深度
# ============================================================
DATASETS = ['Cora', 'Chameleon']
DEPTHS = [2, 4, 8, 16, 32]
INITS = ['glorot', 'fp']
SEEDS = [0, 1, 2]

all_results = {}

for ds_name in DATASETS:
    data = load_dataset(ds_name)
    num_classes = int(data.y.max()) + 1
    print(f'\n{"="*60}\n{ds_name}: {data.num_nodes} nodes, '
          f'{data.num_edges} edges, {num_classes} classes\n{"="*60}')

    for init_type in INITS:
        for depth in DEPTHS:
            test_accs, entropies = [], []
            for seed in SEEDS:
                torch.manual_seed(seed); np.random.seed(seed)
                model = GCN(data.x.shape[1], 64, num_classes, depth, init_type).to(device)
                lr = 0.01 if depth <= 8 else 0.005
                val, test = train_model(model, data, epochs=200, lr=lr)
                test_accs.append(test)
                with torch.no_grad():
                    _, reps = model(data.x, data.edge_index, return_layers=True)
                ents = [spectral_entropy(r) for r in reps]
                entropies.append(ents)
            # 对种子取平均
            min_len = min(len(e) for e in entropies)
            ent_mean = np.mean([e[:min_len] for e in entropies], axis=0)
            acc_mean = np.mean(test_accs)
            acc_std = np.std(test_accs)
            all_results[(ds_name, init_type, depth)] = {
                'entropy': ent_mean,
                'test_acc': acc_mean,
                'test_std': acc_std,
            }
            print(f'  {init_type:>6} | depth={depth:>2} | '
                  f'test={acc_mean:.4f} ± {acc_std:.4f} | '
                  f'final entropy={ent_mean[-1]:.4f}')

# ============================================================
# 画图：每个数据集一张图，横轴层数，纵轴谱熵
# ============================================================
fig, axes = plt.subplots(1, len(DATASETS), figsize=(14, 5))

for ax_idx, ds_name in enumerate(DATASETS):
    ax = axes[ax_idx]
    colors = {'glorot': 'tab:blue', 'fp': 'tab:orange'}
    for init_type in INITS:
        # 选几个代表性深度画曲线
        for depth, ls in zip([4, 8, 16], ['-', '--', ':']):
            key = (ds_name, init_type, depth)
            if key not in all_results:
                continue
            ent = all_results[key]['entropy']
            x = np.arange(len(ent))
            ax.plot(x, ent, ls, color=colors[init_type],
                    label=f'{init_type}, D={depth}', alpha=0.8)
    ax.set_xlabel('Layer')
    ax.set_ylabel('Spectral Entropy')
    ax.set_title(f'{ds_name}: Spectral Entropy per Layer')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/fp_init_spectral_entropy.png', dpi=150)
plt.show()
print('\n图已保存到 /tmp/fp_init_spectral_entropy.png')

# ============================================================
# 汇总表：每个深度的 final entropy 和 test acc
# ============================================================
print('\n\n================ 汇总 ================')
print(f"{'Dataset':>10} {'Init':>8} {'Depth':>6} {'TestAcc':>10} {'FinalEnt':>10}")
for ds_name in DATASETS:
    for init_type in INITS:
        for depth in DEPTHS:
            r = all_results[(ds_name, init_type, depth)]
            print(f"{ds_name:>10} {init_type:>8} {depth:>6} "
                  f"{r['test_acc']:>10.4f} {r['entropy'][-1]:>10.4f}")

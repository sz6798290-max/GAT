import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops, to_networkx
from torch_geometric.nn import GCNConv

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 有效秩：奇异值谱的归一化熵的指数
# ============================================================
def effective_rank(H):
    """H: (n, d) 表示矩阵。返回有效秩（有效维度数）。"""
    H = H - H.mean(dim=0, keepdim=True)
    try:
        s = torch.linalg.svdvals(H)
    except Exception:
        return float('nan')
    s = s[s > 1e-10]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    entropy = -(p * torch.log(p)).sum()
    return float(torch.exp(entropy).item())

# ============================================================
# GCN
# ============================================================
class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=4):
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
# 加载数据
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
# 局部邻域集合（k-hop）
# ============================================================
def get_khop_neighbors(edge_index, num_nodes, k=2):
    G = to_networkx((torch.zeros(num_nodes, 1), edge_index), to_undirected=True)
    neighbors = {}
    for v in range(num_nodes):
        nbrs = set(nx.single_source_shortest_path_length(G, v, cutoff=k).keys())
        neighbors[v] = sorted(nbrs)
    return neighbors

# ============================================================
# 实验
# ============================================================
N_LAYERS = 4
K_HOP = 2

for ds_name in ['Cora', 'Chameleon']:
    print(f'\n{"="*70}\n{ds_name}\n{"="*70}')
    data = load_dataset(ds_name)
    num_classes = int(data.y.max()) + 1
    print(f'  nodes={data.num_nodes}, edges={data.num_edges}, classes={num_classes}')

    torch.manual_seed(0); np.random.seed(0)
    model = GCN(data.x.shape[1], 64, num_classes, N_LAYERS).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(200):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        _, reps = model(data.x, data.edge_index, return_layers=True)

    # 预计算k-hop邻域
    print(f'  计算 {K_HOP}-hop 邻域...')
    khop = get_khop_neighbors(data.edge_index, data.num_nodes, k=K_HOP)

    print(f'\n  全局有效秩 vs. 局部有效秩分布（{K_HOP}-hop邻域）')
    print(f'  {"Layer":>6} {"GlobalER":>10} {"Local mean":>12} {"Local std":>10} {"Local 5%":>10} {"Local 95%":>10}')
    print('  ' + '-' * 65)

    layer_stats = []
    for layer_idx in range(len(reps)):
        H = reps[layer_idx]  # (N, d)
        # 全局有效秩
        global_er = effective_rank(H)
        # 局部有效秩
        local_ers = []
        for v in range(data.num_nodes):
            nbrs = khop[v]
            H_local = H[nbrs]
            local_ers.append(effective_rank(H_local))
        local_ers = np.array(local_ers)
        local_ers = local_ers[~np.isnan(local_ers)]
        layer_stats.append({
            'global': global_er,
            'local_mean': np.mean(local_ers),
            'local_std': np.std(local_ers),
            'local_5': np.percentile(local_ers, 5),
            'local_95': np.percentile(local_ers, 95),
            'all_local': local_ers,
        })
        print(f'  {layer_idx:>6} {global_er:>10.2f} {np.mean(local_ers):>12.2f} '
              f'{np.std(local_ers):>10.2f} {np.percentile(local_ers, 5):>10.2f} '
              f'{np.percentile(local_ers, 95):>10.2f}')

    # ============================================================
    # 画图：全局有效秩 vs 局部有效秩的5%分位数
    # ============================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    layers_x = list(range(len(layer_stats)))
    ax = axes[0]
    ax.plot(layers_x, [s['global'] for s in layer_stats], 'b-o', label='Global ER', markersize=8)
    ax.plot(layers_x, [s['local_mean'] for s in layer_stats], 'r-s', label='Local ER mean', markersize=8)
    ax.plot(layers_x, [s['local_5'] for s in layer_stats], 'g-^', label='Local ER 5% percentile', markersize=8)
    ax.set_xlabel('Layer')
    ax.set_ylabel('Effective Rank')
    ax.set_title(f'{ds_name}: Global vs Local Effective Rank')
    ax.legend()
    ax.grid(alpha=0.3)

    # 局部有效秩分布：layer 1, 2, 4 各画一个直方图
    ax = axes[1]
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']
    for layer_idx in [1, 2, 4]:
        if layer_idx < len(layer_stats):
            ax.hist(layer_stats[layer_idx]['all_local'], bins=40, alpha=0.5,
                    label=f'Layer {layer_idx}', color=colors[layer_idx])
    ax.set_xlabel('Local Effective Rank')
    ax.set_ylabel('Count')
    ax.set_title(f'{ds_name}: Distribution of Local ER')
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'/tmp/local_er_{ds_name}.png', dpi=150)
    plt.show()
    print(f'  图已保存到 /tmp/local_er_{ds_name}.png')

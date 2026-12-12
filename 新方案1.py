import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops
from torch_geometric.nn import GCNConv

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 有效秩：奇异值谱归一化熵的指数
# ============================================================
def effective_rank(H):
    """H: (n, d) 表示矩阵。返回有效秩（连续值，越大表示维度越多）。"""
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
# k-hop 邻域
# ============================================================
def build_graph(edge_index, num_nodes):
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    row, col = edge_index.cpu().numpy()
    G.add_edges_from(zip(row.tolist(), col.tolist()))
    return G

def get_khop_neighbors(G, nodes, k=2):
    result = {}
    for v in nodes:
        result[v] = list(nx.single_source_shortest_path_length(G, v, cutoff=k).keys())
    return result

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
# 训练 + 逐层诊断
# ============================================================
def train_and_diagnose(data, n_layers, G, sample_nodes, khop, seed=0, epochs=200):
    torch.manual_seed(seed); np.random.seed(seed)
    num_classes = int(data.y.max()) + 1
    model = GCN(data.x.shape[1], 64, num_classes, n_layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        out, reps = model(data.x, data.edge_index, return_layers=True)
        test_acc = (out[data.test_mask].argmax(1) == data.y[data.test_mask]).float().mean().item()

    results = []
    for l in range(len(reps)):
        H = reps[l]
        global_er = effective_rank(H)
        local_ers = []
        for v in sample_nodes:
            idx = khop[v]
            if len(idx) >= 3:
                local_ers.append(effective_rank(H[idx]))
        local_ers = np.array(local_ers)
        local_ers = local_ers[~np.isnan(local_ers)]
        results.append({
            'layer': l,
            'global_er': global_er,
            'local_mean': np.mean(local_ers),
            'local_std': np.std(local_ers),
            'local_5': np.percentile(local_ers, 5),
            'local_95': np.percentile(local_ers, 95),
            'all_local': local_ers,
        })
    return results, test_acc

# ============================================================
# 主实验
# ============================================================
SEEDS = [0, 1, 2]
K_HOP = 2
N_SAMPLE = 500

for ds_name in ['Cora', 'Chameleon']:
    print(f'\n{"="*70}\n{ds_name}\n{"="*70}')
    data = load_dataset(ds_name)
    num_classes = int(data.y.max()) + 1
    print(f'  nodes={data.num_nodes}, edges={data.num_edges}, classes={num_classes}')

    print(f'  构建 {K_HOP}-hop 邻域（采样 {N_SAMPLE} 个节点）...')
    G = build_graph(data.edge_index, data.num_nodes)
    np.random.seed(42)
    sample_nodes = np.random.choice(data.num_nodes, min(N_SAMPLE, data.num_nodes), replace=False)
    khop = get_khop_neighbors(G, sample_nodes, k=K_HOP)
    avg_size = np.mean([len(v) for v in khop.values()])
    print(f'  平均邻域大小: {avg_size:.1f}')

    for n_layers in [2, 4, 8]:
        print(f'\n  --- {n_layers} 层 GCN ---')
        # 多种子平均
        all_results = []
        accs = []
        for s in SEEDS:
            res, acc = train_and_diagnose(data, n_layers, G, sample_nodes, khop, seed=s)
            all_results.append(res)
            accs.append(acc)

        print(f'  测试准确率: {np.mean(accs):.4f} ± {np.std(accs):.4f}')
        print(f'  {"Layer":>6} {"GlobalER":>10} {"Local_mean":>12} {"Local_std":>10} {"Local_5%":>10} {"Local_95%":>10}')
        print('  ' + '-' * 62)

        # 对种子取平均
        n_layers_reps = len(all_results[0])
        for l in range(n_layers_reps):
            g = np.mean([r[l]['global_er'] for r in all_results])
            lm = np.mean([r[l]['local_mean'] for r in all_results])
            ls = np.mean([r[l]['local_std'] for r in all_results])
            l5 = np.mean([r[l]['local_5'] for r in all_results])
            l95 = np.mean([r[l]['local_95'] for r in all_results])
            print(f'  {l:>6} {g:>10.2f} {lm:>12.2f} {ls:>10.2f} {l5:>10.2f} {l95:>10.2f}')

# ============================================================
# 画图：以 4 层为例，GlobalER vs Local 5%
# ============================================================
print(f'\n{"="*70}\n画图：4 层 GCN 的 GlobalER vs Local 5%\n{"="*70}')
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax_idx, ds_name in enumerate(['Cora', 'Chameleon']):
    data = load_dataset(ds_name)
    G = build_graph(data.edge_index, data.num_nodes)
    np.random.seed(42)
    sample_nodes = np.random.choice(data.num_nodes, min(N_SAMPLE, data.num_nodes), replace=False)
    khop = get_khop_neighbors(G, sample_nodes, k=K_HOP)

    all_results = []
    for s in SEEDS:
        res, _ = train_and_diagnose(data, 4, G, sample_nodes, khop, seed=s)
        all_results.append(res)

    layers = list(range(len(all_results[0])))
    global_curve = [np.mean([r[l]['global_er'] for r in all_results]) for l in layers]
    local5_curve = [np.mean([r[l]['local_5'] for r in all_results]) for l in layers]
    local_mean_curve = [np.mean([r[l]['local_mean'] for r in all_results]) for l in layers]

    ax = axes[ax_idx]
    ax.plot(layers, global_curve, 'b-o', label='Global ER', markersize=8)
    ax.plot(layers, local_mean_curve, 'g-s', label='Local ER mean', markersize=8)
    ax.plot(layers, local5_curve, 'r-^', label='Local ER 5% percentile', markersize=8)
    ax.set_xlabel('Layer')
    ax.set_ylabel('Effective Rank')
    ax.set_title(f'{ds_name} (4-layer GCN)')
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/er_global_vs_local.png', dpi=150)
plt.show()
print('图已保存到 /tmp/er_global_vs_local.png')

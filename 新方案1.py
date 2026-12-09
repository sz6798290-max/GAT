import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
import matplotlib.pyplot as plt
import community as community_louvain
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops
from torch_geometric.nn import GCNConv

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=4):
        super().__init__()
        self.convs = torch.nn.ModuleList()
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
            reps.append(x.detach().cpu())
        return (x, reps) if return_layers else x

def get_communities(edge_index, num_nodes):
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(edge_index.cpu().numpy().T.tolist())
    partition = community_louvain.best_partition(G, random_state=0)
    return np.array([partition[i] for i in range(num_nodes)])

def layered_distances(H, communities):
    """返回 intra_dist, inter_dist, global_dist, normalized_intra"""
    H = H - H.mean(dim=0, keepdim=True)
    n = H.shape[0]
    np.random.seed(0)
    samples = [(np.random.randint(n), np.random.randint(n)) for _ in range(min(5000, n*n))]
    intra, inter, all_d = [], [], []
    for i, j in samples:
        if i == j: continue
        d = torch.norm(H[i] - H[j]).item()
        all_d.append(d)
        if communities[i] == communities[j]:
            intra.append(d)
        else:
            inter.append(d)
    intra_m = np.mean(intra)
    inter_m = np.mean(inter)
    global_m = np.mean(all_d)
    return intra_m, inter_m, global_m, intra_m / (global_m + 1e-8)

# 数据加载：统一处理 mask 形状
def load_dataset(name):
    if name == 'Cora':
        data = Planetoid(root='/tmp/Cora', name='Cora')[0]
    else:
        data = WikipediaNetwork(root='/tmp/Wiki', name='chameleon')[0]
    data.edge_index = to_undirected(data.edge_index)
    data.edge_index, _ = remove_self_loops(data.edge_index)
    if data.x.is_sparse: data.x = data.x.to_dense()
    data.x = torch.nan_to_num(data.x).float()
    data.y = data.y.long()
    if data.train_mask.dim() > 1:
        data.train_mask = data.train_mask[:, 0]
        data.val_mask = data.val_mask[:, 0]
        data.test_mask = data.test_mask[:, 0]
    return data.to(device)

for ds_name in ['Cora', 'Chameleon']:
    print(f'\n{"="*70}\n{ds_name}\n{"="*70}')
    data = load_dataset(ds_name)
    num_classes = int(data.y.max()) + 1
    communities = get_communities(data.edge_index, data.num_nodes)
    print(f'  {data.num_nodes} nodes, {len(np.unique(communities))} 个社区 (Louvain)')

    torch.manual_seed(0); np.random.seed(0)
    model = GCN(data.x.shape[1], 64, num_classes, 4).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(200):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        _, reps = model(data.x, data.edge_index, return_layers=True)

    print(f'  {"Layer":>6} {"Intra":>10} {"Inter":>10} {"Ratio":>8} {"Norm.Intra":>12}')
    print('  ' + '-' * 50)
    records = []
    for l in range(len(reps)):
        intra, inter, glob, norm_intra = layered_distances(reps[l], communities)
        ratio = intra / (inter + 1e-8)
        print(f'  {l:>6} {intra:>10.4f} {inter:>10.4f} {ratio:>8.4f} {norm_intra:>12.4f}')
        records.append((l, intra, inter, ratio, norm_intra))

    # 画图：归一化社区内距离
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    layers = [r[0] for r in records]
    axes[0].plot(layers, [r[3] for r in records], 'b-o', label='Intra/Inter ratio', markersize=8)
    axes[0].set_xlabel('Layer'); axes[0].set_ylabel('Ratio')
    axes[0].set_title(f'{ds_name}: Intra/Inter Ratio')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(layers, [r[4] for r in records], 'r-s', label='Normalized Intra', markersize=8)
    axes[1].set_xlabel('Layer'); axes[1].set_ylabel('Intra / Global')
    axes[1].set_title(f'{ds_name}: Normalized Intra-Community Distance')
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'/tmp/echo_chamber_{ds_name}.png', dpi=150)
    plt.show()
    print(f'  图已保存到 /tmp/echo_chamber_{ds_name}.png')

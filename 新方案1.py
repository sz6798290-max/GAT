import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
import matplotlib.pyplot as plt
import community as community_louvain  # python-louvain
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops
from torch_geometric.nn import GCNConv

# 如果没有 community 包：!pip install python-louvain
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

def intra_inter_distances(H, communities):
    """返回 (社区内平均距离, 社区间平均距离)"""
    H = H - H.mean(dim=0, keepdim=True)
    intra, inter = [], []
    n = H.shape[0]
    # 采样以加速（全量对 O(N^2) 对大图太慢）
    np.random.seed(0)
    samples = [(np.random.randint(n), np.random.randint(n)) for _ in range(min(5000, n*n))]
    for i, j in samples:
        if i == j: continue
        d = torch.norm(H[i] - H[j]).item()
        if communities[i] == communities[j]:
            intra.append(d)
        else:
            inter.append(d)
    return np.mean(intra), np.mean(inter)

for ds_name in ['Cora', 'Chameleon']:
    if ds_name == 'Cora':
        data = Planetoid(root='/tmp/Cora', name='Cora')[0]
    else:
        data = WikipediaNetwork(root='/tmp/Wiki', name='chameleon')[0]
    data.edge_index = to_undirected(data.edge_index)
    data.edge_index, _ = remove_self_loops(data.edge_index)
    if data.x.is_sparse: data.x = data.x.to_dense()
    data.x = torch.nan_to_num(data.x).float()
    data = data.to(device)

    communities = get_communities(data.edge_index, data.num_nodes)
    n_comm = len(np.unique(communities))
    print(f'\n{ds_name}: {n_comm} 个社区 (Louvain)')

    torch.manual_seed(0)
    model = GCN(data.x.shape[1], 64, int(data.y.max())+1, 4).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(200):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index)
        F.cross_entropy(out[data.train_mask], data.y[data.train_mask]).backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        _, reps = model(data.x, data.edge_index, return_layers=True)

    print(f'{"Layer":>6} {"Intra-dist":>12} {"Inter-dist":>12} {"Ratio(Intra/Inter)":>20}')
    for l in range(len(reps)):
        intra, inter = intra_inter_distances(reps[l], communities)
        ratio = intra / (inter + 1e-8)
        print(f'{l:>6} {intra:>12.4f} {inter:>12.4f} {ratio:>20.4f}')

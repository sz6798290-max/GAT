import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops
from torch_geometric.nn import GCNConv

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

def local_gram_entropy(H, idx):
    """对索引集合 idx 的表示，算 Gram 矩阵特征值熵"""
    H_sub = H[idx]  # (m, d)
    G = H_sub @ H_sub.T  # (m, m)
    eigvals = torch.linalg.eigvalsh(G).clamp(min=1e-10)
    p = eigvals / eigvals.sum()
    return float(-(p * torch.log(p)).sum().item())

def get_khop(G, node, k=2):
    return list(nx.single_source_shortest_path_length(G, node, cutoff=k).keys())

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
    print(f'\n{"="*60}\n{ds_name}\n{"="*60}')
    data = load_dataset(ds_name)
    G = nx.Graph()
    G.add_nodes_from(range(data.num_nodes))
    G.add_edges_from(data.edge_index.cpu().numpy().T.tolist())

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

    # 采样 300 个节点
    np.random.seed(0)
    sample_nodes = np.random.choice(data.num_nodes, min(300, data.num_nodes), replace=False)

    print(f'{"Layer":>6} {"GlobalTC":>10} {"LocalTC_mean":>14} {"LocalTC_5%":>12} {"LocalTC_95%":>12}')
    for l in range(len(reps)):
        H = reps[l]
        # 全局 TC：整个表示矩阵的 Gram 矩阵特征值熵
        global_tc = local_gram_entropy(H, list(range(H.shape[0])))
        # 节点级 TC
        local_vals = []
        for v in sample_nodes:
            idx = get_khop(G, v, k=2)
            if len(idx) >= 3:
                local_vals.append(local_gram_entropy(H, idx))
        local_vals = np.array(local_vals)
        print(f'{l:>6} {global_tc:>10.4f} {local_vals.mean():>14.4f} '
              f'{np.percentile(local_vals, 5):>12.4f} {np.percentile(local_vals, 95):>12.4f}')

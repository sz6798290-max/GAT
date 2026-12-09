import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
import community as community_louvain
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

def get_communities(edge_index, num_nodes):
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(edge_index.cpu().numpy().T.tolist())
    partition = community_louvain.best_partition(G, random_state=0)
    return np.array([partition[i] for i in range(num_nodes)])

def norm_intra(H, communities):
    """返回每个社区的归一化社区内距离：该社区内节点对平均距离 / 全局节点对平均距离"""
    H = H - H.mean(dim=0, keepdim=True)
    n = H.shape[0]
    np.random.seed(0)
    samples = [(np.random.randint(n), np.random.randint(n)) for _ in range(5000)]
    all_d = [torch.norm(H[i] - H[j]).item() for i, j in samples if i != j]
    global_d = np.mean(all_d) + 1e-8

    result = {}
    for c in np.unique(communities):
        idx = np.where(communities == c)[0]
        if len(idx) < 3:
            continue
        intra = []
        for _ in range(min(200, len(idx) * len(idx))):
            i, j = np.random.choice(idx, 2, replace=False)
            intra.append(torch.norm(H[i] - H[j]).item())
        result[c] = np.mean(intra) / global_d if len(intra) > 0 else float('nan')
    return result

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

    torch.manual_seed(0); np.random.seed(0)
    model = GCN(data.x.shape[1], 64, num_classes, 4).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(200):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index)
        F.cross_entropy(out[data.train_mask], data.y[data.train_mask]).backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        out, reps = model(data.x, data.edge_index, return_layers=True)

    # 每层的 Norm.Intra
    ni_by_layer = [norm_intra(reps[l], communities) for l in range(len(reps))]

    # 每个社区的坍缩幅度：第0层 Norm.Intra - 第4层 Norm.Intra
    common_comm = set(ni_by_layer[0].keys())
    for ni in ni_by_layer[1:]:
        common_comm &= set(ni.keys())
    common_comm = sorted(common_comm)

    # 每个社区的测试准确率
    test_mask = data.test_mask.cpu().numpy()
    pred = out.argmax(1).cpu().numpy()
    y_np = data.y.cpu().numpy()

    print(f'  {"Community":>10} {"Size":>6} {"NormIntra_L0":>14} {"NormIntra_L4":>14} {"Drop":>8} {"Acc":>8}')
    print('  ' + '-' * 70)
    drops, accs = [], []
    for c in common_comm:
        idx = np.where(communities == c)[0]
        test_idx = idx[test_mask[idx]]
        if len(test_idx) < 3:
            continue
        acc = np.mean(pred[test_idx] == y_np[test_idx])
        drop = ni_by_layer[0][c] - ni_by_layer[-1][c]
        drops.append(drop)
        accs.append(acc)
        print(f'  {c:>10} {len(idx):>6} {ni_by_layer[0][c]:>14.4f} '
              f'{ni_by_layer[-1][c]:>14.4f} {drop:>8.4f} {acc:>8.4f}')

    corr = np.corrcoef(drops, accs)[0, 1]
    print(f'\n  社区坍缩幅度 vs 社区准确率 相关系数: {corr:.4f}')
    print(f'  (如果显著为负，说明坍缩越严重的社区，准确率越低)')

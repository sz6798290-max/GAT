import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
import matplotlib.pyplot as plt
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
    H_sub = H[idx]
    G = H_sub @ H_sub.T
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
        out, reps = model(data.x, data.edge_index, return_layers=True)

    # 最终层 LocalTC（全部测试节点，不只采样）
    H_final = reps[-1]
    test_nodes = data.test_mask.nonzero(as_tuple=True)[0].cpu().numpy()
    local_tcs = []
    for v in test_nodes:
        idx = get_khop(G, int(v), k=2)
        if len(idx) >= 3:
            local_tcs.append(local_gram_entropy(H_final, idx))
        else:
            local_tcs.append(float('nan'))
    local_tcs = np.array(local_tcs)

    # 预测准确率
    pred = out.argmax(1).cpu().numpy()
    y_np = data.y.cpu().numpy()
    correct = (pred[test_nodes] == y_np[test_nodes]).astype(float)

    # 按 LocalTC 分桶
    valid = ~np.isnan(local_tcs)
    local_tcs_v = local_tcs[valid]
    correct_v = correct[valid]

    print(f'  测试节点数: {len(local_tcs_v)}')
    print(f'  {"LocalTC区间":>20} {"节点数":>8} {"准确率":>10}')
    quantiles = np.percentile(local_tcs_v, [0, 20, 40, 60, 80, 100])
    for i in range(5):
        lo, hi = quantiles[i], quantiles[i+1]
        mask = (local_tcs_v >= lo) & (local_tcs_v <= hi)
        if mask.sum() > 0:
            print(f'  [{lo:.4f}, {hi:.4f}]  {mask.sum():>8} {correct_v[mask].mean():>10.4f}')

    # 相关系数
    corr = np.corrcoef(local_tcs_v, correct_v)[0, 1]
    print(f'\n  LocalTC vs 准确率 相关系数: {corr:.4f}')

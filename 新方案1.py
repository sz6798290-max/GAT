import numpy as np
import networkx as nx
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_networkx, to_undirected, remove_self_loops
from torch_geometric.nn import GCNConv

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 加载 Cora
data = Planetoid(root='/tmp/Cora', name='Cora')[0].to(device)
data.edge_index = to_undirected(data.edge_index)
data.edge_index, _ = remove_self_loops(data.edge_index)
if data.x.is_sparse: data.x = data.x.to_dense()
data.x = torch.nan_to_num(data.x).float()

G = to_networkx(data, to_undirected=True)

# 预计算不同 L 下的感受野
receptive_fields = {}
for L in [1, 2, 3, 4]:
    rf = {}
    for node in G.nodes():
        rf[node] = set(nx.single_source_shortest_path_length(G, node, cutoff=L).keys())
    receptive_fields[L] = rf

# 训练一个 4 层 GCN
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
                x = F.dropout(x, p=0.5, training=self.training)
            reps.append(x.detach().cpu())
        return (x, reps) if return_layers else x

torch.manual_seed(0); np.random.seed(0)
model = GCN(data.x.shape[1], 64, int(data.y.max())+1, 4).to(device)
opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
for _ in range(200):
    model.train(); opt.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward(); opt.step()

model.eval()
with torch.no_grad():
    _, reps = model(data.x, data.edge_index, return_layers=True)

# 对每一层表示，算感受野重叠系数 vs 表示余弦相似度的相关性
nodes = list(G.nodes())
np.random.seed(0)
sample_pairs = [(np.random.choice(nodes), np.random.choice(nodes)) for _ in range(500)]
sample_pairs = [(u, v) for u, v in sample_pairs if u != v]

print("层数 | 感受野重叠系数 vs. 表示相似度的相关系数")
print("-" * 55)
for layer_idx in [1, 2, 3, 4]:
    H = reps[layer_idx]
    rf = receptive_fields[min(layer_idx, 4)]  # 该层能"看到"的最大范围
    overlaps, sims = [], []
    for u, v in sample_pairs:
        ru, rv = rf[u], rf[v]
        overlap = len(ru & rv) / min(len(ru), len(rv))
        hu, hv = H[u].numpy(), H[v].numpy()
        sim = np.dot(hu, hv) / (np.linalg.norm(hu) * np.linalg.norm(hv) + 1e-8)
        overlaps.append(overlap)
        sims.append(sim)
    corr = np.corrcoef(overlaps, sims)[0, 1]
    print(f"  L={layer_idx}  |  {corr:.4f}")

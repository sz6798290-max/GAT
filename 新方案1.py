import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import WikipediaNetwork
from torch_geometric.utils import to_undirected, remove_self_loops, to_networkx
from torch_geometric.nn import GCNConv

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 加载 Chameleon
# ============================================================
data = WikipediaNetwork(root='/tmp/Wiki', name='chameleon')[0].to(device)
data.edge_index = to_undirected(data.edge_index)
data.edge_index, _ = remove_self_loops(data.edge_index)
if data.x.is_sparse:
    data.x = data.x.to_dense()
data.x = torch.nan_to_num(data.x).float()
data.y = data.y.long()
if data.train_mask.dim() > 1:
    data.train_mask = data.train_mask[:, 0]
    data.val_mask = data.val_mask[:, 0]
    data.test_mask = data.test_mask[:, 0]

N = data.num_nodes
num_classes = int(data.y.max()) + 1
print(f'Chameleon: {N} nodes, {data.num_edges} edges, {num_classes} classes')

# ============================================================
# 关联方案剖面
# ============================================================
G = to_networkx(data, to_undirected=True)
K = 4
profiles = np.zeros((N, K + 1), dtype=float)
for n in range(N):
    dist = nx.single_source_shortest_path_length(G, n, cutoff=K)
    for d in dist.values():
        profiles[n, d] += 1
profiles = profiles / N
profiles_t = torch.tensor(profiles, dtype=torch.float, device=device)

# ============================================================
# GCN
# ============================================================
class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, use_profile=False, profile_dim=0):
        super().__init__()
        self.use_profile = use_profile
        self.profile_proj = nn.Linear(profile_dim, hidden) if use_profile else None
        self.input_lin = nn.Linear(in_dim, hidden)
        self.conv1 = GCNConv(hidden, hidden)
        self.conv2 = GCNConv(hidden, out_dim)
    def forward(self, x, edge_index, profile=None):
        h = F.relu(self.input_lin(x))
        if self.use_profile and profile is not None:
            h = h + F.relu(self.profile_proj(profile))
        h = F.relu(self.conv1(h, edge_index))
        h = F.dropout(h, p=0.5, training=self.training)
        return self.conv2(h, edge_index)

def train_eval(use_profile, seed=0, epochs=300, lr=0.01, wd=5e-4):
    torch.manual_seed(seed); np.random.seed(seed)
    model = GCN(data.x.shape[1], 64, num_classes,
                use_profile=use_profile,
                profile_dim=profiles_t.shape[1] if use_profile else 0).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best_val, best_test = 0, 0
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index,
                    profile=profiles_t if use_profile else None)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index,
                        profile=profiles_t if use_profile else None)
            val = (out[data.val_mask].argmax(1) == data.y[data.val_mask]).float().mean().item()
            if val > best_val:
                best_val = val
                best_test = (out[data.test_mask].argmax(1) == data.y[data.test_mask]).float().mean().item()
    return best_test

# ============================================================
# 对比
# ============================================================
SEEDS = [0, 1, 2, 3, 4]
accs_base, accs_prof = [], []
for s in SEEDS:
    a_base = train_eval(use_profile=False, seed=s)
    a_prof = train_eval(use_profile=True, seed=s)
    accs_base.append(a_base); accs_prof.append(a_prof)
    print(f'seed={s}: GCN={a_base:.4f}, GCN+Profile={a_prof:.4f}, Δ={a_prof-a_base:+.4f}')

print(f'\nGCN          : {np.mean(accs_base):.4f} ± {np.std(accs_base):.4f}')
print(f'GCN + Profile: {np.mean(accs_prof):.4f} ± {np.std(accs_prof):.4f}')
print(f'Δ mean       : {np.mean(accs_prof) - np.mean(accs_base):+.4f}')

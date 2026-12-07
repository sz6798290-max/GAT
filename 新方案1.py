import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.datasets import Amazon, WebKB
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected, remove_self_loops

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============================================================
# 通用工具
# ============================================================
def load_dataset(name):
    if name == 'Amazon-Photo':
        data = Amazon(root='/tmp/Amazon', name='Photo')[0].to(device)
    elif name == 'Texas':
        data = WebKB(root='/tmp/WebKB', name='Texas')[0].to(device)
    else:
        raise ValueError(name)

    data.edge_index = to_undirected(data.edge_index)
    data.edge_index, _ = remove_self_loops(data.edge_index)
    if data.x.is_sparse:
        data.x = data.x.to_dense()
    data.x = data.x.float()
    data.x = torch.nan_to_num(data.x)
    data.y = data.y.long()

    if hasattr(data, 'train_mask') and data.train_mask is not None:
        if data.train_mask.dim() > 1:
            data.train_mask = data.train_mask[:, 0]
            data.val_mask = data.val_mask[:, 0]
            data.test_mask = data.test_mask[:, 0]
    else:
        n = data.num_nodes
        perm = torch.randperm(n)
        a, b = int(0.6 * n), int(0.8 * n)
        data.train_mask = torch.zeros(n, dtype=torch.bool)
        data.val_mask = torch.zeros(n, dtype=torch.bool)
        data.test_mask = torch.zeros(n, dtype=torch.bool)
        data.train_mask[perm[:a]] = True
        data.val_mask[perm[a:b]] = True
        data.test_mask[perm[b:]] = True

    return data

# ============================================================
# 初始残差 GCN
# ============================================================
class InitialResidualGCN(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers, alpha=0.1):
        super().__init__()
        self.alpha = alpha
        self.input_proj = torch.nn.Linear(in_dim, hidden)
        self.convs = torch.nn.ModuleList([GCNConv(hidden, hidden) for _ in range(n_layers - 1)])
        self.out_proj = torch.nn.Linear(hidden, out_dim)
    def forward(self, x, edge_index, return_layers=False):
        h0 = self.input_proj(x)
        h = h0
        layers = [h.detach().cpu()]
        for conv in self.convs:
            h_agg = conv(h, edge_index)
            h = F.relu((1 - self.alpha) * h_agg + self.alpha * h0)
            layers.append(h.detach().cpu())
        out = self.out_proj(h)
        return (out, layers) if return_layers else out

# ============================================================
# RRC 指标
# ============================================================
def compute_rrc(layers):
    centered_normed = []
    for H in layers:
        mu = H.mean(dim=0, keepdim=True)
        Hc = H - mu
        norm = Hc.norm(dim=1, keepdim=True).clamp(min=1e-12)
        centered_normed.append(Hc / norm)
    H0_norm = centered_normed[0].norm().item() + 1e-12
    deltas = []
    for l in range(1, len(centered_normed)):
        diff = (centered_normed[l] - centered_normed[l-1]).norm().item()
        deltas.append(diff / H0_norm)
    return np.array(deltas), np.cumsum(deltas)

def train_model(model, data, epochs=300, lr=0.01, wd=5e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tm = data.train_mask
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[tm], data.y[tm])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        train_acc = (out[tm].argmax(1) == data.y[tm]).float().mean().item()
        test_acc = (out[data.test_mask].argmax(1) == data.y[data.test_mask]).float().mean().item()
    return train_acc, test_acc

# ============================================================
# 对一个数据集跑深度扫描
# ============================================================
def run_scan(name):
    print(f'\n========== {name} ==========')
    data = load_dataset(name)
    num_classes = int(data.y.max()) + 1
    print(f'  nodes={data.num_nodes}, edges={data.num_edges}, '
          f'classes={num_classes}, feat_dim={data.x.shape[1]}')

    DEPTHS = [4, 8, 16, 32, 64]
    results = {}
    for depth in DEPTHS:
        torch.manual_seed(0)
        np.random.seed(0)
        model = InitialResidualGCN(data.x.shape[1], 64, num_classes, depth).to(device)
        lr = 0.01 if depth <= 16 else 0.005
        train_acc, test_acc = train_model(model, data, epochs=300, lr=lr)
        with torch.no_grad():
            _, layers = model(data.x, data.edge_index, return_layers=True)
        rrc_deltas, rrc_cum = compute_rrc(layers)
        results[depth] = {
            'rrc_deltas': rrc_deltas,
            'rrc_cum': rrc_cum,
            'train_acc': train_acc,
            'test_acc': test_acc,
        }
        print(f'  depth={depth:>2}: train={train_acc:.4f}, test={test_acc:.4f}, '
              f'RRC final={rrc_cum[-1]:.4f}, last5 δ={rrc_deltas[-5:].mean():.4f}')
    return results

# ============================================================
# 跑两个数据集
# ============================================================
all_results = {}
for name in ['Amazon-Photo', 'Texas']:
    all_results[name] = run_scan(name)

# ============================================================
# 汇总表：把两个数据集和之前 Cora / Chameleon 的结果放一起
# （Cora 和 Chameleon 的数值来自你之前的运行，这里手动填进去做对比）
# ============================================================
CORA_RRC_FINAL = {4: 3.7734, 8: 8.8156, 16: 9.1085, 32: 12.0408, 64: 9.8668}
CHAM_RRC_FINAL = {4: 3.7410, 8: 7.0605, 16: 6.3740, 32: 6.3435, 64: 6.6517}

DEPTHS = [4, 8, 16, 32, 64]

print('\n\n================ 四数据集 RRC final 对比 ================')
print(f"{'Depth':>6} {'Cora':>10} {'Chameleon':>12} {'Amazon-Photo':>15} {'Texas':>10}")
for d in DEPTHS:
    cora = CORA_RRC_FINAL[d]
    cham = CHAM_RRC_FINAL[d]
    ap = all_results['Amazon-Photo'][d]['rrc_cum'][-1]
    tex = all_results['Texas'][d]['rrc_cum'][-1]
    print(f"{d:>6} {cora:>10.4f} {cham:>12.4f} {ap:>15.4f} {tex:>10.4f}")

# ============================================================
# 画图：每个数据集的 RRC 累积曲线 + 最终 RRC vs 准确率
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# 左图：每个数据集画一条"final RRC vs depth"曲线
ax = axes[0]
cora_vals = [CORA_RRC_FINAL[d] for d in DEPTHS]
cham_vals = [CHAM_RRC_FINAL[d] for d in DEPTHS]
ap_vals = [all_results['Amazon-Photo'][d]['rrc_cum'][-1] for d in DEPTHS]
tex_vals = [all_results['Texas'][d]['rrc_cum'][-1] for d in DEPTHS]

ax.plot(DEPTHS, cora_vals, '-o', label='Cora (homophilous)', markersize=7)
ax.plot(DEPTHS, cham_vals, '-s', label='Chameleon (heterophilous)', markersize=7)
ax.plot(DEPTHS, ap_vals, '-^', label='Amazon-Photo (homophilous)', markersize=7)
ax.plot(DEPTHS, tex_vals, '-d', label='Texas (heterophilous)', markersize=7)
ax.set_xscale('log', base=2)
ax.set_xticks(DEPTHS)
ax.set_xticklabels([str(d) for d in DEPTHS])
ax.set_xlabel('Depth')
ax.set_ylabel('Final RRC (cumulative)')
ax.set_title('Final RRC vs Depth (Initial Residual)')
ax.legend()
ax.grid(alpha=0.3)

# 右图：每个数据集的准确率 vs depth
ax = axes[1]
accs = {
    'Amazon-Photo': [all_results['Amazon-Photo'][d]['test_acc'] for d in DEPTHS],
    'Texas': [all_results['Texas'][d]['test_acc'] for d in DEPTHS],
}
for name, accs_list in accs.items():
    ax.plot(DEPTHS, accs_list, '-o', label=name, markersize=7)
ax.set_xscale('log', base=2)
ax.set_xticks(DEPTHS)
ax.set_xticklabels([str(d) for d in DEPTHS])
ax.set_xlabel('Depth')
ax.set_ylabel('Test Accuracy')
ax.set_title('Test Accuracy vs Depth (Amazon-Photo / Texas)')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/four_dataset_scan.png', dpi=150)
plt.show()
print('\n图已保存到 /tmp/four_dataset_scan.png')

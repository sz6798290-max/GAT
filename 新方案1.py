import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, WikipediaNetwork
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected, remove_self_loops

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')
if device.type != 'cuda':
    print('WARNING: BF16 autocast 在 CPU 上支持有限，建议用 GPU 跑。')
    print('Colab: Runtime -> Change runtime type -> T4 GPU')

# ============================================================
# 模型
# ============================================================
class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_dim, hidden))
        for _ in range(n_layers - 2):
            self.convs.append(GCNConv(hidden, hidden))
        self.convs.append(GCNConv(hidden, out_dim))
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x

class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, n_layers=2):
        super().__init__()
        self.fcs = nn.ModuleList()
        self.fcs.append(nn.Linear(in_dim, hidden))
        for _ in range(n_layers - 2):
            self.fcs.append(nn.Linear(hidden, hidden))
        self.fcs.append(nn.Linear(hidden, out_dim))
    def forward(self, x, edge_index=None):
        for i, fc in enumerate(self.fcs):
            x = fc(x)
            if i < len(self.fcs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x

# ============================================================
# 训练
# ============================================================
def train_eval(model, data, use_bf16, seed=0, epochs=200, lr=0.01, wd=5e-4):
    torch.manual_seed(seed); np.random.seed(seed)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tm, vm, te = data.train_mask, data.val_mask, data.test_mask
    best_val, best_test = 0, 0
    train_losses = []

    for epoch in range(epochs):
        model.train(); opt.zero_grad()
        if use_bf16 and device.type == 'cuda':
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                out = model(data.x, data.edge_index) if isinstance(model, GCN) else model(data.x)
                loss = F.cross_entropy(out[tm], data.y[tm])
        else:
            out = model(data.x, data.edge_index) if isinstance(model, GCN) else model(data.x)
            loss = F.cross_entropy(out[tm], data.y[tm])
        loss.backward()
        opt.step()
        train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            if use_bf16 and device.type == 'cuda':
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    out = model(data.x, data.edge_index) if isinstance(model, GCN) else model(data.x)
                    out = out.float()
            else:
                out = model(data.x, data.edge_index) if isinstance(model, GCN) else model(data.x)
            val = (out[vm].argmax(1) == data.y[vm]).float().mean().item()
            if val > best_val:
                best_val = val
                best_test = (out[te].argmax(1) == data.y[te]).float().mean().item()
    return best_test, train_losses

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
# 主实验
# ============================================================
SEEDS = [0, 1, 2, 3, 4]
all_results = {}

for ds_name in ['Cora', 'Chameleon']:
    data = load_dataset(ds_name)
    num_classes = int(data.y.max()) + 1
    random_baseline = 1.0 / num_classes
    print(f'\n{"="*70}')
    print(f'{ds_name}: {data.num_nodes} nodes, {data.num_edges} edges, '
          f'{num_classes} classes (random baseline = {random_baseline:.3f})')
    print(f'{"="*70}')

    for model_name, model_cls in [('GCN', GCN), ('MLP', MLP)]:
        for use_bf16, dtype_name in [(False, 'FP32'), (True, 'BF16')]:
            accs = []
            crash_count = 0
            for seed in SEEDS:
                m = model_cls(data.x.shape[1], 64, num_classes, 2)
                acc, losses = train_eval(m, data, use_bf16=use_bf16, seed=seed)
                accs.append(acc)
                if acc < random_baseline * 1.5:
                    crash_count += 1
                # 打印第一个种子的最终 loss
                if seed == 0:
                    print(f'  {model_name:>4} {dtype_name:>5} | seed=0 '
                          f'acc={acc:.4f}, final_loss={losses[-1]:.4f}')
            mean_acc = np.mean(accs)
            std_acc = np.std(accs)
            all_results[(ds_name, model_name, dtype_name)] = (mean_acc, std_acc, crash_count)
            print(f'  {model_name:>4} {dtype_name:>5} | '
                  f'acc={mean_acc:.4f} ± {std_acc:.4f}, '
                  f'crash={crash_count}/{len(SEEDS)}')

# ============================================================
# 汇总
# ============================================================
print('\n\n================ 汇总 ================')
print(f"{'Dataset':>10} {'Model':>5} {'Dtype':>6} {'Acc':>10} {'Std':>8} {'Crash':>8} {'Δ(BF16-FP32)':>15}")
print('-' * 75)
for ds_name in ['Cora', 'Chameleon']:
    for model_name in ['GCN', 'MLP']:
        fp32_m, fp32_s, _ = all_results[(ds_name, model_name, 'FP32')]
        bf16_m, bf16_s, bf16_c = all_results[(ds_name, model_name, 'BF16')]
        delta = bf16_m - fp32_m
        print(f"{ds_name:>10} {model_name:>5} {'FP32':>6} {fp32_m:>10.4f} {fp32_s:>8.4f} {'-':>8} {'-':>15}")
        print(f"{'':>10} {'':>5} {'BF16':>6} {bf16_m:>10.4f} {bf16_s:>8.4f} {bf16_c:>8} {delta:>+15.4f}")
    print('-' * 75)

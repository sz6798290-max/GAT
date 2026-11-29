import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
import numpy as np
import random
import warnings
warnings.filterwarnings('ignore')

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

set_seed(42)

dataset = Planetoid(root='/tmp/Cora', name='Cora')
data = dataset[0]
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data = data.to(device)

# ==========================================
# 1. 计算重叠度与缩放系数（向量迭代法）
# ==========================================
def compute_lss(edge_index, num_nodes, num_layers, beta):
    edge_index = edge_index.to(device)
    values = torch.ones(edge_index.size(1), device=device)
    adj = torch.sparse_coo_tensor(edge_index, values, (num_nodes, num_nodes), device=device)
    loop_i = torch.arange(num_nodes, device=device)
    loop_i = torch.stack([loop_i, loop_i])
    loop_v = torch.ones(num_nodes, device=device)
    adj = adj + torch.sparse_coo_tensor(loop_i, loop_v, (num_nodes, num_nodes), device=device)
    
    lss_list = []
    d_over = torch.ones(num_nodes, device=device)
    
    for l in range(1, num_layers + 1):
        d_over = torch.sparse.mm(adj, d_over.unsqueeze(1)).squeeze(1)
        max_v = d_over.max()
        if max_v > 0:
            d_over = d_over / max_v
        
        eta = beta * num_nodes + (1 - beta) * num_nodes / np.exp(l)
        eta_int = max(1, min(int(eta), num_nodes))
        tau = torch.kthvalue(d_over, eta_int).values
        
        d_over_star = d_over / (tau + 1e-12)
        lss = torch.where(d_over_star <= 1.0, torch.ones_like(d_over_star), 1.0 / d_over_star)
        lss_list.append(lss.float())
    return lss_list

# ==========================================
# 2. LSGAT 卷积层
# ==========================================
class LSGATConv(MessagePassing):
    def __init__(self, in_c, out_c, heads=1, concat=True, dropout=0.0):
        super().__init__(aggr='add', node_dim=0)
        self.in_c = in_c
        self.out_c = out_c
        self.heads = heads
        self.concat = concat
        self.dropout = dropout
        self.lin = nn.Linear(in_c, heads * out_c, bias=False)
        self.att = nn.Parameter(torch.Tensor(1, heads, 2 * out_c))
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att)
    
    def forward(self, x, edge_index, lss):
        x = self.lin(x.float()).view(-1, self.heads, self.out_c)
        out = self.propagate(edge_index, x=x, lss=lss.float())
        if self.concat:
            out = out.view(-1, self.heads * self.out_c)
        else:
            out = out.mean(dim=1)
        return out
    
    def message(self, x_i, x_j, lss_j, index, ptr, size_i):
        alpha = (torch.cat([x_i, x_j], dim=-1) * self.att).sum(dim=-1)
        alpha = alpha * lss_j.view(-1, 1)  # ★ LSGAT 核心
        alpha = F.leaky_relu(alpha, 0.2)
        alpha = softmax(alpha, index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return x_j * alpha.view(-1, self.heads, 1)

# ==========================================
# 3. LSGAT 模型
# ==========================================
class LSGAT(nn.Module):
    def __init__(self, in_c, hid_c, out_c, num_layers, heads, dropout):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(LSGATConv(in_c, hid_c, heads, True, dropout))
        for _ in range(num_layers - 2):
            self.convs.append(LSGATConv(hid_c * heads, hid_c, heads, True, dropout))
        self.convs.append(LSGATConv(hid_c * heads, out_c, 1, False, dropout))
        self.dropout = dropout
        self.lss_list = None
    
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, self.lss_list[i])
            if i < len(self.convs) - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

# ==========================================
# 4. 训练（含早停）
# ==========================================
def train(model, data, lr, wd, patience=100, max_epochs=1000):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best_val = 0
    best_test = 0
    bad = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()
        
        model.eval()
        with torch.no_grad():
            pred = model(data.x, data.edge_index).argmax(dim=1)
            val = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
            if val > best_val:
                best_val = val
                best_test = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
                bad = 0
            else:
                bad += 1
        if bad >= patience:
            break
    return best_val, best_test

# ==========================================
# 5. 跑实验：30 层，两组 β
# ==========================================
if __name__ == '__main__':
    NUM_LAYERS = 30
    HIDDEN = 64
    HEADS = 8
    LR = 0.005
    WD = 5e-4
    DROPOUT = 0.5
    
    print(f"\n🚀 LSGAT 纯复现 (30 层, HIDDEN={HIDDEN}, HEADS={HEADS}, LR={LR}, DROPOUT={DROPOUT})")
    print(f"   早停: patience=100, 最大epochs=1000\n")
    
    for beta in [0.2, 0.6]:
        print(f"📊 测试 β={beta} ...")
        lss = compute_lss(data.edge_index, data.num_nodes, NUM_LAYERS, beta=beta)
        model = LSGAT(dataset.num_features, HIDDEN, dataset.num_classes, NUM_LAYERS, HEADS, DROPOUT).to(device)
        model.lss_list = lss
        val, test = train(model, data, lr=LR, wd=WD)
        print(f"  -> 验证集: {val*100:.2f}% | 测试集: {test*100:.2f}%\n")
    
    print("✅ 完成。原论文30层Cora参考值：73.5%")

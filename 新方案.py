import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv, MessagePassing
from torch_geometric.utils import softmax
from sklearn.linear_model import LogisticRegression
import numpy as np
import random
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 0. 固定随机种子 (保证结果可复现)
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(42)

# ==========================================
# 1. 数据准备
# ==========================================
dataset = Planetoid(root='/tmp/Cora', name='Cora')
data = dataset[0]
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data = data.to(device)

# ==========================================
# 2. 核心组件：离线计算重叠度与缩放系数 (LSGAT基础)
# ==========================================
def compute_lsgat_scaling_scores(edge_index, num_nodes, num_layers, beta=0.6, device='cpu'):
    """计算LSGAT每层的重叠度和缩放系数 lss"""
    print("正在离线计算重叠度与缩放系数...")
    
    edge_index = edge_index.to(device)
    
    # 修复点：所有的张量都显式加上 device=device
    values = torch.ones(edge_index.size(1), device=device)
    adj = torch.sparse_coo_tensor(
        edge_index, values, (num_nodes, num_nodes), device=device
    )
    
    # 加自环
    loop_index = torch.arange(num_nodes, device=device)
    loop_index = torch.stack([loop_index, loop_index], dim=0)
    loop_values = torch.ones(num_nodes, device=device)
    
    adj = adj + torch.sparse_coo_tensor(
        loop_index, loop_values, (num_nodes, num_nodes), device=device
    )
    
    lss_all_layers = []
    A_power = adj.clone()
    
    for l in range(1, num_layers + 1):
        if l > 1:
            A_power = torch.sparse.mm(A_power, adj)
        
        # 重叠度 = 矩阵幂的列和
        d_over = torch.sparse.sum(A_power, dim=0).to_dense() 
        
        # 阈值 tau (论文Eq.6)
        eta = beta * num_nodes + (1 - beta) * num_nodes / torch.exp(torch.tensor(l, device=device))
        eta_int = max(1, min(int(eta.item()), num_nodes))
        tau = torch.kthvalue(d_over, eta_int).values 
        
        # 缩放分数 (论文Eq.8)
        d_over_star = d_over / (tau + 1e-12)
        lss = torch.where(d_over_star <= 1.0, torch.ones_like(d_over_star), 1.0 / d_over_star)
        
        lss_all_layers.append(lss)
    return lss_all_layers

# ==========================================
# 3. 自定义卷积层：LSGATConv 和 PTALSConv 结合
# ==========================================
class LSGATConv(MessagePassing):
    def __init__(self, in_channels, out_channels, heads=1, concat=True, negative_slope=0.2, dropout=0.0, use_mask=False):
        super().__init__(aggr='add', node_dim=0)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.use_mask = use_mask  # 是否使用探针熵Mask
        
        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.att = nn.Parameter(torch.Tensor(1, heads, 2 * out_channels))
        nn.init.xavier_uniform_(self.att)
    
    def forward(self, x, edge_index, lss, mask=None):
        x = self.lin(x).view(-1, self.heads, self.out_channels)
        out = self.propagate(edge_index, x=x, lss=lss, mask=mask)
        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)
        return out
    
    def message(self, edge_index_i, x_i, x_j, lss_j, mask_j, index, ptr, size_i):
        alpha = (torch.cat([x_i, x_j], dim=-1) * self.att).sum(dim=-1)
        
        # ★ 核心干预逻辑
        if self.use_mask and mask_j is not None:
            # PTALS: 健康节点(Mask=0)系数置1，病发节点(Mask=1)使用lss
            effective_lss = mask_j * lss_j + (1.0 - mask_j) * 1.0
            alpha = alpha * effective_lss.view(-1, 1)
        else:
            # LSGAT: 无差别使用lss
            alpha = alpha * lss_j.view(-1, 1)
            
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return x_j * alpha.view(-1, self.heads, 1)

# ==========================================
# 4. 模型定义
# ==========================================
class DeepGAT(nn.Module):
    """官方GAT基线"""
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, heads=8):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, heads=heads, concat=True))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels * heads, hidden_channels, heads=heads, concat=True))
        self.convs.append(GATConv(hidden_channels * heads, out_channels, heads=1, concat=False))
    
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.elu(x)
                x = F.dropout(x, p=0.6, training=self.training)
        return x

class DeepLSGAT(nn.Module):
    """LSGAT基线"""
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, heads=8):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(LSGATConv(in_channels, hidden_channels, heads=heads, concat=True, use_mask=False))
        for _ in range(num_layers - 2):
            self.convs.append(LSGATConv(hidden_channels * heads, hidden_channels, heads=heads, concat=True, use_mask=False))
        self.convs.append(LSGATConv(hidden_channels * heads, out_channels, heads=1, concat=False, use_mask=False))
        self.lss_list = None
        
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, self.lss_list[i])
            if i < len(self.convs) - 1:
                x = F.elu(x)
                x = F.dropout(x, p=0.6, training=self.training)
        return x

class DeepPTALS(nn.Module):
    """我们的方案：PTALS"""
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, heads=8):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(LSGATConv(in_channels, hidden_channels, heads=heads, concat=True, use_mask=True))
        for _ in range(num_layers - 2):
            self.convs.append(LSGATConv(hidden_channels * heads, hidden_channels, heads=heads, concat=True, use_mask=True))
        self.convs.append(LSGATConv(hidden_channels * heads, out_channels, heads=1, concat=False, use_mask=True))
        self.lss_list = None
        self.mask_list = None
        
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, self.lss_list[i], self.mask_list[i])
            if i < len(self.convs) - 1:
                x = F.elu(x)
                x = F.dropout(x, p=0.6, training=self.training)
        return x

# ==========================================
# 5. 探针熵离线诊断逻辑
# ==========================================
def generate_probe_masks(model, data, num_layers, delta=0.1):
    """冻结模型，提取特征，拟合探针，计算熵并生成Mask"""
    print("\n正在运行探针熵诊断，生成PTALS掩码...")
    model.eval()
    x, edge_index = data.x, data.edge_index
    hidden_features = []
    
    # 提取每一层的特征
    with torch.no_grad():
        for i, conv in enumerate(model.convs):
            x = conv(x, edge_index, model.lss_list[i])
            if i < len(model.convs) - 1:
                x = F.elu(x)
            hidden_features.append(x.cpu().numpy())
            
    y = data.y.cpu().numpy()
    mask_list = []
    
    # 基准层熵 (第1层)
    base_probe = LogisticRegression(max_iter=1000, multi_class='multinomial')
    base_probe.fit(hidden_features[0][data.train_mask.cpu().numpy()], y[data.train_mask.cpu().numpy()])
    base_probs = base_probe.predict_proba(hidden_features[0])
    base_entropy = -np.sum(base_probs * np.log(base_probs + 1e-12), axis=1)
    
    for l in range(num_layers):
        probe = LogisticRegression(max_iter=1000, multi_class='multinomial')
        probe.fit(hidden_features[l][data.train_mask.cpu().numpy()], y[data.train_mask.cpu().numpy()])
        probs = probe.predict_proba(hidden_features[l])
        entropy = -np.sum(probs * np.log(probs + 1e-12), axis=1)
        
        delta_H = entropy - base_entropy
        # 生成 Mask: 如果熵退化超过 delta 则为 1 (病发)，否则为 0 (健康)
        mask = (delta_H > delta).astype(np.float32)
        mask_tensor = torch.tensor(mask, dtype=torch.float32).to(device)
        mask_list.append(mask_tensor)
        
        # 打印诊断信息 (只打印前5层、中间层和最后几层，避免刷屏)
        if l < 5 or l >= num_layers - 5 or l % 5 == 0:
            collapse_rate = mask.mean() * 100
            print(f"  -> 第 {l+1:02d} 层探针诊断: 信息坍缩节点比例 {collapse_rate:.1f}%")
        
    return mask_list

# ==========================================
# 6. 统一训练与评估函数
# ==========================================
def train_and_evaluate(model, data, model_name, epochs=200, lr=0.005, weight_decay=5e-4):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val_acc = 0
    best_test_acc = 0
    
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                pred = model(data.x, data.edge_index).argmax(dim=1)
                val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
                test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
                
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_test_acc = test_acc
                    
    print(f"🏆 {model_name} 最佳验证集精度: {best_val_acc*100:.2f}% | 测试集精度: {best_test_acc*100:.2f}%")
    return best_test_acc

# ==========================================
# 7. 主实验流程
# ==========================================
if __name__ == '__main__':
    NUM_LAYERS = 30
    HIDDEN = 8
    HEADS = 8
    
    print(f"\n🚀 开始对比实验 (深度 = {NUM_LAYERS} 层) 🚀")
    print(f"运行设备: {device}")
    
    # 1. 预处理 LSGAT 系数
    lss_list = compute_lsgat_scaling_scores(data.edge_index, data.num_nodes, NUM_LAYERS, beta=0.6, device=device)
    
    # 2. 训练官方 GAT
    print("\n[1/3] 训练基线 GAT...")
    gat_model = DeepGAT(dataset.num_features, HIDDEN, dataset.num_classes, NUM_LAYERS, HEADS).to(device)
    train_and_evaluate(gat_model, data, "基线 GAT")
    
    # 3. 训练 LSGAT
    print("\n[2/3] 训练 LSGAT 基线...")
    lsgat_model = DeepLSGAT(dataset.num_features, HIDDEN, dataset.num_classes, NUM_LAYERS, HEADS).to(device)
    lsgat_model.lss_list = lss_list
    train_and_evaluate(lsgat_model, data, "LSGAT 基线")
    
    # 4. 生成 PTALS 探针掩码 (借助训练好的 LSGAT 提取特征)
    mask_list = generate_probe_masks(lsgat_model, data, NUM_LAYERS, delta=0.1)
    
    # 5. 训练 PTALS (我们的方案)
    print("\n[3/3] 训练 PTALS (我们的方案)...")
    ptals_model = DeepPTALS(dataset.num_features, HIDDEN, dataset.num_classes, NUM_LAYERS, HEADS).to(device)
    ptals_model.lss_list = lss_list
    ptals_model.mask_list = mask_list
    train_and_evaluate(ptals_model, data, "PTALS (我们的方案)")
    
    print("\n✅ 实验结束。请观察 PTALS 是否在深层保住了精度，且打败了 GAT 和 LSGAT。")

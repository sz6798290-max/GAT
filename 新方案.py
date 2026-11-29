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

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(42)

dataset = Planetoid(root='/tmp/Cora', name='Cora')
data = dataset[0]
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data = data.to(device)

# ==========================================
# 核心升级：使用对数空间累加 (Log-Space Accumulation)
# ==========================================
def compute_lsgat_scaling_scores(edge_index, num_nodes, num_layers, beta=0.6, device='cpu'):
    print("正在离线计算重叠度与缩放系数 (对数空间)...")
    edge_index = edge_index.to(device)
    epsilon = 1e-10  # 防止 log(0) = -inf
    
    # 构建带自环的稀疏矩阵
    values = torch.ones(edge_index.size(1), device=device, dtype=torch.float64)
    adj = torch.sparse_coo_tensor(edge_index, values, (num_nodes, num_nodes), device=device).to(torch.float64)
    
    loop_index = torch.arange(num_nodes, device=device)
    loop_index = torch.stack([loop_index, loop_index], dim=0)
    loop_values = torch.ones(num_nodes, device=device, dtype=torch.float64)
    adj = adj + torch.sparse_coo_tensor(loop_index, loop_values, (num_nodes, num_nodes), device=device).to(torch.float64)
    
    # 初始化对数矩阵
    adj_indices = adj.indices()
    adj_values = adj.values()
    
    lss_all_layers = []
    # 第1层（L=1），此时 log_A_power = log(adj)
    log_A_power = torch.sparse_coo_tensor(
        adj_indices, torch.log(adj_values + epsilon), (num_nodes, num_nodes)
    ).to(device)
    
    for l in range(1, num_layers + 1):
        if l > 1:
            # ★ 对数空间的连加等价于原空间的连乘
            # 在稀疏格式下，需要找到对应的索引位置进行相加
            # 为了简化实现，这里转为稠密进行运算（Cora只有2700节点，float64稠密矩阵仅58MB，GPU完全吃得下）
            log_A_dense = log_A_power.to_dense()
            adj_dense = adj.to_dense() # 用于提取 mask
            # 对数空间的矩阵乘法：(A*B)_ij = sum_k A_ik * B_kj
            # 但由于 log 空间相加无法直接对应矩阵乘法，我们用近似：取加权平均的对数
            # 更简单且严格的方案：转回原空间，但用 log 截断上下溢
            raise NotImplementedError("这里需要特殊处理")
            
    return lss_all_layers


# ============================================================
# CS-GAT 前期诊断实验（修正版）
# 数据集：Cora / CiteSeer / PubMed
# 模型：标准 GAT
# 曲率：Forman-Ricci
# 随机种子：25 / 66 / 147
# ============================================================

import os
import random
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from scipy.stats import spearmanr
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv


# ============================================================
# 1. 实验配置
# ============================================================

print("=" * 75)
print("CS-GAT Diagnostic Experiment")
print("=" * 75)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [25, 66, 147]
DATASETS = ["Cora", "CiteSeer", "PubMed"]

ROOT = "/content/CS_GAT_data"

EPOCHS = 200
PATIENCE = 50

LR = 0.005
WEIGHT_DECAY = 0.0005

HIDDEN = 8
HEADS = 8
DROPOUT = 0.6

print("Device:", DEVICE)
print("Datasets:", DATASETS)
print("Seeds:", SEEDS)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. 标准 GAT
# ============================================================

class GAT(torch.nn.Module):

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        heads=8,
        dropout=0.6
    ):

        super().__init__()

        self.dropout = dropout

        self.conv1 = GATConv(
            in_channels,
            hidden_channels,
            heads=heads,
            dropout=dropout
        )

        self.conv2 = GATConv(
            hidden_channels * heads,
            out_channels,
            heads=1,
            concat=False,
            dropout=dropout
        )

    def forward(self, x, edge_index):

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        x = self.conv1(x, edge_index)

        x = F.elu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        x = self.conv2(x, edge_index)

        return x


# ============================================================
# 3. 训练 GAT
# 修复：类别数从 dataset.num_classes 传入
# ============================================================

def train_gat(data, seed, num_classes):

    set_seed(seed)

    model = GAT(
        in_channels=data.num_features,
        hidden_channels=HIDDEN,
        out_channels=num_classes,
        heads=HEADS,
        dropout=DROPOUT
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    data = data.to(DEVICE)

    best_val = -1
    best_state = None
    patience_count = 0
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):

        model.train()

        optimizer.zero_grad()

        logits = model(data.x, data.edge_index)

        loss = F.cross_entropy(
            logits[data.train_mask],
            data.y[data.train_mask]
        )

        loss.backward()

        optimizer.step()

        model.eval()

        with torch.no_grad():

            logits = model(data.x, data.edge_index)

            pred = logits.argmax(dim=1)

            val_acc = (
                pred[data.val_mask] ==
                data.y[data.val_mask]
            ).float().mean().item()

        if val_acc > best_val:

            best_val = val_acc
            best_epoch = epoch

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            patience_count = 0

        else:

            patience_count += 1

        if patience_count >= PATIENCE:
            break

    model.load_state_dict(best_state)

    model.to(DEVICE)
    model.eval()

    with torch.no_grad():

        logits = model(data.x, data.edge_index)

        probabilities = F.softmax(logits, dim=1)

        predictions = probabilities.argmax(dim=1)

        test_acc = (
            predictions[data.test_mask] ==
            data.y[data.test_mask]
        ).float().mean().item()

    return (
        probabilities.cpu().numpy(),
        predictions.cpu().numpy(),
        data.y.cpu().numpy(),
        data.edge_index.cpu().numpy(),
        data.test_mask.cpu().numpy(),
        test_acc,
        best_epoch
    )


# ============================================================
# 4. 节点预测熵
# ============================================================

def calculate_entropy(probabilities):

    eps = 1e-12

    entropy = -np.sum(
        probabilities * np.log(probabilities + eps),
        axis=1
    )

    num_classes = probabilities.shape[1]

    normalized_entropy = entropy / np.log(num_classes)

    return normalized_entropy


# ============================================================
# 5. JS 散度
# ============================================================

def calculate_js(prob_u, prob_v):

    eps = 1e-12

    middle = (prob_u + prob_v) / 2.0

    kl_u = np.sum(
        prob_u * np.log(
            (prob_u + eps) / (middle + eps)
        )
    )

    kl_v = np.sum(
        prob_v * np.log(
            (prob_v + eps) / (middle + eps)
        )
    )

    js = 0.5 * kl_u + 0.5 * kl_v

    return js / np.log(2.0)


# ============================================================
# 6. Forman-Ricci 曲率
# ============================================================

def calculate_forman_curvature(edge_index, num_nodes):

    edges = edge_index.T

    # 去掉自环
    edges = edges[edges[:, 0] != edges[:, 1]]

    # 转换为无向边
    edges = np.sort(edges, axis=1)

    edges = np.unique(edges, axis=0)

    degree = np.bincount(
        edges.reshape(-1),
        minlength=num_nodes
    )

    u = edges[:, 0]
    v = edges[:, 1]

    # 无权简单图的 Forman-Ricci 曲率
    curvature = 4.0 - degree[u] - degree[v]

    return edges, curvature


# ============================================================
# 7. 边级别诊断分析
# ============================================================

def analyze_edges(
    probabilities,
    predictions,
    labels,
    edge_index,
    test_mask
):

    num_nodes = len(labels)

    # 节点预测熵
    entropy = calculate_entropy(probabilities)

    # 曲率
    edges, curvature = calculate_forman_curvature(
        edge_index,
        num_nodes
    )

    u = edges[:, 0]
    v = edges[:, 1]

    # 边两端平均熵
    edge_entropy = (
        entropy[u] + entropy[v]
    ) / 2.0

    # 边两端 JS 散度
    edge_js = np.array([
        calculate_js(probabilities[a], probabilities[b])
        for a, b in edges
    ])

    # 节点预测错误标记
    node_error = (
        predictions != labels
    ).astype(float)

    # 边两端平均错误率
    edge_error = (
        node_error[u] + node_error[v]
    ) / 2.0

    # 是否至少有一个端点预测错误
    has_error = (
        (node_error[u] + node_error[v]) > 0
    ).astype(float)

    # 真实类别是否不同
    different_labels = (
        labels[u] != labels[v]
    ).astype(float)

    # 置信度修正的语义差异
    semantic_risk = (
        (1.0 - entropy[u]) *
        (1.0 - entropy[v]) *
        edge_js
    )

    # 曲率标准化
    curvature_z = (
        curvature - np.mean(curvature)
    ) / (np.std(curvature) + 1e-12)

    results = pd.DataFrame({

        "curvature": curvature,
        "curvature_z": curvature_z,
        "entropy": edge_entropy,
        "JS": edge_js,
        "semantic_risk": semantic_risk,
        "edge_error": edge_error,
        "has_error": has_error,
        "different_labels": different_labels

    })

    # 只分析至少有一个端点属于测试集的边
    test_edge_mask = (
        test_mask[u] | test_mask[v]
    )

    test_results = results.loc[
        test_edge_mask
    ].copy()

    return results, test_results


# ============================================================
# 8. 统计分析
# ============================================================

def analyze_statistics(df, dataset_name, seed):

    print("\n" + "-" * 75)

    print(
        f"Dataset: {dataset_name} | Seed: {seed}"
    )

    print("-" * 75)

    print("\n[1] 边级别统计")

    print(
        df[
            [
                "curvature",
                "entropy",
                "JS",
                "semantic_risk",
                "edge_error"
            ]
        ].describe().round(4)
    )

    print("\n[2] Spearman 相关性：边属性与错误率")

    features = [
        "curvature",
        "entropy",
        "JS",
        "semantic_risk"
    ]

    for feature in features:

        rho, p_value = spearmanr(
            df[feature],
            df["edge_error"]
        )

        print(
            f"{feature:18s} "
            f"rho={rho: .4f} "
            f"p={p_value:.6f}"
        )

    print("\n[3] 按 JS 散度四分位分组")

    df = df.copy()

    df["JS_group"] = pd.qcut(
        df["JS"],
        q=4,
        labels=["Q1-low", "Q2", "Q3", "Q4-high"],
        duplicates="drop"
    )

    js_table = df.groupby(
        "JS_group",
        observed=False
    ).agg(
        edge_count=("JS", "count"),
        mean_entropy=("entropy", "mean"),
        mean_error=("edge_error", "mean"),
        error_edge_ratio=("has_error", "mean")
    )

    print(js_table.round(4))

    print("\n[4] 按预测熵四分位分组")

    df["Entropy_group"] = pd.qcut(
        df["entropy"],
        q=4,
        labels=["Q1-low", "Q2", "Q3", "Q4-high"],
        duplicates="drop"
    )

    entropy_table = df.groupby(
        "Entropy_group",
        observed=False
    ).agg(
        edge_count=("entropy", "count"),
        mean_JS=("JS", "mean"),
        mean_error=("edge_error", "mean"),
        error_edge_ratio=("has_error", "mean")
    )

    print(entropy_table.round(4))

    print("\n[5] 结构—语义冲突边分析")

    high_curvature = (
        df["curvature_z"] >=
        df["curvature_z"].quantile(0.75)
    )

    high_js = (
        df["JS"] >= df["JS"].quantile(0.75)
    )

    high_confidence = (
        df["entropy"] <=
        df["entropy"].quantile(0.50)
    )

    conflict = (
        high_curvature &
        high_js &
        high_confidence
    )

    normal = ~conflict

    print("冲突边数量:", int(conflict.sum()))
    print("普通边数量:", int(normal.sum()))

    if conflict.sum() > 0 and normal.sum() > 0:

        conflict_error = df.loc[
            conflict, "edge_error"
        ].mean()

        normal_error = df.loc[
            normal, "edge_error"
        ].mean()

        print(
            "冲突边平均错误率:",
            round(conflict_error, 4)
        )

        print(
            "普通边平均错误率:",
            round(normal_error, 4)
        )

        print(
            "差值:",
            round(conflict_error - normal_error, 4)
        )

    else:

        print("冲突边或普通边数量不足，暂不比较。")

    print("\n[6] 跨类别边分析")

    same_class = (
        df["different_labels"] == 0
    )

    cross_class = (
        df["different_labels"] == 1
    )

    print(
        "跨类别边比例:",
        round(df["different_labels"].mean(), 4)
    )

    if cross_class.sum() > 0:

        print(
            "跨类别边平均错误率:",
            round(
                df.loc[
                    cross_class, "edge_error"
                ].mean(),
                4
            )
        )

    if same_class.sum() > 0:

        print(
            "同类别边平均错误率:",
            round(
                df.loc[
                    same_class, "edge_error"
                ].mean(),
                4
            )
        )


# ============================================================
# 9. 主实验
# ============================================================

all_summary = []
all_edge_results = []

for dataset_name in DATASETS:

    print("\n\n")

    print("#" * 75)
    print("DATASET:", dataset_name)
    print("#" * 75)

    dataset = Planetoid(
        root=os.path.join(ROOT, dataset_name),
        name=dataset_name
    )

    data = dataset[0]

    num_classes = dataset.num_classes

    print("节点数:", data.num_nodes)
    print("边数:", data.num_edges)
    print("特征维度:", dataset.num_features)
    print("类别数:", num_classes)

    for seed in SEEDS:

        print("\n训练 GAT，Seed =", seed)

        (
            probabilities,
            predictions,
            labels,
            edge_index,
            test_mask,
            test_acc,
            best_epoch
        ) = train_gat(
            data,
            seed,
            num_classes
        )

        print("最佳训练轮数:", best_epoch)

        print(
            "Test Accuracy:",
            round(test_acc, 4)
        )

        all_edges, test_edges = analyze_edges(
            probabilities,
            predictions,
            labels,
            edge_index,
            test_mask
        )

        print("全部边数量:", len(all_edges))

        print(
            "测试节点关联边数量:",
            len(test_edges)
        )

        analyze_statistics(
            test_edges,
            dataset_name,
            seed
        )

        test_edges["dataset"] = dataset_name
        test_edges["seed"] = seed

        all_edge_results.append(test_edges)

        all_summary.append({

            "dataset": dataset_name,
            "seed": seed,
            "test_accuracy": test_acc,
            "best_epoch": best_epoch,
            "num_edges": len(all_edges),
            "num_test_edges": len(test_edges)

        })


# ============================================================
# 10. 汇总结果
# ============================================================

summary_df = pd.DataFrame(all_summary)

edge_df = pd.concat(
    all_edge_results,
    ignore_index=True
)

print("\n\n")

print("=" * 75)
print("FINAL SUMMARY")
print("=" * 75)

print("\n[1] 每次实验结果")

print(
    summary_df.round(4).to_string(index=False)
)

print("\n[2] 各数据集平均准确率")

print(
    summary_df.groupby("dataset")[
        "test_accuracy"
    ].agg(["mean", "std"]).round(4)
)

print("\n[3] 所有数据集总体边级相关性")

for feature in [
    "curvature",
    "entropy",
    "JS",
    "semantic_risk"
]:

    rho, p_value = spearmanr(
        edge_df[feature],
        edge_df["edge_error"]
    )

    print(
        f"{feature:18s} "
        f"rho={rho: .4f} "
        f"p={p_value:.6f}"
    )


# ============================================================
# 11. 保存结果
# ============================================================

summary_path = "/content/CS_GAT_summary.csv"

edge_path = "/content/CS_GAT_edge_diagnostics.csv"

summary_df.to_csv(
    summary_path,
    index=False
)

edge_df.to_csv(
    edge_path,
    index=False
)

print("\n实验全部完成！")

print("结果文件：")
print(summary_path)
print(edge_path)

print("\n可以从 Colab 左侧文件栏下载 CSV 文件。")


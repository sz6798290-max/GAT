
# ============================================================
# CS-GAT 第二轮诊断实验
# 数据集：Cora / CiteSeer / PubMed
# Seeds：25 / 66 / 147
#
# 目的：
# 1. 修正测试节点错误率统计
# 2. 分析 Forman-Ricci 曲率、预测熵、JS 散度
# 3. 使用多变量逻辑回归检验三个指标的独立关联
# 4. 保存完整 CSV 结果
# ============================================================

import os
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv
from torch_geometric.utils import to_undirected, remove_self_loops

warnings.filterwarnings("ignore")

# -------------------- 参数设置 --------------------

ROOT = "/content/CS_GAT_data"
DATASETS = ["Cora", "CiteSeer", "PubMed"]
SEEDS = [25, 66, 147]

HIDDEN = 8
HEADS = 8
DROPOUT = 0.6
LR = 0.005
WEIGHT_DECAY = 0.0005
MAX_EPOCHS = 500
PATIENCE = 100

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(ROOT, exist_ok=True)

print("=" * 70)
print("CS-GAT SECOND ROUND DIAGNOSTIC EXPERIMENT")
print("Device:", DEVICE)
print("=" * 70)


# -------------------- 随机种子 --------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -------------------- GAT 模型 --------------------

class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()

        self.conv1 = GATConv(
            in_channels,
            hidden_channels,
            heads=HEADS,
            dropout=DROPOUT,
            concat=True
        )

        self.conv2 = GATConv(
            hidden_channels * HEADS,
            out_channels,
            heads=1,
            concat=False,
            dropout=DROPOUT
        )

    def forward(self, x, edge_index):
        x = F.dropout(x, p=DROPOUT, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)

        x = F.dropout(x, p=DROPOUT, training=self.training)
        x = self.conv2(x, edge_index)

        return x


# -------------------- 加载数据集 --------------------

def load_dataset(name):
    dataset = Planetoid(
        root=os.path.join(ROOT, name),
        name=name
    )

    data = dataset[0]

    edge_index = to_undirected(
        data.edge_index,
        num_nodes=data.num_nodes
    )

    edge_index, _ = remove_self_loops(edge_index)
    data.edge_index = edge_index

    return dataset, data


# -------------------- 训练 GAT --------------------

def train_gat(data, seed):
    set_seed(seed)

    model = GAT(
        data.num_features,
        HIDDEN,
        int(data.y.max().item()) + 1
    ).to(DEVICE)

    x = data.x.to(DEVICE)
    y = data.y.to(DEVICE)
    edge_index = data.edge_index.to(DEVICE)

    train_mask = data.train_mask.to(DEVICE)
    val_mask = data.val_mask.to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()
        optimizer.zero_grad()

        logits = model(x, edge_index)
        loss = F.cross_entropy(
            logits[train_mask],
            y[train_mask]
        )

        loss.backward()
        optimizer.step()

        model.eval()

        with torch.no_grad():
            val_logits = model(x, edge_index)
            val_loss = F.cross_entropy(
                val_logits[val_mask],
                y[val_mask]
            ).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            best_epoch = epoch
            wait = 0
        else:
            wait += 1

        if wait >= PATIENCE:
            break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        logits = model(x, edge_index)
        probabilities = F.softmax(logits, dim=1).cpu().numpy()
        predictions = logits.argmax(dim=1).cpu().numpy()

    labels = data.y.cpu().numpy()
    test_mask = data.test_mask.cpu().numpy().astype(bool)

    accuracy = np.mean(
        predictions[test_mask] == labels[test_mask]
    )

    return {
        "probabilities": probabilities,
        "predictions": predictions,
        "labels": labels,
        "test_mask": test_mask,
        "accuracy": float(accuracy),
        "best_epoch": best_epoch
    }


# -------------------- Forman-Ricci 曲率 --------------------

def calculate_curvature(num_nodes, edge_index):

    edges = edge_index.cpu().numpy()

    degrees = np.bincount(
        edges[0],
        minlength=num_nodes
    )

    # 无向边只保留 u < v 的一份
    mask = edges[0] < edges[1]
    undirected_edges = edges[:, mask].T

    curvature = np.array([
        4.0 - degrees[u] - degrees[v]
        for u, v in undirected_edges
    ])

    return undirected_edges, curvature


# -------------------- 预测熵 --------------------

def normalized_entropy(probabilities):

    eps = 1e-12
    p = np.clip(probabilities, eps, 1.0)

    entropy = -np.sum(
        p * np.log(p),
        axis=1
    )

    num_classes = probabilities.shape[1]

    return entropy / np.log(num_classes)


# -------------------- JS 散度 --------------------

def js_divergence(p, q):

    eps = 1e-12

    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)

    p = p / p.sum()
    q = q / q.sum()

    m = 0.5 * (p + q)

    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))

    return 0.5 * (kl_pm + kl_qm)


# -------------------- 构建测试节点分析表 --------------------

def build_node_analysis(data, result):

    probabilities = result["probabilities"]
    predictions = result["predictions"]
    labels = result["labels"]
    test_mask = result["test_mask"]

    num_nodes = data.num_nodes

    edges, curvature = calculate_curvature(
        num_nodes,
        data.edge_index
    )

    entropy = normalized_entropy(probabilities)

    # 每个节点自己的预测是否错误
    node_error = (predictions != labels).astype(int)

    curv_sum = np.zeros(num_nodes)
    js_sum = np.zeros(num_nodes)
    neighbor_entropy_sum = np.zeros(num_nodes)
    edge_count = np.zeros(num_nodes, dtype=int)

    edge_js = np.zeros(len(edges))

    for i, (u, v) in enumerate(edges):

        js_value = js_divergence(
            probabilities[u],
            probabilities[v]
        )

        edge_js[i] = js_value

        curv_sum[u] += curvature[i]
        curv_sum[v] += curvature[i]

        js_sum[u] += js_value
        js_sum[v] += js_value

        neighbor_entropy_sum[u] += entropy[v]
        neighbor_entropy_sum[v] += entropy[u]

        edge_count[u] += 1
        edge_count[v] += 1

    valid = edge_count > 0

    mean_curvature = np.zeros(num_nodes)
    mean_js = np.zeros(num_nodes)
    mean_neighbor_entropy = np.zeros(num_nodes)

    mean_curvature[valid] = curv_sum[valid] / edge_count[valid]
    mean_js[valid] = js_sum[valid] / edge_count[valid]

    mean_neighbor_entropy[valid] = (
        neighbor_entropy_sum[valid] / edge_count[valid]
    )

    # 每个测试节点只保留一行
    df = pd.DataFrame({
        "node_id": np.where(test_mask)[0],
        "error": node_error[test_mask],
        "entropy": entropy[test_mask],
        "mean_neighbor_entropy": mean_neighbor_entropy[test_mask],
        "mean_forman_curvature": mean_curvature[test_mask],
        "mean_neighbor_js": mean_js[test_mask],
        "degree": edge_count[test_mask]
    })

    df["has_neighbors"] = df["degree"] > 0

    return df, edges, curvature, edge_js


# -------------------- Spearman 相关性 --------------------

def safe_spearman(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 3:
        return np.nan, np.nan

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan

    r = spearmanr(x, y)

    return float(r.statistic), float(r.pvalue)


# -------------------- 多变量逻辑回归 --------------------

def multivariable_analysis(df):

    features = [
        "mean_forman_curvature",
        "entropy",
        "mean_neighbor_js"
    ]

    data = df[df["has_neighbors"]].copy()

    if len(data) < 30 or data["error"].nunique() < 2:
        return None

    X = data[features].replace(
        [np.inf, -np.inf],
        np.nan
    )

    valid = X.notna().all(axis=1)

    X = X.loc[valid]
    y = data.loc[valid, "error"].astype(int)

    if len(X) < 30 or y.nunique() < 2:
        return None

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(
        max_iter=3000,
        solver="lbfgs"
    )

    model.fit(X_scaled, y)

    try:
        pred_prob = model.predict_proba(X_scaled)[:, 1]
        auc = roc_auc_score(y, pred_prob)
    except Exception:
        auc = np.nan

    output = []

    for name, coef in zip(features, model.coef_[0]):

        output.append({
            "feature": name,
            "standardized_coefficient": float(coef),
            "odds_ratio_per_1SD": float(np.exp(coef))
        })

    return {
        "n": len(X),
        "error_count": int(y.sum()),
        "auc_in_sample_descriptive_only": float(auc),
        "coefficients": pd.DataFrame(output)
    }


# ============================================================
# 主实验
# ============================================================

all_node_results = []
all_corr_results = []
all_accuracy_results = []
all_regression_results = []
all_edge_results = []

for dataset_name in DATASETS:

    print("\n" + "=" * 70)
    print("DATASET:", dataset_name)
    print("=" * 70)

    dataset, data = load_dataset(dataset_name)

    print(
        "Nodes:", data.num_nodes,
        "| Features:", data.num_features,
        "| Classes:", dataset.num_classes,
        "| Undirected edges:", data.edge_index.size(1) // 2
    )

    for seed in SEEDS:

        print("\nSeed:", seed)

        result = train_gat(data, seed)

        print("Best epoch:", result["best_epoch"])
        print("Test accuracy:", round(result["accuracy"], 4))

        all_accuracy_results.append({
            "dataset": dataset_name,
            "seed": seed,
            "test_accuracy": result["accuracy"],
            "best_epoch": result["best_epoch"]
        })

        df, edges, curvature, edge_js = build_node_analysis(
            data,
            result
        )

        df["dataset"] = dataset_name
        df["seed"] = seed

        all_node_results.append(df)

        # 节点级相关性
        print("\nNode-level Spearman correlations:")

        features = [
            "entropy",
            "mean_neighbor_entropy",
            "mean_forman_curvature",
            "mean_neighbor_js"
        ]

        for feature in features:

            rho, p = safe_spearman(
                df[feature],
                df["error"]
            )

            print(
                f"{feature:28s} "
                f"rho={rho: .4f} "
                f"p={p:.4g}"
            )

            all_corr_results.append({
                "dataset": dataset_name,
                "seed": seed,
                "analysis": "node_level",
                "feature": feature,
                "rho": rho,
                "p_value_descriptive_only": p,
                "n": len(df)
            })

        # 熵四分位错误率
        try:

            df["entropy_group"] = pd.qcut(
                df["entropy"],
                q=4,
                labels=["Q1_low", "Q2", "Q3", "Q4_high"],
                duplicates="drop"
            )

            group_result = (
                df.groupby("entropy_group", observed=False)["error"]
                .agg(["mean", "count"])
            )

            print("\nError rate by entropy quartile:")
            print(group_result)

        except Exception as e:
            print("Quartile analysis skipped:", e)

        # 多变量逻辑回归
        regression = multivariable_analysis(df)

        print("\nMultivariable logistic regression:")

        if regression is None:

            print("Not enough usable observations.")

        else:

            print("Sample size:", regression["n"])
            print("Error count:", regression["error_count"])
            print(
                "Descriptive in-sample AUC:",
                round(
                    regression["auc_in_sample_descriptive_only"],
                    4
                )
            )

            print(regression["coefficients"].to_string(index=False))

            for _, row in regression["coefficients"].iterrows():

                all_regression_results.append({
                    "dataset": dataset_name,
                    "seed": seed,
                    "n": regression["n"],
                    "error_count": regression["error_count"],
                    "feature": row["feature"],
                    "standardized_coefficient":
                        row["standardized_coefficient"],
                    "odds_ratio_per_1SD":
                        row["odds_ratio_per_1SD"],
                    "auc_in_sample_descriptive_only":
                        regression["auc_in_sample_descriptive_only"]
                })

        # 只分析测试-测试边，不混入训练/验证节点
        test_mask = result["test_mask"]

        test_test_mask = (
            test_mask[edges[:, 0]] &
            test_mask[edges[:, 1]]
        )

        if test_test_mask.sum() > 0:

            test_curv = curvature[test_test_mask]
            test_js = edge_js[test_test_mask]

            edge_rho, _ = safe_spearman(
                test_curv,
                test_js
            )

            edge_row = {
                "dataset": dataset_name,
                "seed": seed,
                "test_test_edge_count": int(test_test_mask.sum()),
                "mean_curvature": float(np.mean(test_curv)),
                "mean_js": float(np.mean(test_js)),
                "curvature_js_spearman": edge_rho
            }

        else:

            edge_row = {
                "dataset": dataset_name,
                "seed": seed,
                "test_test_edge_count": 0,
                "mean_curvature": np.nan,
                "mean_js": np.nan,
                "curvature_js_spearman": np.nan
            }

        all_edge_results.append(edge_row)

        print("\nTest-test edge summary:")
        print(edge_row)


# ============================================================
# 汇总结果
# ============================================================

node_results = pd.concat(
    all_node_results,
    ignore_index=True
)

corr_results = pd.DataFrame(all_corr_results)
accuracy_results = pd.DataFrame(all_accuracy_results)
regression_results = pd.DataFrame(all_regression_results)
edge_results = pd.DataFrame(all_edge_results)

node_results.to_csv(
    os.path.join(ROOT, "node_level_results.csv"),
    index=False
)

corr_results.to_csv(
    os.path.join(ROOT, "correlation_results.csv"),
    index=False
)

accuracy_results.to_csv(
    os.path.join(ROOT, "gat_accuracy_results.csv"),
    index=False
)

regression_results.to_csv(
    os.path.join(ROOT, "multivariable_logistic_results.csv"),
    index=False
)

edge_results.to_csv(
    os.path.join(ROOT, "test_test_edge_results.csv"),
    index=False
)


# ============================================================
# 输出汇总
# ============================================================

print("\n" + "=" * 70)
print("FINAL RESULTS")
print("=" * 70)

print("\nGAT accuracy mean and standard deviation:")

print(
    accuracy_results.groupby("dataset")["test_accuracy"]
    .agg(["mean", "std"])
)

print("\nNode-level correlation results:")

print(
    corr_results.pivot_table(
        index=["dataset", "seed"],
        columns="feature",
        values="rho"
    )
)

print("\nMultivariable regression coefficients:")

if len(regression_results) > 0:

    print(
        regression_results.pivot_table(
            index=["dataset", "seed"],
            columns="feature",
            values="standardized_coefficient"
        )
    )

else:

    print("No valid regression results.")

print("\nTest-test edge results:")
print(edge_results.to_string(index=False))


# ============================================================
# 可视化
# ============================================================

for dataset_name in DATASETS:

    subset = node_results[
        node_results["dataset"] == dataset_name
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].scatter(
        subset["entropy"],
        subset["error"],
        alpha=0.25
    )

    axes[0].set_title(
        f"{dataset_name}: Entropy vs Test Error"
    )

    axes[0].set_xlabel("Normalized prediction entropy")
    axes[0].set_ylabel("Test-node error (0/1)")

    axes[1].scatter(
        subset["mean_neighbor_js"],
        subset["error"],
        alpha=0.25
    )

    axes[1].set_title(
        f"{dataset_name}: Neighbor JS vs Test Error"
    )

    axes[1].set_xlabel("Mean neighbor JS divergence")
    axes[1].set_ylabel("Test-node error (0/1)")

    plt.tight_layout()
    plt.show()


# ============================================================
# 保存实验结果压缩包
# ============================================================

import zipfile

zip_path = os.path.join(ROOT, "CS_GAT_second_round_results.zip")

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:

    for filename in [
        "node_level_results.csv",
        "correlation_results.csv",
        "gat_accuracy_results.csv",
        "multivariable_logistic_results.csv",
        "test_test_edge_results.csv"
    ]:

        z.write(
            os.path.join(ROOT, filename),
            arcname=filename
        )

print("\n实验完成！")
print("结果目录:", ROOT)
print("压缩包:", zip_path)

print("\n请下载并发给我：")
print("CS_GAT_second_round_results.zip")



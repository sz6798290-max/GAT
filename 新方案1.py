
# ============================================================
# ATG-inspired Local Geometric Cost Diagnostic Experiment
# Datasets: Cora / CiteSeer / PubMed
# Platform: Google Colab
#
# Experiments:
# 1. Local feature similarity
# 2. Effective dimension
# 3. Projected convex-hull perimeter
# 4. ATG-inspired geometric cost
# 5. Local homophily
# 6. GCN classification correctness correlation
# 7. Statistical analysis and visualization
#
# Note:
# This is an exploratory graph adaptation, NOT a theorem
# or a direct implementation of the original ATG framework.
# ============================================================

import os
import sys
import time
import warnings
import subprocess

warnings.filterwarnings("ignore")

# -------------------------------
# 1. Install dependencies
# -------------------------------

print("=" * 70)
print("ATG GEOMETRIC COST DIAGNOSTIC EXPERIMENT")
print("=" * 70)

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "torch_geometric", "scipy", "pandas",
    "matplotlib", "scikit-learn"
])

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

from scipy.spatial import ConvexHull, QhullError
from scipy.stats import spearmanr, pearsonr

from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected, remove_self_loops

# -------------------------------
# 2. Configuration
# -------------------------------

SEEDS = [25, 66, 147, 596, 888]

DATASETS = ["Cora", "CiteSeer", "PubMed"]

HIDDEN_CHANNELS = 64
DROPOUT = 0.5
LR = 0.01
WEIGHT_DECAY = 5e-4

MAX_EPOCHS = 300
PATIENCE = 50

ROOT = "/content/ATG_experiment"
os.makedirs(ROOT, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)
print("Seeds:", SEEDS)
print("Datasets:", DATASETS)
print("Output directory:", ROOT)


# -------------------------------
# 3. Load datasets
# -------------------------------

def load_dataset(name):
    dataset = Planetoid(
        root=f"/content/Planetoid/{name}",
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


# -------------------------------
# 4. Global PCA projection
# -------------------------------

def global_pca_projection(x):
    """
    Project all node features into 2D using global PCA.

    The projection is calculated from node features only.
    Labels are never used.
    """

    x = x.detach().cpu().numpy().astype(np.float64)

    x_centered = x - x.mean(axis=0, keepdims=True)

    # SVD-based PCA
    U, S, Vt = np.linalg.svd(
        x_centered,
        full_matrices=False
    )

    components = Vt[:2].T

    z = x_centered @ components

    # Normalize coordinates to avoid numerical scale issues
    scale = np.std(z, axis=0)
    scale[scale < 1e-12] = 1.0

    z = z / scale

    return z


# -------------------------------
# 5. Calculate convex hull perimeter
# -------------------------------

def convex_hull_perimeter(points):
    """
    Convex hull perimeter.

    For fewer than 3 points, use twice the
    distance between the two most distant points.
    """

    points = np.asarray(points, dtype=np.float64)

    if len(points) <= 1:
        return 0.0

    # Remove duplicate points
    points = np.unique(points, axis=0)

    if len(points) <= 1:
        return 0.0

    if len(points) == 2:
        return 2.0 * np.linalg.norm(
            points[0] - points[1]
        )

    try:
        hull = ConvexHull(points)
        return float(hull.area)

    except QhullError:
        # Degenerate or collinear points
        distances = np.linalg.norm(
            points[:, None, :] - points[None, :, :],
            axis=2
        )

        return float(2.0 * distances.max())


# -------------------------------
# 6. Effective dimension
# -------------------------------

def calculate_effective_dimension(features):
    """
    Entropy-based effective rank.

    deff = exp(-sum(q_r * ln(q_r)))

    q_r = lambda_r / sum(lambda)
    """

    features = np.asarray(
        features, dtype=np.float64
    )

    if features.shape[0] <= 1:
        return 1.0

    centered = features - features.mean(
        axis=0, keepdims=True
    )

    covariance = (
        centered.T @ centered
    ) / features.shape[0]

    eigenvalues = np.linalg.eigvalsh(covariance)

    eigenvalues = np.maximum(eigenvalues, 0.0)

    total = eigenvalues.sum()

    if total < 1e-12:
        return 1.0

    q = eigenvalues / total

    q = q[q > 1e-12]

    entropy = -np.sum(q * np.log(q))

    return float(np.exp(entropy))


# -------------------------------
# 7. Neighbor similarity
# -------------------------------

def calculate_neighbor_similarity(features):
    """
    Mean pairwise cosine similarity.
    """

    features = np.asarray(
        features, dtype=np.float64
    )

    k = len(features)

    if k < 2:
        return np.nan

    norms = np.linalg.norm(
        features, axis=1, keepdims=True
    )

    normalized = features / np.maximum(
        norms, 1e-12
    )

    similarity = normalized @ normalized.T

    upper = similarity[
        np.triu_indices(k, k=1)
    ]

    return float(upper.mean())


# -------------------------------
# 8. Calculate local homophily
# -------------------------------

def calculate_local_homophily(
    node_id, neighbors, labels
):
    """
    Fraction of neighbors sharing the
    central node's class.

    Used ONLY for post-hoc analysis.
    Never used to construct geometric cost.
    """

    if len(neighbors) == 0:
        return np.nan

    node_label = labels[node_id]

    neighbor_labels = labels[neighbors]

    return float(
        np.mean(neighbor_labels == node_label)
    )


# -------------------------------
# 9. Construct adjacency list
# -------------------------------

def build_neighbors(edge_index, num_nodes):

    edge_index = edge_index.cpu().numpy()

    neighbors = [
        set() for _ in range(num_nodes)
    ]

    for src, dst in zip(
        edge_index[0], edge_index[1]
    ):
        if src != dst:
            neighbors[src].add(dst)

    return [
        np.array(sorted(list(v)), dtype=np.int64)
        for v in neighbors
    ]


# -------------------------------
# 10. Local geometric diagnostics
# -------------------------------

def calculate_all_diagnostics(data):

    print("\nCalculating local geometric diagnostics...")

    x = data.x.cpu().numpy().astype(np.float64)

    labels = data.y.cpu().numpy()

    n = data.num_nodes

    neighbors = build_neighbors(
        data.edge_index, n
    )

    # Global feature-based 2D projection
    z = global_pca_projection(data.x)

    records = []

    for i in range(n):

        nbrs = neighbors[i]

        degree = len(nbrs)

        if degree == 0:

            records.append({
                "node": i,
                "degree": 0,
                "similarity": np.nan,
                "effective_dim": 1.0,
                "perimeter": 0.0,
                "geometric_cost": 0.0,
                "homophily": np.nan
            })

            continue

        neighbor_features = x[nbrs]

        # A. Neighbor feature similarity
        similarity = calculate_neighbor_similarity(
            neighbor_features
        )

        # B. Effective dimension
        effective_dim = calculate_effective_dimension(
            neighbor_features
        )

        # C. Convex hull perimeter
        perimeter = convex_hull_perimeter(
            z[nbrs]
        )

        # D. ATG-inspired geometric cost
        geometric_cost = (
            perimeter / 2.0
        ) * np.log2(
            max(effective_dim, 1.0)
        )

        # E. Local homophily (post-hoc only)
        homophily = calculate_local_homophily(
            i, nbrs, labels
        )

        records.append({
            "node": i,
            "degree": degree,
            "similarity": similarity,
            "effective_dim": effective_dim,
            "perimeter": perimeter,
            "geometric_cost": geometric_cost,
            "homophily": homophily
        })

    df = pd.DataFrame(records)

    return df, neighbors


# -------------------------------
# 11. Simple GCN baseline
# -------------------------------

class GCN(torch.nn.Module):

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        dropout
    ):

        super().__init__()

        self.conv1 = GCNConv(
            in_channels, hidden_channels
        )

        self.conv2 = GCNConv(
            hidden_channels, out_channels
        )

        self.dropout = dropout

    def forward(self, x, edge_index):

        x = self.conv1(x, edge_index)

        x = F.relu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        x = self.conv2(x, edge_index)

        return x


# -------------------------------
# 12. Train GCN
# -------------------------------

def train_gcn(data, seed):

    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = GCN(
        data.num_features,
        HIDDEN_CHANNELS,
        int(data.y.max().item()) + 1,
        DROPOUT
    ).to(DEVICE)

    data_device = data.to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    best_val = -1.0
    best_test = 0.0
    best_state = None

    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        optimizer.zero_grad()

        out = model(
            data_device.x,
            data_device.edge_index
        )

        loss = F.cross_entropy(
            out[data_device.train_mask],
            data_device.y[data_device.train_mask]
        )

        loss.backward()

        optimizer.step()

        model.eval()

        with torch.no_grad():

            out = model(
                data_device.x,
                data_device.edge_index
            )

            pred = out.argmax(dim=1)

            val_acc = (
                pred[data_device.val_mask]
                == data_device.y[data_device.val_mask]
            ).float().mean().item()

            test_acc = (
                pred[data_device.test_mask]
                == data_device.y[data_device.test_mask]
            ).float().mean().item()

        if val_acc > best_val:

            best_val = val_acc

            best_test = test_acc

            best_epoch = epoch

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    model.load_state_dict(best_state)

    model = model.to(DEVICE)

    model.eval()

    with torch.no_grad():

        logits = model(
            data_device.x,
            data_device.edge_index
        )

        predictions = logits.argmax(dim=1)

        correct = (
            predictions == data_device.y
        ).cpu().numpy().astype(float)

    test_mask = data.test_mask.cpu().numpy()

    test_correct = correct[test_mask]

    result = {
        "seed": seed,
        "best_val_acc": best_val,
        "test_acc": float(test_correct.mean()),
        "best_epoch": best_epoch,
        "correctness": correct
    }

    return result


# -------------------------------
# 13. Statistical correlations
# -------------------------------

def safe_correlation(x, y):

    x = np.asarray(x)
    y = np.asarray(y)

    valid = (
        np.isfinite(x) &
        np.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.nan, np.nan

    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan, np.nan

    result = spearmanr(x, y)

    return float(result.statistic), float(result.pvalue)


# -------------------------------
# 14. Visualization
# -------------------------------

def plot_diagnostics(df, dataset_name):

    columns = [
        "geometric_cost",
        "effective_dim",
        "perimeter",
        "similarity",
        "homophily"
    ]

    fig, axes = plt.subplots(
        2, 3, figsize=(16, 9)
    )

    axes = axes.flatten()

    for idx, col in enumerate(columns):

        values = df[col].dropna()

        axes[idx].hist(
            values,
            bins=35,
            edgecolor="black",
            alpha=0.8
        )

        axes[idx].set_title(
            f"{col} distribution"
        )

        axes[idx].set_xlabel(col)

        axes[idx].set_ylabel("Node count")

    axes[5].scatter(
        df["geometric_cost"],
        df["homophily"],
        alpha=0.35,
        s=12
    )

    axes[5].set_xlabel("Geometric cost")

    axes[5].set_ylabel("Local homophily")

    axes[5].set_title(
        "Geometric cost vs homophily"
    )

    plt.suptitle(
        f"{dataset_name} - ATG Diagnostic",
        fontsize=15
    )

    plt.tight_layout()

    path = os.path.join(
        ROOT,
        f"{dataset_name}_diagnostics.png"
    )

    plt.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()

    print("Saved:", path)


def plot_correctness(df, dataset_name):

    valid = df[
        np.isfinite(df["geometric_cost"]) &
        np.isfinite(df["correctness"])
    ].copy()

    if len(valid) < 10:
        return

    # Divide nodes into five cost groups
    valid["cost_group"] = pd.qcut(
        valid["geometric_cost"],
        q=5,
        duplicates="drop"
    )

    grouped = valid.groupby(
        "cost_group",
        observed=True
    )["correctness"].mean()

    plt.figure(figsize=(9, 5))

    plt.bar(
        range(len(grouped)),
        grouped.values,
        edgecolor="black"
    )

    plt.xticks(
        range(len(grouped)),
        [str(x) for x in grouped.index],
        rotation=25,
        ha="right"
    )

    plt.ylabel("Classification correctness rate")

    plt.xlabel("Geometric cost groups")

    plt.title(
        f"{dataset_name}: Cost vs Classification Correctness"
    )

    plt.tight_layout()

    path = os.path.join(
        ROOT,
        f"{dataset_name}_correctness.png"
    )

    plt.savefig(path, dpi=200)

    plt.show()

    print("Saved:", path)


# -------------------------------
# 15. Main experiment
# -------------------------------

all_summary = []

all_correlations = []

all_node_results = []

for dataset_name in DATASETS:

    print("\n")
    print("#" * 70)
    print("DATASET:", dataset_name)
    print("#" * 70)

    dataset, data = load_dataset(dataset_name)

    print("Nodes:", data.num_nodes)
    print("Features:", data.num_features)
    print("Classes:", dataset.num_classes)
    print("Edges:", data.edge_index.size(1))

    # Step 1: Geometric diagnostics
    df, neighbors = calculate_all_diagnostics(data)

    print("\nGeometric statistics:")

    print(
        df[
            [
                "degree",
                "similarity",
                "effective_dim",
                "perimeter",
                "geometric_cost",
                "homophily"
            ]
        ].describe().round(4)
    )

    # Step 2: GCN classification
    print("\nTraining GCN baseline...")

    seed_results = []

    for seed in SEEDS:

        start = time.time()

        result = train_gcn(data, seed)

        seed_results.append(result)

        elapsed = time.time() - start

        print(
            f"Seed {seed}: "
            f"Val={result['best_val_acc']:.4f}, "
            f"Test={result['test_acc']:.4f}, "
            f"Epoch={result['best_epoch']}, "
            f"Time={elapsed:.1f}s"
        )

    # Step 3: Aggregate node correctness
    correctness_matrix = np.stack([
        r["correctness"]
        for r in seed_results
    ])

    df["correctness"] = correctness_matrix.mean(
        axis=0
    )

    # Step 4: Correlation analysis
    print("\nCorrelation analysis:")

    metric_names = [
        "geometric_cost",
        "effective_dim",
        "perimeter",
        "similarity"
    ]

    for metric in metric_names:

        rho, p = safe_correlation(
            df[metric],
            df["homophily"]
        )

        rho_acc, p_acc = safe_correlation(
            df[metric],
            df["correctness"]
        )

        print(
            f"{metric:20s} | "
            f"Homophily rho={rho:.4f}, p={p:.5g} | "
            f"Correctness rho={rho_acc:.4f}, "
            f"p={p_acc:.5g}"
        )

        all_correlations.append({
            "dataset": dataset_name,
            "metric": metric,
            "homophily_spearman": rho,
            "homophily_p": p,
            "correctness_spearman": rho_acc,
            "correctness_p": p_acc
        })

    # Step 5: GCN results
    test_scores = [
        r["test_acc"] for r in seed_results
    ]

    val_scores = [
        r["best_val_acc"] for r in seed_results
    ]

    print("\nGCN results:")

    print(
        f"Test Accuracy: "
        f"{np.mean(test_scores):.4f} "
        f"+/- {np.std(test_scores, ddof=1):.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{np.mean(val_scores):.4f} "
        f"+/- {np.std(val_scores, ddof=1):.4f}"
    )

    # Step 6: Visualizations
    plot_diagnostics(df, dataset_name)

    plot_correctness(df, dataset_name)

    # Step 7: Save results
    csv_path = os.path.join(
        ROOT,
        f"{dataset_name}_node_diagnostics.csv"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    print("Saved:", csv_path)

    all_node_results.append(df.assign(
        dataset=dataset_name
    ))

    all_summary.append({
        "dataset": dataset_name,
        "nodes": data.num_nodes,
        "features": data.num_features,
        "classes": dataset.num_classes,
        "mean_geometric_cost": df[
            "geometric_cost"
        ].mean(),
        "std_geometric_cost": df[
            "geometric_cost"
        ].std(),
        "mean_effective_dim": df[
            "effective_dim"
        ].mean(),
        "mean_perimeter": df[
            "perimeter"
        ].mean(),
        "mean_similarity": df[
            "similarity"
        ].mean(),
        "mean_homophily": df[
            "homophily"
        ].mean(),
        "test_acc_mean": np.mean(test_scores),
        "test_acc_std": np.std(
            test_scores, ddof=1
        )
    })


# -------------------------------
# 16. Export overall results
# -------------------------------

summary_df = pd.DataFrame(all_summary)

correlation_df = pd.DataFrame(all_correlations)

node_df = pd.concat(
    all_node_results,
    ignore_index=True
)

summary_path = os.path.join(
    ROOT, "ATG_summary.csv"
)

correlation_path = os.path.join(
    ROOT, "ATG_correlations.csv"
)

all_nodes_path = os.path.join(
    ROOT, "ATG_all_nodes.csv"
)

summary_df.to_csv(
    summary_path, index=False
)

correlation_df.to_csv(
    correlation_path, index=False
)

node_df.to_csv(
    all_nodes_path, index=False
)

# -------------------------------
# 17. Final report
# -------------------------------

print("\n")
print("=" * 70)
print("FINAL EXPERIMENT SUMMARY")
print("=" * 70)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nCorrelation results:")

print(
    correlation_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nAll files saved in:", ROOT)

print("\nGenerated files:")

for filename in sorted(os.listdir(ROOT)):
    print(" -", filename)

print("\nEXPERIMENT FINISHED.")

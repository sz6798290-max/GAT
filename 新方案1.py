
# ============================================================
# Neighbor Conflict Diagnostic Experiment for GAT
# Fixed Version: GPU training + CPU diagnostics
# Datasets: Cora / CiteSeer / PubMed
# Seeds: 25, 66, 147
# ============================================================

import os
import copy
import random
import zipfile
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from scipy.stats import spearmanr
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv
from torch_geometric.utils import to_undirected, remove_self_loops

# ============================================================
# 1. Configuration
# ============================================================

DATASETS = ["Cora", "CiteSeer", "PubMed"]
SEEDS = [25, 66, 147]

HIDDEN = 8
HEADS = 8
DROPOUT = 0.6
LR = 0.005
WEIGHT_DECAY = 0.0005

MAX_EPOCHS = 500
PATIENCE = 100

FUSION_LAMBDAS = [0.25, 0.50, 0.75]

OUTPUT_DIR = "/content/Neighbor_Conflict_Results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 70)
print("NEIGHBOR CONFLICT DIAGNOSTIC EXPERIMENT")
print("Device:", DEVICE)
print("Datasets:", DATASETS)
print("Seeds:", SEEDS)
print("Diagnostics device: CPU")
print("=" * 70)


# ============================================================
# 2. Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. GAT model
# ============================================================

class GAT(torch.nn.Module):

    def __init__(self, num_features, num_classes):
        super().__init__()

        self.conv1 = GATConv(
            num_features,
            HIDDEN,
            heads=HEADS,
            dropout=DROPOUT
        )

        self.conv2 = GATConv(
            HIDDEN * HEADS,
            num_classes,
            heads=1,
            concat=False,
            dropout=DROPOUT
        )

    def forward(self, x, edge_index):

        x = F.dropout(
            x,
            p=DROPOUT,
            training=self.training
        )

        x = self.conv1(x, edge_index)
        x = F.elu(x)

        x = F.dropout(
            x,
            p=DROPOUT,
            training=self.training
        )

        x = self.conv2(x, edge_index)

        return x


# ============================================================
# 4. Entropy and JS divergence
# All functions below operate on CPU tensors.
# ============================================================

def entropy(prob):
    prob = prob.clamp(min=1e-12)
    return -(prob * prob.log()).sum(dim=-1)


def normalized_entropy(prob):
    num_classes = prob.size(-1)

    if num_classes <= 1:
        return torch.zeros(prob.size(0), dtype=torch.float32)

    return entropy(prob) / np.log(num_classes)


def js_divergence(p, q):

    p = p.clamp(min=1e-12)
    q = q.clamp(min=1e-12)

    m = 0.5 * (p + q)

    js = (
        entropy(m)
        - 0.5 * entropy(p)
        - 0.5 * entropy(q)
    )

    return (js / np.log(2)).clamp(min=0.0, max=1.0)


# ============================================================
# 5. Calculate neighborhood prediction statistics
# CPU implementation to avoid CUDA indexing errors.
# ============================================================

@torch.no_grad()
def calculate_neighbor_statistics(prob, edge_index):

    # Explicitly ensure CPU tensors.
    prob = prob.detach().cpu().float()
    edge_index = edge_index.detach().cpu().long()

    num_nodes = prob.size(0)
    num_classes = prob.size(1)

    src = edge_index[0]
    dst = edge_index[1]

    # Check edge indices before aggregation.
    if edge_index.numel() > 0:
        if edge_index.min().item() < 0:
            raise ValueError("Negative node index detected in edge_index.")

        if edge_index.max().item() >= num_nodes:
            raise ValueError(
                f"Edge index out of range: max index "
                f"{edge_index.max().item()}, num_nodes {num_nodes}"
            )

    neighbor_prob_sum = torch.zeros(
        (num_nodes, num_classes),
        dtype=torch.float32
    )

    neighbor_prob_sum.index_add_(
        0,
        dst,
        prob[src]
    )

    degree = torch.zeros(
        num_nodes,
        dtype=torch.float32
    )

    degree.index_add_(
        0,
        dst,
        torch.ones(dst.size(0), dtype=torch.float32)
    )

    safe_degree = degree.clamp(min=1.0)

    neighbor_mean_prob = (
        neighbor_prob_sum / safe_degree.unsqueeze(-1)
    )

    # 1. Average prediction entropy among neighbors.
    node_entropy = normalized_entropy(prob)

    neighbor_entropy_sum = torch.zeros(
        num_nodes,
        dtype=torch.float32
    )

    neighbor_entropy_sum.index_add_(
        0,
        dst,
        node_entropy[src]
    )

    mean_neighbor_entropy = (
        neighbor_entropy_sum / safe_degree
    )

    # 2. Generalized Jensen-Shannon divergence among neighbors.
    neighbor_mean_entropy = normalized_entropy(
        neighbor_mean_prob
    )

    neighbor_disagreement = (
        neighbor_mean_entropy - mean_neighbor_entropy
    ).clamp(min=0.0, max=1.0)

    # 3. Disagreement between center and average neighbor prediction.
    center_neighbor_js = js_divergence(
        prob,
        neighbor_mean_prob
    )

    valid_neighbor = degree > 0

    neighbor_disagreement[~valid_neighbor] = 0.0
    center_neighbor_js[~valid_neighbor] = 0.0

    return {
        "degree": degree,
        "neighbor_mean_prob": neighbor_mean_prob,
        "mean_neighbor_entropy": mean_neighbor_entropy,
        "neighbor_disagreement": neighbor_disagreement,
        "center_neighbor_js": center_neighbor_js,
        "valid_neighbor": valid_neighbor
    }


# ============================================================
# 6. Train one GAT
# GPU is used only for model training and inference.
# Outputs are transferred to CPU before further processing.
# ============================================================

def train_gat(data, seed):

    set_seed(seed)

    model = GAT(
        data.num_features,
        int(data.y.max().item()) + 1
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    x = data.x.to(DEVICE)
    edge_index = data.edge_index.to(DEVICE)
    y = data.y.to(DEVICE)

    train_mask = data.train_mask.to(DEVICE)
    val_mask = data.val_mask.to(DEVICE)
    test_mask = data.test_mask.to(DEVICE)

    best_val_acc = -1.0
    best_epoch = 0
    best_state = None
    patience_counter = 0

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

            val_pred = val_logits[val_mask].argmax(dim=1)

            val_acc = (
                val_pred == y[val_mask]
            ).float().mean().item()

        if val_acc > best_val_acc:

            best_val_acc = val_acc
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("Training failed: no valid model checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():

        logits = model(x, edge_index)
        prob = F.softmax(logits, dim=-1)

        pred = prob.argmax(dim=-1)

        test_acc = (
            pred[test_mask] == y[test_mask]
        ).float().mean().item()

    # Transfer all outputs to CPU immediately.
    return {
        "prob": prob.detach().cpu().float(),
        "pred": pred.detach().cpu().long(),
        "test_acc": test_acc,
        "best_epoch": best_epoch
    }


# ============================================================
# 7. Evaluate probability fusion
# CPU implementation.
# ============================================================

def evaluate_fusion(
    center_prob,
    neighbor_prob,
    true_labels,
    lambdas
):

    center_prob = center_prob.cpu()
    neighbor_prob = neighbor_prob.cpu()
    true_labels = true_labels.cpu()

    center_pred = center_prob.argmax(dim=1)

    center_correct = (
        center_pred == true_labels
    )

    results = []

    for lam in lambdas:

        fused_prob = (
            (1.0 - lam) * center_prob
            + lam * neighbor_prob
        )

        fused_pred = fused_prob.argmax(dim=1)

        fused_correct = (
            fused_pred == true_labels
        )

        improved = (
            (~center_correct) & fused_correct
        )

        harmed = (
            center_correct & (~fused_correct)
        )

        unchanged_correct = (
            center_correct & fused_correct
        )

        unchanged_wrong = (
            (~center_correct) & (~fused_correct)
        )

        results.append({
            "lambda": lam,
            "fusion_accuracy": fused_correct.float().mean().item(),
            "center_accuracy": center_correct.float().mean().item(),
            "improved_count": int(improved.sum().item()),
            "harmed_count": int(harmed.sum().item()),
            "unchanged_correct_count": int(
                unchanged_correct.sum().item()
            ),
            "unchanged_wrong_count": int(
                unchanged_wrong.sum().item()
            )
        })

    return results


# ============================================================
# 8. Safe Spearman correlation
# ============================================================

def safe_spearman(a, b):

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if len(a) < 3:
        return np.nan, np.nan

    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan, np.nan

    rho, p = spearmanr(a, b)

    if not np.isfinite(rho):
        return np.nan, np.nan

    return float(rho), float(p)


# ============================================================
# 9. Main experiment
# ============================================================

node_records = []
correlation_records = []
quartile_records = []
fusion_records = []
accuracy_records = []

for dataset_name in DATASETS:

    print("\n" + "=" * 70)
    print("DATASET:", dataset_name)
    print("=" * 70)

    dataset = Planetoid(
        root=f"/content/CS_GAT_data/{dataset_name}",
        name=dataset_name
    )

    data = dataset[0]

    # Make graph undirected and remove self-loops.
    edge_index = to_undirected(data.edge_index)
    edge_index, _ = remove_self_loops(edge_index)

    data.edge_index = edge_index.contiguous()

    num_nodes = data.num_nodes

    # Basic data validation.
    assert data.x.size(0) == num_nodes
    assert data.y.size(0) == num_nodes

    assert data.edge_index.min().item() >= 0
    assert data.edge_index.max().item() < num_nodes

    assert data.train_mask.numel() == num_nodes
    assert data.val_mask.numel() == num_nodes
    assert data.test_mask.numel() == num_nodes

    print(
        "Nodes:", num_nodes,
        "| Features:", data.num_features,
        "| Classes:", dataset.num_classes,
        "| Undirected edges:", data.edge_index.size(1) // 2
    )

    # Keep diagnostic data on CPU.
    cpu_edge_index = data.edge_index.cpu().long()
    cpu_y = data.y.cpu().long()
    cpu_test_mask = data.test_mask.cpu().bool()

    for seed in SEEDS:

        print("\nSeed:", seed)

        result = train_gat(data, seed)

        # Everything from this point is CPU-based.
        prob = result["prob"].cpu()
        pred = result["pred"].cpu()

        test_indices = torch.where(cpu_test_mask)[0]

        test_prob = prob[test_indices]
        test_pred = pred[test_indices]
        test_y = cpu_y[test_indices]

        own_correct = test_pred == test_y
        own_error = (~own_correct).float()

        # Neighbor statistics are calculated on CPU.
        stats = calculate_neighbor_statistics(
            prob,
            cpu_edge_index
        )

        neighbor_prob = stats["neighbor_mean_prob"][test_indices]
        valid_neighbor = stats["valid_neighbor"][test_indices]

        neighbor_pred = neighbor_prob.argmax(dim=1)
        neighbor_correct = neighbor_pred == test_y

        valid_indices = torch.where(valid_neighbor)[0]

        if len(valid_indices) == 0:
            print("No valid test nodes with neighbors.")
            continue

        test_entropy = normalized_entropy(test_prob)

        test_neighbor_entropy = (
            stats["mean_neighbor_entropy"][test_indices]
        )

        test_disagreement = (
            stats["neighbor_disagreement"][test_indices]
        )

        test_center_neighbor_js = (
            stats["center_neighbor_js"][test_indices]
        )

        test_degree = stats["degree"][test_indices]

        idx = valid_indices

        e = own_error[idx]
        d = test_disagreement[idx]
        cjs = test_center_neighbor_js[idx]
        ent = test_entropy[idx]
        nent = test_neighbor_entropy[idx]

        # Correlations with node classification errors.
        seed_correlations = {}

        for feature_name, values in [
            ("neighbor_disagreement", d),
            ("center_neighbor_js", cjs),
            ("center_entropy", ent[idx]),
            ("mean_neighbor_entropy", nent)
        ]:

            rho, p_value = safe_spearman(
                values.numpy(),
                e.numpy()
            )

            seed_correlations[feature_name] = rho

            correlation_records.append({
                "dataset": dataset_name,
                "seed": seed,
                "feature": feature_name,
                "spearman_rho": rho,
                "p_value": p_value,
                "sample_size": len(idx)
            })

        # Save node-level records.
        for local_i, global_i in enumerate(test_indices.tolist()):

            node_records.append({

                "dataset": dataset_name,
                "seed": seed,
                "node_id": int(global_i),

                "true_label": int(cpu_y[global_i].item()),
                "predicted_label": int(pred[global_i].item()),

                "own_correct": int(
                    own_correct[local_i].item()
                ),

                "own_error": int(
                    own_error[local_i].item()
                ),

                "center_entropy": float(
                    test_entropy[local_i].item()
                ),

                "mean_neighbor_entropy": float(
                    test_neighbor_entropy[local_i].item()
                ),

                "neighbor_disagreement": float(
                    test_disagreement[local_i].item()
                ),

                "center_neighbor_js": float(
                    test_center_neighbor_js[local_i].item()
                ),

                "degree": int(
                    test_degree[local_i].item()
                ),

                "neighbor_only_correct": int(
                    neighbor_correct[local_i].item()
                ),

                "has_neighbor": int(
                    valid_neighbor[local_i].item()
                )
            })

        # Disagreement quartiles.
        disagreement_np = d.numpy()
        error_np = e.numpy()

        quartile = pd.qcut(
            pd.Series(disagreement_np).rank(method="first"),
            q=4,
            labels=["Q1_low", "Q2", "Q3", "Q4_high"]
        )

        quartile_df = pd.DataFrame({
            "group": quartile,
            "error": error_np
        })

        for group_name, group in quartile_df.groupby(
            "group",
            observed=False
        ):

            quartile_records.append({

                "dataset": dataset_name,
                "seed": seed,
                "disagreement_group": str(group_name),

                "mean_error_rate": (
                    group["error"].mean()
                    if len(group) > 0 else np.nan
                ),

                "count": len(group)
            })

        # Fusion experiment.
        fusion_results = evaluate_fusion(
            test_prob[idx],
            neighbor_prob[idx],
            test_y[idx],
            FUSION_LAMBDAS
        )

        for item in fusion_results:

            fusion_records.append({
                "dataset": dataset_name,
                "seed": seed,
                **item
            })

        # Dataset baseline.
        accuracy_records.append({

            "dataset": dataset_name,
            "seed": seed,

            "test_accuracy": result["test_acc"],
            "best_epoch": result["best_epoch"],

            "test_nodes": int(cpu_test_mask.sum().item()),
            "valid_test_nodes": len(idx)
        })

        print("Best epoch:", result["best_epoch"])
        print("Test accuracy:", round(result["test_acc"], 4))

        print(
            "Neighbor disagreement/error correlation:",
            seed_correlations["neighbor_disagreement"]
        )

        print(
            "Center-neighbor JS/error correlation:",
            seed_correlations["center_neighbor_js"]
        )

        print("Fusion results:")

        for item in fusion_results:

            print(
                "  lambda =", item["lambda"],
                "| fusion acc =", round(
                    item["fusion_accuracy"], 4
                ),
                "| improved =", item["improved_count"],
                "| harmed =", item["harmed_count"]
            )


# ============================================================
# 10. Save results
# ============================================================

node_df = pd.DataFrame(node_records)
corr_df = pd.DataFrame(correlation_records)
quartile_df = pd.DataFrame(quartile_records)
fusion_df = pd.DataFrame(fusion_records)
accuracy_df = pd.DataFrame(accuracy_records)

files_to_save = {
    "node_level_results.csv": node_df,
    "correlation_results.csv": corr_df,
    "disagreement_quartile_results.csv": quartile_df,
    "fusion_results.csv": fusion_df,
    "gat_accuracy_results.csv": accuracy_df
}

for filename, df in files_to_save.items():

    path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print("Saved:", path)


# ============================================================
# 11. Summary tables
# ============================================================

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

if not accuracy_df.empty:

    print("\nGAT accuracy:")
    print(
        accuracy_df.groupby("dataset")["test_accuracy"]
        .agg(["mean", "std"])
    )

if not corr_df.empty:

    print("\nCorrelation results:")
    print(
        corr_df.groupby(
            ["dataset", "feature"]
        )["spearman_rho"].agg(["mean", "std"])
    )

if not quartile_df.empty:

    print("\nDisagreement quartiles:")
    print(
        quartile_df.groupby(
            ["dataset", "disagreement_group"],
            observed=False
        )["mean_error_rate"].mean()
    )

if not fusion_df.empty:

    print("\nFusion results:")
    print(
        fusion_df.groupby(
            ["dataset", "lambda"]
        )[[
            "center_accuracy",
            "fusion_accuracy",
            "improved_count",
            "harmed_count"
        ]].mean()
    )


# ============================================================
# 12. Package ZIP
# ============================================================

zip_path = os.path.join(
    OUTPUT_DIR,
    "Neighbor_Conflict_Diagnostic_Results.zip"
)

with zipfile.ZipFile(
    zip_path,
    "w",
    zipfile.ZIP_DEFLATED
) as zf:

    for filename in files_to_save:

        file_path = os.path.join(
            OUTPUT_DIR,
            filename
        )

        zf.write(
            file_path,
            arcname=filename
        )

print("\n" + "=" * 70)
print("EXPERIMENT COMPLETED")
print("=" * 70)

print("Result directory:", OUTPUT_DIR)
print("ZIP file:", zip_path)

# Colab download
from google.colab import files
files.download(zip_path)



import os

THREADS = int(os.environ.get("GNN_CPU_THREADS", str(min(2, os.cpu_count() or 1))))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(THREADS))

import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from torch_geometric.utils import softmax, scatter

# ====== 实验配置 ======
DATASETS = ["Cora", "CiteSeer", "PubMed"]

SEED_MAP = {
    "Cora":     [209, 216, 225, 293, 593],
    "CiteSeer": [203, 360, 424, 493, 666],
    "PubMed":   [62, 125, 272, 627, 784],
}

THRESHOLD = 0.8            # 阈值模式使用
SELECT_MODE = "threshold"  # "threshold" 或 "ratio"
SELECT_RATIO = 0.30        # ratio 模式下筛选比例，建议先跑 full 阈值模式记录实际比例

# variant: (use_centering, use_relative)
VARIANTS = {
    "full":           (True,  True),   # 中心化 + 相对相似度差
    "centering_only": (True,  False),  # 只中心化，去掉相对差
    "relative_only":  (False, True),   # 只相对差，去掉中心化
    "none":           (False, False),  # 两个都去掉：原始原型 + 绝对相似度
}
# =====================

HIDDEN = {"Cora": 32, "CiteSeer": 32, "PubMed": 16}
LABEL_HIDDEN = {"Cora": 16, "CiteSeer": 16, "PubMed": 8}
LR_MAP = {"Cora": 0.005, "CiteSeer": 0.005, "PubMed": 0.05}

DROPOUT = 0.5
WEIGHT_DECAY = 5e-4
PRETRAIN_EPOCHS = 200
SELF_TRAIN_EPOCHS = 600
PATIENCE = 100
VALIDATE_EVERY = 5

ALPHA = 0.5
BETA = 0.5
TEMPERATURE = 0.1
LAMBDA_U = 1.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path.cwd() / "ta_slgat_ablation_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def acc(logits, y, mask):
    if not mask.any():
        return 0.0
    return float((logits[mask].argmax(-1) == y[mask]).float().mean().item())


def macro_f1(logits, y, mask, classes):
    pred = logits[mask].argmax(-1).detach().cpu()
    true = y[mask].detach().cpu()
    values = []
    for c in range(classes):
        tp = int(((pred == c) & (true == c)).sum())
        fp = int(((pred == c) & (true != c)).sum())
        fn = int(((pred != c) & (true == c)).sum())
        den = 2 * tp + fp + fn
        values.append(2 * tp / den if den else 0.0)
    return float(np.mean(values))


def clone_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def validate_now(epoch, max_epochs):
    return epoch == 0 or (epoch + 1) % VALIDATE_EVERY == 0 or epoch + 1 == max_epochs


def data_root():
    env_root = os.environ.get("GNN_DATA_ROOT")
    root = Path(env_root) if env_root else (Path.cwd() / "data")
    root.mkdir(parents=True, exist_ok=True)
    return root


def load_data(root, name):
    return Planetoid(root=str(root), name=name)[0].to(DEVICE)


def prepare_graph(data):
    n = data.num_nodes
    data.self_loop_ids = torch.arange(n, device=data.edge_index.device)
    classes = int(data.y.max().item()) + 1
    data.onehot = F.one_hot(data.y, num_classes=classes).to(data.x.dtype)
    data.class_train_masks = [data.train_mask & (data.y == c) for c in range(classes)]
    return data


# ============================================================
# 模型结构
# ============================================================
class LabelGuidedAttention(nn.Module):
    def __init__(self, in_dim, label_dim, out_dim, dropout):
        super().__init__()
        self.dropout = dropout
        self.x_proj = nn.Linear(in_dim, out_dim, bias=False)
        self.g_proj = nn.Linear(label_dim, out_dim, bias=False)
        self.att = nn.Parameter(torch.empty(2 * out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))

        nn.init.xavier_uniform_(self.x_proj.weight)
        nn.init.xavier_uniform_(self.g_proj.weight)
        nn.init.xavier_uniform_(self.att.view(1, -1))

    def forward(self, x, label_repr, edge_index):
        src, dst = edge_index
        h, g = self.x_proj(x), self.g_proj(label_repr)
        score = (g[dst] * self.att[:g.size(-1)]).sum(-1)
        score = score + (h[src] * self.att[g.size(-1):]).sum(-1)
        alpha = softmax(F.leaky_relu(score, 0.2), dst, num_nodes=x.size(0))
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        out = scatter(
            alpha.unsqueeze(-1) * h[src],
            dst,
            dim=0,
            dim_size=x.size(0),
            reduce="sum"
        )
        return out + self.bias


class SLGAT(nn.Module):
    def __init__(self, in_dim, hidden, label_hidden, classes, dropout):
        super().__init__()
        self.dropout = dropout
        self.gcn1 = GCNConv(in_dim, hidden)
        self.gcn2 = GCNConv(hidden, classes)
        self.lc1 = GCNConv(classes, label_hidden)
        self.lc2 = GCNConv(label_hidden, label_hidden)
        self.att1 = LabelGuidedAttention(in_dim, label_hidden, hidden, dropout)
        self.att2 = LabelGuidedAttention(hidden, label_hidden, classes, dropout)

    def forward(self, x, edge_index):
        z = F.dropout(x, p=self.dropout, training=self.training)
        z = F.relu(self.gcn1(z, edge_index))
        z = F.dropout(z, p=self.dropout, training=self.training)
        gcn_logits = self.gcn2(z, edge_index)

        label_repr = F.relu(self.lc1(F.softmax(gcn_logits, -1), edge_index))
        label_repr = F.dropout(label_repr, p=self.dropout, training=self.training)
        label_repr = self.lc2(label_repr, edge_index)

        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.elu(self.att1(h, label_repr, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        att_logits = self.att2(h, label_repr, edge_index)

        return 0.5 * (gcn_logits + att_logits)


# ============================================================
# 拓扑打分
# ============================================================
def build_neighbor_dist(data, probs, num_classes):
    src, dst = data.edge_index
    label_signal = probs.detach().clone()
    true_onehot = F.one_hot(data.y, num_classes=num_classes).to(dtype=probs.dtype)
    label_signal[data.train_mask] = true_onehot[data.train_mask]

    ids = data.self_loop_ids
    src_all = torch.cat([src, ids])
    dst_all = torch.cat([dst, ids])

    sums = scatter(
        label_signal[src_all],
        dst_all,
        dim=0,
        dim_size=data.num_nodes,
        reduce="sum"
    )
    counts = scatter(
        torch.ones(dst_all.numel(), device=probs.device, dtype=probs.dtype),
        dst_all,
        dim=0,
        dim_size=data.num_nodes,
        reduce="sum"
    ).clamp_min(1.0)
    return sums / counts.unsqueeze(-1)


def topology_scores_full(data, probs, alpha, beta,
                         use_centering=True, use_relative=True):
    num_classes = data.onehot.size(-1)
    neighbor_dist = build_neighbor_dist(data, probs, num_classes)

    prototypes = torch.zeros(
        num_classes, num_classes,
        device=probs.device, dtype=probs.dtype
    )
    for c in range(num_classes):
        class_mask = data.train_mask & (data.y == c)
        if class_mask.any():
            prototypes[c] = neighbor_dist[class_mask].mean(dim=0)
        else:
            prototypes[c] = F.one_hot(
                torch.tensor(c, device=probs.device),
                num_classes=num_classes
            ).to(dtype=probs.dtype)

    if use_centering:
        p_bar = prototypes.mean(dim=0, keepdim=True)
        prototypes_eval = prototypes - p_bar
    else:
        prototypes_eval = prototypes

    node_pattern = F.normalize(neighbor_dist, p=2, dim=-1)
    proto_norm = F.normalize(prototypes_eval, p=2, dim=-1)
    cos_all = node_pattern @ proto_norm.T

    confidence, predicted = probs.max(dim=-1)
    pred_cos = cos_all.gather(1, predicted.unsqueeze(1)).squeeze(1)

    if use_relative:
        mask_other = torch.ones_like(cos_all, dtype=torch.bool)
        mask_other.scatter_(1, predicted.unsqueeze(1), False)
        other_max = cos_all.masked_fill(~mask_other, -1e9).max(dim=1).values
        topo = (pred_cos - other_max + 2.0) / 4.0
    else:
        topo = (pred_cos + 1.0) / 2.0

    topo = topo.clamp(0.0, 1.0)
    return alpha * confidence + beta * topo


def select_pseudo_nodes(fused, unlabeled_mask):
    if SELECT_MODE == "threshold":
        return unlabeled_mask & (fused >= THRESHOLD)

    idx = torch.nonzero(unlabeled_mask, as_tuple=False).squeeze(1)
    k = int(round(SELECT_RATIO * idx.numel()))

    if k <= 0:
        return torch.zeros_like(unlabeled_mask)
    if k >= idx.numel():
        return unlabeled_mask.clone()

    order = torch.argsort(fused[idx], descending=True)
    sel_idx = idx[order[:k]]
    selected = torch.zeros_like(unlabeled_mask)
    selected[sel_idx] = True
    return selected


# ============================================================
# 训练
# ============================================================
def train_ta_slgat(data, seed, hidden, label_hidden, lr,
                   variant, use_centering, use_relative):
    set_seed(seed)
    classes = int(data.y.max().item()) + 1
    model = SLGAT(
        data.num_features, hidden, label_hidden, classes, DROPOUT
    ).to(DEVICE)
    opt = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY
    )
    start = time.perf_counter()

    # 阶段一：监督预训练
    best_val = -1.0
    best_state = None
    best_epoch = 0
    wait = 0

    for epoch in range(PRETRAIN_EPOCHS):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(data.x, data.edge_index)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()

        if validate_now(epoch, PRETRAIN_EPOCHS):
            model.eval()
            with torch.inference_mode():
                val = acc(model(data.x, data.edge_index), data.y, data.val_mask)
            if val > best_val:
                best_val = val
                best_state = clone_state(model)
                best_epoch = epoch + 1
                wait = 0
            else:
                wait += VALIDATE_EVERY

        if wait >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("预训练失败：没有保存最佳参数")

    model.load_state_dict(best_state)
    pretrain_actual_epochs = epoch + 1

    # 阶段二：自训练与伪标签筛选
    best_val = -1.0
    best_state = clone_state(model)
    best_epoch = 0
    wait = 0
    best_selected_count = 0
    best_selected_ratio = 0.0

    for epoch in range(SELF_TRAIN_EPOCHS):
        model.eval()
        with torch.no_grad():
            logits_unlabeled = model(data.x, data.edge_index)
            probs = F.softmax(logits_unlabeled, -1)

            fused = topology_scores_full(
                data,
                probs,
                ALPHA,
                BETA,
                use_centering=use_centering,
                use_relative=use_relative
            )

            unlabeled_mask = ~data.train_mask
            selected = select_pseudo_nodes(fused, unlabeled_mask)
            selected_count = int(selected.sum().item())
            selected_ratio = selected_count / max(1, int(unlabeled_mask.sum().item()))

            targets = F.softmax(logits_unlabeled / TEMPERATURE, -1)

        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(data.x, data.edge_index)

        loss_sup = F.cross_entropy(
            logits[data.train_mask],
            data.y[data.train_mask]
        )

        if selected.any():
            loss_unsup = -(
                targets[selected] * F.log_softmax(logits[selected], -1)
            ).sum(-1).mean()
        else:
            loss_unsup = logits.sum() * 0.0

        (loss_sup + LAMBDA_U * loss_unsup).backward()
        opt.step()

        if validate_now(epoch, SELF_TRAIN_EPOCHS):
            model.eval()
            with torch.inference_mode():
                val = acc(model(data.x, data.edge_index), data.y, data.val_mask)

            if val > best_val:
                best_val = val
                best_state = clone_state(model)
                wait = 0
                best_epoch = pretrain_actual_epochs + epoch + 1
                best_selected_count = selected_count
                best_selected_ratio = selected_ratio
            else:
                wait += VALIDATE_EVERY

        if wait >= PATIENCE:
            break

    model.load_state_dict(best_state)
    model.eval()

    with torch.inference_mode():
        test_logits = model(data.x, data.edge_index)
        test_acc = acc(test_logits, data.y, data.test_mask)
        test_f1 = macro_f1(
            test_logits, data.y, data.test_mask, classes
        )

    return dict(
        val_acc=best_val,
        test_acc=test_acc,
        test_macro_f1=test_f1,
        best_epoch=best_epoch,
        elapsed_sec=time.perf_counter() - start,
        selected_pseudo_nodes=best_selected_count,
        selected_ratio=best_selected_ratio,
        variant=variant
    )


def save_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    print("=" * 92)
    print("TA-SLGAT Ablation Experiment")
    print(f"SELECT_MODE={SELECT_MODE}, THRESHOLD={THRESHOLD}, SELECT_RATIO={SELECT_RATIO}")
    print(f"VARIANTS={VARIANTS}")
    print(f"SEED_MAP={SEED_MAP}")
    print(f"LR_MAP={LR_MAP}; pseudo tau={TEMPERATURE}; alpha={ALPHA}, beta={BETA}")
    print(f"Device={DEVICE}; output={OUT_DIR.resolve()}")
    print("=" * 92)

    root = data_root()
    all_rows = []

    for name in DATASETS:
        data = prepare_graph(load_data(root, name))
        hidden = HIDDEN[name]
        label_hidden = LABEL_HIDDEN[name]
        lr = LR_MAP[name]
        classes = int(data.y.max().item()) + 1
        current_seeds = SEED_MAP[name]

        print(
            f"\n{'#' * 92}\n"
            f"{name}: nodes={data.num_nodes}, features={data.num_features}, "
            f"classes={classes}, lr={lr}, "
            f"train/val/test={int(data.train_mask.sum())}/"
            f"{int(data.val_mask.sum())}/{int(data.test_mask.sum())}"
        )
        print(f"Seeds: {current_seeds}")

        for variant, (use_centering, use_relative) in VARIANTS.items():
            print(f"\n========== {name} | {variant} ==========")
            for seed in current_seeds:
                print(f"\n--- {name} {variant} seed={seed} ---")

                r = train_ta_slgat(
                    data,
                    seed,
                    hidden,
                    label_hidden,
                    lr,
                    variant,
                    use_centering,
                    use_relative
                )
                r.update(dataset=name, seed=seed, model=variant)
                all_rows.append(r)

                print(
                    f"{variant} val={r['val_acc']:.4f} "
                    f"test_acc={r['test_acc']:.4f} "
                    f"macro_f1={r['test_macro_f1']:.4f} "
                    f"pseudo_nodes={r['selected_pseudo_nodes']} "
                    f"ratio={r['selected_ratio']:.4f} "
                    f"epoch={r['best_epoch']} "
                    f"time={r['elapsed_sec']:.1f}s"
                )

                save_csv(
                    OUT_DIR / "results_per_seed.csv",
                    all_rows,
                    [
                        "dataset",
                        "seed",
                        "model",
                        "val_acc",
                        "test_acc",
                        "test_macro_f1",
                        "best_epoch",
                        "elapsed_sec",
                        "selected_pseudo_nodes",
                        "selected_ratio"
                    ]
                )

    # 汇总
    summary = []
    print("\n" + "=" * 92)
    print("FINAL SUMMARY (mean +/- sample std)")
    print("=" * 92)

    for name in DATASETS:
        for variant in VARIANTS:
            g = [
                r for r in all_rows
                if r["dataset"] == name and r["model"] == variant
            ]
            if not g:
                continue

            row = {
                "dataset": name,
                "model": variant,
                "n_seeds": len(g)
            }

            for metric in [
                "val_acc",
                "test_acc",
                "test_macro_f1",
                "elapsed_sec",
                "selected_ratio"
            ]:
                vals = np.array([float(r[metric]) for r in g])
                row[metric + "_mean"] = float(vals.mean())
                row[metric + "_std"] = (
                    float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                )

            summary.append(row)
            print(
                f"{name:8s} {variant:15s} "
                f"Acc={row['test_acc_mean']:.4f}+/-{row['test_acc_std']:.4f} "
                f"F1={row['test_macro_f1_mean']:.4f}+/-{row['test_macro_f1_std']:.4f} "
                f"ratio={row['selected_ratio_mean']:.4f}"
            )

    save_csv(
        OUT_DIR / "summary_mean_std.csv",
        summary,
        [
            "dataset",
            "model",
            "n_seeds",
            "val_acc_mean",
            "val_acc_std",
            "test_acc_mean",
            "test_acc_std",
            "test_macro_f1_mean",
            "test_macro_f1_std",
            "elapsed_sec_mean",
            "elapsed_sec_std",
            "selected_ratio_mean",
            "selected_ratio_std"
        ]
    )

    print(f"\n逐 seed 结果：{(OUT_DIR / 'results_per_seed.csv').resolve()}")
    print(f"汇总结果：   {(OUT_DIR / 'summary_mean_std.csv').resolve()}")


if __name__ == "__main__":
    main()

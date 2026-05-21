"""Plotting utilities for connectivity classification experiments.

Import from the notebook with autoreload so edits take effect without a kernel
restart:

    %load_ext autoreload
    %autoreload 2
    from plots import plot_loss_curve, plot_accuracy_curves, plot_predictions, \
        plot_summary, plot_variance, save_plot
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from data_types import Dataset, Graph
from exp_utils import ExperimentSummary, TestRunResult, TrainingRunResult
from training import TrainingConfig


# ---------------------------------------------------------------------------
# Single-run diagnostics
# ---------------------------------------------------------------------------

def plot_loss_curve(train_result: TrainingRunResult, ax=None):
    """Training MSE loss vs epoch (log scale)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))

    losses = train_result.loss_history
    epochs = np.arange(1, len(losses) + 1)

    ax.plot(epochs, losses, color="C0")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.set_yscale("log")
    ax.set_title(f"Training loss — {train_result.config.dataset_name} / {train_result.run_id}")
    ax.grid(True, alpha=0.3)
    return ax


def plot_accuracy_curves(
    train_result: TrainingRunResult,
    test_result: TestRunResult | None = None,
    ax=None,
):
    """Per-epoch train accuracy curve + final test accuracy as a horizontal dashed line.

    Test accuracy is evaluated once after training (not per epoch), so it is
    shown as a single reference line rather than a matching curve.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))

    train_acc = train_result.train_accuracy_history
    epochs = np.arange(1, len(train_acc) + 1)

    ax.plot(epochs, train_acc, label="Train", color="C0")

    if test_result is not None:
        ax.axhline(
            test_result.accuracy,
            color="C1", linestyle="--",
            label=f"Test (final): {test_result.accuracy:.3f}",
        )

    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5, label="Random baseline")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"Accuracy — {train_result.config.dataset_name} / {train_result.run_id}")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    return ax


def plot_predictions(
    train_result: TrainingRunResult,
    test_data: Dataset,
    ax=None,
):
    """Scatter of final ŷ vs true label on the provided test dataset."""
    from circuit import ConnectivityCircuit
    import torch

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))

    assert isinstance(train_result.config.training_config, TrainingConfig)
    circuit = ConnectivityCircuit(
        train_result.config.training_config.into_circuit_spec()
    )
    params = {k: torch.as_tensor(v) for k, v in train_result.final_params.items()}

    y_hats, labels = [], []
    for g in test_data.graphs:
        y_hats.append(circuit.predict_value(params, g.edges))
        labels.append(g.label)

    y_hats = np.array(y_hats)
    labels = np.array(labels)

    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.1, 0.1, size=len(labels))
    ax.scatter(labels + jitter, y_hats, alpha=0.6, s=20)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5, label="Decision boundary")
    ax.axvline(0, color="lightgray", linestyle=":", alpha=0.3)
    ax.set_xlabel("True label")
    ax.set_ylabel("Predicted ŷ = a⟨O⟩ + b")
    ax.set_xticks([-1, +1])
    ax.set_xticklabels(["−1\n(connected)", "+1\n(disconnected)"])
    ax.set_title(f"Predictions — {test_data.name}")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    return ax


def plot_summary(
    train_result: TrainingRunResult,
    test_result: TestRunResult | None,
    test_data: Dataset,
):
    """Combined diagnostic: loss curve, accuracy curve, prediction scatter."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    plot_loss_curve(train_result, ax=axes[0])
    plot_accuracy_curves(train_result, test_result, ax=axes[1])
    plot_predictions(train_result, test_data, ax=axes[2])
    fig.suptitle(
        f"Experiment {train_result.experiment_id} / run {train_result.run_id}",
        fontsize=12,
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Variance analysis (multi-seed runs)
# ---------------------------------------------------------------------------

def plot_variance(
    train_results: list[TrainingRunResult],
    test_results: list[TestRunResult],
):
    """Three-panel variance summary for repeated same-config runs with different seeds.

    Left:   loss curves per seed (faint) + mean ± std band
    Middle: train accuracy curves per seed + mean ± std band
    Right:  final test accuracy per seed as a dot plot with mean ± std
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    n_epochs = len(train_results[0].loss_history)
    epochs = np.arange(1, n_epochs + 1)

    all_losses = np.array([r.loss_history for r in train_results])
    all_train_accs = np.array([r.train_accuracy_history for r in train_results])
    test_accs = np.array([r.accuracy for r in test_results])
    n_seeds = len(test_accs)

    # --- Left: loss curves ---
    ax = axes[0]
    for losses in all_losses:
        ax.plot(epochs, losses, color="C0", alpha=0.2, linewidth=0.8)
    mean_loss = all_losses.mean(axis=0)
    std_loss  = all_losses.std(axis=0)
    ax.plot(epochs, mean_loss, color="C0", linewidth=2, label="Mean")
    ax.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss, alpha=0.2, color="C0")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.set_title(f"Training loss ({n_seeds} seeds)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Middle: train accuracy curves ---
    ax = axes[1]
    for accs in all_train_accs:
        ax.plot(epochs, accs, color="C0", alpha=0.2, linewidth=0.8)
    mean_acc = all_train_accs.mean(axis=0)
    std_acc  = all_train_accs.std(axis=0)
    ax.plot(epochs, mean_acc, color="C0", linewidth=2, label="Mean")
    ax.fill_between(epochs, mean_acc - std_acc, mean_acc + std_acc, alpha=0.2, color="C0")
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5, label="Random baseline")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Train accuracy ({n_seeds} seeds)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Right: final test accuracy per seed ---
    ax = axes[2]
    seeds = np.arange(n_seeds)
    ax.scatter(seeds, test_accs, color="C1", zorder=3, s=60)
    mean_test = test_accs.mean()
    std_test  = test_accs.std()
    ax.axhline(
        mean_test, color="C1", linestyle="--", linewidth=1.5,
        label=f"Mean: {mean_test:.3f} ± {std_test:.3f}",
    )
    ax.fill_between(
        [-0.5, n_seeds - 0.5],
        mean_test - std_test, mean_test + std_test,
        alpha=0.15, color="C1",
    )
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5, label="Random baseline")
    ax.set_xticks(seeds)
    ax.set_xticklabels([f"s{i}" for i in seeds], rotation=45, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Test accuracy")
    ax.set_title(f"Final test accuracy ({n_seeds} seeds)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    dataset_name = train_results[0].config.dataset_name
    cfg = train_results[0].config.training_config
    assert isinstance(cfg, TrainingConfig)
    fig.suptitle(
        f"{dataset_name}, L={cfg.n_layers}, {cfg.n_epochs} epochs — variance across {n_seeds} seeds",
        fontsize=12,
    )
    fig.tight_layout()
    return fig


def find_outlier_predictions(
    train_result: TrainingRunResult,
    test_data: Dataset,
    n_outliers: int = 5,
    mode: str = "extreme",
) -> list[dict]:
    """Identify graphs with notable predictions in the test set.

    Parameters
    ----------
    n_outliers : how many to return
    mode : "extreme"  -> top-n by |ŷ| (largest magnitude predictions)
           "misclassified" -> only graphs where sign(ŷ) != label, sorted by
                              |ŷ| (most-confident misclassifications first)
           "ambiguous" -> top-n by smallest |ŷ| (closest to decision boundary)

    Returns
    -------
    A list of dicts with keys:
        graph_id      — index into test_data.graphs
        graph         — the Graph object
        y_hat         — model's predicted value
        true_label    — the graph's label (-1 or +1)
        correct       — whether sign(y_hat) matches true_label
    """
    from circuit import ConnectivityCircuit
    import torch

    assert isinstance(train_result.config.training_config, TrainingConfig)
    circuit = ConnectivityCircuit(
        train_result.config.training_config.into_circuit_spec()
    )
    params = {k: torch.as_tensor(v) for k, v in train_result.final_params.items()}

    records = []
    for idx, g in enumerate(test_data.graphs):
        y_hat = float(circuit.predict_value(params, g.edges))
        correct = (y_hat >= 0) == (g.label > 0)  # sign agreement with label
        records.append({
            "graph_id": idx,
            "graph": g,
            "y_hat": y_hat,
            "true_label": g.label,
            "correct": correct,
        })

    if mode == "extreme":
        records.sort(key=lambda r: abs(r["y_hat"]), reverse=True)
    elif mode == "misclassified":
        records = [r for r in records if not r["correct"]]
        records.sort(key=lambda r: abs(r["y_hat"]), reverse=True)
    elif mode == "ambiguous":
        records.sort(key=lambda r: abs(r["y_hat"]))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return records[:n_outliers]


def visualize_graph(
    graph: Graph,
    ax=None,
    title: str | None = None,
    layout: str = "spring",
):
    """Render a Graph using networkx.

    Parameters
    ----------
    layout : "spring", "circular", or "kamada_kawai"
    """
    import networkx as nx

    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4))

    nxg = nx.Graph()
    nxg.add_nodes_from(range(graph.n_nodes))
    nxg.add_edges_from(graph.edges)

    layout_fns = {
        "spring": nx.spring_layout,
        "circular": nx.circular_layout,
        "kamada_kawai": nx.kamada_kawai_layout,
    }
    # circular layout is most readable for small graphs where you want to
    # compare topology across instances; spring is fine for one-offs.
    pos = layout_fns[layout](nxg, seed=0) if layout == "spring" else layout_fns[layout](nxg)

    node_color = "#a8d5e2" if graph.is_connected() else "#f4a3a3"
    nx.draw_networkx_nodes(nxg, pos, ax=ax, node_color=node_color,
                           node_size=400, edgecolors="black", linewidths=1)
    nx.draw_networkx_edges(nxg, pos, ax=ax, width=1.5)
    nx.draw_networkx_labels(nxg, pos, ax=ax, font_size=10)

    label_str = "connected" if graph.is_connected() else "disconnected"
    n_edges = len(graph.edges)
    ax.set_title(title or f"n={graph.n_nodes}, {n_edges} edges, {label_str}")
    ax.set_axis_off()
    return ax


def plot_rq1_accuracy_vs_L(
    df: pd.DataFrame, # DataFrame defined by function exp_utils.load_exp_results_as_df
    trainset: str, # Defines trained models
    plot_train_acc: bool, # Whether to plot train accuracy curve
    testset: str, # Defines test set to evaluate the models on
    ax=None, # Optional axis to plot on for composite figures
):
    """Plot test accuracy vs number of layers for models trained on `trainset`,
    evaluated on `testset` (which may differ from `trainset`).

    Aggregates across seeds: shows mean ± SD curves with each seed's point
    overlaid as a faint scatter. If `plot_train_acc` is True, the train
    accuracy curve (always evaluated on `trainset`) is overlaid in blue.
    """
    # Rows whose training run used `trainset`.
    sub = df[df["trainset_name"] == trainset]
    if sub.empty:
        raise KeyError(f"trainset {trainset!r} not in DataFrame. "
                       f"Available: {sorted(df['trainset_name'].unique().tolist())}")

    # Long-form view: one row per (training_run, test_run) pair.
    long = sub.explode(["testset_name", "test_acc"])
    long = long[long["testset_name"] == testset]
    if long.empty:
        available = sorted({t for tup in sub["testset_name"] for t in tup})
        raise KeyError(f"testset {testset!r} has no test runs for trainset {trainset!r}. "
                       f"Available test sets: {available}")
    long = long.copy()
    long["test_acc"] = long["test_acc"].astype(float)

    test_agg = (long.groupby("n_layers")
                    .agg(mean=("test_acc", "mean"), sd=("test_acc", "std"))
                    .reset_index()
                    .sort_values("n_layers"))

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    if plot_train_acc:
        train_agg = (sub.groupby("n_layers")
                        .agg(mean=("train_acc", "mean"), sd=("train_acc", "std"))
                        .reset_index()
                        .sort_values("n_layers"))
        ax.scatter(sub["n_layers"], sub["train_acc"], color="#1f77b4",
                   alpha=0.25, s=20, zorder=1)
        ax.errorbar(train_agg["n_layers"], train_agg["mean"], yerr=train_agg["sd"],
                    color="#1f77b4", marker="o", capsize=4, linewidth=1.5,
                    label=f"Train ({trainset})", zorder=2)

    ax.scatter(long["n_layers"], long["test_acc"], color="#d62728",
               alpha=0.25, s=20, zorder=1)
    ax.errorbar(test_agg["n_layers"], test_agg["mean"], yerr=test_agg["sd"],
                color="#d62728", marker="s", capsize=4, linewidth=1.5,
                label=f"Test ({testset})", zorder=2)

    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5, label="Random baseline")

    ax.set_xlabel("Number of layers $L$")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Accuracy vs depth — train: {trainset}, test: {testset}")
    ax.set_xticks(sorted(long["n_layers"].unique()))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)

    return ax


def plot_classical_vs_quantum_accuracy(
    df: pd.DataFrame,  # DataFrame defined by function exp_utils.load_exp_results_as_df
    trainset_base: str,  # Defines trained models
    trainset_sizes: list[int],
    testset: int,  # Defines which testset to use
    ax=None,  # Optional axis to plot on for composite figures
):
    """Plot test accuracy vs training set size for models trained on `trainset`,
    evaluated on `testset` (which may differ from `trainset`).
    """
    # Rows whose training run used trainset base.
    sub = df[df["trainset_name"].str.startswith(trainset_base)]
    if sub.empty:
        raise KeyError(
            f"trainset base {trainset_base!r} not in DataFrame. "
            f"Available: {sorted(df['trainset_name'].unique().tolist())}"
        )

    # Long-form view: one row per (training_run, test_run) pair.
    # long = sub.explode(["testset_name", "test_acc"])
    # long = long[long["testset_name"] == testset]
    # if long.empty:
    #     available = sorted({t for tup in sub["testset_name"] for t in tup})
    #     raise KeyError(
    #         f"testset {testset!r} has no test runs for trainset {trainset!r}. "
    #         f"Available test sets: {available}"
    #     )
    # long = long.copy()
    # long["test_acc"] = long["test_acc"].astype(float)

    # Select trainset with index testset
    testset_name = str(sub["testset_name"][0][testset])
    sub["chosen_test_acc"] = sub.apply(lambda row: row["test_acc"][testset], axis=1)

    # Extract trainset size
    sub["trainset_size"] = sub["trainset_name"].str.extract("_(\\d+)$").astype(int)

    # Split into quantum and classical backends
    quantum = sub[sub["backend"] == "quantum"]
    classical = sub[sub["backend"] == "classical"]
    print(classical)

    quantum_agg = (
        quantum.groupby("trainset_size")
        .agg(mean=("chosen_test_acc", "mean"), sd=("chosen_test_acc", "std"))
        .reset_index()
        .sort_values("trainset_size")
    )

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    COL_BLUE = "#1f77b4"
    COL_RED = "#d62728"

    # Scatter quantum results
    ax.scatter(
        quantum["trainset_size"],
        quantum["chosen_test_acc"],
        color=COL_BLUE,
        alpha=0.25,
        s=20,
        zorder=2,
    )

    ax.errorbar(
        quantum_agg["trainset_size"],
        quantum_agg["mean"],
        yerr=quantum_agg["sd"],
        color=COL_BLUE,
        marker="s",
        capsize=4,
        linewidth=1.5,
        label="Quantum",
        zorder=2,
    )

    ax.plot(
        classical["trainset_size"],
        classical["chosen_test_acc"],
        color=COL_RED,
        zorder=100,
        label="Classical",
    )

    # if plot_train_acc:
    #     train_agg = (
    #         sub.groupby("n_layers")
    #         .agg(mean=("train_acc", "mean"), sd=("train_acc", "std"))
    #         .reset_index()
    #         .sort_values("n_layers")
    #     )
    #     ax.scatter(
    #         sub["n_layers"],
    #         sub["train_acc"],
    #         color="#1f77b4",
    #         alpha=0.25,
    #         s=20,
    #         zorder=1,
    #     )
    #     ax.errorbar(
    #         train_agg["n_layers"],
    #         train_agg["mean"],
    #         yerr=train_agg["sd"],
    #         color="#1f77b4",
    #         marker="o",
    #         capsize=4,
    #         linewidth=1.5,
    #         label=f"Train ({trainset})",
    #         zorder=2,
    #     )

    # ax.scatter(
    #     long["n_layers"], long["test_acc"], color="#d62728", alpha=0.25, s=20, zorder=1
    # )

    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5, label="Random baseline")

    ax.set_xlabel("Train samples")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Accuracy vs samples — train: {trainset_base}, test: {testset_name}")
    ax.set_xticks(sorted(sub["trainset_size"].unique()))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)

    return ax


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_plot(
    fig: Figure,
    summary: ExperimentSummary,
    name: str,
    results_dir: str | Path = "../results",
) -> Path:
    """Save fig to <results_dir>/<experiment_id>/plots/<name>.svg.

    The path is fully inferred from summary.experiment_id, so usage is just:
        save_plot(fig, summary, "variance_plot")

    Creates the plots/ subdirectory if it does not exist.
    Returns the path of the saved file.
    """
    path = Path(results_dir) / summary.experiment_id / "plots" / f"{name}.svg"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    return path

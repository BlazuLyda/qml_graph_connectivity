from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from sched import scheduler
from typing import TYPE_CHECKING
import torch
import numpy as np
from tqdm.auto import tqdm

from circuit import AnsatzType, CircuitSpec, ConnectivityCircuit, ReuploadingType
from data_types import Dataset

if TYPE_CHECKING:
    # Forward ref only — avoids a runtime cycle classical -> training -> classical.
    # Lets TrainingResult.config carry either backend's config without classical.py
    # importing training.TrainingResult and training.py importing classical at runtime.
    from classical import ClassicalTrainingConfig


@dataclass(frozen=True)
class LRScheduleConfig:
    """Step decay: multiply lr by `gamma` at each of the listed epochs.
    
    Example: LRScheduleConfig(milestones=(300,), gamma=0.1) drops the lr
    by 10x at epoch 300.
    """
    milestones: tuple[int, ...]
    gamma: float = 0.1


@dataclass(frozen=True)
class TrainingConfig:
    n_qubits: int
    n_layers: int
    ansatz: AnsatzType
    reuploading: ReuploadingType
    n_epochs: int
    learning_rate: float
    seed: int
    # optimizer-specific (Adam):
    beta_1: float = 0.9
    beta_2: float = 0.999
    lr_schedule: LRScheduleConfig | None = None

    def into_circuit_spec(self) -> CircuitSpec:
        return CircuitSpec(
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
            ansatz=self.ansatz,
            reuploading=self.reuploading,
        )


@dataclass(frozen=True)
class TrainingResult:
    config: TrainingConfig | ClassicalTrainingConfig
    final_params: dict[str, np.ndarray]
    # For quantum training the history arrays have shape (n_epochs,). The
    # classical closed-form fit produces a single scalar per metric, so its
    # arrays have shape (1,). Downstream code that needs per-epoch curves
    # should branch on len(loss_history) rather than assume one shape.
    loss_history: np.ndarray
    train_accuracy_history: np.ndarray
    test_accuracy_history: np.ndarray  # zeros if no test set was passed


def _accuracy(circuit: ConnectivityCircuit, params: dict[str, torch.Tensor], graphs: list) -> float:
    """Fraction of graphs where sign(y_hat) matches the label."""
    correct = 0
    for g in graphs:
        # Use sign of y_hat as prediction
        pred = +1 if circuit.predict_value(params, g.edges) > 0 else -1
        if pred == g.label:
            correct += 1
    return correct / len(graphs)


def train(
        config: TrainingConfig, 
        train_data: Dataset,
        test_data: Dataset | None = None,
        show_progress: bool = True,
    ) -> TrainingResult:

    # Initialize circuit and parameters
    circuit = ConnectivityCircuit(spec=config.into_circuit_spec())
    params = circuit.initialize_parameters(config.seed)

    # Build optimizer over only the trainable params
    trainable_params = [p for p in params.values() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=config.learning_rate, betas=(config.beta_1, config.beta_2))

    # Build optional lr scheduler. Stepping it once per epoch produces step decay.
    scheduler = None
    if config.lr_schedule is not None:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=list(config.lr_schedule.milestones),
            gamma=config.lr_schedule.gamma,
        )

    # Statistics through the training process for plotting
    loss_history = np.zeros(config.n_epochs)
    train_acc_history = np.zeros(config.n_epochs)
    test_acc_history = np.zeros(config.n_epochs)

    # Progress bar for training epochs
    epoch_iter = range(config.n_epochs)
    if show_progress:
        epoch_iter = tqdm(epoch_iter, desc="Training", unit="epoch")

    # Training loop
    for epoch in epoch_iter:
        optimizer.zero_grad()

        # Forward pass: compute loss over the batch
        losses = []
        for graph in train_data.graphs:
            y_hat = circuit.predict(params, graph.edges)
            losses.append((y_hat - graph.label) ** 2)
        loss = torch.stack(losses).mean()

        # Backward pass + parameter update
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        # Record statistics for this epoch
        loss_history[epoch] = loss.item()
        train_acc_history[epoch] = _accuracy(circuit, params, train_data.graphs)
        if test_data is not None:
            test_acc_history[epoch] = _accuracy(circuit, params, test_data.graphs)

        # Update the progress bar
        if show_progress:
            postfix = {
                "loss": f"{loss_history[epoch]:.4f}",
                "train_acc": f"{train_acc_history[epoch]:.3f}",
            }
            if test_data is not None:
                postfix["test_acc"] = f"{test_acc_history[epoch]:.3f}"
            epoch_iter.set_postfix(postfix) # type: ignore


    return TrainingResult(
        config=config,
        final_params={k: v.detach().numpy() for k, v in params.items()},
        loss_history=loss_history,
        train_accuracy_history=train_acc_history,
        test_accuracy_history=test_acc_history,
    )

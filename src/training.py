from dataclasses import dataclass
import torch
import numpy as np

from circuit import AnsatzType, CircuitSpec, ConnectivityCircuit, ReuploadingType

@dataclass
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

    def into_circuit_spec(self) -> CircuitSpec:
        return CircuitSpec(
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
            ansatz=self.ansatz,
            reuploading=self.reuploading,
        )


@dataclass
class TrainingResult:
    final_params: dict
    loss_history: np.ndarray            # shape (n_epochs,)
    # train_accuracy_history: np.ndarray  # shape (n_epochs,)
    # val_accuracy_history: np.ndarray | None
    config: TrainingConfig


def train(config: TrainingConfig, train_data):

    # Initialize circuit and parameters
    circuit = ConnectivityCircuit(spec=config.into_circuit_spec())
    params = circuit.initialize_parameters(config.seed)

    # Build optimizer over only the trainable params
    trainable_params = [p for p in params.values() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=config.learning_rate, betas=(config.beta_1, config.beta_2))

    loss_history = np.zeros(config.n_epochs)

    for epoch in range(config.n_epochs):
        optimizer.zero_grad()

        # Forward pass: compute loss over the batch
        losses = []
        for graph in train_data.graphs:
            y_hat = circuit.qnode(params, graph.edges)
            losses.append((y_hat - graph.label) ** 2)
        loss = torch.stack(losses).mean()

        # Backward pass + parameter update
        loss.backward()
        optimizer.step()

        loss_history[epoch] = loss.item()

    return TrainingResult(
        final_params={k: v.detach().numpy() for k, v in params.items()},
        loss_history=loss_history,
        config=config,
    )

from dataclasses import dataclass
import typing
import pennylane as qml
import torch

from data_types import AnsatzType, ReuploadingType, EdgeList

@dataclass(frozen=True)
class CircuitSpec:
    """Static structural parameters of the circuit"""
    n_qubits: int
    n_layers: int
    ansatz: AnsatzType
    reuploading: ReuploadingType

class ConnectivityCircuit:
    """
    Call circuit.predict(params, edges) to get the circuit's prediction y_hat as pyTorch scalar with autograd history.
    Call circuit.predict_value(params, edges) to get the prediction as a plain Python float.
    Call circuit.predict_label(params, edges) to get the prediction as a label int: +1 or -1.
    """

    def __init__(self, spec: CircuitSpec, diff_method: str = "adjoint"):
        self.n_qubits = spec.n_qubits
        self.n_layers = spec.n_layers
        self.ansatz = spec.ansatz
        self.reuploading = spec.reuploading
        self.dev = qml.device("default.qubit", wires=self.n_qubits)
        self.qnode = qml.QNode(self.circuit_fn, self.dev, diff_method=diff_method, interface="torch", cache=True)


    def predict_label(self, params: dict[str, torch.Tensor], edges: EdgeList) -> int:
        """Return the predicted label sign(y_hat) = +-1, with no
        autograd history. Use this for inference (accuracy computation,
        final evaluation, plotting predictions)."""
        return 1 if self.predict_value(params, edges) > 0 else -1


    def predict_value(self, params: dict[str, torch.Tensor], edges: EdgeList) -> float:
        """Return the prediction y_hat as a plain Python float, with no
        autograd history. Use this for inference (accuracy computation,
        final evaluation, plotting predictions)."""
        with torch.no_grad():
            y_hat = self.predict(params, edges)
        return y_hat.item()


    def predict(self, params: dict[str, torch.Tensor], edges: EdgeList) -> torch.Tensor:
        """Forward pass: returns y_hat as a torch scalar with autograd history."""

        z_list = self.qnode(params["theta"], params["gamma"], edges)

        # Readout observable: mean of z values
        o = torch.stack(z_list).mean()

        # Affine scaling to get final prediction y_hat
        return params["a"] * o + params["b"]


    def circuit_fn(self, thetas: torch.Tensor, gammas: torch.Tensor, edges: EdgeList) -> torch.Tensor:

        # Hadamards for ket(plus) initialization
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        # Apply L layers of encoding + variational unitaries
        for j in range(self.n_layers):
            self.encoding_layer(j, gammas, edges)
            self.variational_layer(j, thetas)

        # List of z expectation values for each qubit
        return [qml.expval(qml.Z(wires=i)) for i in range(self.n_qubits)] # type: ignore


    @typing.no_type_check
    def encoding_layer(self, layer_idx: int, gammas: torch.Tensor, edges: EdgeList) -> None:

        gamma = gammas[layer_idx]
        for i, j in edges:
            # Pennylane uses the convention IsingZZ(gamma) = exp(-i gamma Z_i Z_j / 2), so fix by (-2.0 * gamma)
            qml.IsingZZ(-2.0 * gamma, wires=[i, j])

    
    @typing.no_type_check
    def variational_layer(self, layer_idx: int, thetas: torch.Tensor) -> None:

        theta = self.get_theta_for_layer(layer_idx, thetas)
        for q in range(self.n_qubits):
            if self.ansatz == AnsatzType.ONE_AXIS:
                qml.RX(theta[0], wires=q)
            elif self.ansatz == AnsatzType.TWO_AXIS:
                qml.RX(theta[0], wires=q)
                qml.RY(theta[1], wires=q)
            elif self.ansatz == AnsatzType.THREE_AXIS:
                qml.RX(theta[0], wires=q)
                qml.RY(theta[1], wires=q)
                qml.RZ(theta[2], wires=q)


    def get_theta_for_layer(self, layer_idx: int, thetas: torch.Tensor) -> list[torch.Tensor]:
        """Returns a list of thetas for the given layer index, in the order they should be applied."""

        return [thetas[layer_idx, k] for k in range(self.ansatz.thetas_per_layer())]


    def initialize_parameters(self, seed: int) -> dict[str, torch.Tensor]:

        g = torch.Generator().manual_seed(seed)

        # theta has shape (n_layers, thetas_per_layer)
        theta_shape = (self.n_layers, self.ansatz.thetas_per_layer())
        theta = torch.empty(theta_shape).uniform_(-torch.pi, torch.pi, generator=g).requires_grad_(True)

        # gamma has shape (n_layers,). If ReuploadingType is FIXED it's always set to 1.0 for each layer
        gamma = torch.ones(self.n_layers, requires_grad=self.reuploading.has_gamma())

        params: dict[str, torch.Tensor] = {
            "theta": theta,
            "gamma": gamma,
            "a":     torch.tensor(1.0, requires_grad=True),
            "b":     torch.tensor(0.0, requires_grad=True),
        }
        return params


    def print_circuit(self, params: dict[str, torch.Tensor], edges: EdgeList, output_path: str) -> None:
        """Render the circuit to a PNG file for debugging."""
        fig, _ = qml.draw_mpl(self.qnode)(params["theta"], params["gamma"], edges)
        fig.savefig(output_path) # type: ignore

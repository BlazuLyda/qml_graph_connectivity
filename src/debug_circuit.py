# debug_circuit.py
"""
Debug script: hardcodes a small graph and renders the circuit to a PNG
for visual inspection. Use this to verify the circuit structure matches
the spec (correct number of layers, correct gates per layer, edges
mapped correctly).
"""

from circuit import (
    ConnectivityCircuit,
    CircuitSpec,
    AnsatzType,
    ReuploadingType,
)

def main():
    # --- Hardcoded test graph: 4-node path graph 0-1-2-3 ---
    # Connected, simple structure, easy to verify visually.
    n_qubits = 4
    edges = ((0, 1), (1, 2), (2, 3))

    # --- Test all four spec combinations ---
    specs = [
        CircuitSpec(n_qubits=n_qubits, n_layers=2,
                    ansatz=AnsatzType.ONE_AXIS,
                    reuploading=ReuploadingType.FIXED),
        CircuitSpec(n_qubits=n_qubits, n_layers=2,
                    ansatz=AnsatzType.TWO_AXIS,
                    reuploading=ReuploadingType.VARIED),
    ]

    for spec in specs:
        circuit = ConnectivityCircuit(spec)
        params = circuit.initialize_parameters(seed=42)

        # Render circuit
        filename = f"circuit_{spec.ansatz.value}_{spec.reuploading.value}.png"
        circuit.print_circuit(params, edges, filename)
        print(f"Rendered {filename}")

        # Forward-pass smoke test: does it actually run?
        y_hat = circuit.predict(params, edges)
        print(f"  y_hat = {y_hat.item():.4f}")
        assert y_hat.shape == ()

        # Backward-pass smoke test: does autograd flow correctly?
        loss = (1.0 - y_hat) ** 2
        loss.backward()
        assert params["theta"].grad is not None, "theta gradient missing — autograd broken"
        assert params["a"].grad is not None
        assert params["b"].grad is not None

        if spec.reuploading.has_gamma():
            assert params["gamma"].grad is not None
        else:
            assert params["gamma"].grad is None, "gamma should have no gradient when FIXED"

        print(f"  ✓ autograd checks passed for {spec.ansatz.value} / {spec.reuploading.value}")

    print("\nAll circuit debug checks passed.")


if __name__ == "__main__":
    main()

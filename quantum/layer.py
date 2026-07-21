"""Shared PennyLane quantum layer for ELIXIR hybrid policies."""

from __future__ import annotations

import pennylane as qml
import torch
import torch.nn as nn

DEFAULT_N_QUBITS = 4
DEFAULT_N_LAYERS = 3


def build_quantum_circuit(n_qubits: int, n_layers: int):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        for i in range(n_qubits):
            qml.RY(inputs[i], wires=i)
            qml.RZ(inputs[i], wires=i)

        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RX(weights[layer, i, 0], wires=i)
                qml.RY(weights[layer, i, 1], wires=i)
                qml.RZ(weights[layer, i, 2], wires=i)
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i + 1) % n_qubits])

        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


class QuantumLayer(nn.Module):
    """Variational quantum feature map (PennyLane TorchLayer)."""

    def __init__(self, n_qubits: int = DEFAULT_N_QUBITS, n_layers: int = DEFAULT_N_LAYERS):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        circuit = build_quantum_circuit(n_qubits, n_layers)
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = torch.tanh(x[:, : self.n_qubits])
        return torch.stack([self.qlayer(row) for row in x], dim=0)

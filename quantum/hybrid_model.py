# ============================================================
# hybrid_model.py
# ELIXIR Quantum Actor-Critic Network
# Hybrid Classical + Quantum Reinforcement Learning Model
# ============================================================

import torch
import torch.nn as nn
import pennylane as qml


# ------------------------------------------------------------
# QUANTUM CONFIG
# ------------------------------------------------------------
n_qubits = 4
n_layers = 3

dev = qml.device("default.qubit", wires=n_qubits)


# ------------------------------------------------------------
# QUANTUM CIRCUIT
# ------------------------------------------------------------
@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):

    # Data encoding
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)
        qml.RZ(inputs[i], wires=i)

    # Variational layers
    for l in range(n_layers):

        for i in range(n_qubits):
            qml.RX(weights[l, i, 0], wires=i)
            qml.RY(weights[l, i, 1], wires=i)
            qml.RZ(weights[l, i, 2], wires=i)

        # Entanglement pattern
        for i in range(n_qubits):
            qml.CNOT(wires=[i, (i + 1) % n_qubits])

    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]


# ------------------------------------------------------------
# QUANTUM TORCH LAYER
# ------------------------------------------------------------
class QuantumLayer(nn.Module):

    def __init__(self):
        super().__init__()

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}

        self.qlayer = qml.qnn.TorchLayer(
            quantum_circuit,
            weight_shapes
        )

    def forward(self, x):

        # normalize inputs to valid rotation range
        x = torch.tanh(x)

        return self.qlayer(x)


# ============================================================
# HYBRID QUANTUM ACTOR-CRITIC
# ============================================================

class HybridActorCritic(nn.Module):

    def __init__(self, state_dim=5, action_dim=3):
        super().__init__()

        # ----------------------------
        # Classical Encoder
        # ----------------------------
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_qubits)
        )

        # ----------------------------
        # Quantum Feature Extractor
        # ----------------------------
        self.quantum = QuantumLayer()

        # ----------------------------
        # Shared Post-Quantum Layer
        # ----------------------------
        self.shared = nn.Sequential(
            nn.Linear(n_qubits, 64),
            nn.ReLU()
        )

        # ----------------------------
        # Actor Head (Policy)
        # ----------------------------
        self.actor = nn.Linear(64, action_dim)

        # ----------------------------
        # Critic Head (Value Function)
        # ----------------------------
        self.critic = nn.Linear(64, 1)

    # --------------------------------------------------------
    # Forward Pass
    # --------------------------------------------------------
    def forward(self, x):

        # classical feature extraction
        x = self.encoder(x)

        # quantum processing
        q_features = self.quantum(x)

        # shared representation
        shared = self.shared(q_features)

        # outputs
        logits = self.actor(shared)
        value = self.critic(shared)

        return logits, value

    # --------------------------------------------------------
    # Action Sampling
    # --------------------------------------------------------
    def act(self, state):

        logits, value = self.forward(state)

        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()

        return action, dist.log_prob(action), value

    # --------------------------------------------------------
    # Evaluate Actions (for PPO/A2C)
    # --------------------------------------------------------
    def evaluate(self, states, actions):

        logits, values = self.forward(states)

        dist = torch.distributions.Categorical(logits=logits)

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, entropy, values
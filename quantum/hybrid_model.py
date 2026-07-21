# ============================================================
# hybrid_model.py
# ELIXIR Quantum Actor-Critic Network
# Hybrid Classical + Quantum Reinforcement Learning Model
# ============================================================

import torch
import torch.nn as nn

from quantum.layer import QuantumLayer, DEFAULT_N_LAYERS, DEFAULT_N_QUBITS

n_qubits = DEFAULT_N_QUBITS
n_layers = DEFAULT_N_LAYERS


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
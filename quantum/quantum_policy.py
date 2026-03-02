# ============================================================
# ELIXIR HYBRID QUANTUM TRANSFORMER AGENT
# Transformer Belief + Quantum Layer + Distributional RL
# + Bayesian Mortality + Meta Learning
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.distributions import Categorical
from collections import deque
import random
import pennylane as qml

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# QUANTUM CONFIG
# ============================================================

n_qubits = 4
n_layers = 3
dev = qml.device("default.qubit", wires=n_qubits)


@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):

    # Data encoding
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)
        qml.RZ(inputs[i], wires=i)

    # Variational layers
    for layer in range(n_layers):

        for i in range(n_qubits):
            qml.RX(weights[layer, i, 0], wires=i)
            qml.RY(weights[layer, i, 1], wires=i)
            qml.RZ(weights[layer, i, 2], wires=i)

        for i in range(n_qubits):
            qml.CNOT(wires=[i, (i + 1) % n_qubits])

    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]


class QuantumLayer(nn.Module):

    def __init__(self):
        super().__init__()
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)

    def forward(self, x):
        x = torch.tanh(x[:, :n_qubits])
        return self.qlayer(x)


# ============================================================
# TRANSFORMER BELIEF
# ============================================================

class BeliefTransformer(nn.Module):

    def __init__(self, state_dim, d_model=128):
        super().__init__()

        self.input_proj = nn.Linear(state_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=256,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

    def forward(self, seq):
        x = self.input_proj(seq)
        x = self.transformer(x)
        return x[:, -1, :]


# ============================================================
# POLICY NETWORK
# ============================================================

class PolicyNetwork(nn.Module):

    def __init__(self, belief_dim, action_dim, meta_dim=3):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(belief_dim + n_qubits + meta_dim, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )

    def forward(self, belief, quantum_feat, meta):
        x = torch.cat([belief, quantum_feat, meta], dim=-1)
        logits = self.net(x)
        return Categorical(logits=logits)


# ============================================================
# DISTRIBUTIONAL VALUE NETWORK
# ============================================================

class QuantileValueNetwork(nn.Module):

    def __init__(self, belief_dim, n_quantiles=51, meta_dim=3):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(belief_dim + n_qubits + meta_dim, 256),
            nn.ReLU(),
            nn.Linear(256, n_quantiles)
        )

    def forward(self, belief, quantum_feat, meta):
        x = torch.cat([belief, quantum_feat, meta], dim=-1)
        return self.net(x)


# ============================================================
# BAYESIAN MORTALITY HEAD
# ============================================================

class BayesianMortalityHead(nn.Module):

    def __init__(self, belief_dim):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(belief_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, belief, samples=10):

        self.train()
        preds = []

        for _ in range(samples):
            preds.append(self.model(belief))

        preds = torch.stack(preds)
        return preds.mean(dim=0), preds.std(dim=0)


# ============================================================
# QUANTILE LOSS
# ============================================================

def quantile_huber_loss(pred, target, taus, kappa=1.0):

    td_error = target.unsqueeze(1) - pred.unsqueeze(2)

    huber = torch.where(
        torch.abs(td_error) <= kappa,
        0.5 * td_error.pow(2),
        kappa * (torch.abs(td_error) - 0.5 * kappa)
    )

    loss = torch.abs(taus - (td_error.detach() < 0).float()) * huber
    return loss.mean()


# ============================================================
# HYBRID AGENT
# ============================================================

class ELIXIRHybridAgent:

    def __init__(self, state_dim, action_dim, seq_len=8):

        self.gamma = 0.99
        self.seq_len = seq_len

        self.belief = BeliefTransformer(state_dim).to(device)
        self.quantum = QuantumLayer().to(device)
        self.policy = PolicyNetwork(128, action_dim).to(device)
        self.value_net = QuantileValueNetwork(128).to(device)
        self.mortality = BayesianMortalityHead(128).to(device)

        self.optimizer = optim.Adam(
            list(self.belief.parameters()) +
            list(self.quantum.parameters()) +
            list(self.policy.parameters()) +
            list(self.value_net.parameters()) +
            list(self.mortality.parameters()),
            lr=3e-4
        )

        self.taus = torch.linspace(0, 1, 52)[1:].to(device)

        self.memory = deque(maxlen=50000)

    # --------------------------------------------------------
    def extract_meta(self, params):

        age = params.get("age", 50) / 100.0
        trauma = params.get("trauma_severity", 0.5)
        resistance = params.get("vascular_resistance", 1.0)

        return np.array([age, trauma, resistance], dtype=np.float32)

    # --------------------------------------------------------
    def select_action(self, state_seq, params):

        seq = torch.tensor(state_seq, dtype=torch.float32).unsqueeze(0).to(device)
        meta = torch.tensor(self.extract_meta(params), dtype=torch.float32).unsqueeze(0).to(device)

        belief = self.belief(seq)
        q_feat = self.quantum(belief)
        dist = self.policy(belief, q_feat, meta)

        return dist.sample().item()

    # --------------------------------------------------------
    def store(self, transition):
        self.memory.append(transition)

    # --------------------------------------------------------
    def update(self, batch_size=64):

        if len(self.memory) < batch_size:
            return 0

        batch = random.sample(self.memory, batch_size)
        seqs, metas, actions, rewards, next_seqs, dones = zip(*batch)

        seqs = torch.tensor(seqs, dtype=torch.float32).to(device)
        next_seqs = torch.tensor(next_seqs, dtype=torch.float32).to(device)
        metas = torch.tensor(metas, dtype=torch.float32).to(device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        dones = torch.tensor(dones, dtype=torch.float32).to(device)

        belief = self.belief(seqs)
        q_feat = self.quantum(belief)

        quantiles = self.value_net(belief, q_feat, metas)

        with torch.no_grad():
            next_belief = self.belief(next_seqs)
            next_q_feat = self.quantum(next_belief)
            next_q = self.value_net(next_belief, next_q_feat, metas)
            target = rewards.unsqueeze(1) + self.gamma * next_q * (1 - dones.unsqueeze(1))

        value_loss = quantile_huber_loss(quantiles, target, self.taus)

        dist = self.policy(belief, q_feat, metas)
        log_probs = dist.log_prob(torch.tensor(actions).to(device))

        expected_value = quantiles.mean(dim=1).detach()
        policy_loss = -(log_probs * expected_value).mean()

        mortality_mean, mortality_std = self.mortality(belief)
        uncertainty_penalty = mortality_std.mean()

        loss = value_loss + policy_loss + 0.1 * uncertainty_penalty

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    # --------------------------------------------------------
    def save(self, path):
        torch.save(self.state_dict(), path)

    def state_dict(self):
        return {
            "belief": self.belief.state_dict(),
            "quantum": self.quantum.state_dict(),
            "policy": self.policy.state_dict(),
            "value": self.value_net.state_dict(),
            "mortality": self.mortality.state_dict(),
        }

    def load(self, path):
        ckpt = torch.load(path, map_location=device)
        self.belief.load_state_dict(ckpt["belief"])
        self.quantum.load_state_dict(ckpt["quantum"])
        self.policy.load_state_dict(ckpt["policy"])
        self.value_net.load_state_dict(ckpt["value"])
        self.mortality.load_state_dict(ckpt["mortality"])
# ============================================================
# ELIXIR ULTRA AGENT
# Transformer + Distributional RL + Bayesian Mortality
# + MAML Meta-Learning
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.distributions import Categorical
from collections import deque
import random

from env.trauma_env import TraumaEnv

try:
    from stable_baselines3 import PPO
except Exception:  # pragma: no cover
    PPO = None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# TRANSFORMER BELIEF ENCODER
# ============================================================

class BeliefTransformer(nn.Module):

    def __init__(self, state_dim, d_model=128, nhead=4, layers=2):
        super().__init__()

        self.input_proj = nn.Linear(state_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=layers
        )

        self.output_proj = nn.Linear(d_model, d_model)

    def forward(self, state_seq):
        x = self.input_proj(state_seq)
        x = self.transformer(x)
        belief = x[:, -1, :]
        return self.output_proj(belief)


# ============================================================
# META-CONDITIONED POLICY
# ============================================================

class PolicyNetwork(nn.Module):

    def __init__(self, belief_dim, action_dim, meta_dim=3):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(belief_dim + meta_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )

    def forward(self, belief, meta):
        x = torch.cat([belief, meta], dim=-1)
        logits = self.net(x)
        return Categorical(logits=logits)


# ============================================================
# DISTRIBUTIONAL VALUE NETWORK
# ============================================================

class QuantileValueNetwork(nn.Module):

    def __init__(self, belief_dim, n_quantiles=51, meta_dim=3):
        super().__init__()

        self.n_quantiles = n_quantiles

        self.net = nn.Sequential(
            nn.Linear(belief_dim + meta_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, n_quantiles)
        )

    def forward(self, belief, meta):
        x = torch.cat([belief, meta], dim=-1)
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

        self.train()  # enable MC dropout

        preds = []
        for _ in range(samples):
            preds.append(self.model(belief))

        preds = torch.stack(preds)

        mean = preds.mean(dim=0)
        std = preds.std(dim=0)

        return mean, std


# ============================================================
# QUANTILE HUBER LOSS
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
# MAIN AGENT
# ============================================================

class ELIXIRAgent:

    def __init__(
        self,
        state_dim,
        action_dim,
        seq_len=8,
        meta_dim=3,
        n_quantiles=51,
        gamma=0.99,
        lr=3e-4
    ):

        self.gamma = gamma
        self.seq_len = seq_len

        self.belief = BeliefTransformer(state_dim).to(device)
        self.policy = PolicyNetwork(128, action_dim, meta_dim).to(device)
        self.value_net = QuantileValueNetwork(128, n_quantiles, meta_dim).to(device)
        self.mortality_head = BayesianMortalityHead(128).to(device)

        self.optimizer = optim.Adam(
            list(self.belief.parameters()) +
            list(self.policy.parameters()) +
            list(self.value_net.parameters()) +
            list(self.mortality_head.parameters()),
            lr=lr
        )

        self.taus = torch.linspace(0, 1, n_quantiles + 1)[1:].to(device)

        self.memory = deque(maxlen=50000)

    # --------------------------------------------------------
    # META FEATURES
    # --------------------------------------------------------
    def extract_meta(self, params):

        age = params.get("age", 50) / 100.0
        trauma = params.get("trauma_severity", 0.5)
        resistance = params.get("vascular_resistance", 1.0)

        return np.array([age, trauma, resistance], dtype=np.float32)

    # --------------------------------------------------------
    # ACTION SELECTION
    # --------------------------------------------------------
    def select_action(self, state_seq, patient_params):

        state_seq = torch.tensor(
            state_seq, dtype=torch.float32
        ).unsqueeze(0).to(device)

        meta = torch.tensor(
            self.extract_meta(patient_params),
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        belief = self.belief(state_seq)

        dist = self.policy(belief, meta)
        action = dist.sample()

        return action.item()

    # --------------------------------------------------------
    # STORE EXPERIENCE
    # --------------------------------------------------------
    def store(self, transition):
        self.memory.append(transition)

    # --------------------------------------------------------
    # MAML INNER UPDATE
    # --------------------------------------------------------
    def maml_inner_update(self, belief, meta, rewards, lr_inner=0.01):

        dist = self.policy(belief, meta)
        log_probs = dist.log_prob(dist.sample())

        loss = -(log_probs * rewards).mean()

        grads = torch.autograd.grad(
            loss,
            self.policy.parameters(),
            create_graph=True
        )

        fast_weights = [
            p - lr_inner * g
            for p, g in zip(self.policy.parameters(), grads)
        ]

        return fast_weights

    # --------------------------------------------------------
    # TRAIN UPDATE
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
        next_belief = self.belief(next_seqs)

        quantiles = self.value_net(belief, metas)

        with torch.no_grad():
            next_q = self.value_net(next_belief, metas)
            target = rewards.unsqueeze(1) + self.gamma * next_q * (1 - dones.unsqueeze(1))

        value_loss = quantile_huber_loss(
            quantiles,
            target,
            self.taus
        )

        dist = self.policy(belief, metas)
        log_probs = dist.log_prob(torch.tensor(actions).to(device))

        expected_value = quantiles.mean(dim=1).detach()
        policy_loss = -(log_probs * expected_value).mean()

        # Bayesian mortality uncertainty penalty
        mortality_mean, mortality_std = self.mortality_head(belief)
        uncertainty_penalty = mortality_std.mean()

        loss = value_loss + policy_loss + 0.1 * uncertainty_penalty

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    # --------------------------------------------------------
    # SAVE / LOAD
    # --------------------------------------------------------
    def save(self, path):
        torch.save(self.state_dict(), path)

    def state_dict(self):
        return {
            "belief": self.belief.state_dict(),
            "policy": self.policy.state_dict(),
            "value": self.value_net.state_dict(),
            "mortality": self.mortality_head.state_dict(),
        }

    def load(self, path):
        ckpt = torch.load(path, map_location=device)
        self.belief.load_state_dict(ckpt["belief"])
        self.policy.load_state_dict(ckpt["policy"])
        self.value_net.load_state_dict(ckpt["value"])
        self.mortality_head.load_state_dict(ckpt["mortality"])


class _RandomPolicyModel:
    def __init__(self, env):
        self.env = env

    def learn(self, total_timesteps=1000):
        _ = total_timesteps
        return self

    def predict(self, state):
        _ = state
        return self.env.action_space.sample(), None

    def save(self, path):
        with open(path, "w", encoding="utf-8") as file:
            file.write("random-policy-placeholder")


def create_agent():
    env = TraumaEnv()

    if PPO is None:
        return _RandomPolicyModel(env), env

    model = PPO("MlpPolicy", env, verbose=0)
    return model, env
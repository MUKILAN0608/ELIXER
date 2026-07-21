"""Differentiable neuro-symbolic encoder — soft clinical rule activations."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from symbolic.rule_engine import NUM_ACTIONS, symbolic_feature_dim


class NeuroSymbolicEncoder(nn.Module):
    """
    Maps patient state to differentiable symbolic features.

    Uses soft sigmoid thresholds aligned with clinical knowledge rules,
    enabling gradient flow from policy loss into symbolic-neural fusion.
    """

    def __init__(self, state_dim: int = 12, symbolic_dim: int = 32):
        super().__init__()
        self.state_dim = state_dim
        raw_dim = symbolic_feature_dim()
        self.raw_dim = raw_dim

        # Soft rule-like activations (differentiable)
        self.soft_rules = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 8),  # matches 8 clinical rules
            nn.Sigmoid(),
        )
        self.vital_encoder = nn.Sequential(
            nn.Linear(state_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 7),
            nn.Sigmoid(),
        )
        self.action_prior_head = nn.Sequential(
            nn.Linear(state_dim + 8 + 7, 64),
            nn.ReLU(),
            nn.Linear(64, NUM_ACTIONS),
        )
        self.action_mask_head = nn.Sequential(
            nn.Linear(state_dim, 32),
            nn.ReLU(),
            nn.Linear(32, NUM_ACTIONS),
            nn.Sigmoid(),
        )
        self.projection = nn.Sequential(
            nn.Linear(8 + 7 + NUM_ACTIONS + NUM_ACTIONS, symbolic_dim),
            nn.ReLU(),
        )
        self.symbolic_dim = symbolic_dim
        self.last_rule_activations: Optional[torch.Tensor] = None

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if state.dim() == 1:
            state = state.unsqueeze(0)

        rules = self.soft_rules(state)
        vitals = self.vital_encoder(state)
        prior = torch.softmax(
            self.action_prior_head(torch.cat([state, rules, vitals], dim=-1)), dim=-1
        )
        mask = self.action_mask_head(state)
        combined = torch.cat([rules, vitals, prior, mask], dim=-1)
        self.last_rule_activations = rules.detach()
        return self.projection(combined)

"""Scientific dynamics model for ELIXIR-P2B.

Ties together: Physiological Graph -> GNN -> Neural ODE/CDE -> scientific
constraints (PINN/PhINN/BINN). Configurable component toggles implement the
A-H ablation ladder from detail.tex §16.

Prediction: next-state (and multi-step rollout) from current state + actions.
Representation: scientific latent used by the policy adapter for reconstruction.

Leakage safety: transitions are collected with trajectory IDs so splits are
trajectory-level (spec §26). The model never consumes future observations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from models.p2b_graph import PhysiologicalGraph
from models import pinn_constraints, phinn_constraints, binn_constraints

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = object

STATE_DIM = 12
ACTION_DIM = 6


@dataclass
class P2BComponents:
    """Toggle set defining an ablation-ladder variant."""
    use_gnn: bool = True
    dynamics_type: str = "ode"      # ode | cde | none
    physics: bool = True
    physiology: bool = True
    biology: bool = True

    @classmethod
    def for_variant(cls, variant: str) -> "P2BComponents":
        v = variant.upper()
        table = {
            "A": cls(False, "none", False, False, False),
            "B": cls(False, "ode", False, False, False),
            "C": cls(True, "ode", False, False, False),
            "D": cls(True, "ode", True, False, False),
            "E": cls(True, "ode", False, True, False),
            "F": cls(True, "ode", False, False, True),
            "G": cls(True, "ode", True, True, True),
            "H": cls(True, "cde", True, True, True),
        }
        return table.get(v, cls())


def _action_onehot(a: int) -> np.ndarray:
    oh = np.zeros(ACTION_DIM, dtype=np.float32)
    oh[int(a)] = 1.0
    return oh


if torch is not None:

    class ScientificDynamicsModel(nn.Module):
        def __init__(
            self,
            components: Optional[P2BComponents] = None,
            graph: Optional[PhysiologicalGraph] = None,
            gnn_type: str = "gat",
            gnn_hidden: int = 64,
            gnn_layers: int = 2,
            gnn_heads: int = 2,
            latent_dim: int = 32,
            dyn_hidden: int = 64,
            solver: str = "rk4",
            step_size: float = 0.25,
            graph_path: str = "configs/physiological_graph.yaml",
        ):
            super().__init__()
            self.comp = components or P2BComponents()
            self.graph = graph or PhysiologicalGraph.from_yaml(graph_path)

            cond_dim = 0
            self.gnn = None
            if self.comp.use_gnn:
                from models.physiological_gnn import PhysiologicalGNN, build_adjacency
                self.gnn = PhysiologicalGNN(
                    node_feature_dim=self.graph.node_feature_dim,
                    num_nodes=self.graph.num_nodes,
                    hidden_dim=gnn_hidden, layers=gnn_layers,
                    gnn_type=gnn_type, heads=gnn_heads,
                )
                adj, mask = build_adjacency(self.graph.edge_index(), self.graph.num_nodes)
                self.register_buffer("adj", adj)
                self.register_buffer("adj_mask", mask)
                cond_dim = gnn_hidden
                # Precompute vectorized node-feature gather index + mask
                width = max(len(idx) for idx in self.graph.node_indices)
                nf_index = np.zeros((self.graph.num_nodes, width), dtype=np.int64)
                nf_mask = np.zeros((self.graph.num_nodes, width), dtype=np.float32)
                for i, idx in enumerate(self.graph.node_indices):
                    for j, d in enumerate(idx):
                        nf_index[i, j] = d
                        nf_mask[i, j] = 1.0
                self.register_buffer("_nf_index", torch.tensor(nf_index))
                self.register_buffer("_nf_mask", torch.tensor(nf_mask))

            self.dynamics_type = self.comp.dynamics_type
            if self.comp.dynamics_type == "ode":
                from models.neural_ode import NeuralODE
                self.dynamics = NeuralODE(
                    state_dim=STATE_DIM, latent_dim=latent_dim, hidden=dyn_hidden,
                    solver=solver, step_size=step_size, cond_dim=cond_dim,
                )
            elif self.comp.dynamics_type == "cde":
                from models.neural_cde import NeuralCDE
                self.dynamics = NeuralCDE(
                    state_dim=STATE_DIM, latent_dim=latent_dim, hidden=dyn_hidden,
                    step_size=step_size,
                )
            else:
                self.dynamics = None
                # trivial residual head as "no dynamics" placeholder (variant A)
                self.residual = nn.Sequential(
                    nn.Linear(STATE_DIM + ACTION_DIM, dyn_hidden), nn.ReLU(),
                    nn.Linear(dyn_hidden, STATE_DIM),
                )

        # ---- GNN conditioning ----
        def _gnn_cond(self, state: torch.Tensor, action_oh: torch.Tensor) -> Optional[torch.Tensor]:
            if self.gnn is None:
                return None
            B = state.shape[0]
            # vectorized gather: (B, N, width)
            gathered = state[:, self._nf_index]  # (B, N, width)
            m = self._nf_mask.unsqueeze(0).expand(B, -1, -1)
            feats = gathered * m
            node_feats = torch.cat([feats, m], dim=-1)  # (B, N, 2*width)
            _, global_emb = self.gnn(node_feats, self.adj, self.adj_mask, action_oh)
            return global_emb

        # ---- prediction ----
        def predict_next(self, state: torch.Tensor, action_oh: torch.Tensor) -> torch.Tensor:
            if self.dynamics_type == "ode":
                cond = self._gnn_cond(state, action_oh)
                pred = self.dynamics(state, action_oh.unsqueeze(1), horizon=1, cond=cond)
                return pred[:, 0, :]
            if self.dynamics_type == "cde":
                obs_path = torch.stack([state, state], dim=1)
                act_path = torch.stack([action_oh, action_oh], dim=1)
                out = self.dynamics(obs_path, act_path)
                return out[:, -1, :]
            return state + self.residual(torch.cat([state, action_oh], dim=-1))

        def rollout(self, state0: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
            """action_seq: (B, H, ACTION_DIM) -> preds (B, H, STATE_DIM)."""
            H = action_seq.shape[1]
            if self.dynamics_type == "ode":
                cond = self._gnn_cond(state0, action_seq[:, 0, :])
                return self.dynamics(state0, action_seq, horizon=H, cond=cond)
            preds = []
            s = state0
            for h in range(H):
                s = self.predict_next(s, action_seq[:, h, :])
                preds.append(s)
            return torch.stack(preds, dim=1)

        # ---- losses ----
        def constraint_losses(self, pred: torch.Tensor, prev: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
            out = {}
            if self.comp.physics:
                out["physics"] = pinn_constraints.physics_loss(pred, prev)
            if self.comp.physiology:
                out["physiology"] = phinn_constraints.physiology_loss(pred)
            if self.comp.biology:
                out["biology"] = binn_constraints.biology_loss(pred)
            return out

        def forward(self, state, action_oh):
            return self.predict_next(state, action_oh)

    class ScientificDynamicsTrainer:
        """Trains ScientificDynamicsModel with prediction + scientific losses."""

        def __init__(self, model: "ScientificDynamicsModel", weights: Optional[Dict[str, float]] = None,
                     lr: float = 1e-3, device: str = "cpu"):
            self.model = model.to(device)
            self.device = device
            self.weights = weights or {"physics": 0.2, "physiology": 0.2, "biology": 0.1}
            self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)

        def train_step(self, states, actions, next_states) -> Dict[str, float]:
            self.model.train()
            s = torch.tensor(states, dtype=torch.float32, device=self.device)
            a = torch.zeros(len(actions), ACTION_DIM, device=self.device)
            for i, act in enumerate(actions):
                a[i, int(act)] = 1.0
            tgt = torch.tensor(next_states, dtype=torch.float32, device=self.device)

            pred = self.model.predict_next(s, a)
            l_pred = nn.functional.mse_loss(pred, tgt)
            closs = self.model.constraint_losses(pred, s)
            l_sci = sum(self.weights.get(k, 0.0) * v for k, v in closs.items())
            loss = l_pred + l_sci
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            out = {"total": float(loss.item()), "pred": float(l_pred.item())}
            for k, v in closs.items():
                out[k] = float(v.item()) if hasattr(v, "item") else float(v)
            return out

        @torch.no_grad()
        def evaluate_rmse(self, states, actions, next_states) -> Dict[str, float]:
            self.model.eval()
            s = torch.tensor(states, dtype=torch.float32, device=self.device)
            a = torch.zeros(len(actions), ACTION_DIM, device=self.device)
            for i, act in enumerate(actions):
                a[i, int(act)] = 1.0
            pred = self.model.predict_next(s, a).cpu().numpy()
            err = pred - np.asarray(next_states, dtype=np.float32)
            return {
                "rmse": float(np.sqrt(np.mean(err ** 2))),
                "mae": float(np.mean(np.abs(err))),
                "pce": pinn_constraints.physics_consistency_error(pred),
                "phce": phinn_constraints.physiological_consistency_error(pred),
                "bce": binn_constraints.biological_consistency_error(pred),
                "physics_violation_rate": pinn_constraints.physics_violation_rate(pred),
            }

        def save(self, path: str):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.model.state_dict(), path)

        def load(self, path: str):
            self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
            self.model.eval()

else:  # pragma: no cover
    ScientificDynamicsModel = None
    ScientificDynamicsTrainer = None


def scientific_constraint_disagreement(pce: float, phce: float, bce: float) -> float:
    """SCD diagnostic (spec §14): normalized variance of the three consistency
    errors. High SCD flags conflicting scientific constraints."""
    vals = np.array([pce, phce, bce], dtype=np.float64)
    denom = np.mean(vals) + 1e-8
    norm = vals / denom
    return float(np.var(norm))


# ---- transition collection with trajectory-level IDs (leakage-free) ----

def collect_transitions_with_ids(
    n_episodes: int = 80, max_steps: int = 120, seed: int = 42,
    resource_regime: Optional[str] = None, observation_availability: float = 1.0,
    severity: Optional[str] = None,
):
    """Collect (state, action, next_state, traj_id). Uses full-observation ground
    truth for dynamics targets (targets are simulator truth, not masked)."""
    from experiments.env_factory import make_env_factory, resolve_resource_constraints, resolve_observation_constraints
    from config.experiment import ELIXIRConfig

    cfg = ELIXIRConfig(max_steps=max_steps, severity=severity)
    if resource_regime:
        cfg.resource_regime = resource_regime
    from simulator.digital_twin import TraumaDigitalTwin

    rng = np.random.default_rng(seed)
    states, actions, next_states, traj_ids = [], [], [], []
    for ep in range(n_episodes):
        twin = TraumaDigitalTwin(seed=int(rng.integers(0, 2**31)), severity=severity)
        s = twin.get_state()
        for _ in range(max_steps):
            a = int(rng.integers(0, ACTION_DIM))
            s_next, done = twin.step(a)
            states.append(np.asarray(s, dtype=np.float32))
            actions.append(a)
            next_states.append(np.asarray(s_next, dtype=np.float32))
            traj_ids.append(ep)
            s = s_next
            if done:
                break
    return (
        np.array(states, dtype=np.float32),
        np.array(actions, dtype=np.int64),
        np.array(next_states, dtype=np.float32),
        np.array(traj_ids, dtype=np.int64),
    )


def trajectory_split(traj_ids: np.ndarray, train: float = 0.6, val: float = 0.2, seed: int = 42):
    """Return boolean masks for train/val/test split at the trajectory level."""
    unique = np.unique(traj_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n = len(unique)
    n_tr = int(n * train)
    n_va = int(n * val)
    tr_ids = set(unique[:n_tr].tolist())
    va_ids = set(unique[n_tr:n_tr + n_va].tolist())
    te_ids = set(unique[n_tr + n_va:].tolist())
    tr = np.array([t in tr_ids for t in traj_ids])
    va = np.array([t in va_ids for t in traj_ids])
    te = np.array([t in te_ids for t in traj_ids])
    return tr, va, te

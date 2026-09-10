"""Tests for ELIXIR-P2B (spec §45). Existing tests must remain untouched."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
import torch

from models.p2b_graph import PhysiologicalGraph, BiologicalGraph
from models import pinn_constraints, phinn_constraints, binn_constraints
from models.scientific_dynamics import (
    ScientificDynamicsModel, ScientificDynamicsTrainer, P2BComponents,
    collect_transitions_with_ids, trajectory_split, scientific_constraint_disagreement,
)

GRAPH = "configs/physiological_graph.yaml"
BIO = "configs/biological_graph.yaml"


@pytest.fixture
def graph():
    return PhysiologicalGraph.from_yaml(GRAPH)


@pytest.fixture
def sample_states():
    rng = np.random.default_rng(0)
    return rng.uniform(
        low=[40, 60, 70, 0.5, 0, 5, 10, 0, 0, 0, 0.3, 0],
        high=[140, 140, 100, 8, 20, 15, 200, 1, 1, 1, 2.5, 1],
        size=(8, 12),
    ).astype(np.float32)


def test_physiological_graph_construction(graph):
    assert graph.num_nodes == 9
    ei = graph.edge_index()
    assert ei.shape[0] == 2 and ei.shape[1] > 0
    assert graph.node_feature_dim > 0


def test_biological_graph_construction():
    bg = BiologicalGraph.from_yaml(BIO)
    assert bg.num_nodes == 6
    assert len(bg.edges) > 0
    assert len(bg.monotonic_priors) >= 1


def test_no_invented_variables(graph):
    # every node index must be a valid state dim
    for idx in graph.node_indices:
        for d in idx:
            assert 0 <= d < 12


@pytest.mark.parametrize("variant", ["A", "B", "C", "D", "E", "F", "G", "H"])
def test_gnn_and_forward_pass(variant, sample_states):
    model = ScientificDynamicsModel(components=P2BComponents.for_variant(variant), graph_path=GRAPH)
    s = torch.tensor(sample_states)
    a = torch.zeros(len(s), 6); a[:, 1] = 1
    nxt = model.predict_next(s, a)
    assert nxt.shape == (len(s), 12)
    assert torch.isfinite(nxt).all()


def test_ode_integration_shapes(sample_states):
    model = ScientificDynamicsModel(components=P2BComponents.for_variant("C"), graph_path=GRAPH)
    s = torch.tensor(sample_states)
    act_seq = torch.zeros(len(s), 5, 6); act_seq[:, :, 0] = 1
    roll = model.rollout(s, act_seq)
    assert roll.shape == (len(s), 5, 12)


def test_cde_integration_shapes(sample_states):
    model = ScientificDynamicsModel(components=P2BComponents.for_variant("H"), graph_path=GRAPH)
    s = torch.tensor(sample_states)
    act_seq = torch.zeros(len(s), 3, 6); act_seq[:, :, 2] = 1
    roll = model.rollout(s, act_seq)
    assert roll.shape == (len(s), 3, 12)


def test_physics_residual(sample_states):
    s = torch.tensor(sample_states)
    loss = pinn_constraints.physics_loss(s, s)
    assert float(loss) >= 0.0
    assert 0.0 <= pinn_constraints.physics_violation_rate(sample_states) <= 1.0


def test_physiology_residual(sample_states):
    s = torch.tensor(sample_states)
    assert float(phinn_constraints.physiology_loss(s)) >= 0.0
    assert phinn_constraints.physiological_consistency_error(sample_states) >= 0.0


def test_biology_residual(sample_states):
    s = torch.tensor(sample_states)
    assert float(binn_constraints.biology_loss(s)) >= 0.0
    assert binn_constraints.biological_consistency_error(sample_states) >= 0.0


def test_constraint_aggregation(sample_states):
    model = ScientificDynamicsModel(components=P2BComponents.for_variant("G"), graph_path=GRAPH)
    s = torch.tensor(sample_states)
    losses = model.constraint_losses(s, s)
    assert set(losses.keys()) == {"physics", "physiology", "biology"}


def test_disagreement_metric():
    scd = scientific_constraint_disagreement(0.1, 0.2, 0.3)
    assert scd >= 0.0


def test_policy_adapter_identity_full_obs(sample_states):
    from models.p2b_policy_adapter import P2BPolicyAdapter

    class DummyPolicy:
        def predict(self, state, deterministic=True):
            return 2, None

    adapter = P2BPolicyAdapter(DummyPolicy(), None, observation_availability=1.0, reconstruct=False)
    action, _ = adapter.predict(sample_states[0])
    assert action == 2


def test_trajectory_split_no_leakage():
    s, a, ns, tids = collect_transitions_with_ids(n_episodes=10, max_steps=10, seed=1)
    tr, va, te = trajectory_split(tids, 0.6, 0.2, seed=1)
    tr_ids = set(tids[tr].tolist()); va_ids = set(tids[va].tolist()); te_ids = set(tids[te].tolist())
    # No trajectory appears in more than one split
    assert tr_ids.isdisjoint(va_ids)
    assert tr_ids.isdisjoint(te_ids)
    assert va_ids.isdisjoint(te_ids)


def test_training_reduces_loss():
    from experiments.p2b_common import load_config
    cfg = load_config()
    s, a, ns, tids = collect_transitions_with_ids(n_episodes=15, seed=2)
    model = ScientificDynamicsModel(components=P2BComponents.for_variant("D"), graph_path=GRAPH)
    trainer = ScientificDynamicsTrainer(model, lr=1e-3)
    first = trainer.train_step(s[:64], a[:64], ns[:64])["total"]
    for _ in range(20):
        trainer.train_step(s[:64], a[:64], ns[:64])
    last = trainer.train_step(s[:64], a[:64], ns[:64])["total"]
    assert last <= first + 1e-3

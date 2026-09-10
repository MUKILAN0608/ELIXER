"""Physiological / biological graph loading for ELIXIR-P2B.

Loads configs/physiological_graph.yaml into a structure usable by the GNN:
node groups -> state indices, and directed edges -> integer edge index.
No invented variables: every node maps to real TraumaDigitalTwin state dims.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

STATE_NAMES = (
    "bp", "hr", "spo2", "lactate", "blood_loss", "gcs",
    "urine_output", "organ_stress", "reserve", "microcirculation",
    "shock_index", "mortality_risk",
)


def _load_yaml(path: str) -> dict:
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class PhysiologicalGraph:
    node_names: List[str]
    node_indices: List[List[int]]          # state dims per node
    edges: List[Tuple[int, int]]           # (src_node, dst_node)
    state_dim: int = 12
    add_reverse_edges: bool = True
    add_self_loops: bool = True

    @property
    def num_nodes(self) -> int:
        return len(self.node_names)

    @classmethod
    def from_yaml(cls, path: str) -> "PhysiologicalGraph":
        cfg = _load_yaml(path)
        nodes = cfg["nodes"]
        node_names = list(nodes.keys())
        name_to_idx = {n: i for i, n in enumerate(node_names)}
        node_indices = [list(nodes[n]["indices"]) for n in node_names]
        edges: List[Tuple[int, int]] = []
        for src, dst in cfg.get("edges", []):
            edges.append((name_to_idx[src], name_to_idx[dst]))
        return cls(
            node_names=node_names,
            node_indices=node_indices,
            edges=edges,
            state_dim=int(cfg.get("state_dim", 12)),
            add_reverse_edges=bool(cfg.get("add_reverse_edges", True)),
            add_self_loops=bool(cfg.get("add_self_loops", True)),
        )

    def edge_index(self) -> np.ndarray:
        """Return (2, E) directed edge index including reverse + self loops."""
        e = list(self.edges)
        if self.add_reverse_edges:
            e = e + [(d, s) for s, d in self.edges]
        if self.add_self_loops:
            e = e + [(i, i) for i in range(self.num_nodes)]
        if not e:
            e = [(i, i) for i in range(self.num_nodes)]
        arr = np.array(e, dtype=np.int64).T  # (2, E)
        return arr

    def node_features(self, state: np.ndarray) -> np.ndarray:
        """Map a 12-dim state vector to (num_nodes, max_node_width) padded features."""
        state = np.asarray(state, dtype=np.float32)
        width = max(len(idx) for idx in self.node_indices)
        feats = np.zeros((self.num_nodes, width), dtype=np.float32)
        mask = np.zeros((self.num_nodes, width), dtype=np.float32)
        for i, idx in enumerate(self.node_indices):
            for j, d in enumerate(idx):
                feats[i, j] = state[d]
                mask[i, j] = 1.0
        return np.concatenate([feats, mask], axis=1)  # (num_nodes, 2*width)

    def scatter_to_state(self, node_values: np.ndarray) -> np.ndarray:
        """Inverse-ish: average node contributions back onto state dims (for aux losses)."""
        state = np.zeros(self.state_dim, dtype=np.float32)
        counts = np.zeros(self.state_dim, dtype=np.float32)
        for i, idx in enumerate(self.node_indices):
            for d in idx:
                state[d] += float(np.mean(node_values[i]))
                counts[d] += 1.0
        counts[counts == 0] = 1.0
        return state / counts

    @property
    def node_feature_dim(self) -> int:
        width = max(len(idx) for idx in self.node_indices)
        return 2 * width


@dataclass
class BiologicalGraph:
    node_names: List[str]
    group_map: Dict[str, List[str]]
    edges: List[Tuple[int, int]]
    monotonic_priors: List[dict] = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        return len(self.node_names)

    @classmethod
    def from_yaml(cls, path: str) -> "BiologicalGraph":
        cfg = _load_yaml(path)
        nodes = cfg["nodes"]
        node_names = list(nodes.keys())
        name_to_idx = {n: i for i, n in enumerate(node_names)}
        group_map = {n: list(nodes[n]["physiological_groups"]) for n in node_names}
        edges = [(name_to_idx[s], name_to_idx[d]) for s, d in cfg.get("edges", [])]
        return cls(
            node_names=node_names,
            group_map=group_map,
            edges=edges,
            monotonic_priors=cfg.get("monotonic_priors", []),
        )

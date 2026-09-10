"""BINN — Biology-Informed constraints for ELIXIR-P2B.

Encodes higher-level biological structure from configs/biological_graph.yaml.
Physiological groups are aggregated into biological nodes; monotonic priors
along the biological cascade are enforced as soft constraints.

Cascade: circulation -> oxygen_transport -> metabolic_response
         -> organ_function -> survival_state (+ systemic_reserve -> survival)

Provides biology_loss (torch) and biological_consistency_error (numpy).
Every relationship is traceable to biological_graph.yaml (no invented mechanisms).
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

# Map biological nodes to representative state indices (from physiological groups)
# circulation: bp(0),hr(1),shock(10),blood_loss(4),micro(9)
# oxygen_transport: spo2(2),blood_loss(4),micro(9)
# metabolic_response: lactate(3)
# organ_function: urine(6),gcs(5),organ_stress(7)
# systemic_reserve: reserve(8)
# survival_state: mortality_risk(11)
_BIO_INDICES: Dict[str, List[int]] = {
    "circulation": [0, 1, 10, 4, 9],
    "oxygen_transport": [2, 4, 9],
    "metabolic_response": [3],
    "organ_function": [6, 5, 7],
    "systemic_reserve": [8],
    "survival_state": [11],
}
_SCALE = np.array([120, 120, 100, 10, 30, 12, 300, 1, 1, 1, 3, 1], dtype=np.float32)


def _bio_score_torch(pred, name):
    idx = _BIO_INDICES[name]
    scale = torch.tensor([_SCALE[i] for i in idx], device=pred.device)
    return (pred[:, idx] / scale).mean(dim=1)


def biology_loss(pred):
    """Monotonic biological-cascade priors as soft penalties (B,12)."""
    if torch is None:
        return 0.0
    metabolic = _bio_score_torch(pred, "metabolic_response")  # higher lactate = worse
    organ = _bio_score_torch(pred, "organ_function")
    reserve = _bio_score_torch(pred, "systemic_reserve")
    survival_risk = pred[:, 11]

    # worse metabolism -> risk should not be low
    p1 = torch.clamp(metabolic - survival_risk - 0.4, min=0.0).pow(2).mean()
    # worse organ function -> risk should not be low (organ_stress high = worse)
    organ_stress = pred[:, 7]
    p2 = torch.clamp(organ_stress - survival_risk - 0.5, min=0.0).pow(2).mean()
    # more reserve -> lower risk
    p3 = torch.clamp(reserve + survival_risk - 1.5, min=0.0).pow(2).mean()
    return p1 + p2 + p3


def biological_consistency_error(states: np.ndarray) -> float:
    """BCE: mean squared biological monotonic-prior residual."""
    s = np.asarray(states, dtype=np.float32).reshape(-1, 12)
    if len(s) == 0:
        return 0.0
    metabolic = s[:, 3] / _SCALE[3]
    organ_stress = s[:, 7]
    reserve = s[:, 8]
    risk = s[:, 11]
    p1 = np.clip(metabolic - risk - 0.4, 0, None) ** 2
    p2 = np.clip(organ_stress - risk - 0.5, 0, None) ** 2
    p3 = np.clip(reserve + risk - 1.5, 0, None) ** 2
    return float(np.mean(p1 + p2 + p3))

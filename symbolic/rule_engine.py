"""Clinical rule engine — symbolic reasoning over patient state vectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import yaml
except ImportError:
    yaml = None

KNOWLEDGE_PATH = Path(__file__).parent / "clinical_knowledge.yaml"

# Canonical state layout (12-dim trauma observation)
STATE_INDEX = {
    "bp": 0,
    "hr": 1,
    "spo2": 2,
    "lactate": 3,
    "blood_loss": 4,
    "gcs": 5,
    "urine": 6,
    "organ_stress": 7,
    "reserve": 8,
    "microcirc": 9,
    "shock": 10,
    "mortality": 11,
}

NUM_ACTIONS = 6


def _load_knowledge(path: Optional[Path] = None) -> Dict[str, Any]:
    path = path or KNOWLEDGE_PATH
    if yaml is None or not path.exists():
        return {"rules": [], "contraindications": [], "severity_weights": {}}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _state_vars(state: np.ndarray) -> Dict[str, float]:
    s = np.asarray(state, dtype=np.float64).ravel()
    shock = float(s[10]) if len(s) > 10 else float(s[1] / max(s[0], 1.0))
    mortality = float(s[11]) if len(s) > 11 else float(s[-1])
    return {
        "bp": float(s[0]),
        "hr": float(s[1]),
        "spo2": float(s[2]),
        "lactate": float(s[3]),
        "blood_loss": float(s[4]),
        "gcs": float(s[5]) if len(s) > 5 else 15.0,
        "shock": shock,
        "mortality": mortality,
    }


def _eval_condition(condition: str, vars_: Dict[str, float]) -> bool:
    """Evaluate simple clinical conditions (and/or, comparisons)."""
    cond = condition.strip()
    if " and " in cond:
        return all(_eval_condition(part.strip(), vars_) for part in cond.split(" and "))
    if " or " in cond:
        return any(_eval_condition(part.strip(), vars_) for part in cond.split(" or "))

    for op, fn in (("<=", lambda a, b: a <= b), (">=", lambda a, b: a >= b),
                   ("<", lambda a, b: a < b), (">", lambda a, b: a > b)):
        if op in cond:
            left, right = cond.split(op, 1)
            key = left.strip()
            val = float(right.strip())
            if key not in vars_:
                return False
            return fn(vars_[key], val)
    return False


@dataclass
class RuleEvaluation:
    rule_id: str
    fired: bool
    severity: str
    recommended_action: int
    description: str = ""


@dataclass
class ClinicalRuleEngine:
    """Symbolic clinical rule evaluator backed by YAML knowledge base."""

    knowledge: Dict[str, Any] = field(default_factory=_load_knowledge)

    def evaluate_rules(self, state: np.ndarray) -> List[RuleEvaluation]:
        vars_ = _state_vars(state)
        results: List[RuleEvaluation] = []
        for rule in self.knowledge.get("rules", []):
            fired = _eval_condition(rule["condition"], vars_)
            results.append(
                RuleEvaluation(
                    rule_id=rule["id"],
                    fired=fired,
                    severity=rule.get("severity", "none"),
                    recommended_action=int(rule.get("recommended_action", 0)),
                    description=rule.get("description", ""),
                )
            )
        return results

    def action_mask(self, state: np.ndarray) -> np.ndarray:
        """1 = allowed, 0 = blocked by contraindication rules."""
        vars_ = _state_vars(state)
        mask = np.ones(NUM_ACTIONS, dtype=np.float32)
        for contra in self.knowledge.get("contraindications", []):
            if _eval_condition(contra["condition"], vars_):
                for action in contra.get("blocked_actions", []):
                    if 0 <= int(action) < NUM_ACTIONS:
                        mask[int(action)] = 0.0
        return mask

    def action_prior(self, state: np.ndarray) -> np.ndarray:
        """Soft action prior from fired rules (highest severity wins)."""
        weights = self.knowledge.get("severity_weights", {})
        prior = np.zeros(NUM_ACTIONS, dtype=np.float32)
        best_weight = -1.0
        for ev in self.evaluate_rules(state):
            if not ev.fired:
                continue
            w = float(weights.get(ev.severity, 0.0))
            if w >= best_weight:
                best_weight = w
                prior = np.zeros(NUM_ACTIONS, dtype=np.float32)
                prior[ev.recommended_action] = 1.0
        if best_weight < 0:
            prior[0] = 1.0
        return prior

    def severity_vector(self, state: np.ndarray) -> np.ndarray:
        """Per-severity activation counts."""
        order = ["critical", "high", "moderate", "low", "none"]
        counts = {k: 0.0 for k in order}
        for ev in self.evaluate_rules(state):
            if ev.fired and ev.severity in counts:
                counts[ev.severity] += 1.0
        return np.array([counts[k] for k in order], dtype=np.float32)

    def vital_deviation_vector(self, state: np.ndarray) -> np.ndarray:
        """Normalized deviation from clinical targets."""
        vars_ = _state_vars(state)
        return np.array([
            max(0.0, (90.0 - vars_["bp"]) / 90.0),
            max(0.0, (vars_["hr"] - 120.0) / 80.0),
            max(0.0, (92.0 - vars_["spo2"]) / 92.0),
            max(0.0, (vars_["lactate"] - 2.0) / 10.0),
            vars_["blood_loss"] / 10.0,
            vars_["shock"] / 2.0,
            vars_["mortality"],
        ], dtype=np.float32)


def evaluate_symbolic_features(state: np.ndarray, engine: Optional[ClinicalRuleEngine] = None) -> np.ndarray:
    """Full symbolic feature vector for a single patient state."""
    engine = engine or ClinicalRuleEngine()
    rule_activations = np.array(
        [1.0 if ev.fired else 0.0 for ev in engine.evaluate_rules(state)],
        dtype=np.float32,
    )
    return np.concatenate([
        rule_activations,
        engine.severity_vector(state),
        engine.vital_deviation_vector(state),
        engine.action_prior(state),
        engine.action_mask(state),
    ])


def symbolic_feature_dim(knowledge: Optional[Dict[str, Any]] = None) -> int:
    knowledge = knowledge or _load_knowledge()
    n_rules = len(knowledge.get("rules", []))
    return n_rules + 5 + 7 + NUM_ACTIONS + NUM_ACTIONS  # rules + severity + vitals + prior + mask

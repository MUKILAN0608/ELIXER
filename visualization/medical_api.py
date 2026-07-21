from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional
import asyncio

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from explainability.explainer import ELIXIRExplainer, ACTION_NAMES
from rl.agent import create_agent
from rl.algorithms.adaptive_safe_ppo import AdaptiveSafePPO
from safety.risk_controller import RiskController

try:
    from stable_baselines3 import PPO
except Exception:  # pragma: no cover
    PPO = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "live_checkpoints"
LATEST_MODEL = CHECKPOINT_DIR / "model_latest.zip"
ADAPTIVE_MODEL = PROJECT_ROOT / "models" / "adaptive_safe_ppo.zip"
MORTALITY_FOCUS_MODEL = PROJECT_ROOT / "models" / "mortality_focus" / "adaptive_safe_ppo.zip"
MORTALITY_FOCUS_LATEST = PROJECT_ROOT / "models" / "mortality_focus" / "live_checkpoints" / "model_latest.zip"
QUANTUM_HYBRID_MODEL = PROJECT_ROOT / "models" / "quantum_hybrid" / "adaptive_safe_ppo.zip"
QUANTUM_HYBRID_LATEST = PROJECT_ROOT / "models" / "quantum_hybrid" / "live_checkpoints" / "model_latest.zip"
FULL_HYBRID_MODEL = PROJECT_ROOT / "models" / "full_hybrid" / "adaptive_safe_ppo.zip"
FULL_HYBRID_LATEST = PROJECT_ROOT / "models" / "full_hybrid" / "live_checkpoints" / "model_latest.zip"
PUBLICATION_RESULTS = PROJECT_ROOT / "logs" / "publication_results.json"
TRAINING_RESULTS = PROJECT_ROOT / "logs" / "training_results.json"

MODEL_SEARCH_PATHS = [
    MORTALITY_FOCUS_LATEST,
    MORTALITY_FOCUS_MODEL,
    LATEST_MODEL,
    ADAPTIVE_MODEL.with_suffix(".zip"),
    ADAPTIVE_MODEL,
]

QUANTUM_MODEL_SEARCH_PATHS = [
    QUANTUM_HYBRID_LATEST,
    QUANTUM_HYBRID_MODEL,
]

FULL_HYBRID_MODEL_SEARCH_PATHS = [
    FULL_HYBRID_LATEST,
    FULL_HYBRID_MODEL,
]


def _obs_dim_from_checkpoint(path: str) -> int | None:
    try:
        from stable_baselines3.common.save_util import load_from_zip_file
        data, _, _ = load_from_zip_file(str(path), print_system_info=False)
        return int(data["observation_space"].shape[0])
    except Exception:
        return None


def _seq_len_from_checkpoint(path: str) -> int:
    obs_dim = _obs_dim_from_checkpoint(path)
    if obs_dim and obs_dim > 12 and obs_dim % 12 == 0:
        return obs_dim // 12
    return 4


def _first_available_model_path() -> Path | None:
    for path in MODEL_SEARCH_PATHS:
        if path.exists():
            return path
    return None


def _create_adaptive_agent(use_quantum: bool = False, use_neuro_symbolic: bool = False) -> AdaptiveSafePPO:
    if use_neuro_symbolic and use_quantum:
        search_paths = FULL_HYBRID_MODEL_SEARCH_PATHS + QUANTUM_MODEL_SEARCH_PATHS + MODEL_SEARCH_PATHS
    elif use_quantum:
        search_paths = QUANTUM_MODEL_SEARCH_PATHS + MODEL_SEARCH_PATHS
    else:
        search_paths = MODEL_SEARCH_PATHS
    model_path = next((p for p in search_paths if p.exists()), None)
    seq_len = _seq_len_from_checkpoint(str(model_path)) if model_path else 4

    agent = AdaptiveSafePPO(
        use_transformer=True,
        use_quantum=use_quantum,
        use_neuro_symbolic=use_neuro_symbolic,
        transformer_seq_len=seq_len,
        transformer_features_dim=64,
        transformer_layers=1,
        transformer_nhead=4,
        quantum_n_qubits=4,
        quantum_layers=3,
        symbolic_dim=32,
    ).build()

    for path in search_paths:
        if not path.exists():
            continue
        try:
            agent.load(str(path))
            state.last_checkpoint = str(path)
            break
        except Exception:
            continue

    return agent


def _predict_action(observation) -> int:
    obs = np.asarray(observation, dtype=np.float32)
    if isinstance(state.model, AdaptiveSafePPO):
        action, _ = state.model.predict(obs, deterministic=True)
        return int(action)
    action, _ = state.model.predict(obs, deterministic=True)
    return int(action)


class StartRequest(BaseModel):
    maxEpisodes: int = Field(default=20, ge=1, le=2000)
    reuseOnly: bool = True
    useAdaptiveSafePPO: bool = False
    useQuantumHybrid: bool = False
    useNeuroSymbolic: bool = False


class StepRequest(BaseModel):
    steps: int = Field(default=5, ge=1, le=500)


class ExplainRequest(BaseModel):
    action: Optional[int] = None


@dataclass
class SessionState:
    training_active: bool = False
    max_episodes: int = 20
    current_episode: int = 0
    current_step: int = 0
    total_steps: int = 0
    episode_reward: float = 0.0
    episode_rewards: List[float] = field(default_factory=list)
    episode_steps: List[int] = field(default_factory=list)
    training_status: str = "idle"
    last_checkpoint: str = ""
    model: object | None = None
    env: object | None = None
    risk_controller: RiskController | None = None
    explainer: ELIXIRExplainer | None = None
    current_state: List[float] | None = None
    clinical_state: List[float] | None = None
    last_action: int = 0
    last_explanation: Dict | None = None
    last_safety_info: Dict | None = None
    policy_probs: List[float] | None = None
    attention_weights: List[float] | None = None
    history: Dict[str, List[float]] = field(default_factory=lambda: {
        "bp": [], "hr": [], "spo2": [], "lactate": [],
        "shock": [], "mortality": [], "perfusion": [], "instability": [],
    })

    def reset_histories(self) -> None:
        for key in self.history:
            self.history[key] = []


app = FastAPI(title="ELIXIR Medical Dashboard API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

state = SessionState()
state_lock = Lock()


def _save_checkpoint(episode_number: int) -> str:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    episode_path = CHECKPOINT_DIR / f"model_episode_{episode_number}.zip"
    save_target = str(episode_path.with_suffix(""))
    state.model.save(save_target)
    state.model.save(str(LATEST_MODEL.with_suffix("")))
    state.last_checkpoint = str(episode_path)
    return str(episode_path)


def _load_latest_if_available(env):
    candidates = [
        MORTALITY_FOCUS_LATEST,
        MORTALITY_FOCUS_MODEL,
        LATEST_MODEL,
        ADAPTIVE_MODEL,
    ]
    for path in candidates:
        if path.exists() and PPO is not None:
            try:
                loaded = PPO.load(str(path), env=env)
                state.last_checkpoint = str(path)
                return loaded
            except Exception:
                continue
    return None


def _build_explanation(action: int, safety_info: dict) -> dict:
    if state.explainer is None or state.clinical_state is None:
        return {}

    probs = np.array(state.policy_probs) if state.policy_probs else None
    explanation = state.explainer.explain(
        np.array(state.clinical_state),
        action=action,
        policy_probs=probs,
        safety_info=safety_info,
        attention=np.array(state.attention_weights) if state.attention_weights else None,
    )
    return state.explainer.to_dict(explanation)


def _clinical_from_env(env, obs) -> List[float]:
    """Extract 12-dim clinical state from env or observation."""
    if hasattr(env, "patient"):
        return [float(x) for x in env.patient.get_state()]
    if hasattr(env, "env") and hasattr(env.env, "patient"):
        return [float(x) for x in env.env.patient.get_state()]
    obs = list(obs)
    if len(obs) > 12:
        return obs[-12:]
    return obs


def _serialize() -> dict:
    current = state.clinical_state or state.current_state or [0.0] * 12
    return {
        "trainingActive": state.training_active,
        "trainingStatus": state.training_status,
        "maxEpisodes": state.max_episodes,
        "currentEpisode": state.current_episode,
        "currentStep": state.current_step,
        "totalSteps": state.total_steps,
        "episodeReward": state.episode_reward,
        "episodeRewards": state.episode_rewards,
        "episodeSteps": state.episode_steps,
        "lastCheckpoint": state.last_checkpoint,
        "checkpointDir": str(CHECKPOINT_DIR),
        "lastAction": state.last_action,
        "lastActionName": ACTION_NAMES.get(state.last_action, "Unknown"),
        "current": {
            "bp": current[0], "hr": current[1], "spo2": current[2],
            "lactate": current[3], "shock": current[10], "mortality": current[11],
            "perfusion": (current[0] * current[2]) / 100.0,
            "instability": current[10] + current[11],
        },
        "history": state.history,
        "explanation": state.last_explanation,
        "safetyInfo": state.last_safety_info,
        "policyConfidence": (
            max(state.policy_probs) if state.policy_probs else None
        ),
        "policyEntropy": (
            float(-sum(p * np.log(p + 1e-8) for p in state.policy_probs))
            if state.policy_probs else None
        ),
        "policyProbs": state.policy_probs,
        "attentionWeights": state.attention_weights,
    }


def _run_steps(num_steps: int) -> None:
    if not state.training_active:
        return

    for _ in range(num_steps):
        if not state.training_active or state.current_episode >= state.max_episodes:
            state.training_active = False
            state.training_status = "completed"
            break

        action = _predict_action(state.current_state)
        safe_action, safety_info = state.risk_controller.enforce_safety_with_info(
            action, np.array(state.clinical_state or state.current_state)
        )

        if isinstance(state.model, AdaptiveSafePPO):
            state.policy_probs = state.model.get_policy_probs(
                np.array(state.current_state)
            )
            if state.policy_probs is not None:
                state.policy_probs = [float(x) for x in state.policy_probs]
            state.attention_weights = state.model.get_attention_weights()
        elif hasattr(state.model, "get_policy_probs"):
            state.policy_probs = state.model.get_policy_probs(
                np.array(state.current_state)
            )
            if state.policy_probs is not None:
                state.policy_probs = [float(x) for x in state.policy_probs]
        if hasattr(state.model, "get_attention_weights") and not isinstance(state.model, AdaptiveSafePPO):
            state.attention_weights = state.model.get_attention_weights()

        next_state, reward, terminated, truncated, step_info = state.env.step(safe_action)

        done = bool(terminated or truncated)
        state.current_step += 1
        state.total_steps += 1
        state.episode_reward += float(reward)
        state.current_state = [float(x) for x in next_state]
        state.clinical_state = _clinical_from_env(state.env, next_state)
        state.last_action = int(safe_action)
        state.last_safety_info = safety_info
        state.last_explanation = _build_explanation(safe_action, safety_info)

        bp, hr, spo2, lactate = state.clinical_state[0], state.clinical_state[1], state.clinical_state[2], state.clinical_state[3]
        shock, mortality = state.clinical_state[10], state.clinical_state[11]

        state.history["bp"].append(bp)
        state.history["hr"].append(hr)
        state.history["spo2"].append(spo2)
        state.history["lactate"].append(lactate)
        state.history["shock"].append(shock)
        state.history["mortality"].append(mortality)
        state.history["perfusion"].append((bp * spo2) / 100.0)
        state.history["instability"].append(shock + mortality)

        if done:
            learn_steps = max(64, state.current_step)
            if hasattr(state.model, "learn"):
                try:
                    state.model.learn(
                        total_timesteps=learn_steps,
                        reset_num_timesteps=False,
                        progress_bar=False,
                    )
                except TypeError:
                    state.model.learn(
                        total_timesteps=learn_steps,
                        reset_num_timesteps=False,
                    )

            state.episode_rewards.append(state.episode_reward)
            state.episode_steps.append(state.current_step)
            state.current_episode += 1
            _save_checkpoint(state.current_episode)

            if state.current_episode >= state.max_episodes:
                state.training_active = False
                state.training_status = "completed"
                break

            new_state, _ = state.env.reset()
            state.current_state = [float(x) for x in new_state]
            state.clinical_state = _clinical_from_env(state.env, new_state)
            state.current_step = 0
            state.episode_reward = 0.0
            state.reset_histories()
            state.training_status = "running"


@app.get("/health")
def health() -> dict:
    return {"ok": True, "service": "elixir-medical-api", "version": "2.0.0"}


@app.get("/api/session/state")
def get_state() -> dict:
    with state_lock:
        return _serialize()


@app.get("/api/explain/latest")
def get_latest_explanation() -> dict:
    with state_lock:
        if state.last_explanation is None:
            raise HTTPException(status_code=404, detail="No explanation available yet.")
        return {
            "explanation": state.last_explanation,
            "safetyInfo": state.last_safety_info,
            "policyProbs": state.policy_probs,
            "attentionWeights": state.attention_weights,
            "action": state.last_action,
            "actionName": ACTION_NAMES.get(state.last_action, "Unknown"),
        }


@app.post("/api/explain")
def explain_decision(payload: ExplainRequest) -> dict:
    with state_lock:
        if state.clinical_state is None:
            raise HTTPException(status_code=400, detail="No active patient state.")

        action = payload.action if payload.action is not None else state.last_action
        _, safety_info = state.risk_controller.enforce_safety_with_info(
            action, np.array(state.clinical_state)
        )
        explanation = _build_explanation(action, safety_info)
        state.last_explanation = explanation
        return {"explanation": explanation, "safetyInfo": safety_info}


@app.get("/api/benchmark/summary")
def benchmark_summary() -> dict:
    """Return latest benchmark results if available."""
    import json

    for results_path in (PUBLICATION_RESULTS, TRAINING_RESULTS):
        if results_path.exists():
            with open(results_path, encoding="utf-8") as f:
                return json.load(f)

    raise HTTPException(
        status_code=404,
        detail="No benchmark results found. Run: python scripts/run_publication_benchmark.py",
    )


@app.post("/api/session/start")
def start_session(payload: StartRequest) -> dict:
    with state_lock:
        if payload.useAdaptiveSafePPO:
            agent = _create_adaptive_agent(
                use_quantum=payload.useQuantumHybrid,
                use_neuro_symbolic=payload.useNeuroSymbolic,
            )
            env = agent.env
            state.model = agent
        else:
            agent = _create_adaptive_agent()
            env = agent.env
            state.model = agent
            if payload.reuseOnly and state.last_checkpoint == "":
                raise HTTPException(
                    status_code=400,
                    detail="No checkpoint found. Train a model first.",
                )

        state.env = env
        state.risk_controller = RiskController()
        state.explainer = ELIXIRExplainer()
        initial_state, _ = state.env.reset()

        state.training_active = True
        state.training_status = "running"
        state.max_episodes = payload.maxEpisodes
        state.current_episode = 0
        state.current_step = 0
        state.total_steps = 0
        state.episode_reward = 0.0
        state.episode_rewards = []
        state.episode_steps = []
        state.current_state = [float(x) for x in initial_state]
        state.clinical_state = _clinical_from_env(state.env, initial_state)
        state.last_explanation = None
        state.reset_histories()

        return _serialize()


@app.post("/api/session/step")
def step_session(payload: StepRequest) -> dict:
    with state_lock:
        if state.model is None or state.env is None or state.risk_controller is None:
            raise HTTPException(status_code=400, detail="Session not started.")
        _run_steps(payload.steps)
        return _serialize()


@app.post("/api/session/stop")
def stop_session() -> dict:
    with state_lock:
        state.training_active = False
        state.training_status = "paused"
        return _serialize()


@app.post("/api/session/reset")
def reset_session() -> dict:
    with state_lock:
        state.training_active = False
        state.training_status = "idle"
        state.max_episodes = 20
        state.current_episode = 0
        state.current_step = 0
        state.total_steps = 0
        state.episode_reward = 0.0
        state.episode_rewards = []
        state.episode_steps = []
        state.model = None
        state.env = None
        state.risk_controller = None
        state.explainer = None
        state.current_state = None
        state.last_explanation = None
        state.last_checkpoint = ""
        state.reset_histories()
        return _serialize()


@app.websocket("/ws/session")
async def session_stream(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            with state_lock:
                payload = _serialize()
            await websocket.send_json(payload)
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        return

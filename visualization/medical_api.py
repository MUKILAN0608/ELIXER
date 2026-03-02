from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Dict, List
import asyncio

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rl.agent import create_agent
from safety.risk_controller import RiskController

try:
    from stable_baselines3 import PPO
except Exception:  # pragma: no cover
    PPO = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "live_checkpoints"
LATEST_MODEL = CHECKPOINT_DIR / "model_latest.zip"


class StartRequest(BaseModel):
    maxEpisodes: int = Field(default=20, ge=1, le=2000)
    reuseOnly: bool = True


class StepRequest(BaseModel):
    steps: int = Field(default=5, ge=1, le=500)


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
    current_state: List[float] | None = None
    history: Dict[str, List[float]] = field(default_factory=lambda: {
        "bp": [],
        "hr": [],
        "spo2": [],
        "lactate": [],
        "shock": [],
        "mortality": [],
        "perfusion": [],
        "instability": [],
    })

    def reset_histories(self) -> None:
        for key in self.history:
            self.history[key] = []


app = FastAPI(title="ELIXIR Medical Dashboard API", version="1.0.0")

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
    state.model.save(str(episode_path))
    state.model.save(str(LATEST_MODEL))
    state.last_checkpoint = str(episode_path)
    return str(episode_path)


def _load_latest_if_available(env):
    if not LATEST_MODEL.exists() or PPO is None:
        return None
    try:
        loaded = PPO.load(str(LATEST_MODEL), env=env)
        state.last_checkpoint = str(LATEST_MODEL)
        return loaded
    except Exception:
        return None


def _serialize() -> dict:
    current = state.current_state or [0.0] * 12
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
        "current": {
            "bp": current[0],
            "hr": current[1],
            "spo2": current[2],
            "lactate": current[3],
            "shock": current[10],
            "mortality": current[11],
            "perfusion": (current[0] * current[2]) / 100.0,
            "instability": current[10] + current[11],
        },
        "history": state.history,
    }


def _run_steps(num_steps: int) -> None:
    if not state.training_active:
        return

    for _ in range(num_steps):
        if not state.training_active or state.current_episode >= state.max_episodes:
            state.training_active = False
            state.training_status = "completed"
            break

        action, _ = state.model.predict(state.current_state)
        safe_action = state.risk_controller.enforce_safety(action, state.current_state)
        next_state, reward, terminated, truncated, _ = state.env.step(safe_action)

        done = bool(terminated or truncated)
        state.current_step += 1
        state.total_steps += 1
        state.episode_reward += float(reward)
        state.current_state = [float(x) for x in next_state]

        bp, hr, spo2, lactate = state.current_state[0], state.current_state[1], state.current_state[2], state.current_state[3]
        shock, mortality = state.current_state[10], state.current_state[11]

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
            state.model.learn(
                total_timesteps=learn_steps,
                reset_num_timesteps=False,
                progress_bar=False,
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
            state.current_step = 0
            state.episode_reward = 0.0
            state.reset_histories()
            state.training_status = "running"


@app.get("/health")
def health() -> dict:
    return {"ok": True, "service": "elixir-medical-api"}


@app.get("/api/session/state")
def get_state() -> dict:
    with state_lock:
        return _serialize()


@app.post("/api/session/start")
def start_session(payload: StartRequest) -> dict:
    with state_lock:
        model, env = create_agent()
        resumed = _load_latest_if_available(env)

        if payload.reuseOnly and resumed is None:
            raise HTTPException(
                status_code=400,
                detail="Reuse-only mode is enabled, but model_latest.zip was not found or is not loadable.",
            )

        state.model = resumed if resumed is not None else model
        state.env = env
        state.risk_controller = RiskController()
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
        state.current_state = None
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

# ============================================================
# visualization/dashboard.py
# ELIXIR Live Training Dashboard with Streamlit
# ============================================================

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Allow running from either project root or visualization/ directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.agent import create_agent
from safety.risk_controller import RiskController

try:
    from stable_baselines3 import PPO
except Exception:  # pragma: no cover
    PPO = None


st.set_page_config(
    page_title="ELIXIR Live Training",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _empty_history():
    return {
        "bp": [],
        "hr": [],
        "spo2": [],
        "lactate": [],
        "shock": [],
        "mortality": [],
    }


def init_session() -> None:
    defaults = {
        "initialized": True,
        "training_active": False,
        "episode_rewards": [],
        "episode_steps": [],
        "current_episode": 0,
        "total_steps": 0,
        "model": None,
        "env": None,
        "risk_controller": None,
        "current_state": None,
        "episode_reward": 0.0,
        "episode_step": 0,
        "state_history": _empty_history(),
        "done": False,
        "checkpoint_dir": str(PROJECT_ROOT / "models" / "live_checkpoints"),
        "last_checkpoint": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def save_checkpoint(episode_number: int) -> None:
    checkpoint_dir = Path(st.session_state.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    episode_path = checkpoint_dir / f"model_episode_{episode_number}.zip"
    latest_path = checkpoint_dir / "model_latest.zip"

    st.session_state.model.save(str(episode_path))
    st.session_state.model.save(str(latest_path))
    st.session_state.last_checkpoint = str(episode_path)


def load_latest_checkpoint_if_available(env):
    latest_path = Path(st.session_state.checkpoint_dir) / "model_latest.zip"

    if not latest_path.exists() or PPO is None:
        return None

    try:
        loaded_model = PPO.load(str(latest_path), env=env)
        st.session_state.last_checkpoint = str(latest_path)
        return loaded_model
    except Exception:
        return None


def start_training() -> None:
    st.session_state.training_active = True
    st.session_state.episode_rewards = []
    st.session_state.episode_steps = []
    st.session_state.current_episode = 0
    st.session_state.total_steps = 0

    with st.spinner("Initializing agent and environment..."):
        st.session_state.model, st.session_state.env = create_agent()
        resumed_model = load_latest_checkpoint_if_available(st.session_state.env)
        if resumed_model is None:
            st.session_state.training_active = False
            st.session_state.model = None
            st.session_state.env = None
            st.error("Reuse-only mode: `model_latest.zip` not found or PPO is unavailable. Train once from script to create a checkpoint, then start dashboard.")
            return

        st.session_state.model = resumed_model
        st.session_state.risk_controller = RiskController()

    st.session_state.current_state, _ = st.session_state.env.reset()
    st.session_state.episode_reward = 0.0
    st.session_state.episode_step = 0
    st.session_state.state_history = _empty_history()
    st.session_state.done = False


def run_training_steps(max_episodes: int, num_steps: int) -> None:
    for _ in range(num_steps):
        if not st.session_state.training_active:
            break
        if st.session_state.current_episode >= max_episodes:
            st.session_state.training_active = False
            break

        action, _ = st.session_state.model.predict(st.session_state.current_state)
        safe_action = st.session_state.risk_controller.enforce_safety(
            action,
            st.session_state.current_state,
        )

        next_state, reward, terminated, truncated, _ = st.session_state.env.step(safe_action)
        st.session_state.done = bool(terminated or truncated)

        st.session_state.episode_reward += float(reward)
        st.session_state.episode_step += 1
        st.session_state.total_steps += 1

        st.session_state.state_history["bp"].append(float(next_state[0]))
        st.session_state.state_history["hr"].append(float(next_state[1]))
        st.session_state.state_history["spo2"].append(float(next_state[2]))
        st.session_state.state_history["lactate"].append(float(next_state[3]))
        st.session_state.state_history["shock"].append(float(next_state[10]))
        st.session_state.state_history["mortality"].append(float(next_state[11]))

        st.session_state.current_state = next_state

        if st.session_state.done:
            learn_steps = max(64, st.session_state.episode_step)
            st.session_state.model.learn(
                total_timesteps=learn_steps,
                reset_num_timesteps=False,
                progress_bar=False,
            )

            st.session_state.episode_rewards.append(st.session_state.episode_reward)
            st.session_state.episode_steps.append(st.session_state.episode_step)
            st.session_state.current_episode += 1
            save_checkpoint(st.session_state.current_episode)

            if st.session_state.current_episode >= max_episodes:
                st.session_state.training_active = False
                break

            st.session_state.current_state, _ = st.session_state.env.reset()
            st.session_state.episode_reward = 0.0
            st.session_state.episode_step = 0
            st.session_state.state_history = _empty_history()
            st.session_state.done = False


def render_vitals() -> None:
    if st.session_state.current_state is None or not st.session_state.state_history["bp"]:
        return

    st.subheader("🩺 Current Patient Status")

    state = st.session_state.current_state
    vcol1, vcol2, vcol3, vcol4 = st.columns(4)
    vcol1.metric("Blood Pressure", f"{state[0]:.1f} mmHg", delta=f"{state[0] - 100:.1f}")
    vcol2.metric("Heart Rate", f"{state[1]:.1f} bpm", delta=f"{state[1] - 80:.1f}")
    vcol3.metric("SpO₂", f"{state[2]:.1f}%", delta=f"{state[2] - 95:.1f}")
    vcol4.metric(
        "Mortality Risk",
        f"{state[11]:.1%}",
        delta=f"{state[11] - 0.5:.1%}",
        delta_color="inverse",
    )

    st.subheader("📈 Real-time Vitals")
    history = st.session_state.state_history
    steps = list(range(len(history["bp"])))

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    axes[0, 0].plot(steps, history["bp"], color="#1f77b4", linewidth=2)
    axes[0, 0].axhline(y=90, color="green", linestyle="--", alpha=0.5, label="Target")
    axes[0, 0].set_title("Blood Pressure", fontweight="bold")
    axes[0, 0].set_ylabel("mmHg")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(steps, history["spo2"], color="#ff7f0e", linewidth=2)
    axes[0, 1].axhline(y=95, color="green", linestyle="--", alpha=0.5, label="Target")
    axes[0, 1].set_title("Oxygen Saturation", fontweight="bold")
    axes[0, 1].set_ylabel("%")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    axes[1, 0].plot(steps, history["shock"], color="#d62728", linewidth=2)
    axes[1, 0].axhline(y=1.0, color="orange", linestyle="--", alpha=0.5, label="Warning")
    axes[1, 0].set_title("Shock Index", fontweight="bold")
    axes[1, 0].set_xlabel("Step")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(steps, history["mortality"], color="#9467bd", linewidth=2)
    axes[1, 1].fill_between(steps, history["mortality"], alpha=0.3, color="#9467bd")
    axes[1, 1].set_title("Mortality Risk", fontweight="bold")
    axes[1, 1].set_xlabel("Step")
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_training_progress() -> None:
    if not st.session_state.episode_rewards:
        return

    st.subheader("📊 Training Progress")
    episodes = list(range(1, len(st.session_state.episode_rewards) + 1))

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(
            episodes,
            st.session_state.episode_rewards,
            marker="o",
            linewidth=2,
            markersize=6,
            color="#2ca02c",
        )
        if len(st.session_state.episode_rewards) >= 3:
            window = min(3, len(st.session_state.episode_rewards))
            moving_avg = pd.Series(st.session_state.episode_rewards).rolling(window=window).mean()
            ax.plot(
                episodes,
                moving_avg,
                "--",
                linewidth=2,
                color="red",
                alpha=0.7,
                label=f"{window}-Ep MA",
            )
            ax.legend()
        ax.set_title("Episode Rewards", fontsize=12, fontweight="bold")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total Reward")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(
            episodes,
            st.session_state.episode_steps,
            color="#17becf",
            alpha=0.7,
            edgecolor="black",
        )
        ax.set_title("Survival Steps", fontsize=12, fontweight="bold")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Steps")
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def main() -> None:
    init_session()

    st.sidebar.title("⚙️ Training Controls")
    max_episodes = st.sidebar.number_input("Max Episodes", min_value=1, max_value=1000, value=10, step=1)
    steps_per_update = st.sidebar.slider("Steps per Update", min_value=1, max_value=20, value=5, step=1)
    auto_run = st.sidebar.checkbox("🔄 Auto-run training", value=False)
    st.sidebar.caption("Mode: Reuse-only (`model_latest.zip`) ")
    st.sidebar.caption(f"Checkpoints: {st.session_state.checkpoint_dir}")

    if st.sidebar.button("🚀 Start Training", disabled=st.session_state.training_active):
        start_training()
        st.rerun()

    if st.sidebar.button("⏸️ Stop Training", disabled=not st.session_state.training_active):
        st.session_state.training_active = False
        st.rerun()

    if st.sidebar.button("▶️ Run Steps", disabled=not st.session_state.training_active):
        run_training_steps(max_episodes, steps_per_update)
        st.rerun()

    if st.sidebar.button("🔄 Reset Dashboard"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    st.title("🏥 ELIXIR Live Training Dashboard")
    st.markdown("**Real-time RL Agent Training for Trauma Care**")
    st.divider()

    if st.session_state.model is not None:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Episode", f"{st.session_state.current_episode + 1}/{max_episodes}")
        col2.metric("Current Step", st.session_state.episode_step)
        col3.metric("Episode Reward", f"{st.session_state.episode_reward:.2f}")
        status_text = "🟢 Running" if st.session_state.training_active else "⏸️ Paused"
        col4.metric("Status", status_text)
        if st.session_state.last_checkpoint:
            st.caption(f"Last checkpoint: {st.session_state.last_checkpoint}")

    render_vitals()
    render_training_progress()

    if st.session_state.model is None:
        st.info("👈 Click Start Training in the sidebar to begin live training visualization")

    if (not st.session_state.training_active) and st.session_state.current_episode >= max_episodes and st.session_state.current_episode > 0:
        st.success(f"✅ Training complete! Completed {st.session_state.current_episode} episodes.")

    if st.session_state.training_active and auto_run:
        run_training_steps(max_episodes, steps_per_update)
        time.sleep(0.05)
        st.rerun()


if __name__ == "__main__":
    main()

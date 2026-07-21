# ============================================================
# ELIXIR TRAINING PIPELINE
# train.py
# Full Training Loop for Transformer Distributional Agent
# ============================================================

import numpy as np
from collections import deque
import torch

from env.trauma_env import TraumaEnv
from rl.agent import ELIXIRAgent


# ------------------------------------------------------------
# TRAIN SETTINGS
# ------------------------------------------------------------
TOTAL_TIMESTEPS = 50_000
SEQ_LEN = 8
SAVE_PATH = "elixir_model.pt"
LOG_INTERVAL = 1000


# ------------------------------------------------------------
# INITIALIZE ENVIRONMENT
# ------------------------------------------------------------
env = TraumaEnv()

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

agent = ELIXIRAgent(
    state_dim=state_dim,
    action_dim=action_dim,
    seq_len=SEQ_LEN
)

print("✅ ELIXIR Agent Initialized")


# ------------------------------------------------------------
# SEQUENCE BUFFER (Transformer Memory)
# ------------------------------------------------------------
state_history = deque(maxlen=SEQ_LEN)


def pad_sequence(history):
    """
    Pads sequence for early timesteps.
    """
    seq = list(history)

    while len(seq) < SEQ_LEN:
        seq.insert(0, seq[0])

    return np.array(seq, dtype=np.float32)


# ------------------------------------------------------------
# TRAIN LOOP
# ------------------------------------------------------------
state, _ = env.reset()

for _ in range(SEQ_LEN):
    state_history.append(state)

episode_reward = 0
episode = 0

for step in range(1, TOTAL_TIMESTEPS + 1):

    # ----------------------------------------
    # Build transformer input
    # ----------------------------------------
    state_seq = pad_sequence(state_history)

    # select action
    action = agent.select_action(
        state_seq,
        env.patient.params
    )

    # environment step
    next_state, reward, terminated, truncated, info = env.step(action)

    done = terminated or truncated

    # next sequence
    next_history = state_history.copy()
    next_history.append(next_state)
    next_seq = pad_sequence(next_history)

    # meta features
    meta = agent.extract_meta(env.patient.params)

    # store transition
    agent.store((
        state_seq,
        meta,
        action,
        reward,
        next_seq,
        done
    ))

    # learning update
    loss = agent.update()

    # update history
    state_history.append(next_state)
    state = next_state

    episode_reward += reward

    # ----------------------------------------
    # Episode Reset
    # ----------------------------------------
    if done:
        state, _ = env.reset()
        state_history.clear()

        for _ in range(SEQ_LEN):
            state_history.append(state)

        print(
            f"Episode {episode} | Reward: {episode_reward:.2f}"
        )

        episode_reward = 0
        episode += 1

    # ----------------------------------------
    # Logging
    # ----------------------------------------
    if step % LOG_INTERVAL == 0:
        print(
            f"Step {step}/{TOTAL_TIMESTEPS} | "
            f"Loss: {loss:.4f}"
        )

    # ----------------------------------------
    # Save checkpoint
    # ----------------------------------------
    if step % 10000 == 0:
        agent.save(SAVE_PATH)
        print(" Model checkpoint saved")


# ------------------------------------------------------------
# FINAL SAVE
# ------------------------------------------------------------
agent.save(SAVE_PATH)

print("Training Complete")
print(f"Model saved to {SAVE_PATH}")
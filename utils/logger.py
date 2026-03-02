# ============================================================
# utils/logger.py
# ELIXIR Experiment Logger
# CSV + Console + Episode Summary Logging
# ============================================================

import csv
import os
from datetime import datetime


class Logger:
    """
    Clean experiment logger for ELIXIR.

    Features:
    - CSV step logging
    - Episode summaries
    - Console logging
    - Automatic experiment folders
    """

    # --------------------------------------------------------
    # INIT
    # --------------------------------------------------------
    def __init__(self, log_dir="logs"):

        os.makedirs(log_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.file_path = os.path.join(
            log_dir,
            f"run_{timestamp}.csv"
        )

        self.summary_path = os.path.join(
            log_dir,
            f"summary_{timestamp}.csv"
        )

        # open files once (faster)
        self.file = open(self.file_path, mode="w", newline="")
        self.writer = csv.writer(self.file)

        self.summary_file = open(self.summary_path, mode="w", newline="")
        self.summary_writer = csv.writer(self.summary_file)

        # headers
        self.writer.writerow([
            "step",
            "bp",
            "hr",
            "spo2",
            "lactate",
            "shock",
            "mortality",
            "action",
            "reward",
            "catastrophic"
        ])

        self.summary_writer.writerow([
            "episode",
            "mean_bp",
            "mean_shock",
            "mean_mortality",
            "total_reward",
            "survival_steps"
        ])

        self.step_counter = 0

        self.log_message("Logger initialized")

    # --------------------------------------------------------
    # STEP LOGGING
    # --------------------------------------------------------
    def log_step(self, step_or_state, state_or_reward=None, reward=None, action=None, catastrophic=False):
        """
        Logs single timestep.
        """

        if reward is None:
            state = step_or_state
            reward = state_or_reward
        else:
            self.step_counter = int(step_or_state)
            state = state_or_reward

        bp = state[0]
        hr = state[1]
        spo2 = state[2]
        lactate = state[3]

        shock = state[10] if len(state) > 10 else state[-1]
        mortality = state[-1]

        self.writer.writerow([
            self.step_counter,
            bp,
            hr,
            spo2,
            lactate,
            shock,
            mortality,
            action,
            reward,
            catastrophic
        ])

        self.step_counter += 1

    # --------------------------------------------------------
    # EPISODE SUMMARY
    # --------------------------------------------------------
    def log_episode(self, episode, summary_dict):
        """
        Logs aggregated episode metrics.
        """

        self.summary_writer.writerow([
            episode,
            summary_dict.get("mean_bp"),
            summary_dict.get("mean_shock"),
            summary_dict.get("mean_mortality_risk"),
            summary_dict.get("total_reward"),
            summary_dict.get("survival_steps")
        ])

        self.file.flush()
        self.summary_file.flush()

        self.log_message(f"Episode {episode} summary saved")

    # --------------------------------------------------------
    # CONSOLE LOG
    # --------------------------------------------------------
    def log_message(self, message):

        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] [ELIXIR] {message}")

    # --------------------------------------------------------
    # CLOSE LOGGER
    # --------------------------------------------------------
    def close(self):
        self.file.close()
        self.summary_file.close()
        self.log_message("Logger closed")
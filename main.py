import numpy as np
from rl.agent import create_agent
from safety.risk_controller import RiskController
from utils.metrics import MetricsTracker
from utils.logger import Logger
from env.trauma_env import TraumaEnv

def train_model():
    model, env = create_agent()
    model.learn(total_timesteps=50000)
    model.save("elixir_model")
    return model

def evaluate_model(model, episodes=5):

    env = TraumaEnv()
    risk = RiskController()
    metrics = MetricsTracker()
    logger = Logger()

    for episode in range(episodes):

        state, _ = env.reset()
        done = False
        step = 0

        metrics.reset()

        while not done and step < 200:

            action, _ = model.predict(state)
            action = risk.enforce_safety(action)

            next_state, reward, done, _, _ = env.step(action)

            risk_penalty, catastrophic = risk.evaluate_risk(next_state)
            reward += risk_penalty

            metrics.update(next_state, reward)
            logger.log_step(step, next_state, reward)

            state = next_state
            step += 1

            if catastrophic:
                logger.log_message("Catastrophic instability detected.")
                break

        summary = metrics.compute_summary()
        logger.log_message(f"Episode {episode+1} Summary: {summary}")

def main():
    print("Starting ELIXIR Training...")
    model = train_model()

    print("Evaluating ELIXIR...")
    evaluate_model(model)

    print("ELIXIR Execution Complete.")

if __name__ == "__main__":
    main()
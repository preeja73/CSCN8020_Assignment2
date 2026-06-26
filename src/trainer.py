"""Training loop for Q-Learning."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.metrics_logger import MetricsLogger
    from src.qlearning_agent import QLearningAgent
    from src.taxi_environment import TaxiEnvironmentManager
    from src.training_logger import setup_training_logger
else:
    from .metrics_logger import MetricsLogger
    from .qlearning_agent import QLearningAgent
    from .taxi_environment import TaxiEnvironmentManager
    from .training_logger import setup_training_logger


class QLearningTrainer:
    """Runs episodic Q-Learning training and evaluation."""

    def __init__(
        self,
        env_manager: TaxiEnvironmentManager,
        agent: QLearningAgent,
        metrics: MetricsLogger,
        log_path: str | Path = "logs/qlearning_experiments.log",
        log_interval: int = 200,
    ):
        self.env_manager = env_manager
        self.agent = agent
        self.metrics = metrics
        self.log_path = Path(log_path)
        self.log_interval = log_interval
        self.logger = setup_training_logger(self.log_path, metrics.experiment_name)

    def train(self, num_episodes: int) -> MetricsLogger:
        self.logger.info("Starting training: %s", self.metrics.experiment_name)
        self.logger.info(
            "Hyperparameters | alpha=%s | epsilon=%s | gamma=%s | episodes=%s",
            self.agent.alpha,
            self.agent.epsilon,
            self.agent.gamma,
            num_episodes,
        )

        for episode in range(num_episodes):
            state = self.env_manager.reset()
            done = False
            total_return = 0.0
            steps = 0

            while not done:
                action = self.agent.select_action(state, training=True)
                next_state, reward, done = self.env_manager.step(action)
                self.agent.update(state, action, reward, next_state, done)
                total_return += reward
                steps += 1
                state = next_state

            self.metrics.log_episode(total_return, steps)

            if (episode + 1) % self.log_interval == 0 or episode == 0:
                self.logger.info(
                    "Episode %s/%s | return=%.2f | steps=%s | avg_return=%.2f",
                    episode + 1,
                    num_episodes,
                    total_return,
                    steps,
                    self.metrics.average_return,
                )

        summary = self.metrics.summary()
        self.logger.info("Training complete | %s", summary)
        return self.metrics

    def evaluate(self, num_episodes: int = 100) -> dict[str, float]:
        """Evaluate greedy policy without exploration."""
        returns = []
        steps_list = []

        for _ in range(num_episodes):
            state = self.env_manager.reset()
            done = False
            total_return = 0.0
            steps = 0

            while not done:
                action = self.agent.select_action(state, training=False)
                next_state, reward, done = self.env_manager.step(action)
                total_return += reward
                steps += 1
                state = next_state

            returns.append(total_return)
            steps_list.append(steps)

        result = {
            "evaluation_episodes": num_episodes,
            "mean_return": float(sum(returns) / len(returns)),
            "mean_steps": float(sum(steps_list) / len(steps_list)),
        }
        self.logger.info("Evaluation complete | %s", result)
        return result


if __name__ == "__main__":
    env_manager = TaxiEnvironmentManager(seed=42)
    agent = QLearningAgent(
        num_states=env_manager.num_states,
        num_actions=env_manager.num_actions,
        alpha=0.1,
        gamma=0.9,
        epsilon=0.1,
    )
    metrics = MetricsLogger(experiment_name="Trainer Demo")
    trainer = QLearningTrainer(env_manager, agent, metrics)

    trainer.train(num_episodes=50)
    evaluation = trainer.evaluate(num_episodes=10)

    print("Training summary:", metrics.summary())
    print("Evaluation:", evaluation)
    env_manager.close()

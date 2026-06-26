"""Run baseline and hyperparameter experiments."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

# Support both `python -m src.experiment_runner` and direct file execution
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.metrics_logger import MetricsLogger
    from src.plot_manager import PlotManager
    from src.qlearning_agent import QLearningAgent
    from src.taxi_environment import TaxiEnvironmentManager
    from src.trainer import QLearningTrainer
else:
    from .metrics_logger import MetricsLogger
    from .plot_manager import PlotManager
    from .qlearning_agent import QLearningAgent
    from .taxi_environment import TaxiEnvironmentManager
    from .trainer import QLearningTrainer


@dataclass
class ExperimentConfig:
    name: str
    alpha: float
    epsilon: float
    gamma: float = 0.9
    episodes: int = 2000
    seed: int = 42


class ExperimentRunner:
    """Coordinates environment setup, training, plotting, and logging."""

    def __init__(
        self,
        plots_dir: str | Path = "plots",
        logs_dir: str | Path = "logs",
        log_file: str = "qlearning_experiments.log",
    ):
        self.plots_dir = Path(plots_dir)
        self.logs_dir = Path(logs_dir)
        self.log_file = self.logs_dir / log_file
        self.plot_manager = PlotManager(self.plots_dir)
        self.results: dict[str, MetricsLogger] = {}

    def run_experiment(self, config: ExperimentConfig) -> MetricsLogger:
        env_manager = TaxiEnvironmentManager(seed=config.seed)
        agent = QLearningAgent(
            num_states=env_manager.num_states,
            num_actions=env_manager.num_actions,
            alpha=config.alpha,
            gamma=config.gamma,
            epsilon=config.epsilon,
            seed=config.seed,
        )
        metrics = MetricsLogger(experiment_name=config.name)
        trainer = QLearningTrainer(
            env_manager=env_manager,
            agent=agent,
            metrics=metrics,
            log_path=self.log_file,
        )

        trainer.train(config.episodes)
        evaluation = trainer.evaluate(num_episodes=100)

        plot_name = f"{config.name.replace(' ', '_').lower()}.png"
        self.plot_manager.plot_training_metrics(metrics, plot_name, config.name)
        hist_name = f"{config.name.replace(' ', '_').lower()}_returns_hist.png"
        self.plot_manager.plot_return_histogram(metrics, hist_name, config.name)
        self.results[config.name] = metrics
        self.results[config.name].evaluation = evaluation
        env_manager.close()
        return metrics

    def compare_experiments(self, filename: str = "experiment_comparison.png") -> Path:
        return self.plot_manager.plot_experiment_comparison(self.results, filename)


def main() -> None:
    """Run baseline, hyperparameter, and best-combination experiments."""
    runner = ExperimentRunner()
    gamma = 0.9
    episodes = 2000

    configs = [
        ExperimentConfig(name="Baseline", alpha=0.1, epsilon=0.1, gamma=gamma, episodes=episodes),
        ExperimentConfig(name="Alpha 0.01", alpha=0.01, epsilon=0.1, gamma=gamma, episodes=episodes),
        ExperimentConfig(name="Alpha 0.001", alpha=0.001, epsilon=0.1, gamma=gamma, episodes=episodes),
        ExperimentConfig(name="Alpha 0.2", alpha=0.2, epsilon=0.1, gamma=gamma, episodes=episodes),
        ExperimentConfig(name="Epsilon 0.2", alpha=0.1, epsilon=0.2, gamma=gamma, episodes=episodes),
        ExperimentConfig(name="Epsilon 0.3", alpha=0.1, epsilon=0.3, gamma=gamma, episodes=episodes),
        ExperimentConfig(name="Best Combination", alpha=0.2, epsilon=0.1, gamma=gamma, episodes=episodes),
    ]

    for config in configs:
        print(f"\nRunning: {config.name}")
        summary = runner.run_experiment(config).summary()
        print(summary)

    comparison_path = runner.compare_experiments()
    print(f"\nSaved comparison plot: {comparison_path}")


if __name__ == "__main__":
    main()

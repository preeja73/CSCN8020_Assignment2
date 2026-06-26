"""Collect and summarize training metrics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MetricsLogger:
    """Stores per-episode returns, steps, and derived summaries."""

    experiment_name: str
    episode_returns: list[float] = field(default_factory=list)
    episode_steps: list[int] = field(default_factory=list)

    def log_episode(self, total_return: float, steps: int) -> None:
        self.episode_returns.append(total_return)
        self.episode_steps.append(steps)

    @property
    def num_episodes(self) -> int:
        return len(self.episode_returns)

    @property
    def total_steps(self) -> int:
        return int(sum(self.episode_steps))

    @property
    def average_return(self) -> float:
        if not self.episode_returns:
            return 0.0
        return float(np.mean(self.episode_returns))

    @property
    def average_steps(self) -> float:
        if not self.episode_steps:
            return 0.0
        return float(np.mean(self.episode_steps))

    def rolling_average_return(self, window: int = 50) -> np.ndarray:
        returns = np.array(self.episode_returns, dtype=float)
        if len(returns) < window:
            return returns.copy()
        return np.convolve(returns, np.ones(window) / window, mode="valid")

    def summary(self) -> dict[str, float | int | str]:
        return {
            "experiment_name": self.experiment_name,
            "total_episodes": self.num_episodes,
            "total_steps": self.total_steps,
            "average_return": self.average_return,
            "average_steps": self.average_steps,
            "final_return": self.episode_returns[-1] if self.episode_returns else 0.0,
            "best_return": max(self.episode_returns) if self.episode_returns else 0.0,
        }


if __name__ == "__main__":
    logger = MetricsLogger(experiment_name="Demo")
    for episode_return, steps in [(-100.0, 50), (-20.0, 20), (8.0, 13)]:
        logger.log_episode(episode_return, steps)

    print(logger.summary())
    print("Rolling average return:", logger.rolling_average_return(window=2))

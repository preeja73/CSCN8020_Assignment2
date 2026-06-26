"""Plot generation for Assignment 2 metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.metrics_logger import MetricsLogger
else:
    from .metrics_logger import MetricsLogger


class PlotManager:
    """Creates and saves required training plots."""

    def __init__(self, output_dir: str | Path = "plots"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _add_mean_line(self, axis, mean_value: float, orientation: str = "horizontal") -> None:
        if orientation == "horizontal":
            axis.axhline(mean_value, linestyle="--", linewidth=2, label=f"Mean = {mean_value:.2f}")
        else:
            axis.axvline(mean_value, linestyle="--", linewidth=2, label=f"Mean = {mean_value:.2f}")

    def plot_training_metrics(
        self,
        metrics: MetricsLogger,
        filename: str,
        title_prefix: str,
        rolling_window: int = 50,
    ) -> Path:
        """Plot return, steps, and rolling average return on one screen."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        episodes = np.arange(1, metrics.num_episodes + 1)
        mean_return = metrics.average_return
        mean_steps = metrics.average_steps

        axes[0].plot(episodes, metrics.episode_returns, alpha=0.35, label="Return")
        self._add_mean_line(axes[0], mean_return)
        axes[0].scatter(len(episodes), mean_return, s=100, zorder=5)
        axes[0].annotate(
            f"Mean = {mean_return:.2f}",
            xy=(len(episodes), mean_return),
            xytext=(-120, 20),
            textcoords="offset points",
        )
        axes[0].set_title(f"{title_prefix}: Return per Episode")
        axes[0].set_xlabel("Episode")
        axes[0].set_ylabel("Return")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(episodes, metrics.episode_steps, alpha=0.35, label="Steps")
        self._add_mean_line(axes[1], mean_steps)
        axes[1].scatter(len(episodes), mean_steps, s=100, zorder=5)
        axes[1].annotate(
            f"Mean = {mean_steps:.2f}",
            xy=(len(episodes), mean_steps),
            xytext=(-120, 20),
            textcoords="offset points",
        )
        axes[1].set_title(f"{title_prefix}: Steps per Episode")
        axes[1].set_xlabel("Episode")
        axes[1].set_ylabel("Steps")
        axes[1].legend()
        axes[1].grid(True)

        rolling = metrics.rolling_average_return(rolling_window)
        rolling_episodes = np.arange(rolling_window, metrics.num_episodes + 1)
        axes[2].plot(rolling_episodes, rolling, linewidth=2, label=f"{rolling_window}-episode avg")
        self._add_mean_line(axes[2], mean_return)
        if len(rolling_episodes) > 0:
            axes[2].scatter(rolling_episodes[-1], mean_return, s=100, zorder=5)
            axes[2].annotate(
                f"Mean = {mean_return:.2f}",
                xy=(rolling_episodes[-1], mean_return),
                xytext=(-120, 20),
                textcoords="offset points",
            )
        axes[2].set_title(f"{title_prefix}: Average Return Over Time")
        axes[2].set_xlabel("Episode")
        axes[2].set_ylabel("Average Return")
        axes[2].legend()
        axes[2].grid(True)

        plt.tight_layout()
        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def plot_return_histogram(
        self,
        metrics: MetricsLogger,
        filename: str,
        title_prefix: str,
    ) -> Path:
        """Plot episode return distribution with mean line."""
        fig, ax = plt.subplots(figsize=(10, 6))
        mean_return = metrics.average_return
        ax.hist(metrics.episode_returns, bins=20, edgecolor="black")
        self._add_mean_line(ax, mean_return, orientation="vertical")
        ax.text(
            mean_return,
            ax.get_ylim()[1] * 0.8,
            f"Mean = {mean_return:.2f}",
            rotation=90,
        )
        ax.set_title(f"{title_prefix}: Distribution of Episode Returns")
        ax.set_xlabel("Return")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def plot_experiment_comparison(
        self,
        experiment_metrics: dict[str, MetricsLogger],
        filename: str = "experiment_comparison.png",
        metric: str = "average_return",
    ) -> Path:
        """Compare average return across experiments."""
        names = list(experiment_metrics.keys())
        values = [experiment_metrics[name].summary()[metric] for name in names]

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(names, values)
        overall_mean = float(np.mean(values))
        self._add_mean_line(ax, overall_mean)

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.2f}", ha="center", va="bottom")

        ax.set_title("Experiment Comparison: Average Return")
        ax.set_xlabel("Experiment")
        ax.set_ylabel("Average Return")
        ax.legend()
        ax.grid(axis="y")

        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path


if __name__ == "__main__":
    demo_metrics = MetricsLogger(experiment_name="Demo Plot")
    demo_returns = [-100, -50, -20, 0, 5, 8, 7, 8]
    demo_steps = [40, 30, 25, 20, 18, 15, 14, 13]

    for episode_return, steps in zip(demo_returns, demo_steps):
        demo_metrics.log_episode(episode_return, steps)

    plot_manager = PlotManager(output_dir="plots")
    output = plot_manager.plot_training_metrics(
        demo_metrics,
        filename="plot_manager_demo.png",
        title_prefix="Demo Plot",
        rolling_window=3,
    )
    hist = plot_manager.plot_return_histogram(demo_metrics, "plot_manager_demo_hist.png", "Demo Plot")
    print(f"Saved demo plot: {output}")
    print(f"Saved demo histogram: {hist}")

"""File logging for algorithm execution."""

from __future__ import annotations

import logging
from pathlib import Path


def setup_training_logger(log_path: str | Path, experiment_name: str) -> logging.Logger:
    """Create a readable training log file for one experiment run."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(f"assignment2.{experiment_name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


if __name__ == "__main__":
    log_path = Path("logs/training_logger_demo.log")
    logger = setup_training_logger(log_path, "Demo")
    logger.info("Training logger demo started")
    logger.info("Hyperparameters | alpha=0.1 | epsilon=0.1 | gamma=0.9 | episodes=2000")
    logger.info("Episode 1/2000 | return=-470.00 | steps=200 | avg_return=-470.00")
    logger.info("Training complete | demo entry written")

    print(f"Demo log written to: {log_path.resolve()}")
    print("Full assignment log: logs/qlearning_experiments.log")
    print(log_path.read_text())

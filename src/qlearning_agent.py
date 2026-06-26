"""Q-Learning agent for tabular control."""

from __future__ import annotations

import numpy as np


class QLearningAgent:
    """Tabular Q-Learning agent with epsilon-greedy exploration."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.9,
        epsilon: float = 0.1,
        seed: int | None = 42,
    ):
        self.num_states = num_states
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((num_states, num_actions))

    def select_action(self, state: int, training: bool = True) -> int:
        """Epsilon-greedy action selection during training; greedy at evaluation."""
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.num_actions))
        return int(np.argmax(self.q_table[state]))

    def update(self, state: int, action: int, reward: float, next_state: int, done: bool) -> float:
        """Apply the Q-Learning TD update and return TD error."""
        current_q = self.q_table[state, action]
        max_next_q = 0.0 if done else float(np.max(self.q_table[next_state]))
        target = reward + self.gamma * max_next_q
        td_error = target - current_q
        self.q_table[state, action] += self.alpha * td_error
        return float(td_error)

    def greedy_policy(self, state: int) -> int:
        return int(np.argmax(self.q_table[state]))

    def get_q_table(self) -> np.ndarray:
        return self.q_table.copy()


if __name__ == "__main__":
    agent = QLearningAgent(num_states=500, num_actions=6, alpha=0.1, gamma=0.9, epsilon=0.1)
    state, action, reward, next_state = 0, 2, -1.0, 1

    action = agent.select_action(state, training=True)
    td_error = agent.update(state, action, reward, next_state, done=False)

    print("Selected action:", action)
    print("TD error:", round(td_error, 4))
    print("Updated Q-value:", round(agent.q_table[state, action], 4))
    print("Greedy action in state 0:", agent.greedy_policy(0))

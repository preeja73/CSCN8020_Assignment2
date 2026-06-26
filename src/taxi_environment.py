"""Environment handling for the Taxi Gymnasium environment."""

from __future__ import annotations

import gymnasium as gym


ACTION_NAMES = {
    0: "Move south (down)",
    1: "Move north (up)",
    2: "Move east (right)",
    3: "Move west (left)",
    4: "Pickup passenger",
    5: "Drop off passenger",
}

PASSENGER_LOCATIONS = {
    0: "Red",
    1: "Green",
    2: "Yellow",
    3: "Blue",
    4: "In taxi",
}

DESTINATIONS = {
    0: "Red",
    1: "Green",
    2: "Yellow",
    3: "Blue",
}


class TaxiEnvironmentManager:
    """Creates and inspects the Taxi Gymnasium environment (Taxi-v4, same structure as v3)."""

    def __init__(
        self,
        env_id: str = "Taxi-v4",
        render_mode: str | None = None,
        seed: int | None = 42,
    ):
        self.env_id = env_id
        self.env = gym.make(env_id, render_mode=render_mode)
        self.seed = seed
        self.num_states = self.env.observation_space.n
        self.num_actions = self.env.action_space.n

    def reset(self) -> int:
        state, _ = self.env.reset(seed=self.seed)
        return int(state)

    def step(self, action: int) -> tuple[int, float, bool]:
        next_state, reward, terminated, truncated, _ = self.env.step(action)
        done = terminated or truncated
        return int(next_state), float(reward), done

    def close(self) -> None:
        self.env.close()

    @staticmethod
    def decode_state(state: int) -> dict[str, int | str]:
        """Decode scalar observation into taxi row/col, passenger, destination."""
        destination = state % 4
        state //= 4
        passenger = state % 5
        state //= 5
        taxi_col = state % 5
        taxi_row = state // 5

        return {
            "taxi_row": taxi_row,
            "taxi_col": taxi_col,
            "passenger_location": passenger,
            "passenger_label": PASSENGER_LOCATIONS[passenger],
            "destination": destination,
            "destination_label": DESTINATIONS[destination],
        }

    def describe_state(self, state: int) -> str:
        decoded = self.decode_state(state)
        return (
            f"State {state}: taxi=({decoded['taxi_row']}, {decoded['taxi_col']}), "
            f"passenger={decoded['passenger_label']}, "
            f"destination={decoded['destination_label']}"
        )

    def environment_summary(self) -> str:
        return (
            f"{self.env_id} | states={self.num_states} | actions={self.num_actions}\n"
            "Rewards: -1 per step, +20 delivery, -10 illegal pickup/drop-off."
        )


if __name__ == "__main__":
    manager = TaxiEnvironmentManager(seed=42)
    print(manager.environment_summary())

    state = manager.reset()
    print(manager.describe_state(state))

    for action_id, action_name in ACTION_NAMES.items():
        print(f"{action_id}: {action_name}")

    manager.close()

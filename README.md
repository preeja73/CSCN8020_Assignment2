# CSCN8020 Assignment 2 — Taxi Gymnasium Environment with Q-Learning

**Student:** Preeja Anilal  
**Student ID:** 8791796  
**Course:** CSCN8020 Reinforcement Learning Programming

## Summary

This project implements tabular Q-Learning on the Gymnasium `Taxi-v4` environment. A single Jupyter notebook contains the full object-oriented solution: environment handling, Q-learning agent, training loop, hyperparameter experiments, plots, metrics, and written analysis. Baseline settings are α = 0.1, ε = 0.1, and γ = 0.9.

## How to Run the Notebook

1. Clone the repository:
   ```bash
   git clone https://github.com/preeja73/CSCN8020_Assignment2.git
   cd CSCN8020_Assignment2
   ```
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch Jupyter and run all cells from top to bottom:
   ```bash
   jupyter notebook assignment2_qlearning_taxi.ipynb
   ```
   The notebook finds the project root automatically — no hardcoded paths.

## Major Files

| File | Description |
| --- | --- |
| `assignment2_qlearning_taxi.ipynb` | Full assignment solution — theory, OOP code, experiments, plots, and analysis |
| `requirements.txt` | Python packages needed to reproduce the environment |
| `.gitignore` | Excludes virtual environments and cache folders from version control |
| `logs/qlearning_experiments.log` | Training log with hyperparameters, progress, and final metrics |
| `plots/` | Saved figures (returns, steps, rolling average, histograms, comparison chart) |
| `README.md` | Project overview and run instructions |

## Q-Learning Implementation

The agent uses a Q-table of shape `(500, 6)` for the 500 Taxi states and 6 actions. After each environment step, values are updated with:

`Q(S,A) ← Q(S,A) + α [R + γ max_a Q(S',a) − Q(S,A)]`

During training, actions are chosen with epsilon-greedy exploration. During evaluation, the agent follows a greedy policy (`argmax Q`).

## Repository Link

https://github.com/preeja73/CSCN8020_Assignment2

**Clone URL:** https://github.com/preeja73/CSCN8020_Assignment2.git

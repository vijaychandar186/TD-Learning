# TD Learning

Temporal-Difference learning from scratch on a small **GridWorld** problem — implemented in a self-contained Jupyter notebook.

## What's covered

| Section | Algorithm | Goal |
|---------|-----------|------|
| 1 | Environment | 4×4 GridWorld with wall, start, and goal |
| 2 | TD(0) | Learn a value function under a fixed random policy |
| 3 | Q-Learning | Off-policy control via bootstrapped max-Q targets |
| 4 | SARSA | On-policy control — safer, slightly conservative |
| 5 | Comparison | Side-by-side learning curves and final policies |
| 6 | Playback | Watch the greedy agent navigate step-by-step |
| 7 | Experiments | Tune α, γ, ε and observe the effect |

## GridWorld

```
┌───┬───┬───┬───┐
│ S │   │   │   │
├───┼───┼───┼───┤
│   │ X │   │   │     S = start  (0,0)
├───┼───┼───┼───┤     G = goal   (3,3)  reward = +1
│   │   │   │   │     X = wall   (1,1)  blocked
├───┼───┼───┼───┤     every step        reward = −0.04
│   │   │   │ G │
└───┴───┴───┴───┘
```

Actions: UP / DOWN / LEFT / RIGHT (deterministic). Hitting a wall or boundary keeps the agent in place.

## Core update rules

**TD(0)**
$$V(s) \leftarrow V(s) + \alpha \bigl[r + \gamma V(s') - V(s)\bigr]$$

**Q-Learning** (off-policy)
$$Q(s,a) \leftarrow Q(s,a) + \alpha \bigl[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\bigr]$$

**SARSA** (on-policy)
$$Q(s,a) \leftarrow Q(s,a) + \alpha \bigl[r + \gamma Q(s',a') - Q(s,a)\bigr]$$

## Results

With default hyperparameters (`α=0.1`, `γ=0.99`, `ε` annealed from 1.0 → 0.05 over 3000 episodes):

- Both Q-Learning and SARSA converge to the optimal 6-step path (start value ≈ **0.75**).
- Q-Learning is marginally more aggressive; SARSA is slightly more conservative due to on-policy exploration.
- The greedy agent reaches the goal in **6 steps** with total reward **0.80**.

## Setup

```bash
# with uv (recommended)
uv sync
uv run jupyter notebook notebooks/td_learning.ipynb

# or with pip
pip install -r requirements.txt
jupyter notebook notebooks/td_learning.ipynb
```

Requires Python ≥ 3.12.

## Dependencies

- `numpy` — array ops and RNG
- `matplotlib` — grid visualisation and learning curves
- `ipykernel` / `ipywidgets` — notebook runtime

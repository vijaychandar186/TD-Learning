# Reinforcement Learning — Theory

A complete reference covering the concepts behind this project, from first principles through TD(0), Q-Learning, and SARSA.

---

## Table of Contents

1. [The RL Problem](#1-the-rl-problem)
2. [Markov Decision Processes](#2-markov-decision-processes)
3. [Returns and Discounting](#3-returns-and-discounting)
4. [Value Functions](#4-value-functions)
5. [Bellman Equations](#5-bellman-equations)
6. [Solving MDPs — Three Approaches](#6-solving-mdps--three-approaches)
7. [Temporal-Difference Learning — TD(0)](#7-temporal-difference-learning--td0)
8. [Q-Learning](#8-q-learning)
9. [SARSA](#9-sarsa)
10. [Exploration vs. Exploitation](#10-exploration-vs-exploitation)
11. [Convergence Guarantees](#11-convergence-guarantees)
12. [This Project — GridWorld](#12-this-project--gridworld)
13. [Hyperparameter Effects](#13-hyperparameter-effects)
14. [Q-Learning vs. SARSA — Key Differences](#14-q-learning-vs-sarsa--key-differences)
15. [Glossary](#15-glossary)

---

## 1. The RL Problem

Reinforcement Learning is the study of how an **agent** should act in an **environment** to maximise cumulative reward.

```
         action aₜ
Agent ──────────────▶ Environment
  ▲                        │
  │   state sₜ₊₁            │
  └────────────────────────┘
        reward rₜ₊₁
```

Unlike supervised learning, there is no labelled dataset. The agent must **explore** the environment and learn from the **consequences** of its own actions. This creates the fundamental tension:

- **Exploration** — try unknown actions to gather information.
- **Exploitation** — use known information to maximise reward.

---

## 2. Markov Decision Processes

An MDP is the formal framework for RL problems. It is a tuple **(S, A, P, R, γ)**:

| Symbol | Name | Meaning |
|--------|------|---------|
| **S** | State space | All possible situations the agent can be in |
| **A** | Action space | All possible actions the agent can take |
| **P** | Transition function | P(s' \| s, a) — probability of landing in s' after taking a in s |
| **R** | Reward function | R(s, a, s') — scalar signal received after each transition |
| **γ** | Discount factor | 0 ≤ γ ≤ 1 — how much future rewards are worth |

### The Markov Property

The key assumption: the future depends **only on the current state**, not the history.

$$P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \ldots) = P(s_{t+1} \mid s_t, a_t)$$

This makes the problem tractable. Everything relevant is captured in *s*.

### Policy

A **policy** π defines the agent's behaviour — a mapping from states to actions:

- **Deterministic**: π(s) = a
- **Stochastic**: π(a | s) = probability of choosing a in state s

The goal is to find the **optimal policy** π* that maximises expected cumulative reward.

---

## 3. Returns and Discounting

The **return** Gₜ is the total reward collected from time step t onward:

$$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \cdots = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}$$

### Why discount?

1. **Mathematical convenience** — ensures Gₜ is finite for continuing tasks.
2. **Economic intuition** — a reward now is worth more than the same reward later.
3. **Uncertainty** — the further into the future, the less certain we are.

### Discount factor γ

| γ value | Behaviour |
|---------|-----------|
| γ = 0 | Completely myopic — only cares about the immediate reward |
| γ → 1 | Far-sighted — values distant rewards nearly as much as immediate ones |
| γ = 0.99 | Used in this project — slightly discounts the future |

---

## 4. Value Functions

Value functions estimate **how good** it is to be in a state (or to take an action).

### State-value function V^π(s)

The expected return starting from state s, following policy π:

$$V^\pi(s) = \mathbb{E}_\pi \left[ G_t \mid s_t = s \right] = \mathbb{E}_\pi \left[ \sum_{k=0}^{\infty} \gamma^k r_{t+k+1} \;\middle|\; s_t = s \right]$$

### Action-value function Q^π(s, a)

The expected return starting from state s, taking action a, then following policy π:

$$Q^\pi(s, a) = \mathbb{E}_\pi \left[ G_t \mid s_t = s,\, a_t = a \right]$$

### Relationship between V and Q

$$V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a)$$

$$Q^\pi(s, a) = \sum_{s'} P(s' \mid s, a) \left[ R(s, a, s') + \gamma V^\pi(s') \right]$$

### Optimal value functions

The **optimal** value functions are achieved by the optimal policy π*:

$$V^*(s) = \max_\pi V^\pi(s)$$

$$Q^*(s, a) = \max_\pi Q^\pi(s, a)$$

Once we have Q*, the optimal policy is simply:

$$\pi^*(s) = \arg\max_a Q^*(s, a)$$

---

## 5. Bellman Equations

The Bellman equations express a recursive relationship: the value of a state equals the immediate reward plus the discounted value of the next state.

### Bellman Expectation Equation (for V^π)

$$V^\pi(s) = \sum_a \pi(a \mid s) \sum_{s'} P(s' \mid s, a) \left[ R(s,a,s') + \gamma V^\pi(s') \right]$$

### Bellman Optimality Equation (for V*)

$$V^*(s) = \max_a \sum_{s'} P(s' \mid s, a) \left[ R(s,a,s') + \gamma V^*(s') \right]$$

### Bellman Optimality Equation (for Q*)

$$Q^*(s, a) = \sum_{s'} P(s' \mid s, a) \left[ R(s,a,s') + \gamma \max_{a'} Q^*(s', a') \right]$$

These are **self-consistency conditions** — the value of a state is consistent with the values of its successors. All TD methods are approximations of these equations learned from experience.

---

## 6. Solving MDPs — Three Approaches

### 6.1 Dynamic Programming (requires full model)

If P and R are known, we can solve the Bellman equations exactly via iterative sweeps:

- **Policy Evaluation** — compute V^π for a fixed π by iterating the Bellman expectation equation until convergence.
- **Policy Improvement** — make the policy greedy with respect to V^π.
- **Policy Iteration** — alternate evaluation and improvement until stable.
- **Value Iteration** — apply the Bellman optimality equation directly at every step.

**Limitation**: requires the full transition model P(s'|s,a), which is rarely available.

### 6.2 Monte Carlo (model-free, episodic)

Sample complete episodes, then average the returns observed at each state:

$$V(s) \leftarrow V(s) + \alpha \left[ G_t - V(s) \right]$$

- **Pros**: Unbiased estimate of V(s), no bootstrapping.
- **Cons**: Must wait until episode ends; high variance; cannot handle continuing tasks.

### 6.3 Temporal-Difference (model-free, online)

The key insight: we don't need to wait until the episode ends. We can update immediately using a **bootstrapped** estimate of Gₜ:

$$G_t \approx r_{t+1} + \gamma V(s_{t+1}) \quad \text{(TD target)}$$

This is the idea behind all TD methods. It combines the model-free nature of Monte Carlo with the online, step-by-step updates of Dynamic Programming.

---

## 7. Temporal-Difference Learning — TD(0)

TD(0) learns the **value function V^π** for a given (fixed) policy π.

### The Update Rule

$$V(s) \leftarrow V(s) + \alpha \underbrace{\left[ r + \gamma V(s') - V(s) \right]}_{\delta_t \text{ — TD error}}$$

### The TD Error δ

$$\delta_t = r_{t+1} + \gamma V(s_{t+1}) - V(s_t)$$

- **δ > 0**: The next state was better than expected → increase V(s).
- **δ < 0**: The next state was worse than expected → decrease V(s).
- **δ = 0**: No surprise — the value estimate is locally consistent.

The TD error is the central signal in TD learning and is also related to dopaminergic reward prediction errors in neuroscience.

### Algorithm

```
Initialise V(s) = 0 for all s
For each episode:
    s ← start state
    Repeat until terminal:
        a ← π(s)                           # follow fixed policy
        s', r ← step(s, a)
        V(s) ← V(s) + α[r + γV(s') - V(s)]  # TD update
        s ← s'
```

### Properties

- **Online**: updates happen after every single step.
- **Bootstraps**: uses V(s') — a current estimate, not the true value.
- **Biased but lower variance** than Monte Carlo (because the target is an estimate).
- Converges to V^π under standard step-size conditions (Robbins-Monro).

---

## 8. Q-Learning

Q-Learning learns the **optimal action-value function Q*** directly, regardless of what policy the agent follows during exploration.

### The Update Rule

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$

The target is **r + γ max_a' Q(s', a')** — it assumes the best possible action will be taken next, even if the agent is currently exploring randomly.

### Algorithm

```
Initialise Q(s,a) = 0 for all s, a
For each episode:
    s ← start state
    Repeat until terminal:
        a ← ε-greedy(Q, s)                         # choose action
        s', r ← step(s, a)
        best_next ← max_a' Q(s', a')
        Q(s,a) ← Q(s,a) + α[r + γ·best_next - Q(s,a)]  # off-policy update
        s ← s'
```

### Off-Policy

Q-Learning is **off-policy** — it learns Q* regardless of the behaviour policy used to collect data. The behaviour policy (ε-greedy) is used for exploration, but the update target always uses the greedy max, not the actual next action taken.

This separation of behaviour policy and target policy is what makes Q-Learning off-policy.

### Deriving V from Q

Once Q is learned:

$$V(s) = \max_a Q(s, a)$$

$$\pi^*(s) = \arg\max_a Q(s, a)$$

---

## 9. SARSA

SARSA is an **on-policy** control method. It learns Q^π — the value of the policy it is actually following (including exploration).

The name comes from the quintuple it uses: **(S**tate, **A**ction, **R**eward, next **S**tate, next **A**ction**)**.

### The Update Rule

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma Q(s', a') - Q(s, a) \right]$$

The target uses **Q(s', a')** — the value of the action **actually selected** next under the behaviour policy, not the best possible action.

### Algorithm

```
Initialise Q(s,a) = 0 for all s, a
For each episode:
    s ← start state
    a ← ε-greedy(Q, s)              # choose first action
    Repeat until terminal:
        s', r ← step(s, a)
        a' ← ε-greedy(Q, s')        # choose NEXT action before updating
        Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]
        s ← s';  a ← a'             # advance both state AND action
```

### On-Policy

SARSA evaluates and improves the **same** policy it uses to collect data. If the behaviour policy is ε-greedy, SARSA learns the value of that ε-greedy policy — including the cost of accidental random actions.

---

## 10. Exploration vs. Exploitation

Without exploration, the agent may never discover better actions. Without exploitation, it never uses what it has learned.

### ε-Greedy

The simplest exploration strategy:

$$\pi(s) = \begin{cases} \text{random action} & \text{with probability } \varepsilon \\ \arg\max_a Q(s,a) & \text{with probability } 1 - \varepsilon \end{cases}$$

### ε Annealing (used in this project)

Start with high ε (lots of exploration), decay it over time:

$$\varepsilon_t = \max\left(\varepsilon_{\min},\; \varepsilon_{\text{start}} - (\varepsilon_{\text{start}} - \varepsilon_{\min}) \cdot \frac{t}{T}\right)$$

| Phase | ε | Behaviour |
|-------|---|-----------|
| Early training | ≈ 1.0 | Almost all random — explore broadly |
| Mid training | ≈ 0.5 | Mix of exploration and exploitation |
| Late training | 0.05 | Mostly greedy — exploit learned values |

### Other Strategies (not implemented here)

- **UCB (Upper Confidence Bound)**: prefer actions with high uncertainty.
- **Boltzmann/Softmax**: sample actions proportional to exp(Q/τ).
- **Thompson Sampling**: sample from a posterior over Q values.

---

## 11. Convergence Guarantees

### TD(0)

Converges to V^π with probability 1 if:
1. All state-action pairs are visited infinitely often.
2. Step sizes satisfy the **Robbins-Monro conditions**: Σ αₜ = ∞ and Σ αₜ² < ∞.

With a fixed α (as used here), convergence is to a neighbourhood of V^π, not exactly V^π.

### Q-Learning

Converges to Q* with probability 1 under the same conditions. This was proven by Watkins & Dayan (1992).

### SARSA

Converges to Q^π (the value of the current ε-greedy policy). As ε → 0, Q^π → Q*.

### Why the TD error doesn't go to zero

Even after convergence, the mean |δ| remains nonzero under a stochastic or random policy — each new trajectory produces different states and rewards. The TD error reflects **realised** stochasticity, not estimation error. Under a deterministic greedy policy, |δ| does converge toward zero.

---

## 12. This Project — GridWorld

A 4×4 deterministic grid.

```
(0,0) S ┬─────┬─────┬─────┐
         │     │     │     │
    (1,0)├──X──┼(1,2)┼(1,3)│   X = WALL (1,1) — blocked
         │     │     │     │
    (2,0)├─────┼─────┼─────┤
         │     │     │     │
    (3,0)└─────┴─────┴─G(3,3)
```

| Property | Value |
|----------|-------|
| Grid size | 4 × 4 |
| Start | (0, 0) |
| Goal | (3, 3) — terminal, reward = +1 |
| Wall | (1, 1) — impassable |
| Step reward | −0.04 |
| Actions | UP, DOWN, LEFT, RIGHT |
| Transitions | Deterministic (hitting wall/boundary → stay) |
| γ | 0.99 |
| α | 0.1 |

### Optimal path

The shortest path from (0,0) to (3,3) avoiding the wall is **6 steps**, e.g.:

```
(0,0) → (1,0) → (2,0) → (3,0) → (3,1) → (3,2) → (3,3)
```

Expected return along optimal path (undiscounted): `−0.04 × 5 + 1.0 = 0.80`

Expected return (discounted, γ=0.99): `−0.04 × (1 + 0.99 + ... + 0.99⁴) + 0.99⁵ × 1.0 ≈ 0.75`

This matches the learned start-state value in both Q-Learning and SARSA.

### TD(0) under random policy

Under a uniform random policy, every state has a negative expected value (the agent wanders aimlessly). States closer to the goal are less negative because the agent occasionally stumbles into it. This is exactly what the TD(0) heatmap shows.

---

## 13. Hyperparameter Effects

### Learning rate α

| α | Effect |
|---|--------|
| Large (0.5–1.0) | Fast but noisy updates; can oscillate |
| Medium (0.1) | Good balance — default in this project |
| Small (0.01) | Slow, smooth convergence; needs many episodes |

### Discount factor γ

| γ | Effect |
|---|--------|
| 0.0 | Agent only cares about immediate reward; ignores goal unless adjacent |
| 0.5 | Moderate foresight; values decay fast with distance |
| 0.99 | Near-sighted on steps, but effectively plans 100+ steps ahead |
| 1.0 | Undiscounted; all future rewards equally valuable (can diverge) |

### Exploration ε

| ε (final) | Effect |
|-----------|--------|
| 0.0 | Fully greedy; may get stuck if early exploration was insufficient |
| 0.05 | Used here — mostly greedy with 5% random noise at convergence |
| 0.2 | More exploration maintained; slower convergence, more robust |
| 1.0 | Fully random; never exploits — SARSA/Q values never converge |

---

## 14. Q-Learning vs. SARSA — Key Differences

| Property | Q-Learning | SARSA |
|----------|-----------|-------|
| Policy type | Off-policy | On-policy |
| Update target | r + γ **max** Q(s',a') | r + γ Q(s', **a'**) where a'~π |
| What it learns | Q* (optimal) | Q^π (current policy) |
| Convergence | → optimal policy | → policy being followed |
| Behaviour near cliffs | Can be aggressive (ignores exploration cost) | More conservative (accounts for ε-random steps) |
| Final values | Slightly higher | Slightly lower (penalises exploration noise) |

**In practice**: on simple environments like GridWorld both converge to nearly identical final policies. The difference is most visible in environments where exploration near danger (e.g., a cliff edge) causes irreversible penalty — Q-Learning walks near the cliff; SARSA avoids it.

---

## 15. Glossary

| Term | Definition |
|------|-----------|
| **Agent** | The learner/decision-maker |
| **Environment** | Everything outside the agent |
| **State s** | A complete description of the world at a given time |
| **Action a** | A choice made by the agent |
| **Reward r** | A scalar signal from the environment |
| **Return G** | Cumulative discounted reward from time t onward |
| **Policy π** | Mapping from states to actions (or action probabilities) |
| **V^π(s)** | Expected return from state s under policy π |
| **Q^π(s,a)** | Expected return from (s,a) then following π |
| **TD error δ** | r + γV(s') − V(s) — the "surprise" at each step |
| **Bootstrapping** | Using current value estimates as targets (vs. waiting for true return) |
| **On-policy** | Learning about the policy being used to collect data |
| **Off-policy** | Learning about a different (target) policy than the behaviour policy |
| **ε-greedy** | Explore randomly with prob ε, exploit greedily with prob 1−ε |
| **α** | Learning rate — controls the step size of updates |
| **γ** | Discount factor — controls how much future rewards are worth |
| **Bellman equation** | Recursive self-consistency condition on value functions |

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exercise 8.3 — Average value of greedy policy during Q-learning (Taxi-v3)

Implements:
- Q-learning with fixed ε = 0.2.
- Every `eval_every` episodes, compute the greedy policy π_g(Q_k).
- Use the model (P, r) to perform exact policy evaluation V^{π_g(Q_k)}.
- Plot the average value V(π_g(Q_k)) over the state space as a function of k.
"""

import numpy as np
import matplotlib.pyplot as plt

try:
    import gymnasium as gym
except Exception:
    import gym


# -------------------- Helper functions --------------------
def make_env():
    """Create Taxi-v3 environment."""
    return gym.make("Taxi-v3", render_mode=None)


def epsilon_greedy_action(Q_row, eps, rng):
    """ε-greedy with uniform random tie-breaking."""
    nA = len(Q_row)
    if rng.random() < eps:
        return int(rng.integers(nA))
    maxQ = np.max(Q_row)
    best = np.flatnonzero(np.isclose(Q_row, maxQ))
    return int(rng.choice(best))


def greedy_policy_from_Q(Q):
    """Deterministic greedy policy π_g(Q)."""
    nS, nA = Q.shape
    pi = np.zeros((nS, nA))
    best = np.argmax(Q, axis=1)
    pi[np.arange(nS), best] = 1.0
    return pi


def policy_evaluation(P, nS, nA, policy, gamma=0.9, tol=1e-8):
    """Exact policy evaluation using model P."""
    V = np.zeros(nS)
    while True:
        delta = 0.0
        for s in range(nS):
            v_old = V[s]
            v_new = 0.0
            for a in range(nA):
                if policy[s, a] == 0.0:
                    continue
                for (p, ns, r, done) in P[s][a]:
                    v_new += policy[s, a] * p * (r + gamma * (0 if done else V[ns]))
            V[s] = v_new
            delta = max(delta, abs(v_new - v_old))
        if delta < tol:
            break
    return V


# -------------------- Q-learning --------------------
def q_learning_with_snapshots(env, episodes=10000, alpha=0.1, gamma=0.9,
                              eps=0.2, eval_every=10, seed=0):
    rng = np.random.default_rng(seed)
    nX, nA = env.observation_space.n, env.action_space.n
    Q = np.zeros((nX, nA))
    snapshots = {}

    for ep in range(1, episodes + 1):
        x, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
        done, steps = False, 0
        while not done:
            a = epsilon_greedy_action(Q[x], eps, rng)
            x_next, r, term, trunc, _ = env.step(a)
            done = term or trunc
            Q[x, a] += alpha * (r + gamma * np.max(Q[x_next]) - Q[x, a])
            x = x_next
            steps += 1
            if steps > 200:  # environment limit
                break
        if ep % eval_every == 0 or ep == episodes:
            snapshots[ep] = Q.copy()
    return snapshots


# -------------------- Main experiment --------------------
def main():
    env = make_env()
    nX, nA = env.observation_space.n, env.action_space.n
    gamma = 0.9
    episodes = 10000
    eval_every = 10

    # Fixed ε = 0.2 as in previous parts
    snapshots = q_learning_with_snapshots(env, episodes=episodes, alpha=0.1,
                                           gamma=gamma, eps=0.2,
                                           eval_every=eval_every)

    P = env.unwrapped.P
    avg_values, eps_list = [], []
    for ep, Qk in sorted(snapshots.items()):
        pi_g = greedy_policy_from_Q(Qk)
        V_pi = policy_evaluation(P, nX, nA, pi_g, gamma)
        avg_values.append(np.mean(V_pi))
        eps_list.append(ep)

    plt.figure(figsize=(7, 4))
    plt.plot(eps_list, avg_values, marker='o', linewidth=1.6)
    plt.xlabel('episode (k)')
    plt.ylabel(r'$V(\pi_g(Q_k)) = \frac{1}{|\mathcal{X}|}\sum_x V^{\pi_g(Q_k)}(x)$')
    plt.title('Average value of greedy policy vs episodes')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('qlearn_avgV_greedy_vs_episodes.png', dpi=300)
    plt.show()


if __name__ == "__main__":
    main()

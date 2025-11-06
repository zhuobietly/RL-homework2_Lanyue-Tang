
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym


PLACE_TO_ID = {"R":0, "G":1, "Y":2, "B":3}

def make_env():
    try:
        return gym.make("Taxi-v3", render_mode=None, is_rainy=True, fickle_passenger=True)
    except TypeError:
        return gym.make("Taxi-v3", render_mode=None)

def epsilon_greedy_action(Q_row: np.ndarray, eps: float, rng: np.random.Generator) -> int:
    nA = Q_row.shape[0]
    if rng.random() < eps:
        return int(rng.integers(nA))
    m = np.max(Q_row)
    idx = np.flatnonzero(np.isclose(Q_row, m, atol=1e-12))
    return int(rng.choice(idx))

def rolling_mean(x, window=10):
    x = np.asarray(x, dtype=float)
    if window <= 1 or window > len(x):
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    y = (c[window:] - c[:-window]) / window
    pad = np.empty_like(x)
    pad[:] = np.nan
    pad[window-1:] = y
    return pad

def encode_state(taxi_row:int, taxi_col:int, passenger_loc:int, dest:int)->int:
    i = taxi_row
    i = i*5 + taxi_col
    i = i*5 + passenger_loc
    i = i*4 + dest
    return i

def grid_from_Q(Q: np.ndarray, passenger_letter: str, dest_letter: str) -> np.ndarray:
    p = PLACE_TO_ID[passenger_letter]
    d = PLACE_TO_ID[dest_letter]
    Vgrid = np.zeros((5,5), dtype=float)
    for r in range(5):
        for c in range(5):
            s = encode_state(r, c, p, d)
            Vgrid[r, c] = np.max(Q[s])
    return Vgrid

def plot_heatmap_with_numbers(grid, title, fname):
    plt.figure(figsize=(5.0,4.5))
    im = plt.imshow(grid, origin='upper', cmap='coolwarm')
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(title)
    plt.xlabel('Taxi col (0–4)')
    plt.ylabel('Taxi row (0–4)')
    for r in range(5):
        for c in range(5):
            plt.text(c, r, f'{grid[r,c]:.1f}', ha='center', va='center', fontsize=10, weight='bold', color='black')
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()

def q_learning(env, episodes=10000, alpha=0.1, gamma=0.9,
               eps = 0.2,
               seed=42, max_steps=None, milestones=(100,1000,10000)):
    rng = np.random.default_rng(seed)
    nS = env.observation_space.n
    nA = env.action_space.n
    Q = np.zeros((nS, nA), dtype=float)

    returns = []
    snapshots = {}

    for ep in range(1, episodes+1):
        obs, _ = env.reset(seed=int(rng.integers(0, 2**31-1)))
        s = obs
        done = False
        G = 0.0
        discount = 1.0
        steps = 0
        eps = eps
        if max_steps is None:
            max_steps = getattr(env.spec, "max_episode_steps", 200)
        while not done and steps < max_steps:
            a = epsilon_greedy_action(Q[s], eps, rng)
            obs, r, terminated, truncated, _ = env.step(a)
            s_next = obs
            done = terminated or truncated
            best_next = np.max(Q[s_next]) if not done else 0.0
            td_target = r + gamma * best_next
            Q[s, a] += alpha * (td_target - Q[s, a])
            G += discount * r
            discount *= gamma
            s = s_next
            steps += 1

        returns.append(G)
        if ep in milestones:
            snapshots[ep] = Q.copy()

    return Q, np.array(returns, dtype=float), snapshots

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=10000)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--gamma', type=float, default=0.9)
    parser.add_argument('--eps', type=float, default=0.20)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()

    env = make_env()
    Q, returns, snaps = q_learning(env,
                                   episodes=args.episodes,
                                   alpha=args.alpha,
                                   gamma=args.gamma,
                                   eps=args.eps,
                                   seed=args.seed,
                                   milestones=(100, 1000, args.episodes))

    plt.figure(figsize=(7,4))
    plt.plot(returns, label='return per episode', linewidth=1)
    sm = rolling_mean(returns, window=10)
    plt.plot(sm, label='rolling mean (w=10)')
    plt.xlabel('episode')
    plt.ylabel('return')
    plt.title('Q-learning on Taxi-v3 — episode returns')
    plt.legend()
    plt.tight_layout()
    plt.savefig('qlearn_returns.png', dpi=300)
    plt.close()

    for ep, Qsnap in snaps.items():
        grid = grid_from_Q(Qsnap, 'B', 'R')
        plot_heatmap_with_numbers(grid, f'Passenger=B, Destination=R (after {ep} episodes)', f'qlearn_grid_BR_ep{ep}.png')

    print('Saved: qlearn_returns.png and qlearn_grid_BR_ep{100,1000,%d}.png' % args.episodes)

if __name__ == '__main__':
    main()

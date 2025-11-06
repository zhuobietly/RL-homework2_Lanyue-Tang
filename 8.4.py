
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym


# ---------- Taxi helpers ----------
PLACE_TO_ID = {"R":0, "G":1, "Y":2, "B":3}

def make_env():
    try:
        return gym.make("Taxi-v3", render_mode=None, is_rainy=True, fickle_passenger=True)
    except TypeError:
        return gym.make("Taxi-v3", render_mode=None)

def encode_state(taxi_row:int, taxi_col:int, passenger_loc:int, dest:int)->int:
    i = taxi_row
    i = i*5 + taxi_col
    i = i*5 + passenger_loc
    i = i*4 + dest
    return i

# ---------- Q-learning core ----------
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

def q_learning(env, episodes=10000, alpha=0.1, gamma=0.9,
               eps_start=1.0, eps_end=0.05, eps_decay=0.995,
               seed=7, max_steps=None, eval_every=10):
    rng = np.random.default_rng(seed)
    nS = env.observation_space.n
    nA = env.action_space.n
    Q = np.zeros((nS, nA), dtype=float)

    returns = []
    # store snapshots for Q3: every eval_every episodes (including last)
    snapshots = {}

    for ep in range(1, episodes+1):
        obs, _ = env.reset(seed=int(rng.integers(0, 2**31-1)))
        s = obs
        done = False
        G = 0.0
        discount = 1.0
        steps = 0
        eps = max(eps_end, eps_start * (eps_decay ** (ep-1)))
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
        if (ep % eval_every == 0) or (ep == episodes):
            snapshots[ep] = Q.copy()

    return Q, np.array(returns, dtype=float), snapshots

# ---------- Q3: exact policy evaluation for greedy policies ----------
def greedy_policy_from_Q(Q):
    nS, nA = Q.shape
    pi = np.zeros((nS, nA), dtype=float)
    a_star = np.argmax(Q, axis=1)
    pi[np.arange(nS), a_star] = 1.0
    return pi

def policy_evaluation(P, nX, nA, policy, gamma=0.9, tol=1e-8):
    V = np.zeros(nX, dtype=float)
    while True:
        delta = 0.0
        for x in range(nX):
            v_old = V[x]
            acc = 0.0
            for a in range(nA):
                pi = policy[x,a]
                if pi == 0.0: 
                    continue
                q = 0.0
                for (p, nx, r, done) in P[x][a]:
                    q += p * (r + gamma * (0 if done else V[nx]))
                acc += pi * q
            V[x] = acc
            delta = max(delta, abs(acc - v_old))
        if delta < tol:
            break
    return V

def eval_avg_value_over_snapshots(env, gamma, snapshots: dict):
    P = env.unwrapped.P
    nX = env.observation_space.n
    nA = env.action_space.n
    episodes = sorted(snapshots.keys())
    avg_values = []
    for ep in episodes:
        Qk = snapshots[ep]
        pi_g = greedy_policy_from_Q(Qk)
        V_pi = policy_evaluation(P, nX, nA, pi_g, gamma, 1e-8)
        avg_values.append(float(np.mean(V_pi)))
    return episodes, np.array(avg_values, dtype=float)

# ---------- Q4: sweep alpha / epsilon ----------
def run_and_plot_returns(configs, episodes=5000, gamma=0.9, eval_every=25, seed=7, tag='alpha'):
    env = make_env()
    plt.figure(figsize=(7.2,4.2))
    legends = []
    final_avgV = []
    for cfg in configs:
        Q, rets, snaps = q_learning(env,
                                    episodes=episodes,
                                    alpha=cfg['alpha'],
                                    gamma=gamma,
                                    eps_start=cfg['eps_start'],
                                    eps_end=cfg['eps_end'],
                                    eps_decay=cfg['eps_decay'],
                                    seed=seed,
                                    eval_every=eval_every)
        sm = rolling_mean(rets, 20)
        plt.plot(sm, linewidth=1.6)
        # compute final greedy average V
        eps_list, avgV = eval_avg_value_over_snapshots(env, gamma, {episodes: Q})
        final_avgV.append(avgV[-1])
        legends.append(cfg['label'])
    plt.xlabel('episode')
    plt.ylabel('return (20-episode mean)')
    plt.title(f'Q-learning returns — varying {tag}')
    plt.legend(legends)
    plt.tight_layout()
    png1 = f'qlearn_returns_compare_{tag}.png'
    plt.savefig(png1, dpi=300)
    plt.close()

    # bar chart for final averaged V
    plt.figure(figsize=(6.2,3.8))
    x = np.arange(len(configs))
    plt.bar(x, final_avgV)
    plt.xticks(x, legends, rotation=15)
    plt.ylabel(r'$\overline{V}(\pi_g(Q_T))$')
    plt.title(f'Final averaged value of greedy policy — varying {tag}')
    plt.tight_layout()
    png2 = f'qlearn_final_avgV_{tag}.png'
    plt.savefig(png2, dpi=300)
    plt.close()
    return png1, png2

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=10000)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--gamma', type=float, default=0.9)
    parser.add_argument('--eps_start', type=float, default=1.0)
    parser.add_argument('--eps_end', type=float, default=0.05)
    parser.add_argument('--eps_decay', type=float, default=0.995)
    parser.add_argument('--eval_every', type=int, default=10)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--compare', type=str, choices=[None,'alpha','epsilon'], default=None)
    args = parser.parse_args()

    env = make_env()

    # --- Baseline run (also needed for Q3 curve) ---
    Q, returns, snaps = q_learning(env,
                                   episodes=args.episodes,
                                   alpha=args.alpha,
                                   gamma=args.gamma,
                                   eps_start=args.eps_start,
                                   eps_end=args.eps_end,
                                   eps_decay=args.eps_decay,
                                   seed=args.seed,
                                   eval_every=args.eval_every)


    # Q4: sweeps
    if args.compare == 'alpha':
        configs = [
            {'label':'α=0.05','alpha':0.05,'eps_start':1.0,'eps_end':0.05,'eps_decay':0.995},
            {'label':'α=0.1','alpha':0.10,'eps_start':1.0,'eps_end':0.05,'eps_decay':0.995},
            {'label':'α=0.2','alpha':0.20,'eps_start':1.0,'eps_end':0.05,'eps_decay':0.995},
        ]
        p1, p2 = run_and_plot_returns(configs, episodes=min(5000,args.episodes),
                                      gamma=args.gamma, eval_every=args.eval_every,
                                      seed=args.seed, tag='alpha')
        print('Saved:', p1, 'and', p2)
    elif args.compare == 'epsilon':
        configs = [
            {'label':'ε: 1.0→0.1 (0.995)','alpha':args.alpha,'eps_start':1.0,'eps_end':0.1,'eps_decay':0.995},
            {'label':'ε: 1.0→0.05 (0.995)','alpha':args.alpha,'eps_start':1.0,'eps_end':0.05,'eps_decay':0.995},
            {'label':'ε: 1.0→0.01 (0.997)','alpha':args.alpha,'eps_start':1.0,'eps_end':0.01,'eps_decay':0.997},
        ]
        p1, p2 = run_and_plot_returns(configs, episodes=min(5000,args.episodes),
                                      gamma=args.gamma, eval_every=args.eval_every,
                                      seed=args.seed, tag='epsilon')
        print('Saved:', p1, 'and', p2)
    else:
        print('Saved: qlearn_avgV_greedy_vs_episodes.png and qlearn_returns_baseline.png')

if __name__ == '__main__':
    main()

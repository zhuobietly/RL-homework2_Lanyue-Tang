#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym


GAMMA = 0.9
TOL = 1e-6


def make_env():
    return gym.make("Taxi-v3", render_mode="ansi"
                    )

PLACE_TO_ID = {"R": 0, "G": 1, "Y": 2, "B": 3}

def encode_state(taxi_row: int, taxi_col: int, passenger_loc: int, dest: int) -> int:
    i = taxi_row
    i = i * 5 + taxi_col
    i = i * 5 + passenger_loc
    i = i * 4 + dest
    return i

def policy_evaluation(P, nX, nA, policy, gamma=GAMMA, tol=TOL):
    V = np.zeros(nX, dtype=float)
    while True:
        delta = 0.0
        for x in range(nX):
            v_old = V[x]
            v_new = 0.0
            for a in range(nA):
                pi_sa = policy[x, a]
                if pi_sa == 0.0:
                    continue
                q = 0.0
                for (p, ns, r, done) in P[x][a]:
                    q += p * (r + gamma * (0 if done else V[ns]))
                v_new += pi_sa * q
            V[x] = v_new
            delta = max(delta, abs(v_new - v_old))
        if delta < tol:
            break
    return V


def greedy_from_V(P, nX, nA, V, gamma=GAMMA):
    pol = np.zeros((nX, nA), dtype=float)
    for x in range(nX):
        q = np.zeros(nA, dtype=float)
        for a in range(nA):
            for (p, ns, r, done) in P[x][a]:
                q[a] += p * (r + gamma * (0 if done else V[ns]))
        pol[x, int(np.argmax(q))] = 1.0
    return pol


def policy_iteration(P, nX, nA, gamma=GAMMA, tol=TOL, max_iter=1000):
    policy = np.ones((nX, nA)) / nA
    for _ in range(max_iter):
        V = policy_evaluation(P, nX, nA, policy, gamma, tol)
        new_policy = greedy_from_V(P, nX, nA, V, gamma)
        if np.allclose(policy, new_policy):
            return new_policy, V
        policy = new_policy
    return policy, policy_evaluation(P, nX, nA, policy, gamma, tol)




def value_grid_for_fixed_pd(V, passenger_letter: str, destination_letter: str):
    p = PLACE_TO_ID[passenger_letter]
    d = PLACE_TO_ID[destination_letter]
    grid = np.zeros((5, 5), dtype=float)
    for r in range(5):
        for c in range(5):
            s = encode_state(r, c, p, d)
            grid[r, c] = V[s]
    return grid


def plot_heatmap_with_numbers(grid, title, fname):
    plt.figure(figsize=(5, 4.5))
    im = plt.imshow(grid, origin="upper", cmap="coolwarm")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(title)
    plt.xlabel("Taxi col (0–4)")
    plt.ylabel("Taxi row (0–4)")

    # 在每个格点中心标出数值
    for r in range(5):
        for c in range(5):
            plt.text(
                c,
                r,
                f"{grid[r, c]:.1f}",
                ha="center",
                va="center",
                color="black",
                fontsize=10,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()
def compute_Q_from_V(P, nS, nA, V, gamma=GAMMA):
    Q = np.zeros((nS,nA), dtype=float)
    for s in range(nS):
        for a in range(nA):
            val = 0.0
            for (p, ns, r, done) in P[s][a]:
                val += p * (r + gamma * (0 if done else V[ns]))
            Q[s,a] = val
    return Q

def greedy_from_Q(Q):
    nS, nA = Q.shape
    pol = np.zeros((nS,nA), dtype=float)
    a_star = np.argmax(Q, axis=1)
    pol[np.arange(nS), a_star] = 1.0
    return pol

def plot_vk_curve(vals_x0, gamma, fname):
    plt.figure()
    plt.plot(range(len(vals_x0)), vals_x0, marker='o')
    plt.xlabel('PI iteration k')
    plt.ylabel(fr'$V^{{\pi_k}}(x_0)$ with $\gamma={gamma}$')
    plt.title('Policy Iteration convergence')
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()


def value_iteration(P, nS, nA, gamma, tol=TOL, max_iter=10_000):
    V = np.zeros(nS, dtype=float)
    deltas = []
    for it in range(max_iter):
        delta = 0.0
        V_new = np.zeros_like(V)
        for s in range(nS):
            q_best = -1e18
            for a in range(nA):
                q = 0.0
                for (p, ns, r, done) in P[s][a]:
                    q += p*(r + gamma * (0 if done else V[ns]))
                if q > q_best:
                    q_best = q
            V_new[s] = q_best
            delta = max(delta, abs(V_new[s] - V[s]))
        V = V_new
        deltas.append(delta)
        if delta < tol:
            break
    pol = greedy_from_V(P, nS, nA, V, gamma)
    return V, pol, deltas



def main():
    env = make_env()
    P = env.unwrapped.P
    nX, nA = env.observation_space.n, env.action_space.n
   
    # ---- Q1 ----
    x0 =3
    z = np.load("policies_ex5.npz")   
    names = ["pi_uniform", "pi_rand-2", "pi_rand-3", "pi_rand-4", "pi_rand-5"]
    policies = [z["pi_uniform"], z["pi_rand2"], z["pi_rand3"], z["pi_rand4"], z["pi_rand5"]]
    for name, pi in zip(names, policies):
        V_pi = policy_evaluation(P, nX, nA, pi, gamma=GAMMA, tol=TOL)
        print(f"{name}: V^π(x0) = {V_pi[x0]:.6f}")

    # ---- Policy Iteration ----
    pi_star, V_star = policy_iteration(P, nX, nA, gamma=GAMMA, tol=TOL)

    # ---- Q2 ----
    grid_RB = value_grid_for_fixed_pd(V_star, "R", "B")
    grid_BR = value_grid_for_fixed_pd(V_star, "B", "R")

    plot_heatmap_with_numbers(grid_RB, "Passenger=R, Destination=B (V*)", "grid_R_to_B.png")
    plot_heatmap_with_numbers(grid_BR, "Passenger=B, Destination=R (V*)", "grid_B_to_R.png")

    print("[Q2] Saved: grid_R_to_B.png, grid_B_to_R.png (with value labels)")

    # ---- Q3 ----
    with open('q3_q4_results.txt', 'w') as f:
        print('[Q3] Average V(pi) over state space (five loaded policies):', file=f)
        for name, pi in zip(names, policies):
            V_pi = policy_evaluation(P, nX, nA, pi)
            avg_V_pi = float(np.mean(V_pi))
            print(f'  {name}:  V(pi) = {avg_V_pi:.6f}', file=f)
    print("[Q3] Saved: q3_q4_results.txt")

    # ---- Q4 ----
    with open('q3_q4_results.txt', 'a') as f:
        print('\n[Q4] One-step greedy improvement for each loaded policy:', file=f)
        for name, pi in zip(names, policies):
            V_pi = policy_evaluation(P, nX, nA, pi)
            avg_V_pi = float(np.mean(V_pi))
            Q_pi = compute_Q_from_V(P, nX, nA, V_pi)
            pi_new = greedy_from_Q(Q_pi)
            V_pi_new = policy_evaluation(P, nX, nA, pi_new)
            avg_V_pi_new = float(np.mean(V_pi_new))
            delta_avg = avg_V_pi_new - avg_V_pi
            print(f'  {name} -> greedy(pi): V(pi_new) = {avg_V_pi_new:.6f}  (Δ = {delta_avg:.6f})', file=f)
    print("[Q4] Saved: q3_q4_results.txt")
    # ---- Q5 ----
    policies, Vs, last_k = policy_iteration(P, nX, nA)
    vals_x0 = [V[x0] for V in Vs]
    plt.figure()
    plt.plot(range(len(vals_x0)), vals_x0, marker='o')
    plt.xlabel('Iteration k')
    plt.ylabel(r'$V^{\pi_k}(x_0)$ (x0=3)')
    plt.title(r'Convergence of $V^{\pi_k}(x_0)$ under Policy Iteration')
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig('Vk_x0_vs_iter.png', dpi=300)
    plt.close()

    ks = [0, 1, 2, min(5, last_k), last_k]
    seen = set()
    for k in ks:
        if 0 <= k < len(Vs) and k not in seen:
            seen.add(k)
            grid = value_grid_for_fixed_pd(Vs[k], 'R', 'B')
            plot_heatmap_with_numbers(grid, f'Passenger=R, Destination=B (k={k})', f'grid_RB_k{k}.png')

    print('Saved files: q3_q4_results.txt, Vk_x0_vs_iter.png, grid_RB_k*.png')

    gammas = [0.5, 0.9, 0.99]
    lines = []
    for g in gammas:
        pi_star, Vs= policy_iteration(P, nX=nX, nA=nA, gamma=g)
        vals_x0 = [V[x0] for V in Vs]
        plot_vk_curve(vals_x0, g, f'Vk_x0_vs_iter_gamma{g}.png')
        lines.append(f'gamma={g}: PI iters={last_k+1}')

    # Q7: compare with Value Iteration at gamma=0.9
    g = 0.9
    V_vi, pi_vi, deltas = value_iteration(P, nX, nA, g)
    pi_pi, Vs_pi, _, _ = policy_iteration(P, nX, nA, g)
    V_pi = Vs_pi[-1]
    same_V = np.allclose(V_vi, V_pi, atol=1e-6)
    same_pi = np.allclose(pi_vi, pi_pi)

    with open('q6_q7_summary.txt','w') as f:
        f.write('[Q6] Convergence statistics for Policy Iteration:\\n')
        for ln in lines:
            f.write('  ' + ln + '\\n')
        f.write('\\n[Q7] VI vs PI at gamma=0.9:\\n')
        f.write(f'  V* equal (allclose): {same_V}\\n')
        f.write(f'  policies identical (one-hot matrices allclose): {same_pi}\\n')
        f.write('  Note: policies may differ only on tie states; both are optimal.\\n')

    print('Saved: q6_q7_summary.txt and Vk_x0_vs_iter_gamma{0.5,0.9,0.99}.png')


if __name__ == "__main__":
    main()

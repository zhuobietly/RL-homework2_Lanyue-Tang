# filename: value_iteration_taxi_full.py
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt


def make_env():
    try:
        env = gym.make("Taxi-v3", render_mode="ansi",
                       is_rainy=True, fickle_passenger=True)
    except TypeError:
        env = gym.make("Taxi-v3", render_mode="ansi")
    return env


# =====================================================
# 2) Value Iteration（Q-version）
# =====================================================
def value_iteration_Q(env, gamma=0.9, K=100, record_states=None):
    """
    Perform Bellman optimality backup using the environment's explicit transition table env.unwrapped.P:
        Q_{k+1}(x,a) = E[ r + gamma * max_{a'} Q_k(x', a') ].
    For terminal transitions, no continuation term is added (future value is treated as 0).
    Returns:
      Q_hist:  List of length K+1, storing Q(k) (X×A) after each iteration
      V_hist:  {state: [V_k(state) for k=0..K]}
      deltas:  Sup-norm change ||Q_{k+1}-Q_k||_∞ at each iteration
    """
    P = env.unwrapped.P
    nX = env.observation_space.n
    nA = env.action_space.n

    Q = np.zeros((nX, nA), dtype=np.float64)
    Q_hist = [Q.copy()]
    deltas = []

    if record_states is None:
        record_states = []
    V_hist = {x: [np.max(Q[x])] for x in record_states}

    for _ in range(K):
        Q_new = np.zeros_like(Q)
        for x in range(nX):
            for a in range(nA):
                val = 0.0
                for (p, x_next, r, done) in P[x][a]:
                    cont = 0.0 if done else np.max(Q[x_next])
                    val += p * (r + gamma * cont)
                Q_new[x, a] = val
        delta = np.max(np.abs(Q_new - Q))
        deltas.append(delta)
        Q = Q_new
        Q_hist.append(Q.copy())

        for x in record_states:
            V_hist[x].append(np.max(Q[x]))

    return Q_hist, V_hist, deltas



def plot_Vk_and_delta(env, V_hist, gamma, deltas,
                      f_vk="Vk_curve_linear.png",
                      f_delta="delta_convergence_linear.png"):
    # ---- 图 1：V_k(x) vs k ----
    plt.figure()
    for x, vals in V_hist.items():
        row, col, passenger_loc, destination = env.unwrapped.decode(x)
        label = f"state x={x} (row={row}, col={col}, passenger={passenger_loc}, dest={destination})"
        plt.plot(range(len(vals)), vals, label=label, linewidth=1.8)
    plt.xlabel("Iteration k")
    plt.ylabel(r"$V_k(x)=\max_a Q_k(x,a)$")
    plt.title(f"Value Iteration on Taxi-v3 (gamma={gamma})")
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f_vk, dpi=300)

    # ---- 图 2：Δ_k = ||Q_k - Q_{k-1}||_∞----
    plt.figure()
    plt.plot(range(1, len(deltas) + 1), deltas, marker="o", linewidth=1.5)
    plt.xlabel("Iteration k")
    plt.ylabel(r"$\|Q_{k}-Q_{k-1}\|_\infty$")
    plt.title("Convergence of Value Iteration")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f_delta, dpi=300)
    plt.close("all")


# =====================================================
# 4) Optimal Policy Visualization (given passenger location and destination)
# =====================================================
def greedy_policy_from_Q(Q):
    """Extract greedy policy from Q-table: pi(x) = argmax_a Q(x,a)"""
    return np.argmax(Q, axis=1)

def visualize_policy_for(env, pi, passenger_loc, dest,
                         filename="policy.png", show_text=True):
    """
    在 5×5 网格上画出出租车各位置的最优动作：
      移动用箭头：↓ ↑ → ←
      接客用 'P'，下客用 'D'
    乘客位置 passenger_loc ∈ {0,1,2,3,4}（4 表示“乘客已在车上”）
    目的地 dest ∈ {0,1,2,3}
    """
    nrow, ncol = 5, 5
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    ax.set_xlim(0, ncol); ax.set_ylim(0, nrow)
    ax.set_xticks(np.arange(0, ncol + 1, 1))
    ax.set_yticks(np.arange(0, nrow + 1, 1))
    ax.grid(True); ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.set_title("Greedy policy over taxi locations")


    locs = env.unwrapped.locs  # [(row, col), ...] 按 Red, Green, Yellow, Blue 的顺序
    place_names = ["Red", "Green", "Yellow", "Blue"]


    action_symbol = {0: "↓", 1: "↑", 2: "→", 3: "←", 4: "P", 5: "D"}
    for r in range(nrow):
        for c in range(ncol):
            s = env.unwrapped.encode(r, c, passenger_loc, dest)
            a = pi[s]
            sym = action_symbol.get(a, "?")
            ax.text(c + 0.5, r + 0.6, sym, ha="center", va="center", fontsize=16)


    if passenger_loc != 4:
        pr, pc = locs[passenger_loc]
        ax.add_patch(plt.Rectangle((pc, pr), 1, 1, fill=True, alpha=0.20, color="gold"))
        if show_text:
            ax.text(pc + 0.5, pr + 0.25, f"Passenger = {place_names[passenger_loc]}",
                    ha="center", va="center", fontsize=9)

    dr, dc = locs[dest]
    ax.add_patch(plt.Rectangle((dc, dr), 1, 1, fill=True, alpha=0.20, color="lightgreen"))
    if show_text:
        ax.text(dc + 0.5, dr + 0.25, f"Destination = {place_names[dest]}",
                ha="center", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close(fig)



if __name__ == "__main__":
    env = make_env()
    gamma = 0.9

    K = 50


    rng = np.random.default_rng(0)
    watch_states = [3] + list(rng.choice(env.observation_space.n, size=4, replace=False))


    Q_hist, V_hist, deltas = value_iteration_Q(env, gamma=gamma, K=K, record_states=watch_states)
    Q_star = Q_hist[-1]
    V_star = np.max(Q_star, axis=1)
    pi_star = greedy_policy_from_Q(Q_star)


    print(f"[info] iterations K={K}, gamma={gamma}")
    print(f"[info] sup-norm deltas last 5: {np.round(deltas[-5:], 6)}")
    print(f"[info] V*(x=3) = {V_star[3]:.3f}, greedy action at x=3 = {pi_star[3]}")


    plot_Vk_and_delta(env, V_hist, gamma, deltas,
                      f_vk="Vk_curve_linear.png",
                      f_delta="delta_convergence_linear.png")


    visualize_policy_for(env, pi_star, passenger_loc=0, dest=3,
                         filename="policy_passengerRed_destBlue.png")
    visualize_policy_for(env, pi_star, passenger_loc=3, dest=0,
                         filename="policy_passengerBlue_destRed.png")
    visualize_policy_for(env, pi_star, passenger_loc=4, dest=3,
                     filename="policy_inTaxi_toBlue.png")
    print("[info] Saved figures:",
          "Vk_curve_linear.png, delta_convergence_linear.png,",
          "policy_passengerRed_destBlue.png, policy_passengerBlue_destRed.png,",
          "policy_inTaxi_toBlue.png")

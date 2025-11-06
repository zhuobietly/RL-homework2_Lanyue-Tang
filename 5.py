import numpy as np
import gymnasium as gym

GAMMA = 0.9
EPISODES_PER_POLICY = 100
MAX_STEPS = 200
N_POLICIES = 5

def make_env():
    try:
        return gym.make("Taxi-v3", render_mode="ansi", is_rainy=True, fickle_passenger=True)
    except TypeError:
        print("[warn] stochastic kwargs unsupported → using deterministic Taxi-v3")
        return gym.make("Taxi-v3", render_mode="ansi")

def encode_state(env, r, c, passenger, dest):
    return env.unwrapped.encode(r, c, passenger, dest)

def choose_x0(env):
    return encode_state(env, 0, 0, 0, 3)

def sample_random_policy(nS, nA, rng):
    p = rng.random((nS, nA))
    p /= p.sum(axis=1, keepdims=True)
    return p

def make_policies_5(nS, nA, seed=2025):
    rng = np.random.default_rng(seed)
    pi_uniform = np.full((nS, nA), 1.0 / nA)
    pis = [pi_uniform] + [sample_random_policy(nS, nA, rng) for _ in range(4)]
    names = ["pi_uniform", "pi_rand-2", "pi_rand-3", "pi_rand-4", "pi_rand-5"]
    return names, pis

def run_one_episode(env, policy, x0, rng, gamma=GAMMA, max_steps=MAX_STEPS):
    env.reset()
    env.unwrapped.s = x0
    s = x0
    G = 0.0
    disc = 1.0
    success = False
    for t in range(max_steps):
        a = rng.choice(env.action_space.n, p=policy[s])
        s, r, terminated, truncated, _ = env.step(a)
        G += disc * r
        disc *= gamma
        if terminated and r >= 20:
            success = True
        if terminated or truncated:
            return G, success, t + 1
    return G, success, max_steps

def evaluate_policy(env, policy, x0, episodes, seed):
    rng = np.random.default_rng(seed)
    rets, steps, succ = [], [], 0
    for _ in range(episodes):
        G, ok, st = run_one_episode(env, policy, x0, rng)
        rets.append(G); steps.append(st); succ += int(ok)
    rets = np.asarray(rets, float)
    return {
        "mean_return": float(rets.mean()),
        "var_return": float(rets.var(ddof=1)),
        "success_rate": succ / episodes,
        "mean_steps": float(np.mean(steps)),
        "step_range": (int(min(steps)), int(max(steps))),
    }

def main():
    env = make_env()
    nS, nA = env.observation_space.n, env.action_space.n
    x0 = choose_x0(env)
    names, policies = make_policies_5(nS, nA, seed=2025)

    np.savez("policies_ex5.npz",
             pi_uniform=policies[0],
             pi_rand2=policies[1],
             pi_rand3=policies[2],
             pi_rand4=policies[3],
             pi_rand5=policies[4])

    print("Observation space:", nS)
    print("Chosen x0:", x0)
    results = []
    for i, (name, pi) in enumerate(zip(names, policies), 1):
        stats = evaluate_policy(env, pi, x0, EPISODES_PER_POLICY, seed=1000 + i)
        results.append(stats)
        print(f"{name}: mean={stats['mean_return']:.3f}, var={stats['var_return']:.3f}, "
              f"success_rate={stats['success_rate']:.3f}, steps={stats['mean_steps']:.1f}, "
              f"step_range={stats['step_range']}")

    means = [r["mean_return"] for r in results]
    vars_  = [r["var_return"] for r in results]
    succs  = [r["success_rate"] for r in results]
    stepsm = [r["mean_steps"] for r in results]
    print("-" * 60)
    print(f"mean_return range: [{min(means):.3f}, {max(means):.3f}]")
    print(f"var_return  range: [{min(vars_):.3f}, {max(vars_):.3f}]")
    print(f"success_rate range: [{min(succs):.3f}, {max(succs):.3f}]")
    print(f"steps  mean  range: [{min(stepsm):.1f}, {max(stepsm):.1f}]")
    env.close()

if __name__ == "__main__":
    main()

"""Tabular Q-Learning and SARSA with epsilon-greedy exploration."""
import numpy as np


def epsilon_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    q = Q[s]
    return int(rng.choice(np.flatnonzero(q == q.max())))  # random tie-break


def greedy_eval(env, Q, episodes=1, seed=10_000):
    """Run the greedy policy; returns mean moves, success rate, mean return."""
    moves, succ, rets = [], [], []
    for i in range(episodes):
        s, _ = env.reset(seed=seed + i)
        done, G, t = False, 0.0, 0
        while not done:
            s, r, term, trunc, _ = env.step(int(np.argmax(Q[s])))
            G += r; t += 1; done = term or trunc
        moves.append(t); succ.append(term); rets.append(G)
    return float(np.mean(moves)), float(np.mean(succ)), float(np.mean(rets))


def train(env, algo="qlearning", episodes=2000, alpha=0.1, gamma=0.99,
          eps_start=1.0, eps_end=0.01, eps_decay_frac=0.6, seed=0,
          eval_every=10, eval_episodes=1, target_moves=None, target_return=None):
    """Returns Q table and per-episode history dict.

    Convergence criterion: see convergence_episode().
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    H = {k: [] for k in ["reward", "moves", "success", "eps", "eval_ep", "eval_moves", "eval_success", "eval_reward"]}
    decay_eps = max(1, int(episodes * eps_decay_frac))
    for ep in range(episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / decay_eps)
        s, _ = env.reset(seed=seed * 100_000 + ep)
        a = epsilon_greedy(Q, s, eps, rng)
        done, G, t = False, 0.0, 0
        while not done:
            s2, r, term, trunc, _ = env.step(a)
            a2 = epsilon_greedy(Q, s2, eps, rng)
            if term:
                target = r
            elif algo == "qlearning":
                target = r + gamma * Q[s2].max()               # off-policy: best next action
            elif algo == "sarsa":
                target = r + gamma * Q[s2, a2]                  # on-policy: action actually taken
            elif algo == "expected_sarsa":
                p = np.full(Q.shape[1], eps / Q.shape[1]); p[np.argmax(Q[s2])] += 1 - eps
                target = r + gamma * p @ Q[s2]
            Q[s, a] += alpha * (target - Q[s, a])
            s, a = s2, a2
            G += r; t += 1; done = term or trunc
        H["reward"].append(G); H["moves"].append(t); H["success"].append(float(term)); H["eps"].append(eps)
        if (ep + 1) % eval_every == 0:
            m, sr, R = greedy_eval(env, Q, eval_episodes)
            H["eval_ep"].append(ep + 1); H["eval_moves"].append(m); H["eval_success"].append(sr); H["eval_reward"].append(R)
    H["converged_at"] = convergence_episode(H, target_moves, target_return)
    return Q, H


def convergence_episode(H, target_moves=None, target_return=None, tol=1e-6):
    """First evaluation point after which EVERY later greedy evaluation is 'good':
    100% success, and moves <= target_moves / return >= target_return when given."""
    good = []
    for m, sr, R in zip(H["eval_moves"], H["eval_success"], H["eval_reward"]):
        ok = sr == 1.0
        if target_moves is not None: ok &= m <= target_moves
        if target_return is not None: ok &= R >= target_return - tol
        good.append(ok)
    conv = None
    for i in range(len(good) - 1, -1, -1):
        if not good[i]: break
        conv = H["eval_ep"][i]
    return conv


def value_iteration(env, gamma=0.99, iters=2000):
    """Optimal Q* for the deterministic chosen-dice board (model-based reference)."""
    import copy
    n, A = env.observation_space.n, env.action_space.n
    model = {}
    e = copy.deepcopy(env)
    for s in range(n):
        for a in range(A):
            e.reset(); e.pos = (s % env.n) + 1; e.shield_left = s // env.n if env.shield else 0
            s2, r, term, _, _ = e.step(a)
            model[s, a] = (s2, r, term)
    Q = np.zeros((n, A))
    for _ in range(iters):
        Qn = np.array([[model[s, a][1] + (0 if model[s, a][2] else gamma * Q[model[s, a][0]].max())
                        for a in range(A)] for s in range(n)])
        if np.abs(Qn - Q).max() < 1e-9: Q = Qn; break
        Q = Qn
    return Q

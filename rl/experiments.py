"""Runs every experiment of the course project and writes results/ (JSON, CSV, PNG plots)."""
import json, os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from dice_env import SmartDiceEnv, BOARDS, make_board, bfs_shortest
from tabular import train, greedy_eval, value_iteration, convergence_episode
from drl import train_drl, evaluate, ALGOS

OUT = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT, exist_ok=True)
COLORS = {"Q-Learning": "#257de0", "SARSA": "#f47230", "Expected SARSA": "#00b894",
          "DQN": "#f2a600", "PPO": "#ee7fac", "A2C": "#008a17"}
TAB = {"Q-Learning": "qlearning", "SARSA": "sarsa", "Expected SARSA": "expected_sarsa"}
TAB_EPISODES = {30: 2000, 50: 3000, 100: 5000}
DRL_STEPS = {30: 20_000, 50: 40_000, 100: 80_000}
SEEDS = [0, 1, 2, 3, 4]
FAST = os.environ.get("FAST") == "1"
if FAST:
    TAB_EPISODES = {k: v // 4 for k, v in TAB_EPISODES.items()}; DRL_STEPS = {k: v // 8 for k, v in DRL_STEPS.items()}; SEEDS = [0, 1]

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.edgecolor": "#999999", "font.size": 10,
                     "axes.titleweight": "bold", "lines.linewidth": 2})


def smooth(x, w=50):
    x = np.asarray(x, float)
    if len(x) < w: return x
    c = np.cumsum(np.insert(x, 0, 0))
    out = np.empty(len(x)); out[w - 1:] = (c[w:] - c[:-w]) / w
    out[:w - 1] = [x[:i + 1].mean() for i in range(w - 1)]
    return out


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- core experiments
def core():
    results, curves = {}, {}
    for n in (30, 50, 100):
        env = SmartDiceEnv(**BOARDS[n])
        bfs_len, bfs_path = bfs_shortest(n, env.snakes, env.ladders)
        Qstar = value_iteration(env)
        opt_moves, _, opt_ret = greedy_eval(env, Qstar)
        rnd = random_policy(env)
        results[n] = dict(snakes=env.snakes, ladders=env.ladders, bfs_moves=bfs_len, bfs_dice=bfs_path,
                          optimal_return_moves=opt_moves, optimal_return=opt_ret, random_policy=rnd, algos={})
        curves[n] = {}
        log(f"board {n}: BFS={bfs_len} VI moves={opt_moves} return={opt_ret} random={rnd}")
        for name, algo in TAB.items():
            runs = []
            for seed in SEEDS:
                t0 = time.time()
                Q, H = train(env, algo, episodes=TAB_EPISODES[n], seed=seed, target_return=opt_ret)
                H["train_seconds"] = time.time() - t0
                H["final"] = greedy_eval(env, Q)
                runs.append(H)
                if seed == 0: np.save(os.path.join(OUT, f"Q_{algo}_{n}.npy"), Q)
            results[n]["algos"][name] = summarise(runs, opt_ret)
            curves[n][name] = runs
            log(f"  {name}: {results[n]['algos'][name]}")
        for name in ALGOS:
            runs = []
            for seed in SEEDS[:2]:
                model, H = train_drl(name, BOARDS[n], DRL_STEPS[n], seed=seed)
                H["final"] = evaluate(model, SmartDiceEnv(obs="vector", **BOARDS[n]))
                H["converged_at"] = convergence_episode(H, target_return=opt_ret)
                ce = H["converged_at"]
                H["converged_step"] = None if ce is None else H["eval_step"][H["eval_ep"].index(ce)]
                runs.append(H)
                if seed == 0: model.save(os.path.join(OUT, f"{name}_{n}"))
            results[n]["algos"][name] = summarise(runs, opt_ret)
            curves[n][name] = runs
            log(f"  {name}: {results[n]['algos'][name]}")
    return results, curves


def random_policy(env, episodes=200):
    rng = np.random.default_rng(0); moves, succ, rets = [], [], []
    for i in range(episodes):
        env.reset(seed=i); done, G, t = False, 0, 0
        while not done:
            _, r, term, trunc, _ = env.step(int(rng.integers(env.action_space.n))); G += r; t += 1; done = term or trunc
        moves.append(t); succ.append(term); rets.append(G)
    return dict(moves=float(np.mean(moves)), success=float(np.mean(succ)), reward=float(np.mean(rets)))


def summarise(runs, opt_ret):
    conv = [r["converged_at"] for r in runs]
    ok = [c for c in conv if c is not None]
    last = lambda k: float(np.mean([np.mean(r[k][-100:]) for r in runs]))
    d = dict(
        train_avg_moves=float(np.mean([np.mean(r["moves"]) for r in runs])),
        train_success=float(np.mean([np.mean(r["success"]) for r in runs])),
        train_avg_reward=float(np.mean([np.mean(r["reward"]) for r in runs])),
        last100_moves=last("moves"), last100_success=last("success"), last100_reward=last("reward"),
        eval_moves=float(np.mean([r["final"][0] for r in runs])),
        eval_success=float(np.mean([r["final"][1] for r in runs])),
        eval_reward=float(np.mean([r["final"][2] for r in runs])),
        reached_optimum=f"{sum(abs(r['final'][2]-opt_ret)<1e-6 for r in runs)}/{len(runs)}",
        converged_runs=f"{len(ok)}/{len(runs)}",
        convergence_episode_median=float(np.median(ok)) if ok else None,
        episodes_trained=int(np.mean([len(r["reward"]) for r in runs])),
        train_seconds=float(np.mean([r["train_seconds"] for r in runs])),
    )
    if "converged_step" in runs[0]:
        st = [r["converged_step"] for r in runs if r["converged_step"] is not None]
        d["convergence_step_median"] = float(np.median(st)) if st else None
    return d


def metric_plot(curves, key, ylabel, fname, names, title, scale=1.0):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, n in zip(axes, (30, 50, 100)):
        for name in names:
            runs = curves[n][name]
            L = min(len(r[key]) for r in runs)
            M = np.array([smooth(np.asarray(r[key][:L]) * scale) for r in runs])
            x = np.arange(1, L + 1)
            ax.plot(x, M.mean(0), color=COLORS[name], label=name)
            if len(runs) > 1:
                ax.fill_between(x, M.min(0), M.max(0), color=COLORS[name], alpha=0.12, lw=0)
        ax.set_title(f"Board {n}  ({BOARDS[n]['n_snakes']} snakes, {BOARDS[n]['n_ladders']} ladders)")
        ax.set_xlabel("Training episode"); ax.set_xscale("log")
    axes[0].set_ylabel(ylabel)
    axes[-1].legend(frameon=False, loc="best")
    fig.suptitle(title + "  (moving average of 50 episodes, band = min/max over seeds)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=130); plt.close(fig)


def plots(curves, only_qs=False):
    allnames = list(TAB) + list(ALGOS)
    if only_qs: allnames = []
    if allnames: metric_plot(curves, "reward", "Total reward", "reward_vs_episodes.png", allnames, "Total reward vs training episodes")
    if allnames: metric_plot(curves, "moves", "Moves per episode", "moves_vs_episodes.png", allnames, "Average moves vs training episodes")
    if allnames: metric_plot(curves, "success", "Success rate (%)", "success_vs_episodes.png", allnames, "Success rate vs training episodes", 100)
    # Q-Learning vs SARSA: linear x, all three metrics on the 100-board, plus greedy evaluation
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for col, n in enumerate((30, 50, 100)):
        for name in ("Q-Learning", "SARSA"):
            runs = curves[n][name]
            M = np.array([smooth(r["reward"]) for r in runs]); x = np.arange(1, M.shape[1] + 1)
            axes[0, col].plot(x, M.mean(0), color=COLORS[name], label=name)
            axes[0, col].fill_between(x, M.min(0), M.max(0), color=COLORS[name], alpha=.12, lw=0)
            E = np.array([r["eval_reward"] for r in runs]); xe = runs[0]["eval_ep"]
            axes[1, col].plot(xe, E.mean(0), color=COLORS[name], label=name)
        axes[1, col].set_ylim(0, None)
        axes[0, col].set_title(f"Board {n}: training reward (ε-greedy behaviour)")
        axes[1, col].set_title(f"Board {n}: greedy-policy reward (evaluation)")
        axes[1, col].set_xlabel("Training episode")
    axes[0, 0].set_ylabel("Total reward"); axes[1, 0].set_ylabel("Total reward")
    axes[0, -1].legend(frameon=False)
    fig.suptitle("Q-Learning vs SARSA (mean of 5 seeds)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "qlearning_vs_sarsa.png"), dpi=130); plt.close(fig)


# --------------------------------------------------------------------------- advanced challenges
def csv_table(results):
    rows = ["board,algorithm,eval_moves,eval_success,eval_reward,train_avg_moves,train_success_pct,train_avg_reward,converged_runs,convergence_episode_median,convergence_step_median,train_seconds"]
    for n, R in results.items():
        for a, d in R["algos"].items():
            rows.append(",".join(str(x) for x in [n, a, d["eval_moves"], d["eval_success"], d["eval_reward"], round(d["train_avg_moves"], 2),
                        round(100 * d["train_success"], 1), round(d["train_avg_reward"], 1), d["converged_runs"], d["convergence_episode_median"],
                        d.get("convergence_step_median", ""), round(d["train_seconds"], 1)]))
    open(os.path.join(OUT, "core_results.csv"), "w").write("\n".join(rows) + "\n")


def challenge_random_dice():
    """C1 + C2: environment rolls the dice. Decision = arm the one-time shield on this roll or save it."""
    out = {}
    for n in (30, 50, 100):
        res = {}
        # no decision at all: pure Markov chain -> estimate by simulation
        env = SmartDiceEnv(**BOARDS[n], random_dice=True, max_steps=10 * n)
        res["no_shield"] = mc_eval(env, lambda s: 0)
        envs = SmartDiceEnv(**BOARDS[n], random_dice=True, shield=True, max_steps=10 * n)
        res["shield_always_arm"] = mc_eval(envs, lambda s: 1)
        for algo, key in (("qlearning", "Q-Learning"), ("sarsa", "SARSA")):
            Q, H = train(envs, algo, episodes=8000 if not FAST else 1000, alpha=0.05, seed=0, eval_every=1000, eval_episodes=5)
            res[f"shield_{key}"] = mc_eval(envs, lambda s, Q=Q: int(np.argmax(Q[s])))
            res[f"shield_{key}_squares_where_it_saves_shield"] = [int(s + 1) for s in range(n) if Q[n + s].argmax() == 0 and np.ptp(Q[n + s]) > 1e-9]
        out[n] = res
        log(f"C1/C2 board {n}: {res}")
    return out


def mc_eval(env, policy, episodes=3000):
    moves, succ, rets = [], [], []
    for i in range(episodes):
        s, _ = env.reset(seed=50_000 + i); done, G, t = False, 0, 0
        while not done:
            s, r, term, trunc, _ = env.step(policy(s)); G += r; t += 1; done = term or trunc
        moves.append(t); succ.append(term); rets.append(G)
    return dict(win_prob=float(np.mean(succ)), expected_moves=float(np.mean(moves)),
                expected_return=float(np.mean(rets)), moves_p90=float(np.percentile(moves, 90)))


def challenge_dynamic():
    """C3: snakes/ladders move every episode. Tabular agent (position only) vs DQN/PPO that see the board."""
    n = 50; kw = dict(BOARDS[n], dynamic=True)
    test_boards = [make_board(n, 5, 5, 900 + i) for i in range(100)]

    def run_on(board, act):
        e = SmartDiceEnv(n=n, snakes=board[0], ladders=board[1], obs="vector", dynamic=False)
        o, _ = e.reset(); done, t, G = False, 0, 0
        while not done:
            o, r, term, trunc, _ = e.step(act(o, e)); t += 1; G += r; done = term or trunc
        return t, term, G

    res = {}
    bfs = [bfs_shortest(n, s, l)[0] for s, l in test_boards]
    res["bfs_moves_per_board"] = float(np.mean(bfs))
    # tabular Q-learning trained on ONE fixed board then evaluated on unseen boards
    fixed = SmartDiceEnv(**BOARDS[n]); Q, _ = train(fixed, "qlearning", episodes=3000)
    stats = [run_on(b, lambda o, e: int(np.argmax(Q[e.pos - 1]))) for b in test_boards]
    res["tabular_fixed_board"] = dyn_summary(stats, bfs)
    # tabular Q-learning trained on the dynamic board (cannot see where snakes are)
    dyn_tab = SmartDiceEnv(**kw); Qd, _ = train(dyn_tab, "qlearning", episodes=6000, alpha=0.05, eval_every=1000)
    stats = [run_on(b, lambda o, e: int(np.argmax(Qd[e.pos - 1]))) for b in test_boards]
    res["tabular_dynamic_training"] = dyn_summary(stats, bfs)
    for name in ("DQN", "PPO"):
        model, H = train_drl(name, kw, 40_000 if not FAST else 20_000, eval_every=10_000)
        stats = [run_on(b, lambda o, e: int(model.predict(np.concatenate([o, e._jump_map()]), deterministic=True)[0])) for b in test_boards]
        res[f"{name}_sees_board"] = dyn_summary(stats, bfs)
        res[f"{name}_sees_board"]["train_seconds"] = H["train_seconds"]
    log(f"C3: {res}")
    return res


def dyn_summary(stats, bfs):
    t, s, G = map(np.array, zip(*stats))
    return dict(success=float(s.mean()), avg_moves=float(t[s].mean()) if s.any() else None,
                avg_reward=float(G.mean()), avg_gap_to_bfs=float(np.mean((t - np.array(bfs))[s])) if s.any() else None)


def challenge_multiplayer(n=50, games=2000):
    """C4: race on the same board. Both players choose a dice value; first to N wins; ties -> player 1 moved first."""
    env = SmartDiceEnv(**BOARDS[n])
    Q = np.load(os.path.join(OUT, f"Q_qlearning_{n}.npy"))
    rng = np.random.default_rng(0)

    def moves_to_finish(policy):
        env.reset(); done, t = False, 0
        while not done:
            _, _, term, trunc, _ = env.step(policy()); t += 1; done = term or trunc
        return t if term else 10 ** 6

    pol = {
        "RL (Q-Learning)": lambda: int(np.argmax(Q[env.pos - 1])),
        "Greedy rule (always 6 if legal)": lambda: min(5, env.n - env.pos - 1) if env.n - env.pos >= 1 else 0,
        "Random dice opponent": lambda: int(rng.integers(6)),
    }
    res = {}
    rl = moves_to_finish(pol["RL (Q-Learning)"])
    for opp in list(pol)[1:]:
        wins = 0
        for g in range(games):
            o = moves_to_finish(pol[opp])
            wins += (rl < o) or (rl == o and g % 2 == 0)
        res[opp] = dict(rl_win_rate=wins / games, rl_moves=rl)
    log(f"C4: {res}")
    return res


def challenge_reward(n=100):
    """C6: reward shaping comparison for Q-Learning on the 100 board."""
    designs = {
        "Default (+100/+20/-1/-20/-10)": {},
        "Step cost only (goal +100, every move -1)": dict(ladder=-1, snake=-1, invalid=-1),
        "Sparse (goal +100, else 0)": dict(ladder=0, snake=0, normal=0, invalid=0),
        "Big ladder bonus (+60)": dict(ladder=60),
    }
    res = {}; bfs = bfs_shortest(n, *make_board(**BOARDS[n], seed=0))[0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cols = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
    for (name, rw), c in zip(designs.items(), cols):
        env = SmartDiceEnv(**BOARDS[n], rewards=rw)
        Qs = value_iteration(env); opt = greedy_eval(env, Qs)
        Q, H = train(env, "qlearning", episodes=5000, seed=0, target_return=opt[2])
        m, s, R = greedy_eval(env, Q)
        res[name] = dict(greedy_moves=m, success=s, bfs_moves=bfs, converged_at=H["converged_at"],
                         optimal_moves_under_this_reward=opt[0])
        ax.plot(H["eval_ep"], smooth(H["eval_moves"], 5), color=c, label=name)
    ax.axhline(bfs, color="#666666", ls="--", lw=1); ax.text(10, bfs + .3, f"BFS shortest = {bfs}", color="#666666")
    ax.set_xlabel("Training episode"); ax.set_ylabel("Greedy-policy moves"); ax.set_xscale("log")
    ax.set_ylim(0, 60); ax.legend(frameon=False); ax.set_title("Reward design vs learned path length (board 100)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "reward_shaping.png"), dpi=130); plt.close(fig)
    log(f"C6: {res}")
    return res


def challenge_large_board():
    """C5: DQN vs tabular Q-Learning on a larger board (200 squares, 14 snakes, 14 ladders)."""
    kw = dict(n=200, n_snakes=14, n_ladders=14)
    env = SmartDiceEnv(**kw); opt = greedy_eval(env, value_iteration(env))
    t0 = time.time(); Q, H = train(env, "qlearning", episodes=8000, target_return=opt[2]); tq = time.time() - t0
    model, Hd = train_drl("DQN", kw, 50_000 if not FAST else 15_000, eval_every=5000)
    conv = convergence_episode(Hd, target_return=opt[2])
    res = dict(bfs=bfs_shortest(200, env.snakes, env.ladders)[0], optimal_return=opt[2],
               qlearning=dict(final=greedy_eval(env, Q), converged_at_episode=H["converged_at"], seconds=tq),
               dqn=dict(final=evaluate(model, SmartDiceEnv(obs="vector", **kw)), converged_at_episode=conv,
                        episodes=len(Hd["reward"]), seconds=Hd["train_seconds"]))
    log(f"C5: {res}")
    return res


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("all", "core"):
        results, curves = core()
        plots(curves)
        json.dump(results, open(os.path.join(OUT, "core_results.json"), "w"), indent=1, default=str)
        csv_table(results)
    if part == "core":
        sys.exit()
    if part == "qsplot":
        curves = {}
        for n in (30, 50, 100):
            env = SmartDiceEnv(**BOARDS[n]); curves[n] = {}
            for name in ("Q-Learning", "SARSA"):
                curves[n][name] = [train(env, TAB[name], episodes=TAB_EPISODES[n], seed=sd)[1] for sd in SEEDS]
        plots(curves, only_qs=True); sys.exit()
    path = os.path.join(OUT, "advanced_results.json")
    adv = json.load(open(path)) if os.path.exists(path) else {}
    for key, fn in [("random_dice_and_shield", challenge_random_dice), ("dynamic_board", challenge_dynamic),
                    ("multiplayer", challenge_multiplayer), ("large_board_dqn", challenge_large_board),
                    ("reward_shaping", challenge_reward)]:
        if key in adv:
            continue
        adv[key] = fn()
        json.dump(adv, open(path, "w"), indent=1, default=str)
    log("done")

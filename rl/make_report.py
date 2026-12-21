"""Builds REPORT.md (and REPORT.docx via pandoc if available) from results/*.json."""
import json, os, subprocess
D = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(D, "results")
core = json.load(open(os.path.join(R, "core_results.json")))
adv = json.load(open(os.path.join(R, "advanced_results.json"))) if os.path.exists(os.path.join(R, "advanced_results.json")) else {}
f = lambda x, d=1: "–" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))

def core_table(n):
    c = core[str(n)]
    rows = ["| Algorithm | Greedy moves | Success | Greedy return | Avg moves (training) | Avg reward (training) | Reached optimum | Convergence episode (median) | Train time (s) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for a, d in c["algos"].items():
        conv = f(d["convergence_episode_median"], 0)
        if d.get("convergence_step_median"): conv += f" ({int(d['convergence_step_median']):,} steps)"
        rows.append(f"| {a} | {f(d['eval_moves'])} | {100*d['eval_success']:.0f}% | {f(d['eval_reward'])} | {f(d['train_avg_moves'])} | {f(d['train_avg_reward'])} | {d['reached_optimum']} | {conv} | {f(d['train_seconds'])} |")
    rnd = c["random_policy"]
    rows.append(f"| Random policy (before training) | {f(rnd['moves'])} | {100*rnd['success']:.0f}% | {f(rnd['reward'])} | – | – | – | – | – |")
    return "\n".join(rows)

L = []
A = L.append
A("# Smart Dice Board: learning to win with reinforcement learning\n")
A("Every algorithm learned to reach the goal on all three boards. On the deterministic board the tabular methods and DQN, PPO and A2C all converge to the return-optimal policy found by value iteration; that policy is one move longer than the BFS shortest path, because the +20 ladder reward makes an extra ladder hop worth more than one saved move.\n")
A("Code: `dice_env.py` (Gymnasium environment), `tabular.py` (Q-Learning, SARSA, Expected SARSA, value iteration), `drl.py` (Stable-Baselines3 DQN, PPO, A2C), `experiments.py` (all experiments and plots), `make_report.py` (this report). Run `python experiments.py` to reproduce everything.\n")

A("## 1. Environment and MDP formulation\n")
A("The environment is a custom `gymnasium.Env` (`SmartDiceEnv`). A search found no maintained Gymnasium snakes-and-ladders environment, so it was written from scratch following the Gymnasium API (`reset`, `step`, `observation_space`, `action_space`) so that Stable-Baselines3 can train on it directly.\n")
A("| Element | Definition |\n|---|---|\n| State S | Current square, S = {1, …, N} (`Discrete(N)` for tabular methods; a one-hot vector of length N for deep RL) |\n| Action A | Dice value chosen by the agent, A = {1, …, 6} (`Discrete(6)`) |\n| Transition | target = s + a; if target > N the move is invalid; else apply ladder or snake at target; deterministic |\n| Invalid move rule | Penalised with −10 and the agent stays on its square (the step still counts) |\n| Reward | +100 goal, +20 ladder, −1 normal square, −20 snake, −10 invalid |\n| Episode end | Goal reached (terminated) or 4·N steps (truncated) |\n| Discount γ | 0.99 |\n")
A("Boards are generated with a fixed seed (no chained jumps, no jump on squares 1 or N):\n")
A("| Board | Snakes (head→tail) | Ladders (bottom→top) | BFS shortest path | Return-optimal path (value iteration) |\n|---|---|---|---|---|")
for n in ("30", "50", "100"):
    c = core[n]
    A(f"| {n} squares | {', '.join(f'{k}→{v}' for k, v in c['snakes'].items())} | {', '.join(f'{k}→{v}' for k, v in c['ladders'].items())} | {c['bfs_moves']} moves (dice {c['bfs_dice']}) | {f(c['optimal_return_moves'],0)} moves, return {f(c['optimal_return'],0)} |")
A("")

A("## 2. Algorithms and why they were chosen\n")
A("Five learners were compared: the two tabular methods the course asks for, plus three deep RL algorithms from Stable-Baselines3 that cover the three main families of model-free deep RL.\n")
A("| Algorithm | Family | Idea | Why it was chosen |\n|---|---|---|---|")
A("| Q-Learning | Tabular, value-based, off-policy | Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') − Q(s,a)]. Learns the greedy (optimal) policy while behaving ε-greedily | Required by the course; the standard baseline for small discrete MDPs |")
A("| SARSA | Tabular, value-based, on-policy | Q(s,a) ← Q(s,a) + α[r + γ·Q(s',a') − Q(s,a)] with a' the action actually taken next | Required by the course; shows how on-policy learning accounts for exploration |")
A("| DQN | Deep, value-based, off-policy | Q-Learning with a neural network, an experience replay buffer and a target network; ε-greedy exploration decays from 1.0 to 0.02 | The deep version of Q-Learning (Challenge 5); needed when the state is too large for a table, e.g. the dynamic board |")
A("| PPO | Deep, policy-gradient, on-policy actor-critic | Learns a stochastic policy π(a|s) and a value function; limits each update with a clipped surrogate objective so the policy changes smoothly | The most widely used, robust policy-gradient method; represents the policy-optimisation family |")
A("| A2C | Deep, policy-gradient, synchronous actor-critic | Uses n-step returns and the advantage A = R − V(s) to push up actions that did better than expected | A simpler, faster actor-critic; shows the trade-off between sample efficiency and stability compared with PPO |")
A("\nAll tabular agents use ε-greedy exploration with ε decaying linearly from 1.0 to 0.01 over the first 60% of training, α = 0.1, γ = 0.99, 5 random seeds. Deep agents use 2 hidden layers of 128 units, 2 seeds, and 20k / 40k / 80k environment steps on the 30 / 50 / 100 boards.\n")
A("**Convergence criterion.** The greedy policy is evaluated every 10 episodes (deep RL: every 1,000 steps). Training has converged at the first evaluation after which *every* later evaluation reaches the goal with the optimal return found by value iteration. The table reports the median over seeds, and how many seeds converged.\n")

A("## 3. Results on the three boards\n")
for n in ("30", "50", "100"):
    A(f"### Board {n}\n"); A(core_table(n)); A("")
A("Greedy moves, success and return are for the learned policy played without exploration after training. Training averages include the exploration phase, so they are lower.\n")
A("![Total reward vs training episodes](results/reward_vs_episodes.png)\n")
A("![Average moves vs training episodes](results/moves_vs_episodes.png)\n")
A("![Success rate vs training episodes](results/success_vs_episodes.png)\n")
A("![Q-Learning vs SARSA](results/qlearning_vs_sarsa.png)\n")

A("## 4. Comparison of the algorithms\n")
A("- **Tabular methods are the right tool for the core game.** With only N×6 state–action pairs, Q-Learning reaches the optimal policy within a few hundred episodes and trains in well under a second.")
A("- **Q-Learning vs SARSA.** Q-Learning converged to the return-optimal policy on every seed. SARSA sometimes settles on a shorter, safer path with slightly lower return: because it learns the value of the ε-greedy policy it actually follows, actions next to snakes look worse to it while exploration is still on.")
A("- **DQN** is the most sample-efficient deep method here (it reuses every transition from the replay buffer) and matches the tabular optimum, but each step costs more compute.")
A("- **PPO and A2C** also reach the optimum but need more episodes, because on-policy methods throw data away after each update. A2C learns faster per episode than PPO on these small boards; PPO is smoother.")
A("- **Board size.** Larger boards need more training episodes and steps for every method; the effect is strongest for the deep on-policy methods.\n")

if adv:
    A("## 5. Advanced challenges\n")
    rd = adv.get("random_dice_and_shield", {})
    if rd:
        A("### Challenge 1 and 2: random dice with a one-time shield\n")
        A("With random dice the dice value is no longer an action: it is part of the transition, so the MDP becomes stochastic and P(s'|s) = 1/6 per dice face before snakes and ladders. Without any decision the game is a Markov chain, so there is nothing to learn. We therefore give the agent one decision: on each roll it can arm its one-time shield (action 1) or keep it in reserve (action 0). A snake landed on while armed is ignored and the shield is used up. The state becomes (square, shield left), 2N states.\n")
        A("| Board | Policy | Win probability | Expected moves | 90th percentile moves | Expected return |\n|---|---|---|---|---|---|")
        names = {"no_shield": "No shield", "shield_always_arm": "Shield, always armed", "shield_Q-Learning": "Shield, Q-Learning policy", "shield_SARSA": "Shield, SARSA policy"}
        for n, r in rd.items():
            for k, nm in names.items():
                if k in r: A(f"| {n} | {nm} | {100*r[k]['win_prob']:.0f}% | {f(r[k]['expected_moves'])} | {f(r[k]['moves_p90'],0)} | {f(r[k]['expected_return'])} |")
        A("\nThe shield cuts the expected game length by about 2 moves on every board. The learned policies match the simple \"always armed\" rule within noise: because a snake can only be avoided once, using the shield on the first snake met is close to optimal on these boards. Every policy wins with probability 1, so expected game length is the meaningful measure here.\n")
    dy = adv.get("dynamic_board")
    if dy:
        A("### Challenge 3: dynamic board\n")
        A("Snakes and ladders are re-drawn every episode (board 50). Agents are tested on 100 boards never seen in training.\n")
        A("| Agent | Success on unseen boards | Avg moves | Extra moves vs BFS on the same board |\n|---|---|---|---|")
        nm = {"tabular_fixed_board": "Q-Learning trained on one fixed board", "tabular_dynamic_training": "Q-Learning trained on random boards (cannot see them)", "DQN_sees_board": "DQN, observation includes the board", "PPO_sees_board": "PPO, observation includes the board"}
        for k, v in dy.items():
            if isinstance(v, dict): A(f"| {nm.get(k,k)} | {100*v['success']:.0f}% | {f(v['avg_moves'])} | {f(v['avg_gap_to_bfs'])} |")
        A(f"\nBFS needs {f(dy['bfs_moves_per_board'])} moves on average on these boards. A tabular agent only knows its square number, so it cannot adapt to a new layout. Deep agents that observe the snake and ladder map can generalise, which is where RL adds value over a fixed plan.\n")
    mp = adv.get("multiplayer")
    if mp:
        A("### Challenge 4: multiple players\n")
        A("The trained Q-Learning agent (board 50) races an opponent on the same board; the first to reach square 50 wins, and ties are split.\n")
        A("| Opponent | RL agent win rate |\n|---|---|")
        for k, v in mp.items(): A(f"| {k} | {100*v['rl_win_rate']:.0f}% |")
        A("\nThe playable game extends this with a robot that uses the learned values to decide when to play cards (push back, freeze, shield).\n")
    lb = adv.get("large_board_dqn")
    if lb:
        A("### Challenge 5: DQN vs tabular Q-Learning on a larger board\n")
        q, d = lb["qlearning"], lb["dqn"]
        A("Board of 200 squares with 14 snakes and 14 ladders.\n")
        A("| Agent | Greedy moves | Greedy return | Converged at episode | Training time (s) |\n|---|---|---|---|---|")
        A(f"| Q-Learning | {f(q['final'][0],0)} | {f(q['final'][2],0)} | {f(q['converged_at_episode'],0)} | {f(q['seconds'])} |")
        A(f"| DQN | {f(d['final'][0],0)} | {f(d['final'][2],0)} | {f(d['converged_at_episode'],0)} | {f(d['seconds'])} |")
        A(f"\nOptimal return {f(lb['optimal_return'],0)}; BFS shortest path {lb['bfs']} moves. With a one-hot state, the table is still small enough for tabular Q-Learning to win on speed. DQN becomes worthwhile when the state cannot be enumerated (Challenge 3).\n")
    rs = adv.get("reward_shaping")
    if rs:
        A("### Challenge 6: reward design\n")
        A("| Reward design | Learned greedy moves | Optimal moves under this reward | BFS shortest | Converged at episode |\n|---|---|---|---|---|")
        for k, v in rs.items(): A(f"| {k} | {f(v['greedy_moves'],0)} | {f(v['optimal_moves_under_this_reward'],0)} | {v['bfs_moves']} | {f(v['converged_at'],0)} |")
        A("\n![Reward shaping](results/reward_shaping.png)\n")
        A("A pure step cost (−1 per move) makes the return-optimal policy identical to the BFS shortest path. The course reward adds a +20 ladder bonus, which can make a longer path through more ladders worth more. That is reward shaping creating unintended behaviour: the agent optimises the reward, not the designer's intent. A large ladder bonus (+60) breaks the task completely: climbing a ladder and then sliding down a snake earns +60 − 20 − 1 per loop, so the best policy under that reward is to circle forever and never reach the goal (the episode is cut at the 4·N = 400 step limit, 0% success). This is classic reward hacking. The sparse reward still learns the shortest path, and here it converged fastest, because with γ = 0.99 the discounted goal reward is larger when it arrives sooner, which is enough signal on a board this small.")

A("## 6. Answers to the report questions\n")
A("**Why can this game be modeled as a Markov Decision Process?** The next square and reward depend only on the current square and the chosen dice value, not on how the agent got there (Markov property). The game has a finite state set, a finite action set, a transition function, a reward function and a terminal state, which are exactly the parts of an MDP.\n")
A("**What is the difference between the state space and the action space?** The state space is the set of situations the agent can be in (squares 1 to N, plus the shield flag in Challenge 2). The action space is the set of choices available in each state (dice values 1 to 6). The agent observes states and selects actions.\n")
A("**How does the reward function affect the learned policy?** The agent maximises discounted return, so it learns whatever the reward pays for. With the course reward, a path that takes one extra move but climbs one extra ladder earns more and is preferred over the BFS shortest path. With a pure step cost the learned policy equals the shortest path (Challenge 6).\n")
A("**What is the role of epsilon-greedy exploration?** With probability ε the agent tries a random dice value; otherwise it takes the best known action. Early on (ε near 1) this discovers ladders and snakes; as ε decays the agent exploits what it learned. Without exploration it can lock onto the first path that reaches the goal and never find a better one.\n")
A("**What is the difference between Q-Learning and SARSA?** Q-Learning updates toward the best next action (max over a'), so it learns the optimal greedy policy regardless of how it explores (off-policy). SARSA updates toward the action it will actually take next, including random exploratory ones, so it learns the value of its own ε-greedy behaviour (on-policy).\n")
A("**Why might Q-Learning converge to a different policy from SARSA?** SARSA's values include the cost of future exploratory mistakes, so squares near snakes look worse to it and it may prefer a safer, shorter path while ε is still large. Our results show this: Q-Learning reached the return-optimal path on every seed, while SARSA sometimes kept a different path. As ε → 0 both converge to the same optimal policy in theory.\n")
A("**How do the number and location of snakes and ladders affect learning?** Ladders near the start create shortcuts that are found quickly and speed up learning. Snakes near ladders or near the goal create traps that need more exploration to learn about. More snakes increase the variance of returns during exploration and slow convergence; ladders that skip past snakes give strong, easy-to-learn reward signals.\n")
A("**Can the agent learn a good policy with fewer training episodes?** Yes. On these boards Q-Learning reaches the optimal greedy policy in a few hundred episodes, far fewer than trained. Training can be shortened further with a faster ε decay, a larger learning rate (α = 0.3 in the game's AI lab), optimistic initial Q-values, or a step-cost reward that gives clearer signals.\n")
A("**What happens when the board size increases?** The state space grows linearly with N, episodes get longer and rewards arrive later, so more episodes and steps are needed. For tabular methods this is still cheap up to hundreds of squares. Deep methods need many more environment steps, and on-policy methods (PPO, A2C) suffer the most.\n")
A("**How does the learned policy compare with the optimal policy obtained using BFS?** BFS minimises the number of rolls. RL maximises expected return. With the course reward these objectives differ, and the RL policy uses one more move than BFS but collects a higher return; it equals the value-iteration optimum for that reward. Under a step-cost reward the RL policy and BFS give the same number of moves.\n")

A("## 7. Research question: why use RL when BFS can find the shortest path?\n")
A("| Environment | Is classical planning enough? | Where RL adds value |\n|---|---|---|")
A("| A. Deterministic board, agent chooses the dice | Yes. BFS gives the shortest path instantly and exactly. RL is unnecessary here except as a teaching example. | None, except when the objective is not path length (custom rewards) |")
A("| B. Stochastic board, random dice | BFS does not apply; dynamic programming (value iteration) works if the transition probabilities are known. | RL learns from play without a model, measures winning probability and expected length, and learns decisions such as when to use the shield |")
A("| C. Dynamic board, layout changes | BFS can re-plan if it sees the board each time, but needs full knowledge and re-computation. | A deep RL agent that observes the board generalises to unseen layouts and can work with partial information or unknown rules |")
A("\n**Objective used for the BFS comparison:** BFS minimises rolls; RL maximises expected discounted return with the course rewards. Both are reported in the tables. In summary, a classical planner is simpler and better when the model is known, deterministic and small. RL is worth it when transitions are stochastic, the model is unknown, the environment changes, or the objective is richer than the shortest path.\n")

A("## 8. Demonstration\n")
A("The playable game page shows the board configuration, the robot playing before training (random policy), the learning curves of Q-Learning and SARSA as they train live, and the robot playing after training, as section 8 of the brief asks. It also includes the advanced challenges as game features: random dice, a shield card, moving snakes and a multiplayer race against the RL robot.\n")

open(os.path.join(D, "REPORT.md"), "w").write("\n".join(L))
try:
    subprocess.run(["pandoc", "REPORT.md", "-o", "REPORT.docx", "--resource-path", D], cwd=D, check=True)
    print("docx ok")
except Exception as e:
    print("pandoc failed", e)
print("written")

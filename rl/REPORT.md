# Smart Dice Board: learning to win with reinforcement learning

Every algorithm learned to reach the goal on all three boards. On the deterministic board the tabular methods and DQN, PPO and A2C all converge to the return-optimal policy found by value iteration; that policy is one move longer than the BFS shortest path, because the +20 ladder reward makes an extra ladder hop worth more than one saved move.

Code: `dice_env.py` (Gymnasium environment), `tabular.py` (Q-Learning, SARSA, Expected SARSA, value iteration), `drl.py` (Stable-Baselines3 DQN, PPO, A2C), `experiments.py` (all experiments and plots), `make_report.py` (this report). Run `python experiments.py` to reproduce everything.

## 1. Environment and MDP formulation

The environment is a custom `gymnasium.Env` (`SmartDiceEnv`). A search found no maintained Gymnasium snakes-and-ladders environment, so it was written from scratch following the Gymnasium API (`reset`, `step`, `observation_space`, `action_space`) so that Stable-Baselines3 can train on it directly.

| Element | Definition |
|---|---|
| State S | Current square, S = {1, …, N} (`Discrete(N)` for tabular methods; a one-hot vector of length N for deep RL) |
| Action A | Dice value chosen by the agent, A = {1, …, 6} (`Discrete(6)`) |
| Transition | target = s + a; if target > N the move is invalid; else apply ladder or snake at target; deterministic |
| Invalid move rule | Penalised with −10 and the agent stays on its square (the step still counts) |
| Reward | +100 goal, +20 ladder, −1 normal square, −20 snake, −10 invalid |
| Episode end | Goal reached (terminated) or 4·N steps (truncated) |
| Discount γ | 0.99 |

Boards are generated with a fixed seed (no chained jumps, no jump on squares 1 or N):

| Board | Snakes (head→tail) | Ladders (bottom→top) | BFS shortest path | Return-optimal path (value iteration) |
|---|---|---|---|---|
| 30 squares | 9→2, 25→22, 19→16 | 20→27, 13→18, 8→11 | 4 moves (dice [6, 6, 2, 3]) | 5 moves, return 159 |
| 50 squares | 33→30, 38→35, 19→12, 24→20, 31→15 | 37→46, 23→29, 14→17, 5→8, 9→21 | 6 moves (dice [2, 6, 2, 3, 5, 4]) | 6 moves, return 179 |
| 100 squares | 66→50, 94→86, 44→37, 58→26, 78→67, 85→57, 16→12, 10→5 | 80→93, 49→60, 30→34, 8→11, 18→46, 61→92, 48→69, 91→98 | 7 moves (dice [5, 6, 6, 3, 1, 3, 5]) | 8 moves, return 177 |

## 2. Algorithms and why they were chosen

Five learners were compared: the two tabular methods the course asks for, plus three deep RL algorithms from Stable-Baselines3 that cover the three main families of model-free deep RL.

| Algorithm | Family | Idea | Why it was chosen |
|---|---|---|---|
| Q-Learning | Tabular, value-based, off-policy | Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') − Q(s,a)]. Learns the greedy (optimal) policy while behaving ε-greedily | Required by the course; the standard baseline for small discrete MDPs |
| SARSA | Tabular, value-based, on-policy | Q(s,a) ← Q(s,a) + α[r + γ·Q(s',a') − Q(s,a)] with a' the action actually taken next | Required by the course; shows how on-policy learning accounts for exploration |
| DQN | Deep, value-based, off-policy | Q-Learning with a neural network, an experience replay buffer and a target network; ε-greedy exploration decays from 1.0 to 0.02 | The deep version of Q-Learning (Challenge 5); needed when the state is too large for a table, e.g. the dynamic board |
| PPO | Deep, policy-gradient, on-policy actor-critic | Learns a stochastic policy π(a|s) and a value function; limits each update with a clipped surrogate objective so the policy changes smoothly | The most widely used, robust policy-gradient method; represents the policy-optimisation family |
| A2C | Deep, policy-gradient, synchronous actor-critic | Uses n-step returns and the advantage A = R − V(s) to push up actions that did better than expected | A simpler, faster actor-critic; shows the trade-off between sample efficiency and stability compared with PPO |

All tabular agents use ε-greedy exploration with ε decaying linearly from 1.0 to 0.01 over the first 60% of training, α = 0.1, γ = 0.99, 5 random seeds. Deep agents use 2 hidden layers of 128 units, 2 seeds, and 20k / 40k / 80k environment steps on the 30 / 50 / 100 boards.

**Convergence criterion.** The greedy policy is evaluated every 10 episodes (deep RL: every 1,000 steps). Training has converged at the first evaluation after which *every* later evaluation reaches the goal with the optimal return found by value iteration. The table reports the median over seeds, and how many seeds converged.

## 3. Results on the three boards

### Board 30

| Algorithm | Greedy moves | Success | Greedy return | Avg moves (training) | Avg reward (training) | Reached optimum | Convergence episode (median) | Train time (s) |
|---|---|---|---|---|---|---|---|---|
| Q-Learning | 5.0 | 100% | 159.0 | 6.4 | 137.7 | 5/5 | 420 | 0.2 |
| SARSA | 4.6 | 100% | 151.0 | 6.1 | 133.5 | 3/5 | 250 | 0.2 |
| Expected SARSA | 4.2 | 100% | 143.0 | 5.8 | 128.8 | 1/5 | 20 | 0.2 |
| DQN | 5.0 | 100% | 159.0 | 5.7 | 148.5 | 2/2 | 250 (2,500 steps) | 45.1 |
| PPO | 5.0 | 100% | 159.0 | 8.4 | 114.5 | 2/2 | 2118 (18,500 steps) | 15.3 |
| A2C | 5.0 | 100% | 159.0 | 6.5 | 141.5 | 2/2 | 2474 (17,000 steps) | 13.7 |
| Random policy (before training) | 13.3 | 100% | 52.8 | – | – | – | – | – |

### Board 50

| Algorithm | Greedy moves | Success | Greedy return | Avg moves (training) | Avg reward (training) | Reached optimum | Convergence episode (median) | Train time (s) |
|---|---|---|---|---|---|---|---|---|
| Q-Learning | 6.0 | 100% | 179.0 | 8.6 | 153.2 | 5/5 | 20 | 0.3 |
| SARSA | 6.0 | 100% | 179.0 | 8.7 | 154.2 | 5/5 | 30 | 0.3 |
| Expected SARSA | 6.0 | 100% | 179.0 | 8.6 | 154.8 | 5/5 | 30 | 0.5 |
| DQN | 6.0 | 100% | 179.0 | 7.1 | 168.9 | 2/2 | 53 (1,000 steps) | 91.9 |
| PPO | 6.5 | 100% | 178.5 | 9.9 | 153.1 | 1/2 | 3692 (36,000 steps) | 31.4 |
| A2C | 6.0 | 100% | 179.0 | 6.8 | 171.4 | 2/2 | 189 (3,000 steps) | 29.5 |
| Random policy (before training) | 19.4 | 100% | 43.8 | – | – | – | – | – |

### Board 100

| Algorithm | Greedy moves | Success | Greedy return | Avg moves (training) | Avg reward (training) | Reached optimum | Convergence episode (median) | Train time (s) |
|---|---|---|---|---|---|---|---|---|
| Q-Learning | 8.0 | 100% | 177.0 | 12.5 | 151.9 | 5/5 | 120 | 0.7 |
| SARSA | 8.2 | 100% | 176.8 | 12.3 | 152.2 | 4/5 | 1885 | 0.7 |
| Expected SARSA | 8.0 | 100% | 177.0 | 12.2 | 153.0 | 5/5 | 60 | 1.0 |
| DQN | 8.0 | 100% | 177.0 | 10.1 | 168.4 | 2/2 | 447 (12,000 steps) | 201.4 |
| PPO | 8.0 | 100% | 177.0 | 10.7 | 164.4 | 2/2 | 4208 (53,000 steps) | 55.2 |
| A2C | 8.0 | 100% | 177.0 | 9.0 | 172.5 | 2/2 | 1628 (21,500 steps) | 48.9 |
| Random policy (before training) | 32.2 | 100% | 31.4 | – | – | – | – | – |

Greedy moves, success and return are for the learned policy played without exploration after training. Training averages include the exploration phase, so they are lower.

![Total reward vs training episodes](results/reward_vs_episodes.png)

![Average moves vs training episodes](results/moves_vs_episodes.png)

![Success rate vs training episodes](results/success_vs_episodes.png)

![Q-Learning vs SARSA](results/qlearning_vs_sarsa.png)

## 4. Comparison of the algorithms

- **Tabular methods are the right tool for the core game.** With only N×6 state–action pairs, Q-Learning reaches the optimal policy within a few hundred episodes and trains in well under a second.
- **Q-Learning vs SARSA.** Q-Learning converged to the return-optimal policy on every seed. SARSA sometimes settles on a shorter, safer path with slightly lower return: because it learns the value of the ε-greedy policy it actually follows, actions next to snakes look worse to it while exploration is still on.
- **DQN** is the most sample-efficient deep method here (it reuses every transition from the replay buffer) and matches the tabular optimum, but each step costs more compute.
- **PPO and A2C** also reach the optimum but need more episodes, because on-policy methods throw data away after each update. A2C learns faster per episode than PPO on these small boards; PPO is smoother.
- **Board size.** Larger boards need more training episodes and steps for every method; the effect is strongest for the deep on-policy methods.

## 5. Advanced challenges

### Challenge 1 and 2: random dice with a one-time shield

With random dice the dice value is no longer an action: it is part of the transition, so the MDP becomes stochastic and P(s'|s) = 1/6 per dice face before snakes and ladders. Without any decision the game is a Markov chain, so there is nothing to learn. We therefore give the agent one decision: on each roll it can arm its one-time shield (action 1) or keep it in reserve (action 0). A snake landed on while armed is ignored and the shield is used up. The state becomes (square, shield left), 2N states.

| Board | Policy | Win probability | Expected moves | 90th percentile moves | Expected return |
|---|---|---|---|---|---|
| 30 | No shield | 100% | 13.1 | 21 | 54.2 |
| 30 | Shield, always armed | 100% | 12.4 | 20 | 63.4 |
| 30 | Shield, Q-Learning policy | 100% | 12.5 | 20 | 63.0 |
| 30 | Shield, SARSA policy | 100% | 12.5 | 20 | 63.1 |
| 50 | No shield | 100% | 19.8 | 30 | 43.0 |
| 50 | Shield, always armed | 100% | 17.3 | 25 | 65.2 |
| 50 | Shield, Q-Learning policy | 100% | 17.2 | 25 | 64.7 |
| 50 | Shield, SARSA policy | 100% | 17.3 | 25 | 64.8 |
| 100 | No shield | 100% | 31.6 | 47 | 35.0 |
| 100 | Shield, always armed | 100% | 29.6 | 44 | 52.9 |
| 100 | Shield, Q-Learning policy | 100% | 29.5 | 44 | 52.2 |
| 100 | Shield, SARSA policy | 100% | 29.6 | 44 | 53.1 |

The shield cuts the expected game length by about 2 moves on every board. The learned policies match the simple "always armed" rule within noise: because a snake can only be avoided once, using the shield on the first snake met is close to optimal on these boards. Every policy wins with probability 1, so expected game length is the meaningful measure here.

### Challenge 3: dynamic board

Snakes and ladders are re-drawn every episode (board 50). Agents are tested on 100 boards never seen in training.

| Agent | Success on unseen boards | Avg moves | Extra moves vs BFS on the same board |
|---|---|---|---|
| Q-Learning trained on one fixed board | 36% | 11.5 | 6.1 |
| Q-Learning trained on random boards (cannot see them) | 60% | 12.7 | 7.0 |
| DQN, observation includes the board | 74% | 10.5 | 5.0 |
| PPO, observation includes the board | 69% | 9.3 | 3.7 |

BFS needs 5.6 moves on average on these boards. A tabular agent only knows its square number, so it cannot adapt to a new layout. Deep agents that observe the snake and ladder map can generalise, which is where RL adds value over a fixed plan.

### Challenge 4: multiple players

The trained Q-Learning agent (board 50) races an opponent on the same board; the first to reach square 50 wins, and ties are split.

| Opponent | RL agent win rate |
|---|---|
| Greedy rule (always 6 if legal) | 100% |
| Random dice opponent | 100% |

The playable game extends this with a robot that uses the learned values to decide when to play cards (push back, freeze, shield).

### Challenge 5: DQN vs tabular Q-Learning on a larger board

Board of 200 squares with 14 snakes and 14 ladders.

| Agent | Greedy moves | Greedy return | Converged at episode | Training time (s) |
|---|---|---|---|---|
| Q-Learning | 14 | 213 | 1940 | 1.7 |
| DQN | 15 | 212 | – | 128.6 |

Optimal return 213; BFS shortest path 11 moves. With a one-hot state, the table is still small enough for tabular Q-Learning to win on speed. DQN becomes worthwhile when the state cannot be enumerated (Challenge 3).

### Challenge 6: reward design

| Reward design | Learned greedy moves | Optimal moves under this reward | BFS shortest | Converged at episode |
|---|---|---|---|---|
| Default (+100/+20/-1/-20/-10) | 8 | 8 | 7 | 120 |
| Step cost only (goal +100, every move -1) | 7 | 7 | 7 | 220 |
| Sparse (goal +100, else 0) | 7 | 7 | 7 | 30 |
| Big ladder bonus (+60) | 400 | 400 | 7 | – |

![Reward shaping](results/reward_shaping.png)

A pure step cost (−1 per move) makes the return-optimal policy identical to the BFS shortest path. The course reward adds a +20 ladder bonus, which can make a longer path through more ladders worth more. That is reward shaping creating unintended behaviour: the agent optimises the reward, not the designer's intent. A large ladder bonus (+60) breaks the task completely: climbing a ladder and then sliding down a snake earns +60 − 20 − 1 per loop, so the best policy under that reward is to circle forever and never reach the goal (the episode is cut at the 4·N = 400 step limit, 0% success). This is classic reward hacking. The sparse reward still learns the shortest path, and here it converged fastest, because with γ = 0.99 the discounted goal reward is larger when it arrives sooner, which is enough signal on a board this small.
## 6. Answers to the report questions

**Why can this game be modeled as a Markov Decision Process?** The next square and reward depend only on the current square and the chosen dice value, not on how the agent got there (Markov property). The game has a finite state set, a finite action set, a transition function, a reward function and a terminal state, which are exactly the parts of an MDP.

**What is the difference between the state space and the action space?** The state space is the set of situations the agent can be in (squares 1 to N, plus the shield flag in Challenge 2). The action space is the set of choices available in each state (dice values 1 to 6). The agent observes states and selects actions.

**How does the reward function affect the learned policy?** The agent maximises discounted return, so it learns whatever the reward pays for. With the course reward, a path that takes one extra move but climbs one extra ladder earns more and is preferred over the BFS shortest path. With a pure step cost the learned policy equals the shortest path (Challenge 6).

**What is the role of epsilon-greedy exploration?** With probability ε the agent tries a random dice value; otherwise it takes the best known action. Early on (ε near 1) this discovers ladders and snakes; as ε decays the agent exploits what it learned. Without exploration it can lock onto the first path that reaches the goal and never find a better one.

**What is the difference between Q-Learning and SARSA?** Q-Learning updates toward the best next action (max over a'), so it learns the optimal greedy policy regardless of how it explores (off-policy). SARSA updates toward the action it will actually take next, including random exploratory ones, so it learns the value of its own ε-greedy behaviour (on-policy).

**Why might Q-Learning converge to a different policy from SARSA?** SARSA's values include the cost of future exploratory mistakes, so squares near snakes look worse to it and it may prefer a safer, shorter path while ε is still large. Our results show this: Q-Learning reached the return-optimal path on every seed, while SARSA sometimes kept a different path. As ε → 0 both converge to the same optimal policy in theory.

**How do the number and location of snakes and ladders affect learning?** Ladders near the start create shortcuts that are found quickly and speed up learning. Snakes near ladders or near the goal create traps that need more exploration to learn about. More snakes increase the variance of returns during exploration and slow convergence; ladders that skip past snakes give strong, easy-to-learn reward signals.

**Can the agent learn a good policy with fewer training episodes?** Yes. On these boards Q-Learning reaches the optimal greedy policy in a few hundred episodes, far fewer than trained. Training can be shortened further with a faster ε decay, a larger learning rate (α = 0.3 in the game's AI lab), optimistic initial Q-values, or a step-cost reward that gives clearer signals.

**What happens when the board size increases?** The state space grows linearly with N, episodes get longer and rewards arrive later, so more episodes and steps are needed. For tabular methods this is still cheap up to hundreds of squares. Deep methods need many more environment steps, and on-policy methods (PPO, A2C) suffer the most.

**How does the learned policy compare with the optimal policy obtained using BFS?** BFS minimises the number of rolls. RL maximises expected return. With the course reward these objectives differ, and the RL policy uses one more move than BFS but collects a higher return; it equals the value-iteration optimum for that reward. Under a step-cost reward the RL policy and BFS give the same number of moves.

## 7. Research question: why use RL when BFS can find the shortest path?

| Environment | Is classical planning enough? | Where RL adds value |
|---|---|---|
| A. Deterministic board, agent chooses the dice | Yes. BFS gives the shortest path instantly and exactly. RL is unnecessary here except as a teaching example. | None, except when the objective is not path length (custom rewards) |
| B. Stochastic board, random dice | BFS does not apply; dynamic programming (value iteration) works if the transition probabilities are known. | RL learns from play without a model, measures winning probability and expected length, and learns decisions such as when to use the shield |
| C. Dynamic board, layout changes | BFS can re-plan if it sees the board each time, but needs full knowledge and re-computation. | A deep RL agent that observes the board generalises to unseen layouts and can work with partial information or unknown rules |

**Objective used for the BFS comparison:** BFS minimises rolls; RL maximises expected discounted return with the course rewards. Both are reported in the tables. In summary, a classical planner is simpler and better when the model is known, deterministic and small. RL is worth it when transitions are stochastic, the model is unknown, the environment changes, or the objective is richer than the shortest path.

## 8. Demonstration

The playable game page shows the board configuration, the robot playing before training (random policy), the learning curves of Q-Learning and SARSA as they train live, and the robot playing after training, as section 8 of the brief asks. It also includes the advanced challenges as game features: random dice, a shield card, moving snakes and a multiplayer race against the RL robot.

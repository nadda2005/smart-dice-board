<p align="center">
  <img src="assets/title.jpg" alt="Smart Dice Board title screen" width="100%">
</p>

<h1 align="center">🎲 Smart Dice Board</h1>

<p align="center">
  <b>A snakes-and-ladders adventure where the opponent learned to play by reinforcement learning.</b><br>
  A 3D browser game, plus a Python study of Q-Learning, SARSA, DQN, PPO and A2C on the same board.
</p>

<p align="center">
  <a href="https://nadda2005.github.io/smart-dice-board/"><img src="https://img.shields.io/badge/▶%20Play%20now-in%20your%20browser-F59E0B?style=for-the-badge" alt="Play now"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/JavaScript-three.js-F7DF1E?logo=javascript&logoColor=black" alt="JavaScript and three.js">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Gymnasium-env-0081A5" alt="Gymnasium">
  <img src="https://img.shields.io/badge/Stable--Baselines3-DQN%20·%20PPO%20·%20A2C-8B5CF6" alt="Stable-Baselines3">
</p>

<p align="center">
  <a href="#-the-game">The game</a> ·
  <a href="#-the-rl-study">The RL study</a> ·
  <a href="#-results">Results</a> ·
  <a href="#-run-it">Run it</a> ·
  <a href="rl/REPORT.md">Full report</a>
</p>

---

## 🕹️ The game

**[Play it here](https://nadda2005.github.io/smart-dice-board/)**. Nothing to install, it runs in the browser.

| Pick a world | Race the RL robot |
|:--:|:--:|
| <img src="assets/worlds.jpg" alt="Six themed worlds"> | <img src="assets/board.jpg" alt="A game in progress on the sea board"> |

- **Six worlds:** Sea Adventure, Hero League, Night Guardians, Toy World, Princess & Magic and Vintage Adventure, each with its own board, cards and characters.
- **Your own hero:** pick a picture character, or build a spinning **3D character** (three.js) with hair, outfits, hats and extras.
- **Opponents:** the **RL robot**, a friend on the same device, or solo.
- **Game mechanics:** random or smart dice, mystery cards, stars, freeze traps, and power cards (boost, push back, freeze, shield). Each turn has a 20-second timer.
- **AI lab:** watch an untrained robot, train **Q-Learning and SARSA live in the browser**, then watch the trained robot play.

<p align="center">
  <img src="assets/lab.jpg" alt="AI lab: Q-Learning and SARSA learning curves trained live in the browser" width="90%">
  <br><sub>The AI lab trains both agents on a 100-square board in a couple of seconds. In this run Q-Learning settled on a 7-move path by episode 901.</sub>
</p>

## 🧠 The RL study

`rl/` treats the board as a Markov decision process and compares five learners on boards of 30, 50 and 100 squares.

| MDP element | Definition |
|---|---|
| **State** | the current square (one-hot for the deep agents) |
| **Action** | the dice value the agent chooses, 1–6 |
| **Reward** | +100 goal · +20 ladder · −1 step · −20 snake · −10 invalid move |
| **Discount** | γ = 0.99, episode cut at 4·N steps |

| Algorithm | Family | Why it is here |
|---|---|---|
| Q-Learning | tabular, off-policy | the standard baseline for small discrete MDPs |
| SARSA / Expected SARSA | tabular, on-policy | shows how exploration changes what is learned |
| DQN | deep, value-based | Q-Learning with a network and replay; needed when states cannot be listed |
| PPO | deep, policy gradient | the robust clipped actor-critic |
| A2C | deep, actor-critic | simpler and faster, less smooth than PPO |

## 📊 Results

**Every algorithm learns to reach the goal on all three boards.** On the deterministic board they converge to the return-optimal policy found by value iteration. That policy is one move *longer* than the BFS shortest path, because the +20 ladder bonus makes an extra ladder worth more than one saved move.

| Board | BFS shortest | Value-iteration optimum | Q-Learning | SARSA | DQN | PPO | A2C |
|---|---|---|---|---|---|---|---|
| 30 squares | 4 moves | 5 moves, return 159 | 5.0 | 4.6 | 5.0 | 5.0 | 5.0 |
| 50 squares | 6 moves | 6 moves, return 179 | 6.0 | 6.0 | 6.0 | 7.0 | 6.0 |
| 100 squares | 7 moves | 8 moves, return 177 | 8.0 | 8.2 | 8.0 | 10.0 | 8.0 |

<sub>Greedy moves to the goal after training, averaged over seeds; success rate 100% in every cell. Training time: under 3 s for tabular methods, 36–523 s for the deep ones.</sub>

| Learning curves | Q-Learning vs SARSA |
|:--:|:--:|
| <img src="rl/results/reward_vs_episodes.png" alt="Reward vs episodes"> | <img src="rl/results/qlearning_vs_sarsa.png" alt="Q-Learning vs SARSA"> |

### Advanced challenges

| Challenge | What happened |
|---|---|
| **Random dice + one-time shield** | The shield cuts the expected game by about 2 moves on every board. The learned policy matches "arm it on the first snake". |
| **Dynamic board** (new layout every episode) | A tabular agent wins 36–60% of unseen boards. DQN reaches **74%** and PPO 69%, because they can see the snake and ladder map. |
| **Multiplayer race** | The trained agent beats a greedy and a random opponent 100% of the time. |
| **200-square board** | Tabular Q-Learning still beats DQN on speed (1.7 s vs 129 s). |
| **Reward design** | A pure step cost makes RL equal BFS. A +60 ladder bonus causes **reward hacking**: the agent loops ladder → snake forever and never finishes. |

<p align="center">
  <img src="rl/results/reward_shaping.png" alt="Reward shaping experiment" width="70%">
</p>

> **Why RL if BFS finds the shortest path?** On a known, deterministic board, it is not needed: BFS is exact and instant.
> RL earns its place when the dice are random, the model is unknown, the board changes, or the goal is richer than the shortest path.
> Section 7 of the [report](rl/REPORT.md) gives the full answer.

## 🚀 Run it

**The game:** open the [live version](https://nadda2005.github.io/smart-dice-board/), or open `game/index.html` locally. On Windows, `game/Play_Game.bat` starts a small local server for you.

**The RL code** (Python 3.10+):

```bash
cd rl
pip install -r requirements.txt
python quick_demo.py          # ~10 s: Q-Learning and SARSA vs BFS on boards 30, 50, 100
python experiments.py core    # tabular + DQN / PPO / A2C, writes results/ and plots
python experiments.py         # everything, including the advanced challenges (long, CPU is fine)
python make_report.py         # rebuilds REPORT.md (and REPORT.docx if pandoc is installed)
```

For a quick check of the full pipeline, set `FAST=1` before `experiments.py core`. On Windows, `rl/Run_RL.bat` does all of this.
The saved results are already in `rl/results/`: plots, `core_results.csv`, trained models (`*.zip`) and Q-tables (`*.npy`).

## 📁 Repository layout

```
game/                  the browser game (index.html, js/three.min.js, js/chars3d.js, img/)
rl/
  dice_env.py          Gymnasium environment SmartDiceEnv, boards 30/50/100, BFS
  tabular.py           Q-Learning, SARSA, Expected SARSA, value iteration
  drl.py               DQN, PPO, A2C with Stable-Baselines3
  experiments.py       all experiments, plots and advanced challenges
  make_report.py       builds REPORT.md from the results
  results/             saved plots, tables, models and Q-tables
assets/                screenshots for this README
index.html             sends the website visitor straight to the game
```

## 📄 License

The code is released under the [MIT License](LICENSE). three.js is © the three.js authors, MIT.

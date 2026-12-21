"""Quick demo (about 10 seconds): trains Q-Learning and SARSA on each board and compares with the BFS shortest path."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dice_env import SmartDiceEnv, BOARDS, bfs_shortest
from tabular import train, greedy_eval

for n, kw in BOARDS.items():
    if n not in (30, 50, 100):
        continue
    env = SmartDiceEnv(**kw)
    bfs = bfs_shortest(env.n, env.snakes, env.ladders)[0]
    print(f"\nBoard {n}: snakes {env.snakes}  ladders {env.ladders}")
    print(f"  BFS shortest path: {bfs} moves")
    for algo in ("qlearning", "sarsa"):
        t0 = time.time()
        Q, H = train(env, algo, episodes={30: 2000, 50: 3000, 100: 5000}[n])
        moves, success, ret = greedy_eval(env, Q)
        print(f"  {algo:10s}: {moves:.0f} moves, success {success:.0%}, return {ret:.1f}  ({time.time()-t0:.1f}s)")

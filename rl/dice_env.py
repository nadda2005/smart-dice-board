"""Smart Dice Board environment (Gymnasium).

Core version: the agent CHOOSES the dice value (1-6) -> deterministic, controllable MDP.
Options:
  random_dice=True      Challenge 1: dice is rolled by the environment. The agent's decision is
                        whether to use its single "shield" (Challenge 2) / or just 'roll'.
  shield=True           Challenge 2: one-time ability to ignore a snake. Remaining shields are in the state.
  dynamic=True          Challenge 3: snakes/ladders are re-sampled every episode (board is in the observation).
  jokers=True           Game extension: freeze tiles (lose next turn) and card tiles (+points).

Invalid-move rule (documented): a move that overshoots N is PENALISED (-10) and the agent
STAYS where it is. The step still counts towards the step limit.
"""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces

DEFAULT_REWARDS = dict(goal=100.0, ladder=20.0, normal=-1.0, snake=-20.0, invalid=-10.0)


def make_board(n: int, n_snakes: int, n_ladders: int, seed: int | None = 0):
    """Random but valid board: no chained jumps, no jump touching square 1 or N."""
    rng = np.random.default_rng(seed)
    used: set[int] = set()
    snakes, ladders = {}, {}

    def pick(lo, hi):
        while True:
            x = int(rng.integers(lo, hi + 1))
            if x not in used:
                used.add(x)
                return x

    for _ in range(n_ladders):
        start = pick(2, n - 7)
        end = pick(start + 3, min(n - 1, start + max(6, n // 3)))
        ladders[start] = end
    for _ in range(n_snakes):
        head = pick(8, n - 1)
        tail = pick(max(2, head - max(6, n // 3)), head - 3)
        snakes[head] = tail
    return snakes, ladders


BOARDS = {
    30: dict(n=30, n_snakes=3, n_ladders=3),
    50: dict(n=50, n_snakes=5, n_ladders=5),
    100: dict(n=100, n_snakes=8, n_ladders=8),
}


class SmartDiceEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, n=30, n_snakes=3, n_ladders=3, board_seed=0, snakes=None, ladders=None,
                 random_dice=False, shield=False, dynamic=False, max_steps=None,
                 rewards=None, obs="discrete", render_mode=None):
        super().__init__()
        self.n, self.n_snakes, self.n_ladders = n, n_snakes, n_ladders
        self.board_seed = board_seed
        self.random_dice, self.shield, self.dynamic = random_dice, shield, dynamic
        self.rewards = {**DEFAULT_REWARDS, **(rewards or {})}
        self.max_steps = max_steps or 4 * n
        self.obs_mode = obs
        if snakes is None or ladders is None:
            snakes, ladders = make_board(n, n_snakes, n_ladders, board_seed)
        self.snakes, self.ladders = dict(snakes), dict(ladders)
        self.render_mode = render_mode

        # ---- action space ----
        if random_dice:
            # 0 = roll and accept, 1 = roll and keep shield up (only matters if shield enabled)
            self.action_space = spaces.Discrete(2 if shield else 1)
        else:
            self.action_space = spaces.Discrete(6)  # action a -> dice value a+1

        # ---- observation space ----
        self.n_shield_states = 2 if shield else 1
        if obs == "discrete":
            self.observation_space = spaces.Discrete(n * self.n_shield_states)
        else:  # "vector": used by deep RL (one-hot position [+ board map] [+ shield])
            size = n + (1 if shield else 0) + (n if dynamic else 0)
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(size,), dtype=np.float32)

    # ------------------------------------------------------------------
    def _jump_map(self):
        m = np.zeros(self.n, dtype=np.float32)
        for s, e in self.ladders.items():
            m[s - 1] = (e - s) / self.n
        for s, e in self.snakes.items():
            m[s - 1] = (e - s) / self.n
        return m

    def _obs(self):
        if self.obs_mode == "discrete":
            return (self.pos - 1) + self.n * (self.shield_left if self.shield else 0)
        v = np.zeros(self.n, dtype=np.float32)
        v[self.pos - 1] = 1.0
        parts = [v]
        if self.shield:
            parts.append(np.array([self.shield_left], dtype=np.float32))
        if self.dynamic:
            parts.append(self._jump_map())
        return np.concatenate(parts)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.dynamic:
            self.snakes, self.ladders = make_board(self.n, self.n_snakes, self.n_ladders,
                                                   int(self.np_random.integers(1 << 30)))
        self.pos, self.steps = 1, 0
        self.shield_left = 1 if self.shield else 0
        return self._obs(), {}

    def step(self, action):
        action = int(action)
        r = self.rewards
        self.steps += 1
        if self.random_dice:
            dice = int(self.np_random.integers(1, 7))
            use_shield = self.shield and action == 1
        else:
            dice = action + 1
            use_shield = self.shield  # chosen-dice: shield auto-fires on the first snake
        target = self.pos + dice
        event = "normal"
        if target > self.n:
            reward, event = r["invalid"], "invalid"
        else:
            self.pos = target
            if self.pos in self.ladders:
                self.pos, reward, event = self.ladders[self.pos], r["ladder"], "ladder"
            elif self.pos in self.snakes:
                if use_shield and self.shield_left > 0:
                    self.shield_left -= 1
                    reward, event = r["normal"], "shielded"
                else:
                    self.pos, reward, event = self.snakes[self.pos], r["snake"], "snake"
            else:
                reward = r["normal"]
            if self.pos == self.n:
                reward, event = r["goal"], "goal"
        terminated = self.pos == self.n
        truncated = (not terminated) and self.steps >= self.max_steps
        return self._obs(), float(reward), terminated, truncated, {"dice": dice, "event": event, "pos": self.pos}

    def render(self):
        return f"pos={self.pos}/{self.n} steps={self.steps}"


def bfs_shortest(n, snakes, ladders):
    """Minimum number of chosen-dice moves from 1 to N (classical planning baseline)."""
    from collections import deque
    dist = {1: 0}
    prev = {1: None}
    q = deque([1])
    while q:
        s = q.popleft()
        if s == n:
            break
        for d in range(1, 7):
            t = s + d
            if t > n:
                continue
            t = ladders.get(t, snakes.get(t, t))
            if t not in dist:
                dist[t], prev[t] = dist[s] + 1, (s, d)
                q.append(t)
    path, s = [], n
    while prev.get(s):
        p, d = prev[s]
        path.append(d)
        s = p
    return dist.get(n), path[::-1]

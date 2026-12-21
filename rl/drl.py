"""Deep RL agents (Stable-Baselines3): DQN, PPO, A2C on the vector observation."""
import time
import torch
torch.set_num_threads(1)
import numpy as np
from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from dice_env import SmartDiceEnv

ALGOS = {"DQN": DQN, "PPO": PPO, "A2C": A2C}

HPARAMS = {
    # DQN: value-based, replay buffer + target network, epsilon-greedy exploration (decays 1.0 -> 0.02)
    "DQN": dict(learning_rate=1e-3, buffer_size=50_000, learning_starts=500, batch_size=64,
                gamma=0.99, target_update_interval=500, train_freq=1,
                exploration_fraction=0.4, exploration_final_eps=0.02, policy_kwargs=dict(net_arch=[128, 128])),
    # PPO: on-policy actor-critic with clipped surrogate objective
    "PPO": dict(learning_rate=3e-4, n_steps=1024, batch_size=128, gamma=0.99, ent_coef=0.01,
                policy_kwargs=dict(net_arch=[128, 128])),
    # A2C: synchronous advantage actor-critic, n-step returns
    "A2C": dict(learning_rate=7e-4, n_steps=16, gamma=0.99, ent_coef=0.01,
                policy_kwargs=dict(net_arch=[128, 128])),
}


class EpisodeLogger(BaseCallback):
    """Logs per-episode reward/moves/success and periodic deterministic evaluations."""

    def __init__(self, eval_env, eval_every_steps=1000, eval_episodes=1):
        super().__init__()
        self.eval_env, self.every, self.k = eval_env, eval_every_steps, eval_episodes
        self.H = {k: [] for k in ["reward", "moves", "success", "eval_ep", "eval_step",
                                  "eval_moves", "eval_success", "eval_reward"]}

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "episode" in info:
                self.H["reward"].append(info["episode"]["r"])
                self.H["moves"].append(info["episode"]["l"])
                self.H["success"].append(float(info.get("event") == "goal"))
        if self.num_timesteps % self.every == 0:
            m, s, R = evaluate(self.model, self.eval_env, self.k)
            self.H["eval_ep"].append(len(self.H["reward"])); self.H["eval_step"].append(self.num_timesteps)
            self.H["eval_moves"].append(m); self.H["eval_success"].append(s); self.H["eval_reward"].append(R)
        return True


def evaluate(model, env, episodes=1, seed=10_000):
    moves, succ, rets = [], [], []
    for i in range(episodes):
        o, _ = env.reset(seed=seed + i)
        done, G, t = False, 0.0, 0
        while not done:
            a, _ = model.predict(o, deterministic=True)
            o, r, term, trunc, _ = env.step(a)
            G += r; t += 1; done = term or trunc
        moves.append(t); succ.append(term); rets.append(G)
    return float(np.mean(moves)), float(np.mean(succ)), float(np.mean(rets))


def train_drl(name, env_kwargs, timesteps, seed=0, eval_every=1000, eval_episodes=1):
    env = Monitor(SmartDiceEnv(obs="vector", **env_kwargs))
    eval_env = SmartDiceEnv(obs="vector", **env_kwargs)
    model = ALGOS[name]("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **HPARAMS[name])
    cb = EpisodeLogger(eval_env, eval_every, eval_episodes)
    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=cb)
    cb.H["train_seconds"] = time.time() - t0
    return model, cb.H

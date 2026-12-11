"""Lightweight CPU PPO over the event-decision stream, plus rule baselines.

The decision stream is i.i.d.-like (each event-target is a one-step bandit-style
decision with its own forward return), so we treat each decision as a length-1
episode. PPO here reduces to a clipped policy-gradient with an MLP actor-critic;
it trains in seconds on CPU for tens of thousands of decisions.
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int = 3, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


class PPOTrader:
    def __init__(self, obs_dim: int, cfg: dict):
        rl = cfg["rl"]
        self.net = ActorCritic(obs_dim, 3, rl["hidden_dim"])
        self.opt = torch.optim.Adam(self.net.parameters(), lr=rl["lr"])
        self.clip = rl["clip"]
        self.epochs = rl["epochs_per_update"]
        self.gamma = rl["gamma"]

    def act_batch(self, obs: np.ndarray, greedy: bool = False):
        with torch.no_grad():
            logits, value = self.net(torch.as_tensor(obs, dtype=torch.float32))
            if greedy:
                a = torch.argmax(logits, dim=-1)
            else:
                a = torch.distributions.Categorical(logits=logits).sample()
            logp = torch.log_softmax(logits, dim=-1).gather(-1, a[:, None]).squeeze(-1)
        return a.numpy(), logp.numpy(), value.numpy()

    def update(self, obs, actions, rewards, old_logp):
        obs = torch.as_tensor(obs, dtype=torch.float32)
        actions = torch.as_tensor(actions, dtype=torch.long)
        # rewards arrive already volatility-normalized (O(1)); no extra scaling.
        rewards = torch.as_tensor(rewards, dtype=torch.float32)
        old_logp = torch.as_tensor(old_logp, dtype=torch.float32)
        ent_coef = getattr(self, "ent_coef", 0.003)
        # one-step returns; standardize advantages
        for _ in range(self.epochs):
            logits, value = self.net(obs)
            adv = rewards - value.detach()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            logp = torch.log_softmax(logits, dim=-1).gather(-1, actions[:, None]).squeeze(-1)
            ratio = torch.exp(logp - old_logp)
            s1 = ratio * adv
            s2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv
            pi_loss = -torch.min(s1, s2).mean()
            v_loss = F.mse_loss(value, rewards)
            ent = torch.distributions.Categorical(logits=logits).entropy().mean()
            loss = pi_loss + 0.5 * v_loss - ent_coef * ent
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
        return float(loss.item())


# --------------------------- rule baselines --------------------------- #
def baseline_graph_only(env) -> np.ndarray:
    """Trade strictly in the (noisy, observed) graph propagation direction."""
    acts = []
    for it in env.stream:
        gp = it.get("graph_potential_obs", it["graph_potential"])
        acts.append(1 if gp > 0 else (2 if gp < 0 else 0))
    return np.asarray(acts)


def baseline_llm_only(env) -> np.ndarray:
    """Trade in the LLM hypothesis direction (uses agent only)."""
    acts = []
    for it in env.stream:
        hyp = env.agent.reason(
            it["etype"], it["source"], it["target"], it["hop"],
            relation_path=f"{it['source']}->{it['target']}",
            graph_potential=it["graph_potential"],
        )
        acts.append(1 if hyp.direction > 0 else (2 if hyp.direction < 0 else 0))
    return np.asarray(acts)


def baseline_buy_and_hold(env) -> np.ndarray:
    """Always long the propagated target."""
    return np.ones(len(env.stream), dtype=int)


def baseline_random(env, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 3, size=len(env.stream))

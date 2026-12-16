"""
PPO (Schulman et al. 2017) with GAE, computed independently per
(env, episode, player) sub-trajectory (see training/rollout.py).

PPO suits these games: they are episodic, partially observable, played by
self-play with one shared policy, and some (Kuhn Poker) need *stochastic*
strategies at equilibrium.
"""

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from model.agent import PPOAgent
from training.rollout import RolloutBuffer


@dataclass
class PPOConfig:
    gamma: float = 0.999
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    lr: float = 3e-4
    epochs: int = 4
    minibatch_size: int = 256
    max_grad_norm: float = 0.5
    target_kl: Optional[float] = None   # stop the epoch loop early if exceeded


def compute_advantages(buffer: RolloutBuffer, gamma: float, gae_lambda: float):
    """Returns (advantages, returns), aligned with buffer.transitions."""
    groups = defaultdict(list)
    for idx, tr in enumerate(buffer.transitions):
        groups[(tr.env_idx, tr.episode_id, tr.player)].append(idx)

    advantages = [0.0] * len(buffer.transitions)
    returns = [0.0] * len(buffer.transitions)
    for idxs in groups.values():
        # insertion order == chronological order within one env
        next_gae = 0.0
        for idx in reversed(idxs):
            tr = buffer.transitions[idx]
            not_terminal = 0.0 if tr.is_last_in_episode else 1.0
            delta = tr.reward + gamma * not_terminal * tr.next_value - tr.value
            next_gae = delta + gamma * gae_lambda * not_terminal * next_gae
            advantages[idx] = next_gae
            returns[idx] = next_gae + tr.value
    return advantages, returns


def ppo_update(agent: PPOAgent, optimizer: torch.optim.Optimizer, buffer: RolloutBuffer,
               config: PPOConfig, device) -> dict:
    if not buffer.transitions:
        return {}
    advantages, returns = compute_advantages(buffer, config.gamma, config.gae_lambda)
    adv_t = torch.tensor(advantages, dtype=torch.float32, device=device)
    ret_t = torch.tensor(returns, dtype=torch.float32, device=device)
    old_logp_t = torch.tensor([tr.log_prob for tr in buffer.transitions], dtype=torch.float32, device=device)
    action_t = torch.tensor([tr.action for tr in buffer.transitions], dtype=torch.long, device=device)
    obs_list = [tr.obs for tr in buffer.transitions]

    if adv_t.numel() > 1:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    agent.train()
    n = len(obs_list)
    idx_all = list(range(n))
    stats = defaultdict(float)
    num_updates = 0
    stop = False
    for _ in range(config.epochs):
        random.shuffle(idx_all)
        for start in range(0, n, config.minibatch_size):
            mb_idx = idx_all[start:start + config.minibatch_size]
            mb_obs = [obs_list[i] for i in mb_idx]
            new_logp, entropy, values = agent.evaluate_actions(mb_obs, action_t[mb_idx], device)

            log_ratio = new_logp - old_logp_t[mb_idx]
            ratio = torch.exp(log_ratio)
            mb_adv = adv_t[mb_idx]
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1 - config.clip_ratio, 1 + config.clip_ratio) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = nn.functional.mse_loss(values, ret_t[mb_idx])
            entropy_mean = entropy.mean()
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy_mean

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean().item()   # low-variance KL estimator
                clip_frac = ((ratio - 1).abs() > config.clip_ratio).float().mean().item()
            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy"] += entropy_mean.item()
            stats["approx_kl"] += approx_kl
            stats["clip_frac"] += clip_frac
            num_updates += 1
            if config.target_kl is not None and approx_kl > 1.5 * config.target_kl:
                stop = True
                break
        if stop:
            break

    for k in stats:
        stats[k] /= max(num_updates, 1)
    stats["num_updates"] = num_updates
    return dict(stats)

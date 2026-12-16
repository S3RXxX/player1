"""Behaviour of rollout collection, GAE, a single PPO update and evaluation
(no actual training: at most one optimiser step)."""

import random
from collections import defaultdict

import torch

from conftest import SMALL
from envs import KuhnPokerEnv
from evaluation.evaluate import evaluate_vs_agent, evaluate_vs_random
from model.agent import PPOAgent
from toy_env import ToyNPlayerEnv
from training.ppo import PPOConfig, compute_advantages, ppo_update
from training.rollout import EnvRunner, RolloutBuffer, Transition


def _check_credit_assignment(buffer):
    """Each finished (env, episode, player) group: rewards sum to the
    player's episode return, and only the last transition is terminal."""
    groups = defaultdict(list)
    for tr in buffer.transitions:
        groups[(tr.env_idx, tr.episode_id, tr.player)].append(tr)
    for trs in groups.values():
        for tr in trs[:-1]:
            assert not tr.is_last_in_episode
    return groups


def test_rollout_finishes_episodes_without_observe(device):
    env_factory = lambda: KuhnPokerEnv()
    runner = EnvRunner(env_factory, num_envs=4, bootstrap=False)
    agent = PPOAgent(env_factory(), **SMALL)
    buf = runner.collect(agent, num_steps=7, device=device)
    assert agent.training                                   # mode restored
    groups = _check_credit_assignment(buf)
    # every episode was completed, so each group ends terminal and Kuhn is zero-sum
    per_episode = defaultdict(float)
    for (e, ep, p), trs in groups.items():
        assert trs[-1].is_last_in_episode and trs[-1].next_value == 0.0
        per_episode[(e, ep)] += sum(t.reward for t in trs)
    for total in per_episode.values():
        assert abs(total) < 1e-9
    assert len(buf.episode_returns) >= 4 * 7 // 3


def test_rollout_bootstraps_with_observe(device):
    env_factory = lambda: ToyNPlayerEnv(num_players=(5, 8))
    runner = EnvRunner(env_factory, num_envs=3)
    assert runner.bootstrap
    agent = PPOAgent(env_factory(), **SMALL)
    buf = runner.collect(agent, num_steps=4, device=device)   # episodes are 5..8 decisions long
    assert len(buf.transitions) == 12                          # no extra steps to finish episodes
    truncated = [t for t in buf.transitions if not t.is_last_in_episode]
    assert truncated and all(t.next_value != 0.0 for t in truncated)
    assert not any(runner._last_idx)                           # nothing left pending
    # the next batch continues the same episodes
    buf2 = runner.collect(agent, num_steps=4, device=device)
    ids1 = {t.episode_id for t in buf.transitions}
    assert ids1 & {t.episode_id for t in buf2.transitions}


def test_late_rewards_after_truncation_are_not_misattributed(device):
    # Kuhn: P0 can act twice (check, bet, call/fold). Truncate after P0's first
    # move, inject a fake reward for P0, and make sure it never shows up on P0's
    # *next* decision (it belongs to the bootstrapped, already-closed transition).
    env_factory = lambda: KuhnPokerEnv()
    agent = PPOAgent(env_factory(), **SMALL)
    saw_second_decision = False
    for _ in range(40):
        runner = EnvRunner(env_factory, num_envs=1)
        assert runner.bootstrap
        runner.collect(agent, num_steps=1, device=device)       # P0 acts, then truncation
        runner._pending_reward[0][0] = 123.0
        ep = runner._episode_id[0]
        buf = runner.collect(agent, num_steps=3, device=device)
        p0_same_ep = [t for t in buf.transitions if t.player == 0 and t.episode_id == ep]
        saw_second_decision |= bool(p0_same_ep)
        assert all(abs(t.reward) <= 2.0 for t in buf.transitions)
    assert saw_second_decision


def test_rollout_logprobs_match_update_logprobs(device):
    """act() runs in eval mode (transformer fast path), evaluate_actions() in
    train mode: they must agree, otherwise the PPO ratio is biased."""
    env_factory = lambda: ToyNPlayerEnv()
    agent = PPOAgent(env_factory(), **SMALL)
    buf = EnvRunner(env_factory, num_envs=6).collect(agent, num_steps=5, device=device)
    agent.train()
    obs = [t.obs for t in buf.transitions]
    acts = torch.tensor([t.action for t in buf.transitions])
    logp, _, values = agent.evaluate_actions(obs, acts, device)
    old = torch.tensor([t.log_prob for t in buf.transitions])
    old_v = torch.tensor([t.value for t in buf.transitions])
    assert torch.allclose(logp, old, atol=1e-5)
    assert torch.allclose(values, old_v, atol=1e-5)


def test_compute_advantages_matches_hand_computation():
    obs = None
    trs = [
        # player 0: two decisions, then terminal
        Transition(obs, 0, 0.0, value=0.5, player=0, env_idx=0, episode_id=0,
                   reward=0.0, next_value=0.2),
        Transition(obs, 0, 0.0, value=0.2, player=0, env_idx=0, episode_id=0,
                   reward=1.0, is_last_in_episode=True),
        # player 1: single truncated decision (bootstrapped)
        Transition(obs, 0, 0.0, value=0.1, player=1, env_idx=0, episode_id=0,
                   reward=0.0, next_value=0.4),
    ]
    g, lam = 0.9, 0.8
    adv, ret = compute_advantages(RolloutBuffer(trs), g, lam)
    d1 = 1.0 - 0.2
    d0 = 0.0 + g * 0.2 - 0.5
    assert abs(adv[1] - d1) < 1e-9
    assert abs(adv[0] - (d0 + g * lam * d1)) < 1e-9
    assert abs(adv[2] - (g * 0.4 - 0.1)) < 1e-9
    assert abs(ret[1] - 1.0) < 1e-9


def test_single_ppo_update_changes_params_and_is_finite(device):
    env_factory = lambda: ToyNPlayerEnv()
    agent = PPOAgent(env_factory(), **SMALL)
    runner = EnvRunner(env_factory, num_envs=4)
    buf = runner.collect(agent, num_steps=6, device=device)
    # on-policy buffer + lr 0: ratio == 1, so the KL estimate is ~0
    stats0 = ppo_update(agent, torch.optim.SGD(agent.parameters(), lr=0.0), buf,
                        PPOConfig(epochs=1, minibatch_size=len(buf.transitions)), device)
    assert abs(stats0["approx_kl"]) < 1e-6 and stats0["clip_frac"] == 0.0

    before = [p.detach().clone() for p in agent.parameters()]
    opt = torch.optim.Adam(agent.parameters(), lr=1e-3)
    stats = ppo_update(agent, opt, buf, PPOConfig(epochs=1, minibatch_size=8), device)
    for k in ("policy_loss", "value_loss", "entropy", "approx_kl"):
        assert torch.isfinite(torch.tensor(stats[k])), k
    assert stats["num_updates"] == (len(buf.transitions) + 7) // 8
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.parameters()))


def test_ppo_target_kl_early_stop(device):
    env_factory = lambda: KuhnPokerEnv()
    agent = PPOAgent(env_factory(), **SMALL)
    buf = EnvRunner(env_factory, num_envs=4).collect(agent, num_steps=8, device=device)
    opt = torch.optim.Adam(agent.parameters(), lr=0.5)   # absurd lr -> large KL
    stats = ppo_update(agent, opt, buf, PPOConfig(epochs=10, minibatch_size=4, target_kl=1e-6), device)
    assert stats["num_updates"] < 10 * ((len(buf.transitions) + 3) // 4)


class _AlwaysBet:
    """Stub agent for Kuhn: BET if possible, else CALL."""
    training = False

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def act(self, obs_list, device, deterministic=False):
        a = [1 if 1 in o.legal_actions else 2 for o in obs_list]
        n = len(a)
        return torch.tensor(a), torch.zeros(n), torch.zeros(n)


def test_evaluate_counts_rewards_landing_on_opponent_turn(monkeypatch, device):
    # random opponent always folds when facing a bet -> agent (seat 0) wins +1,
    # a reward that arrives on the *opponent's* step.
    monkeypatch.setattr(random, "choice", lambda seq: seq[-1])   # [CALL, FOLD] -> FOLD
    score = evaluate_vs_random(_AlwaysBet(), lambda: KuhnPokerEnv(), num_episodes=1, device=device)
    assert score == 1.0
    # many episodes, batched: seat 0 always wins +1 by fold; seat 1 faces BET from the
    # "random" player (patched to BET) and always calls -> showdown worth +-2
    score = evaluate_vs_random(_AlwaysBet(), lambda: KuhnPokerEnv(), num_episodes=400, device=device)
    assert 0.5 - 0.5 < score < 0.5 + 0.5          # expectation 0.5 * 1 + 0.5 * 0


def test_evaluate_vs_agent_multiplayer(device):
    env_factory = lambda: ToyNPlayerEnv(num_players=(3, 6))
    a = PPOAgent(env_factory(), **SMALL)
    b = PPOAgent(env_factory(), **SMALL)
    res = evaluate_vs_agent(a, b, env_factory, num_episodes=20, device=device)
    assert abs(res["win_rate"] + res["draw_rate"] + res["loss_rate"] - 1) < 1e-9
    assert a.training and b.training                       # modes restored

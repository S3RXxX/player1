"""Evaluation helpers: Kuhn exploitability, batched play, Trio heuristic memory."""

import torch

from envs import KuhnPokerEnv, TrioEnv
from envs.kuhn_poker import BET, CALL, CHECK, FOLD
from evaluation.evaluate import play_batched
from evaluation.kuhn_exploitability import kuhn_policy_table, nash_conv
from evaluation.trio_heuristic import TrioHeuristic, _memory
from model.agent import PPOAgent
from conftest import SMALL


def _nash(alpha):
    P = {}
    P[(0, ())] = {CHECK: 1 - alpha, BET: alpha}
    P[(1, ())] = {CHECK: 1, BET: 0}
    P[(2, ())] = {CHECK: 1 - 3 * alpha, BET: 3 * alpha}
    P[(0, (CHECK, BET))] = {CALL: 0, FOLD: 1}
    P[(1, (CHECK, BET))] = {CALL: alpha + 1 / 3, FOLD: 2 / 3 - alpha}
    P[(2, (CHECK, BET))] = {CALL: 1, FOLD: 0}
    P[(0, (BET,))] = {CALL: 0, FOLD: 1}
    P[(1, (BET,))] = {CALL: 1 / 3, FOLD: 2 / 3}
    P[(2, (BET,))] = {CALL: 1, FOLD: 0}
    P[(0, (CHECK,))] = {CHECK: 2 / 3, BET: 1 / 3}
    P[(1, (CHECK,))] = {CHECK: 1, BET: 0}
    P[(2, (CHECK,))] = {CHECK: 0, BET: 1}
    return P


def test_kuhn_nash_has_zero_exploitability():
    for alpha in (0.0, 0.2, 1 / 3):
        nc, br0, br1 = nash_conv(_nash(alpha))
        assert abs(nc) < 1e-12 and abs(br0 + 1 / 18) < 1e-12


def test_kuhn_policy_table_covers_all_infosets(device):
    agent = PPOAgent(KuhnPokerEnv(), **SMALL)
    table = kuhn_policy_table(agent, device)
    assert len(table) == 12
    for probs in table.values():
        assert abs(sum(probs.values()) - 1) < 1e-5
    assert nash_conv(table)[0] > 0


def test_play_batched_runs_every_episode_once(device):
    res = play_batched(lambda: KuhnPokerEnv(), 50, lambda ep, n: ([None] * n, ep % n), device,
                       num_envs=7)
    assert len(res) == 50
    assert all(abs(sum(r.values())) < 1e-9 for r, _ in res)


def test_trio_heuristic_memory_and_legality():
    env = TrioEnv(num_players=4)
    bot = TrioHeuristic(seed=0)
    for seed in range(5):
        obs = env.reset(seed=seed)
        for _ in range(400):
            a = bot.choose(obs)
            assert a in obs.legal_actions
            r = env.step(a)
            if r.done:
                break
            obs = r.obs
            middle, _ = _memory(obs)
            for j, v in middle.items():        # remembered middle cards are correct
                assert env.middle[j] == v

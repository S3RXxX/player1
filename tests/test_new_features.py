"""Imitation targets, pre-LN variant and bf16 autocast."""

import pytest
import torch

from conftest import SMALL
from envs import KuhnPokerEnv, TrioEnv
from model.agent import PPOAgent
from training.imitate import generate


class _BetThenFold:
    def choose(self, obs):
        return obs.legal_actions[-1]      # BET when possible, else FOLD


def test_imitation_returns_are_per_player():
    data = generate(lambda: KuhnPokerEnv(), _BetThenFold(), 4, gamma=0.5)
    # P0 bets, P1 folds: P0 return +1, P1 return -1, every game
    assert [(o.current_player, a, g) for o, a, g in data[:2]] == [(0, 1, 1.0), (1, 3, -1.0)]
    assert len(data) == 8


def test_imitation_discounts_in_own_decisions():
    class Teacher:
        def choose(self, obs):
            return obs.legal_actions[0]
    env = TrioEnv(num_players=3, trio_reward=0.5)
    data = generate(lambda: env, Teacher(), 1, gamma=0.9)
    assert all(abs(g) <= 1.5 for _, _, g in data)
    assert len(data) > 0


def test_pre_ln_variant_stays_bounded():
    env = KuhnPokerEnv()
    agent = PPOAgent(env, **{**SMALL, "norm": "pre"}).eval()
    obs = [env.reset() for _ in range(4)]
    _, v, info = agent(obs, "cpu", n_recursions=32, return_trajectory=True)
    norms = info["trajectory"].norm(dim=-1)
    assert torch.isfinite(v).all() and norms.max() < 10 * norms[:, 0].max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_bf16_forward_close_to_fp32():
    env = KuhnPokerEnv()
    a32 = PPOAgent(env, **SMALL).cuda().eval()
    a16 = PPOAgent(env, **{**SMALL, "amp": True}).cuda().eval()
    a16.load_state_dict(a32.state_dict())
    obs = [env.reset() for _ in range(16)]
    l32, v32, _ = a32(obs, "cuda")
    l16, v16, _ = a16(obs, "cuda")
    assert l16.dtype == torch.float32 and v16.dtype == torch.float32
    assert torch.allclose(torch.softmax(l32, -1), torch.softmax(l16, -1), atol=0.05)

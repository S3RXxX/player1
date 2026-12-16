"""Behaviour of the recursive-transformer backbone and the agent wrapper."""

import random

import pytest
import torch

from conftest import SMALL
from envs import BlackjackEnv, KuhnPokerEnv
from envs.base_env import HIDDEN_CARD, PAD_CARD, Observation, make_card
from model.agent import PPOAgent
from model.backbone import CardEmbedding
from toy_env import ToyNPlayerEnv


def _collect_obs(env, n, rng=random):
    out = []
    while len(out) < n:
        obs = env.reset()
        while True:
            out.append(obs)
            r = env.step(rng.choice(env.legal_actions()))
            if r.done:
                break
            obs = r.obs
    return out[:n]


@pytest.mark.parametrize("history_encoder", ["gru", "positional"])
@pytest.mark.parametrize("env_cls", [KuhnPokerEnv, BlackjackEnv, ToyNPlayerEnv])
def test_forward_shapes_and_legal_masking(env_cls, history_encoder, device):
    env = env_cls()
    agent = PPOAgent(env, history_encoder=history_encoder, **SMALL).eval()
    obs = _collect_obs(env, 40)
    logits, values, info = agent(obs, device)
    assert logits.shape == (40, env.num_actions) and values.shape == (40,)
    assert torch.isfinite(values).all()
    probs = torch.softmax(logits, -1)
    for o, p in zip(obs, probs):
        illegal = [a for a in range(env.num_actions) if a not in o.legal_actions]
        assert p[illegal].sum().item() < 1e-6
        assert abs(p.sum().item() - 1) < 1e-5
    actions, logp, _ = agent.act(obs, device)
    for o, a in zip(obs, actions.tolist()):
        assert a in o.legal_actions
    assert torch.isfinite(logp).all()
    assert info["steps"] == SMALL["n_recursions"]


def test_variable_number_of_players_in_one_batch(device):
    env = ToyNPlayerEnv(num_players=(2, 8))
    agent = PPOAgent(env, **SMALL).eval()
    obs = _collect_obs(env, 200)
    assert len({o.num_players for o in obs}) >= 5      # several table sizes mixed together
    assert len({len(o.hand_cards) for o in obs}) >= 3  # and several hand sizes
    logits, values, _ = agent(obs, device)
    assert torch.isfinite(values).all()


def test_padding_does_not_change_outputs(device):
    """An observation must get the same output alone or batched with longer ones."""
    env = ToyNPlayerEnv(num_players=(2, 8))
    agent = PPOAgent(env, **SMALL).eval()
    obs = _collect_obs(env, 30)
    short = min(obs, key=lambda o: len(o.public_cards) + len(o.history_actions))
    l1, v1, _ = agent([short], device)
    l2, v2, _ = agent([short] + obs, device)
    assert torch.allclose(v1, v2[:1], atol=1e-5)
    assert torch.allclose(torch.softmax(l1, -1), torch.softmax(l2[:1], -1), atol=1e-5)


def test_seat_relativity(device):
    """The same situation seen from different absolute seats is the same input."""
    agent = PPOAgent(ToyNPlayerEnv(4), **SMALL).eval()

    def obs_for(me):
        n = 4
        return Observation(
            current_player=me, num_players=n, hand_cards=[make_card(3, 1)],
            public_cards=[HIDDEN_CARD, HIDDEN_CARD], public_owners=[(me + 1) % n, (me + 3) % n],
            public_zones=[3, 3], public_slots=[0, 0],
            history_actions=[1, 0], history_actors=[(me + 2) % n, (me + 3) % n],
            scalars=[0.5], legal_actions=[0, 1], game="toy_n",
        )

    outs = [agent([obs_for(me)], device) for me in range(4)]
    for l, v, _ in outs[1:]:
        assert torch.allclose(v, outs[0][1], atol=1e-6)
        assert torch.allclose(l, outs[0][0], atol=1e-6)
    # ...while changing who did what does change the output
    o = obs_for(0)
    o.history_actors = [1, 1]
    _, v_other, _ = agent([o], device)
    assert not torch.allclose(v_other, outs[0][1], atol=1e-6)


def test_card_embedding_is_factorised():
    emb = CardEmbedding(16)
    ids = torch.tensor([make_card(5, 0), make_card(5, 1), make_card(6, 0), make_card(6, 1),
                        PAD_CARD, HIDDEN_CARD])
    e = emb(ids)
    # rank/suit structure: (5,0) - (5,1) == (6,0) - (6,1)
    assert torch.allclose(e[0] - e[1], e[2] - e[3], atol=1e-6)
    assert not torch.allclose(e[4], e[5])


def test_recursions_change_compute_and_trajectory(device):
    env = KuhnPokerEnv()
    agent = PPOAgent(env, **SMALL).eval()
    obs = _collect_obs(env, 8)
    _, v3, info3 = agent(obs, device, return_trajectory=True)
    _, v6, info6 = agent(obs, device, n_recursions=6, return_trajectory=True)
    assert info3["trajectory"].shape == (8, 3, SMALL["d_model"])
    assert info6["trajectory"].shape == (8, 6, SMALL["d_model"])
    # first 3 recursion states are identical (same weights, same start)
    assert torch.allclose(info3["trajectory"], info6["trajectory"][:, :3], atol=1e-5)
    assert not torch.allclose(v3, v6)
    # recursions share weights: parameter count does not depend on n_recursions
    a1 = PPOAgent(env, **{**SMALL, "n_recursions": 1})
    a8 = PPOAgent(env, **{**SMALL, "n_recursions": 8})
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(a1) == count(a8)


def test_halting_stops_early_at_inference(device):
    env = KuhnPokerEnv()
    agent = PPOAgent(env, **{**SMALL, "n_recursions": 10}).eval()
    obs = _collect_obs(env, 4)
    with torch.no_grad():
        _, _, info = agent(obs, device, halt_tol=1e9)    # everything "converged"
        assert info["steps"] == 2
        _, _, info = agent(obs, device, halt_tol=0.0)    # never converges
        assert info["steps"] == 10
    # halting is ignored while gradients are on (training keeps a fixed depth)
    _, _, info = agent(obs, device, halt_tol=1e9)
    assert info["steps"] == 10


def test_truncated_backprop_through_recursions(device):
    env = KuhnPokerEnv()
    obs = _collect_obs(env, 16)
    full = PPOAgent(env, **{**SMALL, "n_recursions": 4})
    trunc = PPOAgent(env, **{**SMALL, "n_recursions": 4, "grad_recursions": 1})
    trunc.load_state_dict(full.state_dict())
    lf, vf, _ = full(obs, device)
    lt, vt, _ = trunc(obs, device)
    assert torch.allclose(vf, vt, atol=1e-6)            # same forward value
    (vf.sum()).backward()
    (vt.sum()).backward()
    g_full = full.backbone.core.layers[0].linear1.weight.grad
    g_trunc = trunc.backbone.core.layers[0].linear1.weight.grad
    assert g_full is not None and g_trunc is not None
    assert not torch.allclose(g_full, g_trunc)          # fewer recursions contribute


def test_gradients_reach_backbone_and_adapter(device):
    env = ToyNPlayerEnv()
    agent = PPOAgent(env, **SMALL)
    obs = _collect_obs(env, 32)
    actions = torch.tensor([o.legal_actions[0] for o in obs])
    logp, ent, values = agent.evaluate_actions(obs, actions, device)
    (logp.sum() + values.sum() + ent.sum()).backward()
    named = dict(agent.named_parameters())
    for key in ["backbone.core.layers.0.self_attn.in_proj_weight", "backbone.card_emb.rank.weight",
                "backbone.history_rnn.weight_ih_l0", "backbone.owner_emb.weight",
                "adapters.toy_n.action_emb.weight", "adapters.toy_n.scalar_proj.weight",
                "backbone.value_head.0.weight", "backbone.policy_query.weight"]:
        g = named[key].grad
        assert g is not None and g.abs().sum() > 0, key


def test_one_backbone_many_games(device):
    kuhn, bj = KuhnPokerEnv(), BlackjackEnv()
    agent = PPOAgent([kuhn, bj], **SMALL).eval()
    assert set(agent.adapters) == {"kuhn_poker", "blackjack"}
    lk, _, _ = agent(_collect_obs(kuhn, 5), device)
    lb, _, _ = agent(_collect_obs(bj, 5), device)
    assert lk.shape[1] == 4 and lb.shape[1] == 2
    with pytest.raises(AssertionError):
        agent(_collect_obs(kuhn, 2) + _collect_obs(bj, 2), device)
    # backbone parameters are shared: only adapters are game specific
    n_adapter = sum(p.numel() for p in agent.adapters.parameters())
    n_total = sum(p.numel() for p in agent.parameters())
    assert n_adapter < 0.05 * n_total


def test_checkpoint_roundtrip(tmp_path, device):
    env = KuhnPokerEnv()
    agent = PPOAgent([env, BlackjackEnv()], **SMALL).eval()
    path = tmp_path / "a.pt"
    torch.save(agent.checkpoint_dict(iter=3), path)
    loaded = PPOAgent.from_checkpoint(str(path), device).eval()
    assert loaded.config == agent.config and loaded.default_game == "kuhn_poker"
    obs = _collect_obs(env, 6)
    assert torch.allclose(agent(obs, device)[1], loaded(obs, device)[1])
    with pytest.raises(ValueError):
        PPOAgent.from_checkpoint({"model_state": {}}, device)   # old-format checkpoints


def test_deterministic_in_eval_mode(device):
    env = BlackjackEnv()
    agent = PPOAgent(env, **{**SMALL, "dropout": 0.1}).eval()
    obs = _collect_obs(env, 10)
    a, _, _ = agent(obs, device)
    b, _, _ = agent(obs, device)
    assert torch.equal(a, b)

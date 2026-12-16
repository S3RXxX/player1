"""Behaviour of the (existing) environments and of the collate function."""

import random

import torch

from envs import BlackjackEnv, KuhnPokerEnv, make_env
from envs.base_env import (
    HIDDEN_CARD, MAX_PLAYERS, NO_OWNER, Observation, PAD_CARD, ZONE_HAND, ZONE_TABLE,
    card_rank, card_str, card_suit, make_card,
)
from utils.obs_utils import REL_NO_OWNER, collate_observations


def _random_episode(env):
    obs = env.reset()
    total = {}
    steps = 0
    while True:
        assert obs.legal_actions == env.legal_actions()
        result = env.step(random.choice(env.legal_actions()))
        for p, r in result.rewards.items():
            total[p] = total.get(p, 0.0) + r
        steps += 1
        if result.done:
            assert result.obs is None
            return total, steps, result
        obs = result.obs


def test_card_encoding_roundtrip():
    for rank in range(13):
        for suit in range(4):
            c = make_card(rank, suit)
            assert card_rank(c) == rank and card_suit(c) == suit
    assert card_str(make_card(0, 3)) == "AS"
    assert card_str(make_card(7)) == "7"          # suit-less deck
    assert card_str(PAD_CARD) == "--" and card_str(HIDDEN_CARD) == "??"


def test_kuhn_is_zero_sum_and_short():
    env = KuhnPokerEnv()
    for _ in range(300):
        total, steps, _ = _random_episode(env)
        assert abs(total[0] + total[1]) < 1e-9
        assert 2 <= steps <= 3
        assert abs(total[0]) in (1.0, 2.0)


def test_kuhn_observation_hides_opponent_card():
    env = KuhnPokerEnv()
    obs = env.reset(seed=3)
    assert obs.public_cards == [HIDDEN_CARD]
    assert obs.public_owners == [1]
    assert obs.hand_cards == [env._card_to_id(env.player_cards[0])]
    other = env.observe(1)
    assert other.legal_actions == []                 # not its turn
    assert other.hand_cards == [env._card_to_id(env.player_cards[1])]
    # 3-card deck maps to J, Q, K
    assert sorted(card_str(env._card_to_id(r))[0] for r in range(3)) == ["J", "K", "Q"]


def test_blackjack_rewards_and_history_cards():
    env = BlackjackEnv()
    for _ in range(300):
        total, _, result = _random_episode(env)
        assert total[0] in (-1.0, 0.0, 1.0)
        assert result.info["result"] in ("bust", "win", "lose", "push", "dealer_bust")
    obs = env.reset(seed=1)
    r = env.step(1)  # HIT
    if not r.done:
        assert len(r.obs.history_cards) == 1 and r.obs.history_cards[0] == env.player_hand[-1]
        assert len(r.obs.hand_cards) == 3


def test_collate_relative_seats():
    # 4 players, observer is seat 2
    obs = Observation(
        current_player=2, num_players=4,
        hand_cards=[make_card(1, 0)],
        public_cards=[HIDDEN_CARD, HIDDEN_CARD, make_card(5, 1)],
        public_owners=[3, 0, NO_OWNER], public_zones=[3, 3, ZONE_TABLE], public_slots=[0, 0, 0],
        history_actions=[1, 0, 1], history_actors=[2, 3, 1],
        history_owners=[0, NO_OWNER, 2],
        history_cards=[make_card(2, 2), PAD_CARD, make_card(3, 3)],
        history_slots=[4, 0, 2],
        scalars=[], legal_actions=[0],
    )
    b = collate_observations([obs], num_actions=2, scalar_dim=0)
    assert b.card_ids.tolist() == [[make_card(1, 0), HIDDEN_CARD, HIDDEN_CARD, make_card(5, 1)]]
    assert b.card_zones[0, 0].item() == ZONE_HAND
    # seat 3 -> +1, seat 0 -> +2, table -> NO_OWNER token; own hand -> 0
    assert b.card_owners.tolist() == [[0, 1, 2, REL_NO_OWNER]]
    assert b.hist_actors.tolist() == [[0, 1, 3]]
    assert b.hist_owners.tolist() == [[2, REL_NO_OWNER, 0]]
    assert b.hist_slots.tolist() == [[4, 0, 2]]
    assert b.num_players.tolist() == [4]
    assert REL_NO_OWNER == MAX_PLAYERS


def test_collate_padding_masks_and_truncation():
    env = KuhnPokerEnv()
    o1 = env.reset(seed=0)
    env.step(env.legal_actions()[0])
    o2 = env.observe(env.current_player())
    b = collate_observations([o1, o2], num_actions=4, scalar_dim=3)
    assert b.hist_lengths.tolist() == [0, 1]
    assert b.hist_mask.tolist() == [[False], [True]]       # empty history still has width 1
    assert b.legal_action_mask.sum(1).tolist() == [2, 2]

    long_obs = Observation(
        current_player=0, num_players=1, hand_cards=[], public_cards=[],
        history_actions=list(range(10)), history_actors=[0] * 10,
        scalars=[], legal_actions=[0],
    )
    b = collate_observations([long_obs], num_actions=10, scalar_dim=0, max_history=4)
    assert b.hist_actions.tolist() == [[6, 7, 8, 9]]       # keeps the most recent events
    assert b.card_mask.tolist() == [[False]]               # no cards at all is fine


def test_make_env_registry():
    assert isinstance(make_env("kuhn_poker"), KuhnPokerEnv)
    assert "trio" in __import__("envs").ENV_REGISTRY

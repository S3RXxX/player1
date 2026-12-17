"""Cambio: rules, memory, privacy, rule-based player, training plumbing, web table."""

import asyncio
import random

import pytest
import torch

from conftest import SMALL
from envs import CambioEnv, make_env
from envs import cambio as cb
from envs.base_env import HIDDEN_CARD, PAD_CARD, ZONE_PLAYER_HIDDEN, card_str, make_card
from evaluation.cambio_heuristic import CambioHeuristic
from evaluation.evaluate import evaluate_vs_agent
from evaluation.play_session import GameSession
from model.agent import PPOAgent


def _play(env, policy, seed, check=None):
    obs = env.reset(seed=seed)
    total = {}
    while True:
        a = policy(obs)
        assert obs.legal_actions == env.legal_actions() and a in obs.legal_actions
        r = env.step(a)
        for p, v in r.rewards.items():
            total[p] = total.get(p, 0.0) + v
        if check:
            check(env, r)
        if r.done:
            return total, r
        obs = r.obs


def test_card_values_and_powers():
    assert cb.card_value(cb.JOKER) == 0 and card_str(cb.JOKER) == "JK"
    assert cb.card_value(make_card(12, 1)) == -1 and cb.card_value(make_card(12, 2)) == -1  # red K
    assert cb.card_value(make_card(12, 0)) == 13 and cb.card_value(make_card(12, 3)) == 13  # black K
    assert [cb.card_value(make_card(r, 0)) for r in range(12)] == list(range(1, 13))
    assert sum(cb.card_value(c) for c in cb.full_deck()) == 336 and len(cb.full_deck()) == 54
    assert cb.card_power(make_card(6, 0)) == cb.card_power(make_card(7, 2)) == "peek_own"
    assert cb.card_power(make_card(9, 1)) == "peek_other"
    assert cb.card_power(make_card(10, 3)) == cb.card_power(make_card(11, 0)) == "swap"
    assert cb.card_power(make_card(12, 3)) == "king" and cb.card_power(make_card(12, 1)) is None
    assert cb.card_power(make_card(4, 0)) is None and cb.card_power(cb.JOKER) is None
    assert len(CambioEnv.action_names) == CambioEnv.num_actions == 81


def test_random_play_invariants():
    env = CambioEnv(num_players=(2, 6))

    def check(env, r):
        cards = [c for s in env.slots for c in s] + env.deck + env.discard
        cards += [env.held] if env.held is not None else []
        assert sorted(cards) == sorted(cb.full_deck())
        for p, mem in enumerate(env.memories):          # memory never wrong
            for (seat, s), c in mem.known.items():
                assert env.slots[seat][s] == c

    for seed in range(150):
        total, r = _play(env, lambda o: random.choice(o.legal_actions), seed, check)
        assert abs(sum(total.values())) < 1e-9
        assert r.info["reason"] in ("cambio", "max_turns")
        assert r.info["totals"] == [sum(cb.card_value(c) for c in s) for s in env.slots]
        assert min(r.info["totals"]) == r.info["totals"][r.info["winners"][0]]


def test_initial_peek_and_privacy():
    env = CambioEnv(num_players=3)
    obs = env.reset(seed=4)
    me = obs.current_player
    known = {(o, s): c for c, z, o, s in zip(obs.public_cards, obs.public_zones,
                                              obs.public_owners, obs.public_slots)
             if z == ZONE_PLAYER_HIDDEN and c != HIDDEN_CARD}
    assert known == {(me, s): env.slots[me][s] for s in cb.INITIAL_PEEK}
    # the history holds everyone's initial peeks; only mine show a card
    for a, actor, c in zip(obs.history_actions, obs.history_actors, obs.history_cards):
        assert a in (cb.PEEK_OWN + 2, cb.PEEK_OWN + 3)
        assert (c != HIDDEN_CARD) == (actor == me)
    # drawing from the deck: only the drawer sees the card
    env.step(cb.DRAW_DECK)
    mine = env.observe(me)
    other = env.observe((me + 1) % 3)
    assert mine.hand_cards == [env.held] and other.hand_cards == []
    assert mine.history_cards[-1] == env.held and other.history_cards[-1] == HIDDEN_CARD
    assert HIDDEN_CARD in other.public_cards and env.held not in other.hand_cards
    # the discarded card is public
    env.step(cb.REPLACE + 0)
    assert env.observe((me + 1) % 3).history_cards[-1] == env.discard[-1]


def test_history_mode_hides_slots_but_memory_replays():
    for mode in ("perfect", "history"):
        env = CambioEnv(num_players=4, memory=mode)
        rng = random.Random(0)
        for seed in range(30):
            obs = env.reset(seed=seed)
            while True:
                p = rng.randrange(4)
                o = env.observe(p)
                replay = cb.Memory.from_observation(o)
                assert replay.known == env.memories[p].known
                slot_cards = [c for c, z in zip(o.public_cards, o.public_zones) if z == ZONE_PLAYER_HIDDEN]
                if mode == "history":
                    assert set(slot_cards) == {HIDDEN_CARD}
                else:
                    assert sum(c != HIDDEN_CARD for c in slot_cards) == len(replay.known)
                r = env.step(rng.choice(obs.legal_actions))
                if r.done:
                    break
                obs = r.obs


def test_powers_follow_the_discarded_card():
    env = CambioEnv(num_players=3)
    seen = set()
    for seed in range(400):
        obs = env.reset(seed=seed)
        env.step(cb.DRAW_DECK)
        card = env.held
        r = env.step(cb.DISCARD)
        power = cb.card_power(card)
        seen.add(power)
        legal = env.legal_actions()
        if power is None:
            assert env.phase == cb.START and env.turn != obs.current_player
        elif power == "peek_own":
            assert legal == [cb.PEEK_OWN + s for s in range(4)] + [cb.SKIP]
        elif power == "peek_other":
            assert len(legal) == 9 and all(cb.PEEK_OTHER <= a < cb.SWAP_TARGET for a in legal[:-1])
        elif power == "swap":
            me = env.turn
            env.step(cb.SWAP_OWN + 1)
            a, b = env.slots[me][1], env.slots[(me + 2) % 3][3]
            env.step(cb.SWAP_TARGET + 4 + 3)                   # player +2, slot 3
            assert env.slots[me][1] == b and env.slots[(me + 2) % 3][3] == a
        elif power == "king":
            me = env.turn
            env.step(cb.KING_PEEK + 2)                         # player +1, slot 2
            peeked = env.slots[(me + 1) % 3][2]
            assert env.memories[me].known[((me + 1) % 3, 2)] == peeked
            assert env.legal_actions() == [cb.KING_SWAP + s for s in range(4)] + [cb.SKIP]
            env.step(cb.KING_SWAP + 0)
            assert env.slots[me][0] == peeked
            assert env.memories[me].known[(me, 0)] == peeked   # memory follows the swap
    assert seen == {None, "peek_own", "peek_other", "swap", "king"}


def test_cambio_call_gives_everyone_one_last_turn_and_locks_the_caller():
    env = CambioEnv(num_players=4)
    env.reset(seed=1)
    for _ in range(4):                       # one full round before anyone may call
        assert cb.CALL not in env.legal_actions()
        env.step(cb.DRAW_DECK)
        env.step(cb.REPLACE + 0)
    caller = env.turn
    assert cb.CALL in env.legal_actions()
    env.step(cb.CALL)
    others = 0
    rng = random.Random(0)
    while not env.done:
        assert env.turn != caller
        assert cb.CALL not in env.legal_actions()
        for a in env.legal_actions():        # the caller's cards are never targets
            if a >= cb.PEEK_OTHER:
                base = (cb.KING_PEEK if a >= cb.KING_PEEK else
                        cb.SWAP_TARGET if a >= cb.SWAP_TARGET else cb.PEEK_OTHER)
                assert cb.target_seat_slot(env.turn, a - base, 4)[0] != caller
        turn = env.turn_count
        env.step(rng.choice(env.legal_actions()))
        others += env.turn_count != turn
    assert others == 3


def test_rewards_share_ties_and_score_shaping():
    env = CambioEnv(num_players=3, score_coef=0.5)
    env.reset(seed=0)
    env.slots = [[cb.JOKER] * 4, [cb.JOKER] * 4, [make_card(4, 0)] * 4]   # 0, 0, 20
    rewards = {p: 0.0 for p in range(3)}
    info = {}
    env._finish(rewards, info, "cambio")
    assert info["winners"] == [0, 1] and info["winner"] is None
    win, lose = 1 / (2 * 2), -1 / 2
    shaping = [0.5 * (20 / 3 - t) / 10 for t in (0, 0, 20)]
    assert rewards == pytest.approx({0: win + shaping[0], 1: win + shaping[1], 2: lose + shaping[2]})
    assert sum(rewards.values()) == pytest.approx(0.0)


def test_heuristic_is_legal_remembers_and_beats_random(device):
    env = CambioEnv(num_players=3)
    bot = CambioHeuristic(seed=0)
    for seed in range(20):
        _play(env, bot.choose, seed)
    res = evaluate_vs_agent(CambioHeuristic(seed=1), _Random(), lambda: CambioEnv(num_players=3),
                            num_episodes=150, device=device)
    assert res["win_rate"] > 0.6


class _Random:
    training = False

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def act(self, obs_list, device=None, deterministic=False):
        a = [random.choice(o.legal_actions) for o in obs_list]
        return torch.tensor(a), torch.zeros(len(a)), torch.zeros(len(a))


def test_training_plumbing_runs_on_cambio(device):
    from training.imitate import generate, train_bc
    from training.ppo import PPOConfig, ppo_update
    from training.rollout import EnvRunner
    factory = lambda: CambioEnv(num_players=(2, 4), score_coef=0.2)
    data = generate(factory, CambioHeuristic(seed=0), 3, gamma=0.99)
    assert len(data) > 20 and all(o.game == "cambio" for o, _, _ in data)
    agent = PPOAgent(factory(), **SMALL)
    train_bc(agent, data, device, epochs=1, batch_size=32, lr=1e-3, log_every=10 ** 9)
    runner = EnvRunner(factory, num_envs=4)
    buf = runner.collect(agent, num_steps=8, device=device)
    opt = torch.optim.Adam(agent.parameters(), lr=1e-4)
    stats = ppo_update(agent, opt, buf, PPOConfig(epochs=1, minibatch_size=16), device)
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())


def test_session_shows_only_what_the_human_may_see():
    s = GameSession("cambio", CambioHeuristic(seed=0), num_players=4, seed=3)
    rng = random.Random(5)
    first_move = True
    for _ in range(3000):
        if s.done():
            break
        v = s.view()
        env = s.env
        for p in v["players"]:
            for slot, c in enumerate(p["cards"]):
                if c["card"] is None:
                    continue
                assert c["shown"] == "peek"
                card, until = s.peek[(p["seat"], slot)]
                assert env.slots[p["seat"]][slot] == card
                if first_move and p["seat"] == s.human:
                    assert slot in cb.INITIAL_PEEK
        if v["held"] and v["held"]["card"] is not None:
            assert env.turn == s.human or env.held_public
        if s.human_to_act():
            acts = s.actions()
            assert sorted(a["id"] for a in acts) == sorted(env.legal_actions())
            s.human_step(rng.choice(acts)["id"])
            first_move = False
        else:
            s.agent_step()
    assert s.done()
    v = s.view()
    assert all(c["card"] is not None for p in v["players"] for c in p["cards"])
    assert v["result"]["text"]


def test_memory_aid_shows_known_cards():
    s = GameSession("cambio", CambioHeuristic(seed=0), num_players=3, seed=0)
    s.memory_aid = True
    s.peek = {}
    v = s.view()
    shown = {(p["seat"], i) for p in v["players"] for i, c in enumerate(p["cards"]) if c["card"]}
    assert shown == set(s.env.memories[s.human].known)


def test_web_app_falls_back_to_the_rule_based_player():
    from evaluation.web_app import App

    async def loader(game):
        raise FileNotFoundError(game)

    async def run():
        app = App(loader)
        page = await app.handle("game", "cambio")
        assert "rule-based" in page and 'class="error"' not in page
        await app.handle("players", "2")
        assert app.session.env.num_players == 2
        await app.handle("hints")
        await app.handle("memory")
        for _ in range(3000):
            if app.session.done():
                break
            if app.agent_pending():
                page = await app.handle("agent")
            else:
                page = await app.handle("act", app.session.view()["actions"][0]["id"])
            assert 'class="error"' not in page
        assert app.session.done() and "Next game" in app.render()
        assert 'class="error"' in await app.handle("game", "trio")   # no fallback for Trio

    asyncio.run(run())

"""Browser table: NumPy backbone parity, session privacy, web app, synced sources."""

import asyncio
import filecmp
import os
import random

import numpy as np
import pytest
import torch

from conftest import ROOT, SMALL
from envs import make_env
from evaluation.export_web import EMPTY_PACKAGES, PY_SOURCES, export_weights
from evaluation.play_session import GameSession
from model.agent import PPOAgent
from model.np_backbone import NumpyAgent

GAME_KW = {"kuhn_poker": {}, "blackjack": {}, "trio": {"num_players": (3, 6)},
           "cambio": {"num_players": (2, 6)}}


def _export(tmp_path, game, **cfg):
    env = make_env(game, **GAME_KW[game])
    agent = PPOAgent(env, **{**SMALL, **cfg}).eval()
    with torch.no_grad():                      # make the (zero-init) biases non-trivial
        agent.adapters[game].action_bias.normal_()
    path = tmp_path / f"{game}.pt"
    torch.save(agent.checkpoint_dict(), path)
    return agent, NumpyAgent.load(export_weights(str(path), game, str(tmp_path)))


@pytest.mark.parametrize("game", list(GAME_KW))
@pytest.mark.parametrize("cfg", [{}, {"norm": "pre"}, {"history_encoder": "positional"},
                                 {"max_history": 5}])
def test_numpy_backbone_matches_torch(tmp_path, game, cfg):
    torch_agent, np_agent = _export(tmp_path, game, **cfg)
    env = make_env(game, **GAME_KW[game])
    rng = random.Random(0)
    checked = 0
    for ep in range(6):
        obs = env.reset(seed=ep)
        for _ in range(60):
            p, v = torch_agent.action_probs(obs, "cpu")
            q, w = np_agent.action_probs(obs)
            assert np.allclose(p.numpy(), q, atol=1e-5), (p, q)
            assert abs(v - w) < 1e-4
            checked += 1
            res = env.step(rng.choice(obs.legal_actions))
            if res.done:
                break
            obs = res.obs
    assert checked > 10


def test_trio_view_never_shows_hidden_cards(tmp_path):
    _, agent = _export(tmp_path, "trio")
    s = GameSession("trio", agent, num_players=5, seed=0)
    rng = random.Random(1)
    for _ in range(200):
        if s.done():
            break
        if s.human_to_act():
            s.human_step(rng.choice([a["id"] for a in s.actions()]))
        else:
            s.agent_step()
        v = s.view()
        if v["done"]:
            break
        env = s.env
        for p in v["players"]:
            for i, c in enumerate(p["cards"]):
                visible = c["revealed"] or p["seat"] == s.human
                assert (c["value"] is not None) == visible
                if visible:
                    assert c["value"] == env.hands[p["seat"]][i]
        for m in v["middle"]:
            assert m["state"] != "hidden" or m["value"] is None


def test_kuhn_view_hides_agent_card_until_showdown(tmp_path):
    _, agent = _export(tmp_path, "kuhn_poker")
    s = GameSession("kuhn_poker", agent, seed=0)
    shown = folded = 0
    for _ in range(40):
        while not s.done():
            s.run_agents()
            if not s.done():
                assert s.view()["agent"]["card"] is None
                s.human_step(s.actions()[0]["id"])     # check / call: the human never folds
        agent_folded = s.env.history[-1] == 3          # FOLD: no showdown, card stays hidden
        assert (s.view()["agent"]["card"] is None) == agent_folded
        shown += not agent_folded
        folded += agent_folded
        s.new_hand()
    assert shown > 0


def test_web_app_plays_every_game(tmp_path):
    from evaluation.web_app import App
    for g in GAME_KW:
        _export(tmp_path, g)

    async def loader(game):
        return (tmp_path / f"{game}.npz").read_bytes()

    async def run():
        app = App(loader)
        for game in GAME_KW:
            page = await app.handle("game", game)
            await app.handle("hints")
            for _ in range(2000):
                if app.agent_pending():
                    page = await app.handle("agent")
                    continue
                v = app.session.view()
                if v["done"]:
                    break
                page = await app.handle("act", v["actions"][-1]["id"])
            assert app.session.done()
            assert 'class="error"' not in page
            assert "Next" in page
            page = await app.handle("next")
            assert app.session.view()["hand_no"] == 2
            await app.handle("hints")
        assert 'class="error"' in await app.handle("act", "999")   # illegal: shown, not raised

    asyncio.run(run())


def test_web_folder_sources_are_in_sync():
    """docs/py/ must hold current copies: run `python -m evaluation.export_web --sources-only`."""
    for src, dst in PY_SOURCES.items():
        copy = os.path.join(ROOT, "docs", "py", dst)
        assert os.path.exists(copy), f"missing {copy}"
        assert filecmp.cmp(os.path.join(ROOT, src), copy, shallow=False), \
            f"docs/py/{dst} is stale: run python -m evaluation.export_web --sources-only"
    for pkg in EMPTY_PACKAGES:
        assert os.path.exists(os.path.join(ROOT, "docs", "py", pkg))


def test_web_app_steps_agents_and_hides_trio_log(tmp_path):
    from evaluation.web_app import App
    _export(tmp_path, "trio")

    async def loader(game):
        return (tmp_path / f"{game}.npz").read_bytes()

    async def run():
        app = App(loader)
        page = await app.handle("game", "trio")
        assert not app.auto_play and not app.auto_pending()
        assert 'class="log"' not in page and "move log" not in page
        for _ in range(300):
            if app.session.done():
                break
            if app.agent_pending():
                assert 'data-cmd="agent"' in app.render()      # the "Next action" button
                page = await app.handle("agent")
            else:
                page = await app.handle("act", app.session.view()["actions"][0]["id"])
            assert 'class="log"' not in page
        await app.handle("auto")
        assert app.auto_pending() == app.agent_pending()

    asyncio.run(run())


def test_trio_pauses_at_turn_end_with_cards_face_up(tmp_path):
    _, agent = _export(tmp_path, "trio")
    s = GameSession("trio", agent, num_players=4, seed=0, pause_at_turn_end=True)
    rng = random.Random(2)
    pauses = 0
    for _ in range(2000):
        if s.done():
            break
        if s.paused:
            pauses += 1
            v = s.view()
            assert not v["your_turn"] and not v["actions"] and not s.human_to_act()
            shown = [c["value"] for p in v["players"] for c in p["cards"] if c["revealed"]]
            shown += [m["value"] for m in v["middle"] if m["state"] == "revealed"]
            assert sorted(shown) == sorted(c["value"] for c in v["last_turn"]["cards"])
            assert s.agent_step() and s.paused is None          # agent_step = "Next"
        elif s.human_to_act():
            s.human_step(rng.choice([a["id"] for a in s.actions()]))
        else:
            s.agent_step()
    assert pauses > 0

"""
Game sessions for a human playing against trained agents.

One `GameSession` drives one table: it advances the agent seats one move at
a time, applies the human's moves, keeps a running score over many hands,
and exposes `view()`: a JSON-friendly description of the table *as the
human's seat sees it* (never hidden cards). Both front-ends use it:

    docs/ (Pyodide, runs in the browser)          # see evaluation/export_web.py
    python -m evaluation.play_human --env trio    # terminal

The module needs no PyTorch: an agent is anything with
`action_probs(obs) -> (probs as a sequence over all actions, value)`, e.g.
`model.np_backbone.NumpyAgent` (browser) or `TorchPolicy` below (terminal).

Game modes
----------
* kuhn_poker: you vs. the agent, seats alternate every hand, chips tallied.
* blackjack:  the agent replays the hand from the same shuffled shoe
              after you; totals compared.
* trio:       you and n-1 copies of the agent (3-6 players), win counts.
"""

import copy
import glob
import os
import random
from typing import Dict, List, Optional

from envs import make_env
from envs.base_env import card_rank, card_suit
from envs.blackjack import hand_value
from envs.trio import ASK_ACTIONS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAMES = ("kuhn_poker", "blackjack", "trio")
GAME_TITLES = {"kuhn_poker": "Kuhn Poker", "blackjack": "Blackjack", "trio": "Trio"}

_RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
_SUITS = ["♣", "♦", "♥", "♠"]  # clubs, diamonds, hearts, spades


def card_json(card_id: int, show_suit: bool = True) -> dict:
    r, s = card_rank(card_id), card_suit(card_id)
    out = {"rank": _RANKS[r] if r < len(_RANKS) else str(r)}
    if show_suit and s < 4:
        out["suit"] = _SUITS[s]
        out["red"] = s in (1, 2)
    return out


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def find_checkpoints() -> Dict[str, List[str]]:
    """Loadable checkpoints per game, the curated agents/<game>.pt first."""
    import torch
    found: Dict[str, List[str]] = {g: [] for g in GAMES}
    paths = sorted(glob.glob(os.path.join(ROOT, "agents", "*.pt")))
    paths += sorted(glob.glob(os.path.join(ROOT, "runs", "*", "*.pt")))
    paths += sorted(glob.glob(os.path.join(ROOT, "checkpoints", "*.pt")))
    for p in paths:
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if "config" not in ck:          # pre-backbone checkpoint: cannot be loaded
            continue
        for g in ck.get("game_specs", {}):
            if g in found:
                found[g].append(os.path.relpath(p, ROOT).replace("\\", "/"))
    return found


def default_checkpoint(game: str) -> Optional[str]:
    p = os.path.join(ROOT, "agents", f"{game}.pt")
    return p if os.path.exists(p) else None


class TorchPolicy:
    """Wraps a PyTorch PPOAgent in the session's agent interface."""

    def __init__(self, agent, device="cpu"):
        self.agent, self.device = agent, device

    def action_probs(self, obs):
        probs, value = self.agent.action_probs(obs, self.device)
        return probs.numpy().tolist(), value


def load_agent(path: str, device="cpu") -> TorchPolicy:
    from model.agent import PPOAgent
    full = path if os.path.isabs(path) else os.path.join(ROOT, path)
    agent = PPOAgent.from_checkpoint(full, device)
    agent.eval()
    return TorchPolicy(agent, device)


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
class GameSession:
    def __init__(self, game: str, agent, num_players: int = 4,
                 deterministic: bool = False, seed: Optional[int] = None,
                 pause_at_turn_end: bool = False):
        """pause_at_turn_end (Trio): when a turn ends without ending the game,
        view() keeps showing the table as it was at that moment, with every card
        of the turn face up, until the next agent_step() (or resume())."""
        assert game in GAMES, game
        self.pause_at_turn_end = pause_at_turn_end
        self.paused: Optional[dict] = None
        self.game = game
        self.agent = agent
        self.deterministic = deterministic
        self.rng = random.Random(seed)
        self.num_players = num_players if game == "trio" else (2 if game == "kuhn_poker" else 1)
        self.hand_no = 0
        self.score = {"hands": 0, "human": 0.0, "agent": 0.0, "wins": 0, "losses": 0, "draws": 0}
        self.new_hand()

    # -- setup ---------------------------------------------------------------
    def new_hand(self):
        self.hand_no += 1
        self.log: List[str] = []
        self.result: Optional[dict] = None
        self.last_turn: Optional[dict] = None     # trio: the previous turn's reveals
        self.last_event: Optional[str] = None
        self.paused = None
        seed = self.rng.randrange(2 ** 31)
        if self.game == "kuhn_poker":
            self.env = make_env("kuhn_poker")
            self.env.reset(seed=seed)
            self.human = (self.hand_no + 1) % 2          # you start as P0, then alternate
        elif self.game == "blackjack":
            self.env = make_env("blackjack")
            self.env.reset(seed=seed)
            self.agent_env = copy.deepcopy(self.env)     # same deal, separate copy
            self.agent_log: List[str] = []
            self.human = 0
        else:
            self.env = make_env("trio", num_players=self.num_players)
            self.env.reset(seed=seed)
            self.human = 0
            self.log.append(f"New game. P{self.env.turn} ({self._name(self.env.turn)}) starts.")

    # -- turn logic -----------------------------------------------------------
    def done(self) -> bool:
        return self.result is not None

    def human_to_act(self) -> bool:
        return not self.done() and not self.paused and self.env.current_player() == self.human

    def resume(self) -> bool:
        """Leave the end-of-turn pause. Returns False if there was none."""
        was, self.paused = self.paused, None
        return was is not None

    def _choose(self, env, seat: int) -> int:
        probs, _ = self.agent.action_probs(env.observe(seat))
        legal = env.legal_actions()
        if self.deterministic:
            return max(legal, key=lambda a: probs[a])
        return self.rng.choices(legal, weights=[float(probs[a]) for a in legal])[0]

    def hint(self) -> dict:
        """The agent's policy (and value) at the human's decision point."""
        if not self.human_to_act():
            return {}
        probs, value = self.agent.action_probs(self.env.observe(self.human))
        legal = self.env.legal_actions()
        return {"probs": {a: round(float(probs[a]), 3) for a in legal}, "value": round(value, 3)}

    def agent_step(self) -> bool:
        """Play one agent move (or leave the end-of-turn pause). Returns False
        if it is not an agent's turn."""
        if self.resume():
            return True
        if self.done() or self.human_to_act():
            return False
        seat = self.env.current_player()
        self._apply(seat, self._choose(self.env, seat))
        return True

    def human_step(self, action: int):
        if not self.human_to_act():
            raise ValueError("it is not your turn")
        if action not in self.env.legal_actions():
            raise ValueError(f"illegal action {action}")
        self._apply(self.human, action)

    def run_agents(self, max_moves: int = 10_000):
        """Play agent moves until the human must act or the hand ends."""
        for _ in range(max_moves):
            if not self.agent_step():
                break

    def _source_label(self, source: int, idx: int) -> str:
        if source < 0:
            return f"middle {idx + 1}"
        return "you" if source == self.human else self._name(source)

    def _apply(self, seat: int, action: int):
        env = self.env
        desc = self._describe(seat, action)
        before = list(env.revealed) if self.game == "trio" else []
        frozen = self.view() if self.game == "trio" and self.pause_at_turn_end else None
        res = env.step(action)
        self.last_event = res.info.get("event")
        if self.game == "trio":
            ev = res.info.get("event")
            value = card_rank(env.history_cards[-1])
            desc += f": {value}"
            if ev in ("mismatch", "trio"):
                cards = before + [(value, env.history_owners[-1], env.history_slots[-1])]
                self.last_turn = {
                    "who": self._name(seat), "outcome": ev,
                    "cards": [{"value": v, "from": self._source_label(src, i)}
                              for v, src, i in cards],
                }
            if ev == "mismatch":
                desc += " — no match, turn over"
            elif ev == "trio":
                desc += f" — TRIO of {value}s!"
            if frozen is not None and ev in ("mismatch", "trio") and not res.done:
                self.paused = self._freeze(frozen, value, env.history_owners[-1],
                                           env.history_slots[-1])
        self.log.append(desc)
        if res.done:
            self._finish(res)

    def _finish(self, res):
        r = res.rewards
        s = self.score
        s["hands"] += 1
        if self.game == "kuhn_poker":
            mine = r[self.human]
            s["human"] += mine
            s["agent"] -= mine
            if mine > 0: s["wins"] += 1
            elif mine < 0: s["losses"] += 1
            self.result = {"reward": mine,
                           "text": f"You {'win' if mine > 0 else 'lose'} {abs(mine):g} chip"
                                   f"{'s' if abs(mine) != 1 else ''}."}
        elif self.game == "blackjack":
            mine = r[0]
            self.log.append(f"Dealer: {self._bj_total(self.env.dealer_hand)} — "
                            f"{res.info['result'].replace('_', ' ')}")
            # the agent now plays its own copy of the same deal
            env = self.agent_env
            while not env.done:
                a = self._choose(env, 0)
                self.agent_log.append(env.action_names[a])
                ares = env.step(a)
            theirs = ares.rewards[0]
            self.agent_log.append(f"Dealer: {self._bj_total(env.dealer_hand)} — "
                                  f"{ares.info['result'].replace('_', ' ')}")
            s["human"] += mine
            s["agent"] += theirs
            s["wins" if mine > theirs else "losses" if mine < theirs else "draws"] += 1
            word = {1.0: "win", -1.0: "lose", 0.0: "push"}
            self.result = {"reward": mine, "agent_reward": theirs,
                           "text": f"You {word[mine]} ({mine:+g}); the agent would "
                                   f"{word[theirs]} ({theirs:+g}) with the same shoe."}
        else:
            winner = res.info.get("winner")
            if winner is None:
                s["draws"] += 1
                text = "Draw: the turn limit was reached."
            elif winner == self.human:
                s["wins"] += 1
                text = "You win!" + (" (trio of 7s)" if res.info.get("reason") == "seven" else "")
            else:
                s["losses"] += 1
                text = f"{self._name(winner)} wins" + (
                    " with the trio of 7s." if res.info.get("reason") == "seven" else
                    " with three trios.")
            self.result = {"winner": winner, "text": text}
            self.log.append(text)

    def _freeze(self, v: dict, value: int, source: int, idx: int) -> dict:
        """The view taken just before a turn's last reveal, with that card face
        up too: the table as everyone saw it when the turn ended."""
        if source < 0:
            v["middle"][idx] = {"state": "revealed", "value": value}
        else:
            p = next(p for p in v["players"] if p["seat"] == source)
            p["cards"][idx] = {"value": value, "revealed": True}
        for p in v["players"]:
            p["low_action"] = p["high_action"] = None
        v.update(your_turn=False, actions=[], paused=True, last_turn=self.last_turn,
                 last_event=self.last_event, log=list(self.log), score=dict(self.score),
                 revealed_this_turn=v["revealed_this_turn"] + [value])
        return v

    # -- descriptions ---------------------------------------------------------
    def _name(self, seat: int) -> str:
        if seat == self.human:
            return "You"
        if self.game == "trio":
            return f"Agent {(seat - self.human) % self.num_players}"
        return "Agent"

    def _describe(self, seat: int, action: int) -> str:
        who = self._name(seat)
        if self.game != "trio":
            return f"{who}: {self.env.action_names[action]}"
        n = self.env.num_players
        if action < ASK_ACTIONS:
            target = (seat + action // 2) % n
            which = "lowest" if action % 2 == 0 else "highest"
            whom = "own" if target == seat else (
                "your" if target == self.human else f"{self._name(target)}'s")
            return f"{who} reveal{'s' if who != 'You' else ''} {whom} {which} card"
        return f"{who} flip{'s' if who != 'You' else ''} middle card {action - ASK_ACTIONS + 1}"

    @staticmethod
    def _bj_total(cards) -> str:
        total, soft = hand_value(cards)
        return f"{total}{' (soft)' if soft and total <= 21 else ''}"

    # -- view -----------------------------------------------------------------
    def actions(self) -> List[dict]:
        """Legal human moves with readable labels."""
        if not self.human_to_act():
            return []
        out = []
        for a in self.env.legal_actions():
            out.append({"id": a, "label": self._action_label(a)})
        return out

    def _action_label(self, a: int) -> str:
        if self.game != "trio":
            return self.env.action_names[a].capitalize()
        n = self.env.num_players
        if a < ASK_ACTIONS:
            target = (self.human + a // 2) % n
            which = "lowest" if a % 2 == 0 else "highest"
            return f"{'My' if target == self.human else self._name(target) + chr(39) + 's'} {which}"
        return f"Middle {a - ASK_ACTIONS + 1}"

    def view(self) -> dict:
        if self.paused is not None:
            return self.paused
        v = {
            "game": self.game, "title": GAME_TITLES[self.game], "hand_no": self.hand_no,
            "done": self.done(), "result": self.result, "score": dict(self.score),
            "your_turn": self.human_to_act(), "actions": self.actions(),
            "log": list(self.log), "human_seat": self.human,
        }
        v["last_event"] = self.last_event
        v["to_act"] = None if self.done() else self._name(self.env.current_player())
        v.update(getattr(self, f"_view_{self.game}")())
        return v

    def _view_kuhn_poker(self) -> dict:
        e = self.env
        opp = 1 - self.human
        show_opp = self.done() and e.history[-1] != 3           # showdown, not a fold
        return {
            "you": {"card": card_json(e._card_to_id(e.player_cards[self.human]), False),
                    "chips_in": e.contributions[self.human],
                    "position": "first to act" if self.human == 0 else "second to act"},
            "agent": {"card": card_json(e._card_to_id(e.player_cards[opp]), False)
                      if show_opp else None,
                      "chips_in": e.contributions[opp]},
            "pot": sum(e.contributions),
        }

    def _view_blackjack(self) -> dict:
        e = self.env
        dealer = [card_json(c) for c in e.dealer_hand] if self.done() else \
            [card_json(e.dealer_hand[0]), None]
        v = {"you": {"cards": [card_json(c) for c in e.player_hand],
                     "total": self._bj_total(e.player_hand)},
             "dealer": {"cards": dealer,
                        "total": self._bj_total(e.dealer_hand) if self.done() else None}}
        if self.done():
            a = self.agent_env
            v["agent"] = {"cards": [card_json(c) for c in a.player_hand],
                          "total": self._bj_total(a.player_hand), "moves": self.agent_log,
                          "dealer": [card_json(c) for c in a.dealer_hand]}
        return v

    def _view_trio(self) -> dict:
        e = self.env
        n = e.num_players
        players = []
        for k in range(n):                       # clockwise from the human
            seat = (self.human + k) % n
            cards = []
            for i, val in enumerate(e.hands[seat]):
                up = i in e.revealed_hand[seat]
                visible = up or seat == self.human or self.done()
                cards.append({"value": val if visible else None, "revealed": up})
            free = e._unrevealed(seat) if not self.done() else []
            players.append({
                "seat": seat, "name": self._name(seat), "cards": cards,
                "trios": list(e.collected[seat]),
                "to_act": not self.done() and e.turn == seat,
                "low_action": 2 * k if free else None,
                "high_action": 2 * k + 1 if free else None,
            })
        middle = []
        for j, val in enumerate(e.middle):
            if val is None:
                middle.append({"state": "gone"})
            elif j in e.revealed_middle:
                middle.append({"state": "revealed", "value": val})
            else:
                middle.append({"state": "hidden", "action": ASK_ACTIONS + j,
                               "value": val if self.done() else None})
        return {"players": players, "middle": middle, "turn_count": e.turn_count,
                "max_turns": e.max_turns, "last_turn": self.last_turn,
                "revealed_this_turn": [v for v, _, _ in e.revealed]}

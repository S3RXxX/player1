"""
Trio (3-6 players)
==================
36 cards: the numbers 1..12, three copies each. Deal by table size:

    players | cards each | face-down cards in the middle
       3    |     9      |      9
       4    |     7      |      8
       5    |     6      |      6
       6    |     5      |      6

Hands are kept sorted (lowest .. highest). On your turn you reveal cards one
at a time, choosing each time to either
  * ask any player (yourself included) to reveal their LOWEST or HIGHEST
    card that is not already face up this turn, or
  * flip one face-down card from the middle.
As soon as a revealed card differs from the first card revealed this turn,
the turn fails: every revealed card goes back (face down / into its hand)
and play passes to the next player. Revealing three identical cards wins
that trio: the three cards are removed and placed in front of you, and the
turn passes. Everybody sees every revealed card, so remembering them is the
core skill -- which is what the history (event) tokens and the recursive
backbone are for.

Victory (simple mode): collect 3 trios, or the trio of 7s (instant win).
A game that reaches `max_turns` turns is a draw.

Actions (fixed size, independent of the number of players; seats are
*relative to the acting player*):
    2*k     ask the player k seats after you for their LOWEST  card (k=0: yourself)
    2*k + 1 ask the player k seats after you for their HIGHEST card
    12 + j  flip middle card j  (j = 0..8)

Rewards (zero-sum): winner +1, every other player -1/(n-1); draw 0 for all.
`trio_reward` > 0 adds a zero-sum shaping bonus for every trio taken: the
taker gets +trio_reward, everybody else -trio_reward/(n-1). Off by default;
useful early in training, when random play almost never finishes a game.
"""

import random
from typing import List, Optional, Tuple, Union

from .base_env import (
    CardGameEnv, Observation, StepResult, HIDDEN_CARD, NO_OWNER,
    ZONE_COLLECTED, ZONE_PLAYER_HIDDEN, ZONE_REVEALED, ZONE_TABLE_HIDDEN, make_card,
)

DEAL = {3: (9, 9), 4: (7, 8), 5: (6, 6), 6: (5, 6)}
MAX_TRIO_PLAYERS = 6
MAX_MIDDLE = 9
NUM_VALUES = 12
WINNING_VALUE = 7
TRIOS_TO_WIN = 3

ASK_ACTIONS = 2 * MAX_TRIO_PLAYERS
NUM_ACTIONS = ASK_ACTIONS + MAX_MIDDLE


def _action_names() -> List[str]:
    names = []
    for k in range(MAX_TRIO_PLAYERS):
        who = "my" if k == 0 else f"p+{k}"
        names += [f"{who}_low", f"{who}_high"]
    names += [f"mid{j}" for j in range(MAX_MIDDLE)]
    return names


def trio_card(value: int) -> int:
    return make_card(value)  # suit-less deck: rank == printed number


class TrioEnv(CardGameEnv):
    name = "trio"
    num_players = 4
    num_actions = NUM_ACTIONS
    # scalars = [n/6, my_trios/3, best_opponent_trios/3, reveals_this_turn/3,
    #            turn/max_turns, my_hand_size/12]
    scalar_dim = 6
    action_names = _action_names()

    def __init__(self, num_players: Union[int, Tuple[int, int]] = 4, max_turns: int = 300,
                 trio_reward: float = 0.0):
        if isinstance(num_players, int):
            assert num_players in DEAL, f"Trio supports {sorted(DEAL)} players"
        else:
            lo, hi = num_players
            assert lo in DEAL and hi in DEAL and lo <= hi
        self.player_range = num_players
        self.max_turns = max_turns
        self.trio_reward = trio_reward
        self._rng = random.Random()
        self.reset()

    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> Observation:
        if seed is not None:
            self._rng.seed(seed)
        if isinstance(self.player_range, int):
            n = self.player_range
        else:
            n = self._rng.randint(*self.player_range)
        self.num_players = n
        per_hand, n_middle = DEAL[n]
        deck = [v for v in range(1, NUM_VALUES + 1) for _ in range(3)]
        self._rng.shuffle(deck)
        self.hands: List[List[int]] = [
            sorted(deck[i * per_hand:(i + 1) * per_hand]) for i in range(n)
        ]
        self.middle: List[Optional[int]] = list(deck[n * per_hand:n * per_hand + n_middle])
        assert n * per_hand + n_middle == len(deck)
        self.collected: List[List[int]] = [[] for _ in range(n)]
        # per-turn reveal state
        self.revealed: List[Tuple[int, int, int]] = []        # (value, source seat|NO_OWNER, index)
        self.revealed_hand: List[set] = [set() for _ in range(n)]
        self.revealed_middle: set = set()
        self.turn = self._rng.randrange(n)
        self.turn_count = 0
        self.history_actions: List[int] = []
        self.history_actors: List[int] = []
        self.history_cards: List[int] = []
        self.history_owners: List[int] = []
        self.history_slots: List[int] = []
        self.done = False
        self.winner: Optional[int] = None
        return self._make_obs(self.turn)

    # ------------------------------------------------------------------
    def current_player(self) -> int:
        return self.turn

    def _unrevealed(self, seat: int) -> List[int]:
        return [i for i in range(len(self.hands[seat])) if i not in self.revealed_hand[seat]]

    def legal_actions(self) -> List[int]:
        if self.done:
            return []
        n = self.num_players
        legal = []
        for k in range(n):
            if self._unrevealed((self.turn + k) % n):
                legal += [2 * k, 2 * k + 1]
        for j, v in enumerate(self.middle):
            if v is not None and j not in self.revealed_middle:
                legal.append(ASK_ACTIONS + j)
        return legal

    # ------------------------------------------------------------------
    def step(self, action: int) -> StepResult:
        assert not self.done, "step() called on a finished episode"
        assert action in self.legal_actions(), f"illegal action {action}"
        n = self.num_players
        actor = self.turn
        rewards = {p: 0.0 for p in range(n)}
        info = {}

        if action < ASK_ACTIONS:
            target = (actor + action // 2) % n
            free = self._unrevealed(target)
            idx = free[0] if action % 2 == 0 else free[-1]
            value = self.hands[target][idx]
            self.revealed_hand[target].add(idx)
            source = target
        else:
            idx = action - ASK_ACTIONS
            value = self.middle[idx]
            self.revealed_middle.add(idx)
            source = NO_OWNER
        self.revealed.append((value, source, idx))
        self.history_actions.append(action)
        self.history_actors.append(actor)
        self.history_cards.append(trio_card(value))
        self.history_owners.append(source)
        self.history_slots.append(idx)

        first = self.revealed[0][0]
        if value != first:
            info["event"] = "mismatch"
            self._end_turn()
        elif len(self.revealed) == 3:
            info["event"] = "trio"
            info["trio_value"] = value
            self._take_trio(actor, value)
            if self.trio_reward:
                for p in range(n):
                    rewards[p] += self.trio_reward if p == actor else -self.trio_reward / (n - 1)
            if value == WINNING_VALUE or len(self.collected[actor]) >= TRIOS_TO_WIN:
                self.done = True
                self.winner = actor
                for p in range(n):
                    rewards[p] += 1.0 if p == actor else -1.0 / (n - 1)
                info["winner"] = actor
                info["reason"] = "seven" if value == WINNING_VALUE else "three_trios"
            else:
                self._end_turn()
        else:
            info["event"] = "match"

        if not self.done and self.turn_count >= self.max_turns:
            self.done = True
            info["winner"] = None
            info["reason"] = "max_turns"
        if not self.done and not self.legal_actions():  # cannot happen with the official deal
            self.done = True
            info["winner"] = None
            info["reason"] = "no_moves"

        obs = None if self.done else self._make_obs(self.turn)
        return StepResult(obs=obs, rewards=rewards, done=self.done, info=info)

    def _end_turn(self):
        self.revealed = []
        self.revealed_hand = [set() for _ in range(self.num_players)]
        self.revealed_middle = set()
        self.turn = (self.turn + 1) % self.num_players
        self.turn_count += 1

    def _take_trio(self, actor: int, value: int):
        for seat in range(self.num_players):
            for idx in sorted(self.revealed_hand[seat], reverse=True):
                assert self.hands[seat][idx] == value
                del self.hands[seat][idx]
        for j in self.revealed_middle:
            assert self.middle[j] == value
            self.middle[j] = None
        self.collected[actor].append(value)
        self.revealed = []
        self.revealed_hand = [set() for _ in range(self.num_players)]
        self.revealed_middle = set()

    # ------------------------------------------------------------------
    def observe(self, player: int) -> Observation:
        return self._make_obs(player)

    def _make_obs(self, p: int) -> Observation:
        n = self.num_players
        cards, zones, owners, slots = [], [], [], []

        def add(card, zone, owner, slot):
            cards.append(card)
            zones.append(zone)
            owners.append(owner)
            slots.append(slot)

        for seat in range(n):
            for idx, v in enumerate(self.hands[seat]):
                if idx in self.revealed_hand[seat]:
                    add(trio_card(v), ZONE_REVEALED, seat, idx)
                elif seat != p:
                    add(HIDDEN_CARD, ZONE_PLAYER_HIDDEN, seat, idx)
                # own unrevealed cards are only in hand_cards
        for j, v in enumerate(self.middle):
            if v is None:
                continue
            if j in self.revealed_middle:
                add(trio_card(v), ZONE_REVEALED, NO_OWNER, j)
            else:
                add(HIDDEN_CARD, ZONE_TABLE_HIDDEN, NO_OWNER, j)
        for seat in range(n):
            for t, v in enumerate(self.collected[seat]):
                add(trio_card(v), ZONE_COLLECTED, seat, t)

        best_opp = max((len(self.collected[s]) for s in range(n) if s != p), default=0)
        scalars = [
            n / MAX_TRIO_PLAYERS,
            len(self.collected[p]) / TRIOS_TO_WIN,
            best_opp / TRIOS_TO_WIN,
            len(self.revealed) / 3.0,
            self.turn_count / self.max_turns,
            len(self.hands[p]) / NUM_VALUES,
        ]
        return Observation(
            current_player=p,
            num_players=n,
            hand_cards=[trio_card(v) for v in self.hands[p]],
            public_cards=cards,
            public_zones=zones,
            public_owners=owners,
            public_slots=slots,
            history_actions=list(self.history_actions),
            history_actors=list(self.history_actors),
            history_cards=list(self.history_cards),
            history_owners=list(self.history_owners),
            history_slots=list(self.history_slots),
            scalars=scalars,
            legal_actions=self.legal_actions() if p == self.turn and not self.done else [],
            game=self.name,
            done=self.done,
        )

    # ------------------------------------------------------------------
    def render_for(self, viewer: Optional[int]) -> str:
        """Table as seen by `viewer` (None = omniscient)."""
        lines = [f"[Trio] {self.num_players} players | turn {self.turn_count} | "
                 f"to act: P{self.turn if not self.done else '-'}"]
        for seat in range(self.num_players):
            shown = []
            for idx, v in enumerate(self.hands[seat]):
                if viewer is None or seat == viewer:
                    shown.append(f"[{v}]" if idx in self.revealed_hand[seat] else str(v))
                else:
                    shown.append(f"[{v}]" if idx in self.revealed_hand[seat] else "?")
            trios = ",".join(str(v) for v in self.collected[seat]) or "-"
            rel = "" if viewer is None else f" (+{(seat - viewer) % self.num_players})"
            lines.append(f"  P{seat}{rel}: hand {' '.join(shown) or '(empty)'} | trios: {trios}")
        mid = []
        for j, v in enumerate(self.middle):
            if v is None:
                mid.append("_")
            elif j in self.revealed_middle or viewer is None:
                mid.append(f"[{v}]" if j in self.revealed_middle else str(v))
            else:
                mid.append("?")
        lines.append(f"  middle: {' '.join(mid)}   ([x] = revealed this turn)")
        return "\n".join(lines)

    def render(self) -> str:
        return self.render_for(None)

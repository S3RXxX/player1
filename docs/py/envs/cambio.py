"""
Cambio (2-6 players)
====================
54 cards: a standard deck plus two jokers. Card values (lower is better):

    Joker 0, red King -1, Ace 1, 2..10 face value, Jack 11, Queen 12, black King 13

Every player gets four face-down cards in a 2x2 grid (slots 0 1 on top,
2 3 at the bottom, nearest to the player) and looks once at the two bottom
cards. One card starts the discard pile face up. On your turn you either
  * call "Cambio" (not before every player has had one turn): your turn
    ends, every other player gets one last turn, then all cards are shown;
    your cards are locked (no one can look at or swap them), or
  * take the top card of the discard pile and swap it with one of your
    cards (the old card goes face up onto the discard pile), or
  * draw from the deck (only you see the card), then either swap it with one
    of your cards, or discard it. A card discarded straight from the deck
    lets you use its power (optional):
        7, 8      look at one of your own cards
        9, 10     look at one card of another player
        J, Q      blind swap: swap one of your cards with another player's
                  card, without looking at either
        black K   look at another player's card, then you may swap it with
                  one of your cards
When the round ends, the lowest total wins (ties share the win). After
`max_turns` turns without a call the round is scored the same way.

Not implemented: "sticking" (slapping a matching card onto the discard
pile out of turn). It is a real-time race that does not fit a turn-based
environment.

Actions (fixed size; seats are *relative to the acting player*, a target
`t = 4 * (k - 1) + s` is slot s of the player k seats after you, k = 1..5):

     0  draw from the deck          1  take the discard
     2  call Cambio                 3  discard the drawn card
     4  skip (power unused / keep after a King peek)
     5 +  s   replace own slot s with the held card
     9 +  s   look at own slot s                     (7, 8; also the initial peek)
    13 +  s   blind swap: give own slot s            (J, Q, step 1)
    17 +  s   King: swap own slot s with the peeked card
    21 +  t   look at target t                       (9, 10)
    41 +  t   blind swap: take target t              (J, Q, step 2)
    61 +  t   King: look at target t

Memory: every player's knowledge of the cards (what they have seen, kept
up to date through the swaps everybody watches) is tracked by `Memory`,
which reads only the events that player could see. With
`memory="perfect"` (default) the observation shows the cards the observer
knows face up in their slots; with `memory="history"` every slot stays
hidden and the network has to remember from the history events, as in
Trio. `Memory` replayed on an observation's history gives the same
knowledge (the rule-based player uses that).

Rewards (zero-sum): with k winners out of n, every winner gets
(n-k) / (k(n-1)), every loser -1/(n-1). `score_coef` > 0 adds a zero-sum
term proportional to (mean total - own total) / 10, useful as shaping.
"""

import random
from typing import Dict, List, Optional, Tuple, Union

from .base_env import (
    CardGameEnv, Observation, StepResult, HIDDEN_CARD, NO_OWNER, PAD_CARD,
    JOKER_RANK, SUIT_JOKER, ZONE_OTHER, ZONE_PLAYER_HIDDEN, ZONE_TABLE,
    card_rank, card_suit, make_card,
)

MIN_PLAYERS, MAX_CAMBIO_PLAYERS = 2, 6
SLOTS = 4
INITIAL_PEEK = (2, 3)                   # the two bottom cards
DECK_SIZE = 54
JOKER = make_card(JOKER_RANK, SUIT_JOKER)

# -- actions ----------------------------------------------------------------
DRAW_DECK, DRAW_DISCARD, CALL, DISCARD, SKIP = range(5)
REPLACE = 5            # + own slot
PEEK_OWN = 9           # + own slot
SWAP_OWN = 13          # + own slot
KING_SWAP = 17         # + own slot
NUM_TARGETS = (MAX_CAMBIO_PLAYERS - 1) * SLOTS
PEEK_OTHER = 21        # + target
SWAP_TARGET = PEEK_OTHER + NUM_TARGETS    # 41 + target
KING_PEEK = SWAP_TARGET + NUM_TARGETS     # 61 + target
NUM_ACTIONS = KING_PEEK + NUM_TARGETS     # 81

# -- phases -----------------------------------------------------------------
PHASES = ("start", "drawn", "took_discard", "peek_own", "peek_other",
          "swap_own", "swap_target", "king_peek", "king_swap")
(START, DRAWN, TOOK_DISCARD, P_PEEK_OWN, P_PEEK_OTHER,
 P_SWAP_OWN, P_SWAP_TARGET, P_KING_PEEK, P_KING_SWAP) = range(len(PHASES))
POWER_PHASE = {"peek_own": P_PEEK_OWN, "peek_other": P_PEEK_OTHER,
               "swap": P_SWAP_OWN, "king": P_KING_PEEK}


def _action_names() -> List[str]:
    names = ["draw_deck", "take_discard", "cambio", "discard", "skip"]
    names += [f"replace{s}" for s in range(SLOTS)]
    names += [f"peek_own{s}" for s in range(SLOTS)]
    names += [f"swap_give{s}" for s in range(SLOTS)]
    names += [f"king_swap{s}" for s in range(SLOTS)]
    for prefix in ("peek", "swap_take", "king_peek"):
        names += [f"{prefix}_p+{t // SLOTS + 1}_{t % SLOTS}" for t in range(NUM_TARGETS)]
    return names


def card_value(card: int) -> int:
    rank, suit = card_rank(card), card_suit(card)
    if suit == SUIT_JOKER:
        return 0
    if rank == 12:                       # King
        return -1 if suit in (1, 2) else 13
    return rank + 1


def card_power(card: int) -> Optional[str]:
    rank, suit = card_rank(card), card_suit(card)
    if suit == SUIT_JOKER:
        return None
    if rank in (6, 7):
        return "peek_own"
    if rank in (8, 9):
        return "peek_other"
    if rank in (10, 11):
        return "swap"
    if rank == 12 and suit in (0, 3):
        return "king"
    return None


def full_deck() -> List[int]:
    return [make_card(r, s) for r in range(13) for s in range(4)] + [JOKER, JOKER]


def target_index(actor: int, seat: int, slot: int, n: int) -> int:
    k = (seat - actor) % n
    assert k != 0, "a target is another player's card"
    return (k - 1) * SLOTS + slot


def target_seat_slot(actor: int, t: int, n: int) -> Tuple[int, int]:
    return (actor + t // SLOTS + 1) % n, t % SLOTS


def is_real(card: int) -> bool:
    return card not in (HIDDEN_CARD, PAD_CARD)


class Memory:
    """What one player knows: {(seat, slot): card}. Fed the events that
    player saw (private cards of other players arrive as HIDDEN_CARD)."""

    def __init__(self):
        self.known: Dict[Tuple[int, int], int] = {}
        self.held: Optional[int] = None          # the card the actor holds, if seen
        self.pending: Optional[Tuple[int, int]] = None

    def _swap(self, a, b):
        ka, kb = self.known.pop(a, None), self.known.pop(b, None)
        if ka is not None:
            self.known[b] = ka
        if kb is not None:
            self.known[a] = kb

    def apply(self, action: int, actor: int, card: int, owner: int, slot: int):
        if action == DRAW_DECK or action == DRAW_DISCARD:
            self.held = card if is_real(card) else None
        elif REPLACE <= action < REPLACE + SLOTS:
            if self.held is not None:
                self.known[(owner, slot)] = self.held
            else:
                self.known.pop((owner, slot), None)
            self.held = None
        elif action == DISCARD:
            self.held = None
        elif (PEEK_OWN <= action < PEEK_OWN + SLOTS or PEEK_OTHER <= action < SWAP_TARGET
              or KING_PEEK <= action < NUM_ACTIONS):
            if is_real(card):
                self.known[(owner, slot)] = card
            if action >= KING_PEEK:
                self.pending = (owner, slot)
        elif SWAP_OWN <= action < SWAP_OWN + SLOTS:
            self.pending = (owner, slot)
        elif SWAP_TARGET <= action < KING_PEEK or KING_SWAP <= action < KING_SWAP + SLOTS:
            self._swap(self.pending, (owner, slot))
            self.pending = None
        elif action == SKIP:
            self.pending = None

    @classmethod
    def from_observation(cls, obs: Observation) -> "Memory":
        m = cls()
        for ev in zip(obs.history_actions, obs.history_actors, obs.history_cards,
                      obs.history_owners, obs.history_slots):
            m.apply(*ev)
        return m


class CambioEnv(CardGameEnv):
    name = "cambio"
    num_players = 4
    num_actions = NUM_ACTIONS
    # scalars = [n/6, turn/max_turns, cambio called, I called, deck/54,
    #            cards I know of mine/4] + one-hot phase (9)
    scalar_dim = 6 + len(PHASES)
    action_names = _action_names()

    def __init__(self, num_players: Union[int, Tuple[int, int]] = 4, max_turns: int = 100,
                 memory: str = "perfect", score_coef: float = 0.0):
        rng_ok = lambda k: MIN_PLAYERS <= k <= MAX_CAMBIO_PLAYERS
        if isinstance(num_players, int):
            assert rng_ok(num_players), f"Cambio supports {MIN_PLAYERS}-{MAX_CAMBIO_PLAYERS} players"
        else:
            lo, hi = num_players
            assert rng_ok(lo) and rng_ok(hi) and lo <= hi
        assert memory in ("perfect", "history")
        self.player_range = num_players
        self.max_turns = max_turns
        self.memory_mode = memory
        self.score_coef = score_coef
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
        self.deck = full_deck()
        self._rng.shuffle(self.deck)
        self.slots: List[List[int]] = [[self.deck.pop() for _ in range(SLOTS)] for _ in range(n)]
        self.discard: List[int] = [self.deck.pop()]
        self.turn = self._rng.randrange(n)
        self.turn_count = 0
        self.phase = START
        self.held: Optional[int] = None
        self.held_public = False                  # True if the held card came from the discard
        self.pending: Optional[Tuple[int, int]] = None
        self.caller: Optional[int] = None
        self.done = False
        self.winners: List[int] = []
        self.totals: List[int] = []
        # events: (action, actor, card, owner, slot, private)
        self.events: List[Tuple[int, int, int, int, int, bool]] = []
        self.memories = [Memory() for _ in range(n)]
        for p in range(n):
            for s in INITIAL_PEEK:
                self._record(PEEK_OWN + s, p, self.slots[p][s], p, s, private=True)
        return self._make_obs(self.turn)

    def _record(self, action, actor, card, owner, slot, private):
        self.events.append((action, actor, card, owner, slot, private))
        for p, mem in enumerate(self.memories):
            seen = card if (not private or p == actor) else (HIDDEN_CARD if is_real(card) else card)
            mem.apply(action, actor, seen, owner, slot)

    # ------------------------------------------------------------------
    def current_player(self) -> int:
        return self.turn

    def _targets(self) -> List[int]:
        """Other players' cards the actor may look at / swap (not the caller's)."""
        n, me = self.num_players, self.turn
        out = []
        for k in range(1, n):
            seat = (me + k) % n
            if seat != self.caller:
                out += [(k - 1) * SLOTS + s for s in range(SLOTS)]
        return out

    def legal_actions(self) -> List[int]:
        if self.done:
            return []
        ph = self.phase
        own = list(range(SLOTS))
        if ph == START:
            legal = []
            if self.deck or len(self.discard) > 1:
                legal.append(DRAW_DECK)
            if self.discard:
                legal.append(DRAW_DISCARD)
            if self.caller is None and self.turn_count >= self.num_players:
                legal.append(CALL)
            return legal
        if ph == DRAWN:
            return [REPLACE + s for s in own] + [DISCARD]
        if ph == TOOK_DISCARD:
            return [REPLACE + s for s in own]
        if ph == P_PEEK_OWN:
            return [PEEK_OWN + s for s in own] + [SKIP]
        targets = self._targets()
        if ph == P_PEEK_OTHER:
            return [PEEK_OTHER + t for t in targets] + [SKIP]
        if ph == P_SWAP_OWN:
            return ([SWAP_OWN + s for s in own] if targets else []) + [SKIP]
        if ph == P_SWAP_TARGET:
            return [SWAP_TARGET + t for t in targets]
        if ph == P_KING_PEEK:
            return [KING_PEEK + t for t in targets] + [SKIP]
        if ph == P_KING_SWAP:
            return [KING_SWAP + s for s in own] + [SKIP]
        raise AssertionError(ph)

    # ------------------------------------------------------------------
    def _draw(self) -> int:
        if not self.deck:                       # reshuffle the discard pile, keep the top card
            top = self.discard.pop()
            self.deck = self.discard
            self._rng.shuffle(self.deck)
            self.discard = [top]
        return self.deck.pop()

    def step(self, action: int) -> StepResult:
        assert not self.done, "step() called on a finished episode"
        assert action in self.legal_actions(), f"illegal action {action} in phase {PHASES[self.phase]}"
        n, me = self.num_players, self.turn
        info = {}
        end_turn = False

        if action == CALL:
            self.caller = me
            self._record(CALL, me, PAD_CARD, NO_OWNER, 0, False)
            info["event"] = "cambio"
            end_turn = True
        elif action == DRAW_DECK:
            self.held, self.held_public = self._draw(), False
            self._record(DRAW_DECK, me, self.held, NO_OWNER, 0, private=True)
            self.phase = DRAWN
        elif action == DRAW_DISCARD:
            self.held, self.held_public = self.discard.pop(), True
            self._record(DRAW_DISCARD, me, self.held, NO_OWNER, 0, False)
            self.phase = TOOK_DISCARD
        elif REPLACE <= action < REPLACE + SLOTS:
            s = action - REPLACE
            old = self.slots[me][s]
            self.slots[me][s] = self.held
            self.discard.append(old)
            self.held = None
            self._record(action, me, old, me, s, False)       # the old card is shown
            info["event"] = "replace"
            end_turn = True
        elif action == DISCARD:
            card, self.held = self.held, None
            self.discard.append(card)
            self._record(DISCARD, me, card, NO_OWNER, 0, False)
            power = card_power(card)
            info["event"] = "discard"
            if power is None:
                end_turn = True
            else:
                info["power"] = power
                self.phase = POWER_PHASE[power]
                if not [a for a in self.legal_actions() if a != SKIP]:
                    end_turn = True                 # nothing to use it on
        elif action == SKIP:
            self._record(SKIP, me, PAD_CARD, NO_OWNER, 0, False)
            self.pending = None
            end_turn = True
        elif PEEK_OWN <= action < PEEK_OWN + SLOTS:
            s = action - PEEK_OWN
            self._record(action, me, self.slots[me][s], me, s, private=True)
            end_turn = True
        elif PEEK_OTHER <= action < SWAP_TARGET:
            seat, s = target_seat_slot(me, action - PEEK_OTHER, n)
            self._record(action, me, self.slots[seat][s], seat, s, private=True)
            end_turn = True
        elif SWAP_OWN <= action < SWAP_OWN + SLOTS:
            s = action - SWAP_OWN
            self.pending = (me, s)
            self._record(action, me, PAD_CARD, me, s, False)
            self.phase = P_SWAP_TARGET
        elif SWAP_TARGET <= action < KING_PEEK:
            seat, s = target_seat_slot(me, action - SWAP_TARGET, n)
            self._swap_cards(self.pending, (seat, s))
            self._record(action, me, PAD_CARD, seat, s, False)
            info["event"] = "swap"
            end_turn = True
        elif KING_PEEK <= action < NUM_ACTIONS:
            seat, s = target_seat_slot(me, action - KING_PEEK, n)
            self.pending = (seat, s)
            self._record(action, me, self.slots[seat][s], seat, s, private=True)
            self.phase = P_KING_SWAP
        elif KING_SWAP <= action < KING_SWAP + SLOTS:
            s = action - KING_SWAP
            self._swap_cards((me, s), self.pending)
            self._record(action, me, PAD_CARD, me, s, False)
            info["event"] = "swap"
            end_turn = True
        else:
            raise AssertionError(action)

        rewards = {p: 0.0 for p in range(n)}
        if end_turn:
            self._end_turn(rewards, info)
        obs = None if self.done else self._make_obs(self.turn)
        return StepResult(obs=obs, rewards=rewards, done=self.done, info=info)

    def _swap_cards(self, a, b):
        (sa, ia), (sb, ib) = a, b
        self.slots[sa][ia], self.slots[sb][ib] = self.slots[sb][ib], self.slots[sa][ia]
        self.pending = None

    def _end_turn(self, rewards, info):
        self.phase = START
        self.pending = None
        self.turn_count += 1
        self.turn = (self.turn + 1) % self.num_players
        if self.caller is not None and self.turn == self.caller:
            self._finish(rewards, info, "cambio")
        elif self.caller is None and self.turn_count >= self.max_turns:
            self._finish(rewards, info, "max_turns")

    def _finish(self, rewards, info, reason):
        n = self.num_players
        self.done = True
        self.totals = [sum(card_value(c) for c in self.slots[p]) for p in range(n)]
        best = min(self.totals)
        self.winners = [p for p in range(n) if self.totals[p] == best]
        k = len(self.winners)
        mean = sum(self.totals) / n
        for p in range(n):
            if k < n:
                rewards[p] += (n - k) / (k * (n - 1)) if p in self.winners else -1.0 / (n - 1)
            if self.score_coef:
                rewards[p] += self.score_coef * (mean - self.totals[p]) / 10.0
        info.update(reason=reason, totals=list(self.totals), winners=list(self.winners),
                    winner=self.winners[0] if k == 1 else None, caller=self.caller)

    # ------------------------------------------------------------------
    def observe(self, player: int) -> Observation:
        return self._make_obs(player)

    def known_cards(self, player: int) -> Dict[Tuple[int, int], int]:
        """{(seat, slot): card} that `player` has seen and can still place."""
        return dict(self.memories[player].known)

    def _make_obs(self, p: int) -> Observation:
        n = self.num_players
        cards, zones, owners, slots = [], [], [], []
        known = self.memories[p].known if self.memory_mode == "perfect" else {}
        for seat in range(n):
            for s in range(SLOTS):
                cards.append(known.get((seat, s), HIDDEN_CARD))
                zones.append(ZONE_PLAYER_HIDDEN)
                owners.append(seat)
                slots.append(s)
        hand = []
        if self.held is not None:
            if self.turn == p:
                hand = [self.held]
            else:
                cards.append(self.held if self.held_public else HIDDEN_CARD)
                zones.append(ZONE_OTHER)
                owners.append(self.turn)
                slots.append(0)
        if self.discard:
            cards.append(self.discard[-1])
            zones.append(ZONE_TABLE)
            owners.append(NO_OWNER)
            slots.append(0)

        h_act, h_actor, h_card, h_owner, h_slot = [], [], [], [], []
        for action, actor, card, owner, slot, private in self.events:
            h_act.append(action)
            h_actor.append(actor)
            h_card.append(card if (not private or actor == p) else HIDDEN_CARD)
            h_owner.append(owner)
            h_slot.append(slot)

        phase = [0.0] * len(PHASES)
        phase[self.phase] = 1.0
        mine_known = sum((p, s) in known for s in range(SLOTS))      # 0 in "history" mode
        scalars = [
            n / MAX_CAMBIO_PLAYERS,
            self.turn_count / self.max_turns,
            float(self.caller is not None),
            float(self.caller == p),
            len(self.deck) / DECK_SIZE,
            mine_known / SLOTS,
        ] + phase
        return Observation(
            current_player=p,
            num_players=n,
            hand_cards=hand,
            public_cards=cards,
            public_zones=zones,
            public_owners=owners,
            public_slots=slots,
            history_actions=h_act,
            history_actors=h_actor,
            history_cards=h_card,
            history_owners=h_owner,
            history_slots=h_slot,
            scalars=scalars,
            legal_actions=self.legal_actions() if p == self.turn and not self.done else [],
            game=self.name,
            done=self.done,
        )

    # ------------------------------------------------------------------
    def render_for(self, viewer: Optional[int]) -> str:
        """Table as seen by `viewer` (None = omniscient); known cards in (brackets)."""
        from .base_env import card_str
        lines = [f"[Cambio] {self.num_players} players | turn {self.turn_count} | "
                 f"phase {PHASES[self.phase]} | to act: P{self.turn if not self.done else '-'}"
                 + (f" | Cambio called by P{self.caller}" if self.caller is not None else "")]
        known = {} if viewer is None else self.memories[viewer].known
        for seat in range(self.num_players):
            shown = []
            for s, c in enumerate(self.slots[seat]):
                if viewer is None or self.done:
                    shown.append(f"{card_str(c)}")
                elif (seat, s) in known:
                    shown.append(f"({card_str(known[(seat, s)])})")
                else:
                    shown.append("??")
            tot = f" = {self.totals[seat]}" if self.done else ""
            lines.append(f"  P{seat}: {' '.join(shown)}{tot}")
        top = card_str(self.discard[-1]) if self.discard else "--"
        lines.append(f"  discard: {top} | deck: {len(self.deck)}")
        if self.held is not None and (viewer is None or viewer == self.turn or self.held_public):
            lines.append(f"  held by P{self.turn}: {card_str(self.held)}")
        return "\n".join(lines)

    def render(self) -> str:
        return self.render_for(None)

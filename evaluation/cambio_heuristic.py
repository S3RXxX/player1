"""
Rule-based Cambio player with perfect memory (evaluation opponent, imitation
teacher, and the browser opponent until a trained agent exists).

Stateless: it rebuilds what it knows from each Observation by replaying the
history events it saw (`envs.cambio.Memory`), so it plays the same in both
`memory` modes. A card it has not seen is worth `UNKNOWN` (about the deck
average, 6.2) in its estimates.

Policy
  * start of turn: call Cambio when its estimated total is low and clearly
    below every opponent's estimate; take the discard if it is a low card
    that improves on one of its cards; otherwise draw from the deck.
  * drawn card: replace its worst card (known high card, or an unknown card
    when the drawn card is low); otherwise discard it and use the power:
      7/8  look at an unknown own card
      9/10 look at an unknown card of the opponent with the lowest estimate
      J/Q  give a known high card for a known low (or an unknown) card
      K    look at an unknown opponent card, swap it in if it beats its worst
It follows the PPOAgent `act()` interface (torch is imported only there, so
the module also runs in the browser) and `action_probs()` for game sessions.
"""

import random
from typing import Dict, List, Optional, Tuple

from envs.cambio import (
    CALL, DISCARD, DRAW_DECK, DRAW_DISCARD, KING_PEEK, KING_SWAP, NUM_ACTIONS, PEEK_OTHER,
    PEEK_OWN, REPLACE, SKIP, SLOTS, SWAP_OWN, SWAP_TARGET, Memory, card_value,
    target_seat_slot,
)
from envs.base_env import ZONE_TABLE

UNKNOWN = 6.2           # mean card value of the 54-card deck
CALL_MAX = 6.0          # call Cambio only with an estimated total at most this...
CALL_MARGIN = 4.0       # ...and this much below every opponent's estimate
TAKE_DISCARD_MAX = 3    # take a known discard card at most this value


class CambioHeuristic:
    training = False

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    # -- PPOAgent-like interface ----------------------------------------------
    def eval(self):
        return self

    def train(self, mode: bool = True):
        return self

    def act(self, obs_list, device=None, deterministic: bool = False):
        import torch
        actions = [self.choose(o) for o in obs_list]
        n = len(actions)
        return torch.tensor(actions), torch.zeros(n), torch.zeros(n)

    def action_probs(self, obs):
        probs = [0.0] * NUM_ACTIONS
        probs[self.choose(obs)] = 1.0
        return probs, 0.0

    # -- policy -------------------------------------------------------------
    def choose(self, obs) -> int:
        legal = obs.legal_actions
        if len(legal) == 1:
            return legal[0]
        me, n = obs.current_player, obs.num_players
        mem = Memory.from_observation(obs)
        known = mem.known

        def est(seat, s):
            c = known.get((seat, s))
            return UNKNOWN if c is None else card_value(c)

        mine = [est(me, s) for s in range(SLOTS)]
        unknown_own = [s for s in range(SLOTS) if (me, s) not in known]
        # worst own slot: highest known value, an unknown one counts as UNKNOWN
        worst = max(range(SLOTS), key=lambda s: (mine[s], s in unknown_own))

        def targets(base):
            out = []
            for a in legal:
                if base <= a < base + 20:
                    seat, s = target_seat_slot(me, a - base, n)
                    out.append((a, seat, s))
            return out

        def opp_totals():
            return {seat: sum(est(seat, s) for s in range(SLOTS))
                    for seat in range(n) if seat != me}

        held = obs.hand_cards[0] if obs.hand_cards else None

        # start of the turn
        if DRAW_DECK in legal or DRAW_DISCARD in legal:
            total = sum(mine)
            if CALL in legal and total <= CALL_MAX and len(unknown_own) <= 1:
                if all(total <= t - CALL_MARGIN for t in opp_totals().values()):
                    return CALL
            top = self._discard_top(obs)
            if DRAW_DISCARD in legal and top is not None:
                v = card_value(top)
                if v <= TAKE_DISCARD_MAX and v < mine[worst] - 1:
                    return DRAW_DISCARD
            return DRAW_DECK if DRAW_DECK in legal else DRAW_DISCARD

        # holding a card: replace or discard
        if REPLACE in legal or REPLACE + 1 in legal:
            v = card_value(held)
            known_own = [s for s in range(SLOTS) if s not in unknown_own]
            worst_known = max(known_own, key=lambda s: mine[s], default=None)
            if worst_known is not None and mine[worst_known] > v:
                return REPLACE + worst_known
            if unknown_own and v <= 5:
                return REPLACE + self.rng.choice(unknown_own)
            if DISCARD in legal:
                return DISCARD
            return REPLACE + worst                  # took the discard: must place it

        # powers
        if any(PEEK_OWN <= a < PEEK_OWN + SLOTS for a in legal):
            if unknown_own:
                return PEEK_OWN + self.rng.choice(unknown_own)
            return SKIP
        peek = targets(PEEK_OTHER)
        if peek:
            unknown = [t for t in peek if (t[1], t[2]) not in known]
            if not unknown:
                return SKIP
            totals = opp_totals()
            return min(unknown, key=lambda t: (totals[t[1]], self.rng.random()))[0]
        if any(SWAP_OWN <= a < SWAP_OWN + SLOTS for a in legal):
            take = self._blind_swap_target(obs, known, mine[worst])
            return SWAP_OWN + worst if take is not None else SKIP
        if any(SWAP_TARGET <= a < KING_PEEK for a in legal):
            # step 2: the card we gave is mine[pending slot]; same plan as step 1
            gave = mine[mem.pending[1]] if mem.pending else mine[worst]
            take = self._blind_swap_target(obs, known, gave)
            if take is None:          # (cannot happen: step 1 checked) take the least bad card
                take = min((a for a in legal if SWAP_TARGET <= a < KING_PEEK),
                           key=lambda a: est(*target_seat_slot(me, a - SWAP_TARGET, n)))
            return take
        kpeek = targets(KING_PEEK)
        if kpeek:
            unknown = [t for t in kpeek if (t[1], t[2]) not in known]
            if unknown:
                return self.rng.choice(unknown)[0]
            best = min(kpeek, key=lambda t: card_value(known[(t[1], t[2])]))
            if card_value(known[(best[1], best[2])]) < mine[worst]:
                return best[0]
            return SKIP
        if any(KING_SWAP <= a < KING_SWAP + SLOTS for a in legal):
            peeked = known.get(mem.pending) if mem.pending else None
            if peeked is not None and card_value(peeked) < mine[worst] - 0.5:
                return KING_SWAP + worst
            return SKIP
        return self.rng.choice(legal)

    @staticmethod
    def _blind_swap_target(obs, known, give_value: float) -> Optional[int]:
        """J/Q: the SWAP_TARGET action worth taking for a card of value
        `give_value`, or None. Deterministic, so steps 1 and 2 agree."""
        me, n = obs.current_player, obs.num_players
        caller = next((actor for a, actor in zip(obs.history_actions, obs.history_actors)
                       if a == CALL), None)
        cands = []                                  # (action, value or None)
        for k in range(1, n):
            seat = (me + k) % n
            if seat == caller:
                continue
            for s in range(SLOTS):
                c = known.get((seat, s))
                cands.append((SWAP_TARGET + (k - 1) * SLOTS + s,
                              None if c is None else card_value(c)))
        known_c = [c for c in cands if c[1] is not None]
        if known_c:
            a, v = min(known_c, key=lambda c: (c[1], c[0]))
            if v < give_value - 1:
                return a
        if give_value >= 9:
            unknown = [a for a, v in cands if v is None]
            if unknown:
                return unknown[0]
        return None

    @staticmethod
    def _discard_top(obs) -> Optional[int]:
        for c, z in zip(obs.public_cards, obs.public_zones):
            if z == ZONE_TABLE:
                return c
        return None

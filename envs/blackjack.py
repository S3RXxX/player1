"""
Simplified Blackjack (single seat vs. a scripted dealer)
=========================================================
The learning agent is the only seat (`num_players == 1`); the dealer follows
a fixed policy and is resolved internally once the player stands or busts.

Rules: infinite shoe; player and dealer get 2 cards, only the dealer's first
card is visible; HIT or STAND; bust (> 21) loses immediately; the dealer
draws until >= `dealer_stand_total`; payoff +1 / -1 / 0 (push).

`hand_cards` grows one card at a time with no fixed maximum, which is what
the set/attention part of the backbone is for.
"""

import random
from typing import List, Optional, Tuple

from .base_env import (
    CardGameEnv, Observation, StepResult, HIDDEN_CARD, NO_OWNER, PAD_CARD,
    ZONE_TABLE, ZONE_TABLE_HIDDEN, card_rank, card_str, make_card,
)

STAND, HIT = 0, 1
ACTION_NAMES = ["STAND", "HIT"]


def _card_value(card_id: int) -> int:
    rank = card_rank(card_id)  # 0=Ace, 1..9 = 2..10, 10..12 = J/Q/K
    if rank == 0:
        return 11
    return min(rank + 1, 10)


def hand_value(cards: List[int]) -> Tuple[int, bool]:
    """Returns (best total, has_usable_ace)."""
    total = sum(_card_value(c) for c in cards)
    num_aces = sum(1 for c in cards if card_rank(c) == 0)
    while total > 21 and num_aces > 0:
        total -= 10
        num_aces -= 1
    return total, (num_aces > 0 and total <= 21)


class BlackjackEnv(CardGameEnv):
    name = "blackjack"
    num_players = 1
    num_actions = 2
    # scalars = [player_total/21, usable_ace, num_cards/10, dealer_upcard_value/11]
    scalar_dim = 4
    action_names = ACTION_NAMES

    def __init__(self, dealer_stand_total: int = 17):
        self.dealer_stand_total = dealer_stand_total
        self._rng = random.Random()
        self.reset()

    def _draw(self) -> int:
        return make_card(self._rng.randrange(13), self._rng.randrange(4))

    def reset(self, seed: Optional[int] = None) -> Observation:
        if seed is not None:
            self._rng.seed(seed)
        self.player_hand = [self._draw(), self._draw()]
        self.dealer_hand = [self._draw(), self._draw()]
        self.history_actions: List[int] = []
        self.history_actors: List[int] = []
        self.history_cards: List[int] = []
        self.history_slots: List[int] = []
        self.done = False
        return self._make_obs()

    def current_player(self) -> int:
        return 0

    def legal_actions(self) -> List[int]:
        return [] if self.done else [STAND, HIT]

    def step(self, action: int) -> StepResult:
        assert not self.done, "step() called on a finished episode"
        assert action in self.legal_actions(), f"illegal action {action}"

        self.history_actions.append(action)
        self.history_actors.append(0)

        if action == HIT:
            card = self._draw()
            self.player_hand.append(card)
            self.history_cards.append(card)
            self.history_slots.append(len(self.player_hand) - 1)
            total, _ = hand_value(self.player_hand)
            if total > 21:
                self.done = True
                return StepResult(obs=None, rewards={0: -1.0}, done=True,
                                  info={"result": "bust"})
            return StepResult(obs=self._make_obs(), rewards={0: 0.0}, done=False)

        self.history_cards.append(PAD_CARD)
        self.history_slots.append(0)
        self._play_dealer()
        reward, result = self._settle()
        self.done = True
        return StepResult(obs=None, rewards={0: reward}, done=True, info={"result": result})

    def _play_dealer(self):
        while hand_value(self.dealer_hand)[0] < self.dealer_stand_total:
            self.dealer_hand.append(self._draw())

    def _settle(self):
        p_total, _ = hand_value(self.player_hand)
        d_total, _ = hand_value(self.dealer_hand)
        if d_total > 21:
            return 1.0, "dealer_bust"
        if p_total > d_total:
            return 1.0, "win"
        if p_total < d_total:
            return -1.0, "lose"
        return 0.0, "push"

    def observe(self, player: int) -> Observation:
        return self._make_obs()

    def _make_obs(self) -> Observation:
        total, usable_ace = hand_value(self.player_hand)
        dealer_up = self.dealer_hand[0]
        scalars = [
            total / 21.0,
            1.0 if usable_ace else 0.0,
            len(self.player_hand) / 10.0,
            _card_value(dealer_up) / 11.0,
        ]
        return Observation(
            current_player=0,
            num_players=1,
            hand_cards=list(self.player_hand),
            public_cards=[dealer_up, HIDDEN_CARD],
            public_zones=[ZONE_TABLE, ZONE_TABLE_HIDDEN],
            public_owners=[NO_OWNER, NO_OWNER],
            public_slots=[0, 1],
            history_actions=list(self.history_actions),
            history_actors=list(self.history_actors),
            history_cards=list(self.history_cards),
            history_slots=list(self.history_slots),
            scalars=scalars,
            legal_actions=self.legal_actions(),
            game=self.name,
            done=self.done,
        )

    def render(self) -> str:
        p_total, _ = hand_value(self.player_hand)
        d_total, _ = hand_value(self.dealer_hand)
        p_cards = " ".join(card_str(c) for c in self.player_hand)
        if self.done:
            d_cards = " ".join(card_str(c) for c in self.dealer_hand)
            return f"[Blackjack] Player: {p_cards} ({p_total}) | Dealer: {d_cards} ({d_total}) | done"
        return f"[Blackjack] Player: {p_cards} ({p_total}) | Dealer shows: {card_str(self.dealer_hand[0])} ??"

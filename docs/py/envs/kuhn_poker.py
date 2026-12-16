"""
Kuhn Poker
==========
A minimal, well studied 2-player poker game with a known game-theoretic
solution that requires bluffing / mixed strategies.

Rules (standard 3-card version, generalised to `deck_size` cards):
  * Both players ante 1 chip. Each gets one private card from a deck of
    `deck_size` ranked cards (higher rank wins at showdown).
  * Player 0 acts first. At most one bet, no raises:
        CHECK (no outstanding bet), BET (no outstanding bet),
        CALL (facing a bet), FOLD (facing a bet)
  * Sequences: check-check, check-bet-call, check-bet-fold, bet-call, bet-fold.

Rewards are net chip changes: rewards[0] == -rewards[1].
"""

import random
from typing import List, Optional

from .base_env import (
    CardGameEnv, Observation, StepResult, HIDDEN_CARD, ZONE_PLAYER_HIDDEN,
    card_str, make_card,
)

CHECK, BET, CALL, FOLD = 0, 1, 2, 3
ACTION_NAMES = ["CHECK", "BET", "CALL", "FOLD"]


class KuhnPokerEnv(CardGameEnv):
    name = "kuhn_poker"
    num_players = 2
    num_actions = 4
    # scalars = [pot / max_pot, amount_to_call / bet_size, my_card_rank_normalised]
    scalar_dim = 3
    action_names = ACTION_NAMES

    def __init__(self, deck_size: int = 3, ante: int = 1, bet_size: int = 1):
        assert 2 <= deck_size <= 13
        self.deck_size = deck_size
        self.ante = ante
        self.bet_size = bet_size
        self._rng = random.Random()
        self.reset()

    def reset(self, seed: Optional[int] = None) -> Observation:
        if seed is not None:
            self._rng.seed(seed)
        deck = list(range(self.deck_size))
        self._rng.shuffle(deck)
        self.player_cards = [deck[0], deck[1]]  # rank ids, higher wins
        self.contributions = [self.ante, self.ante]
        self.history: List[int] = []
        self.history_actors: List[int] = []
        self.bet_outstanding = False
        self.turn = 0
        self.done = False
        return self._make_obs(self.turn)

    def current_player(self) -> int:
        return self.turn

    def legal_actions(self) -> List[int]:
        if self.done:
            return []
        return [CALL, FOLD] if self.bet_outstanding else [CHECK, BET]

    def step(self, action: int) -> StepResult:
        assert not self.done, "step() called on a finished episode"
        assert action in self.legal_actions(), f"illegal action {action}"

        actor = self.turn
        self.history.append(action)
        self.history_actors.append(actor)
        rewards = {0: 0.0, 1: 0.0}
        winner: Optional[int] = None

        if action == BET:
            self.contributions[actor] += self.bet_size
            self.bet_outstanding = True
            self.turn = 1 - actor
        elif action == CALL:
            self.contributions[actor] += self.bet_size
            winner = self._showdown_winner()
        elif action == FOLD:
            winner = 1 - actor
        elif action == CHECK:
            if len(self.history) >= 2 and self.history[-2] == CHECK:
                winner = self._showdown_winner()
            else:
                self.turn = 1 - actor

        if winner is not None:
            pot = sum(self.contributions)
            for p in (0, 1):
                rewards[p] = float(pot - self.contributions[p]) if p == winner \
                    else float(-self.contributions[p])
            self.done = True

        obs = None if self.done else self._make_obs(self.turn)
        return StepResult(obs=obs, rewards=rewards, done=self.done,
                          info={"winner": winner} if self.done else {})

    def _showdown_winner(self) -> int:
        return 0 if self.player_cards[0] > self.player_cards[1] else 1

    def observe(self, player: int) -> Observation:
        return self._make_obs(player)

    def _make_obs(self, p: int) -> Observation:
        to_call = self.bet_size if self.bet_outstanding else 0
        max_pot = 2 * (self.ante + self.bet_size)
        scalars = [
            sum(self.contributions) / max_pot,
            to_call / max(self.bet_size, 1),
            self.player_cards[p] / max(self.deck_size - 1, 1),
        ]
        opp = 1 - p
        return Observation(
            current_player=p,
            num_players=2,
            hand_cards=[self._card_to_id(self.player_cards[p])],
            public_cards=[HIDDEN_CARD],                 # opponent's face-down card
            public_zones=[ZONE_PLAYER_HIDDEN],
            public_owners=[opp],
            public_slots=[0],
            history_actions=list(self.history),
            history_actors=list(self.history_actors),
            scalars=scalars,
            legal_actions=self.legal_actions() if p == self.turn else [],
            game=self.name,
            done=self.done,
        )

    def _card_to_id(self, rank: int) -> int:
        # Kuhn ranks 0..deck_size-1 placed at the top of a standard deck
        # (3 cards -> J, Q, K), suit irrelevant.
        return make_card(13 - self.deck_size + rank, 0)

    def render_for(self, viewer: int) -> str:
        if self.done:
            return self.render()
        hist = " ".join(f"P{a}:{ACTION_NAMES[act]}"
                        for a, act in zip(self.history_actors, self.history))
        return (f"[KuhnPoker] your card (P{viewer})={card_str(self._card_to_id(self.player_cards[viewer]))} "
                f"| pot={sum(self.contributions)} | history: {hist or '(none)'} | to_act=P{self.turn}")

    def render(self) -> str:
        hist = " ".join(f"P{a}:{ACTION_NAMES[act]}"
                        for a, act in zip(self.history_actors, self.history))
        cards = " vs ".join(card_str(self._card_to_id(c)) for c in self.player_cards)
        return (f"[KuhnPoker] cards(P0 vs P1)={cards} | pot={sum(self.contributions)} "
                f"| history: {hist or '(none)'} | to_act=P{self.turn if not self.done else '-'}")

"""Tiny N-player game used only by the tests to exercise variable table
sizes, hand sizes and public-card counts.

Each player gets 1..4 cards, 0..3 cards are face up on the table. Players
act once each, in order: PASS (0) or PLAY (1). Among the players who PLAY,
the one with the highest card wins 1 from every other player who played.
"""

import random
from typing import Optional, Tuple, Union

from envs.base_env import (
    CardGameEnv, Observation, StepResult, HIDDEN_CARD, NO_OWNER,
    ZONE_PLAYER_HIDDEN, ZONE_TABLE, make_card,
)


class ToyNPlayerEnv(CardGameEnv):
    name = "toy_n"
    num_actions = 2
    scalar_dim = 1
    action_names = ["PASS", "PLAY"]

    def __init__(self, num_players: Union[int, Tuple[int, int]] = (2, 8)):
        self.player_range = num_players
        self._rng = random.Random()
        self.reset()

    def reset(self, seed: Optional[int] = None) -> Observation:
        if seed is not None:
            self._rng.seed(seed)
        r = self.player_range
        self.num_players = r if isinstance(r, int) else self._rng.randint(*r)
        draw = lambda: make_card(self._rng.randrange(13), self._rng.randrange(4))
        self.hands = [[draw() for _ in range(self._rng.randint(1, 4))] for _ in range(self.num_players)]
        self.table = [draw() for _ in range(self._rng.randint(0, 3))]
        self.turn = 0
        self.actions, self.actors = [], []
        self.done = False
        return self._make_obs(0)

    def current_player(self):
        return self.turn

    def legal_actions(self):
        return [] if self.done else [0, 1]

    def step(self, action):
        assert action in self.legal_actions()
        self.actions.append(action)
        self.actors.append(self.turn)
        rewards = {p: 0.0 for p in range(self.num_players)}
        if self.turn == self.num_players - 1:
            self.done = True
            players = [p for p, a in zip(self.actors, self.actions) if a == 1]
            if len(players) >= 2:
                best = max(players, key=lambda p: max(c // 8 for c in self.hands[p]))
                for p in players:
                    rewards[p] = float(len(players) - 1) if p == best else -1.0
            return StepResult(None, rewards, True)
        self.turn += 1
        return StepResult(self._make_obs(self.turn), rewards, False)

    def observe(self, player):
        return self._make_obs(player)

    def _make_obs(self, p):
        pub, zones, owners, slots = [], [], [], []
        for j, c in enumerate(self.table):
            pub.append(c); zones.append(ZONE_TABLE); owners.append(NO_OWNER); slots.append(j)
        for q in range(self.num_players):
            if q == p:
                continue
            for j in range(len(self.hands[q])):
                pub.append(HIDDEN_CARD); zones.append(ZONE_PLAYER_HIDDEN); owners.append(q); slots.append(j)
        return Observation(
            current_player=p, num_players=self.num_players,
            hand_cards=list(self.hands[p]), public_cards=pub, public_zones=zones,
            public_owners=owners, public_slots=slots,
            history_actions=list(self.actions), history_actors=list(self.actors),
            scalars=[self.num_players / 8], legal_actions=self.legal_actions() if p == self.turn else [],
            game=self.name,
        )

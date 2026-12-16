"""
Rule-based Trio player with perfect memory, used as an evaluation opponent.

It rebuilds what it knows from each Observation (stateless):
  * its own hand,
  * the value of every middle card it has seen flipped (until taken),
  * every player's last revealed lowest / highest card (forgotten when a
    trio removes cards from that player's hand).
Turn policy:
  * first reveal: go for the value with the most copies it can reach
    (own extremes, known middle cards, known extremes of other players);
  * next reveals: a source known to hold the target value if any, otherwise
    explore (an unseen middle card, else someone's unknown extreme).
It follows the PPOAgent `act()` interface so evaluation code can use it.
"""

import random
from collections import Counter
from typing import Dict, List, Optional, Tuple

import torch

from envs.base_env import NO_OWNER, ZONE_REVEALED, card_rank
from envs.trio import ASK_ACTIONS, MAX_MIDDLE


def _memory(obs):
    """Returns (middle_known {slot: value}, extremes {(seat, 'low'|'high'): value})."""
    middle: Dict[int, int] = {}
    ext: Dict[Tuple[int, str], int] = {}
    # split the history into turns (the actor changes every turn)
    turns: List[List[int]] = []
    prev_actor = None
    for i, actor in enumerate(obs.history_actors):
        if actor != prev_actor or len(turns[-1]) == 3:
            turns.append([])
        turns[-1].append(i)
        prev_actor = actor
    for idxs in turns:
        vals = [card_rank(obs.history_cards[i]) for i in idxs]
        trio = len(vals) == 3 and len(set(vals)) == 1      # taken as soon as completed
        for i, v in zip(idxs, vals):
            a, owner = obs.history_actions[i], obs.history_owners[i]
            if a >= ASK_ACTIONS:
                middle[a - ASK_ACTIONS] = v
            else:
                ext[(owner, "low" if a % 2 == 0 else "high")] = v
        if trio:
            for i in idxs:
                a, owner = obs.history_actions[i], obs.history_owners[i]
                if a >= ASK_ACTIONS:
                    middle.pop(a - ASK_ACTIONS, None)
                else:
                    ext.pop((owner, "low"), None)
                    ext.pop((owner, "high"), None)
    return middle, ext


class TrioHeuristic:
    training = False

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def eval(self):
        return self

    def train(self, mode: bool = True):
        return self

    def act(self, obs_list, device=None, deterministic: bool = False):
        actions = [self.choose(o) for o in obs_list]
        n = len(actions)
        return torch.tensor(actions), torch.zeros(n), torch.zeros(n)

    def choose(self, obs) -> int:
        me, n = obs.current_player, obs.num_players
        legal = set(obs.legal_actions)
        middle_mem, ext_mem = _memory(obs)

        # current turn state from the public tokens
        revealed = [(card_rank(c), o, s) for c, z, o, s in
                    zip(obs.public_cards, obs.public_zones, obs.public_owners, obs.public_slots)
                    if z == ZONE_REVEALED]
        rev_own = {s for v, o, s in revealed if o == me}
        own = [card_rank(c) for c in obs.hand_cards]
        own_free = [v for i, v in enumerate(own) if i not in rev_own]

        def ask(seat, side):
            return 2 * ((seat - me) % n) + (0 if side == "low" else 1)

        # every source we can reach right now and the value we expect there
        known: List[Tuple[int, int]] = []        # (action, value)
        if own_free:
            known.append((ask(me, "low"), own_free[0]))
            known.append((ask(me, "high"), own_free[-1]))
        for j, v in middle_mem.items():
            known.append((ASK_ACTIONS + j, v))
        busy = {o for _, o, _ in revealed}     # their extremes moved this turn
        for (seat, side), v in ext_mem.items():
            if seat != me and seat != NO_OWNER and seat not in busy:
                known.append((ask(seat, side), v))
        known = [(a, v) for a, v in known if a in legal]

        if revealed:
            target = revealed[0][0]
            hits = [a for a, v in known if v == target]
            if hits:
                # own cards first (certain), then middle, then others' extremes
                return min(hits, key=lambda a: (a >= 2, a < ASK_ACTIONS))
            return self._explore(obs, legal, middle_mem, ext_mem, me, n)

        # first reveal: value with the most reachable copies (+ own copies deeper in hand)
        score = Counter()
        for a, v in known:
            score[v] += 1
        for v in set(own):
            score[v] += 0.5 * (own.count(v) - 1)
        if score:
            best_v, best = max(score.items(), key=lambda kv: (kv[1], kv[0] == 7))
            if best >= 1.5:
                return min((a for a, v in known if v == best_v),
                           key=lambda a: (a >= 2, a < ASK_ACTIONS))
        return self._explore(obs, legal, middle_mem, ext_mem, me, n)

    def _explore(self, obs, legal, middle_mem, ext_mem, me, n) -> int:
        unseen_mid = [a for a in legal if a >= ASK_ACTIONS and (a - ASK_ACTIONS) not in middle_mem]
        if unseen_mid:
            return self.rng.choice(unseen_mid)
        unknown_ext = []
        for a in legal:
            if 2 <= a < ASK_ACTIONS:
                seat = (me + a // 2) % n
                side = "low" if a % 2 == 0 else "high"
                if (seat, side) not in ext_mem:
                    unknown_ext.append(a)
        if unknown_ext:
            return self.rng.choice(unknown_ext)
        return self.rng.choice(sorted(legal))

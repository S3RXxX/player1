"""
Collate: turn a list of variable-size `Observation`s into padded batched
tensors (+ masks). This is the only place padding conventions and the
absolute -> relative seat conversion live.

Relative seats: seat s seen by observer o becomes (s - o) mod num_players,
so 0 is always "me", 1 "the player after me", ... `NO_OWNER` maps to
index MAX_PLAYERS. This is what makes the network independent of the
number of players.
"""

from dataclasses import dataclass, fields
from typing import List, Optional

import torch

from envs.base_env import (
    MAX_PLAYERS, NO_OWNER, Observation, PAD_CARD, ZONE_HAND, ZONE_TABLE,
)

REL_NO_OWNER = MAX_PLAYERS          # index for "belongs to no seat"
NUM_SEAT_TOKENS = MAX_PLAYERS + 1


@dataclass
class Batch:
    card_ids: torch.Tensor          # (B, Lc) long: hand cards followed by public cards
    card_zones: torch.Tensor        # (B, Lc) long
    card_owners: torch.Tensor       # (B, Lc) long, relative seat
    card_slots: torch.Tensor        # (B, Lc) long
    card_mask: torch.Tensor         # (B, Lc) bool, True = real token
    hist_actions: torch.Tensor      # (B, Lt) long
    hist_actors: torch.Tensor       # (B, Lt) long, relative seat
    hist_cards: torch.Tensor        # (B, Lt) long
    hist_owners: torch.Tensor       # (B, Lt) long, relative seat
    hist_slots: torch.Tensor        # (B, Lt) long, slot of the shown card (0 if unknown)
    hist_mask: torch.Tensor         # (B, Lt) bool
    hist_lengths: torch.Tensor      # (B,) long
    scalars: torch.Tensor           # (B, scalar_dim) float
    num_players: torch.Tensor       # (B,) long
    legal_action_mask: torch.Tensor  # (B, num_actions) bool

    def to(self, device):
        return Batch(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    @property
    def batch_size(self) -> int:
        return self.card_ids.size(0)


def _rel(seat: int, observer: int, n: int) -> int:
    if seat == NO_OWNER or seat is None:
        return REL_NO_OWNER
    return (seat - observer) % max(n, 1)


def _pad(rows: List[List[int]], pad_value: int, min_len: int = 1):
    max_len = max([len(r) for r in rows] + [min_len])
    padded = [list(r) + [pad_value] * (max_len - len(r)) for r in rows]
    out = torch.tensor(padded, dtype=torch.long)
    lengths = torch.tensor([len(r) for r in rows], dtype=torch.long)
    mask = torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)
    return out, mask


def collate_observations(obs_list: List[Observation], num_actions: int, scalar_dim: int,
                         max_history: Optional[int] = None) -> Batch:
    assert len(obs_list) > 0
    c_ids, c_zones, c_owners, c_slots = [], [], [], []
    h_act, h_actor, h_card, h_owner, h_slot = [], [], [], [], []
    for o in obs_list:
        me, n = o.current_player, o.num_players
        assert 1 <= n <= MAX_PLAYERS, f"num_players={n} outside 1..{MAX_PLAYERS}"
        np_ = len(o.public_cards)
        pz = o.public_zones if o.public_zones is not None else [ZONE_TABLE] * np_
        po = o.public_owners if o.public_owners is not None else [NO_OWNER] * np_
        ps = o.public_slots if o.public_slots is not None else list(range(np_))
        assert len(pz) == len(po) == len(ps) == np_, "public_* metadata length mismatch"
        nh = len(o.hand_cards)
        c_ids.append(list(o.hand_cards) + list(o.public_cards))
        c_zones.append([ZONE_HAND] * nh + list(pz))
        c_owners.append([0] * nh + [_rel(s, me, n) for s in po])
        c_slots.append(list(range(nh)) + list(ps))

        T = len(o.history_actions)
        assert len(o.history_actors) == T
        hc = o.history_cards if o.history_cards is not None else [PAD_CARD] * T
        ho = o.history_owners if o.history_owners is not None else [NO_OWNER] * T
        hs = o.history_slots if o.history_slots is not None else [0] * T
        assert len(hc) == len(ho) == len(hs) == T, "history_* metadata length mismatch"
        start = 0 if max_history is None else max(0, T - max_history)
        h_act.append(list(o.history_actions[start:]))
        h_actor.append([_rel(s, me, n) for s in o.history_actors[start:]])
        h_card.append(list(hc[start:]))
        h_owner.append([_rel(s, me, n) for s in ho[start:]])
        h_slot.append(list(hs[start:]))

    card_ids, card_mask = _pad(c_ids, PAD_CARD)
    card_zones, _ = _pad(c_zones, 0)
    card_owners, _ = _pad(c_owners, REL_NO_OWNER)
    card_slots, _ = _pad(c_slots, 0)

    hist_actions, hist_mask = _pad(h_act, 0)
    hist_actors, _ = _pad(h_actor, REL_NO_OWNER)
    hist_cards, _ = _pad(h_card, PAD_CARD)
    hist_owners, _ = _pad(h_owner, REL_NO_OWNER)
    hist_slots, _ = _pad(h_slot, 0)
    hist_lengths = hist_mask.sum(dim=1)

    for o in obs_list:
        assert len(o.scalars) == scalar_dim, f"expected {scalar_dim} scalars, got {len(o.scalars)}"
    scalars = torch.tensor([list(o.scalars) for o in obs_list], dtype=torch.float32
                           ).reshape(len(obs_list), scalar_dim)
    legal_rows = [[False] * num_actions for _ in obs_list]
    for row, o in zip(legal_rows, obs_list):
        for a in o.legal_actions:
            row[a] = True
    legal = torch.tensor(legal_rows, dtype=torch.bool).reshape(len(obs_list), num_actions)

    return Batch(
        card_ids=card_ids, card_zones=card_zones, card_owners=card_owners,
        card_slots=card_slots, card_mask=card_mask,
        hist_actions=hist_actions, hist_actors=hist_actors, hist_cards=hist_cards,
        hist_owners=hist_owners, hist_slots=hist_slots, hist_mask=hist_mask, hist_lengths=hist_lengths,
        scalars=scalars,
        num_players=torch.tensor([o.num_players for o in obs_list], dtype=torch.long),
        legal_action_mask=legal,
    )

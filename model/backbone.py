"""
Game-agnostic backbone: a *recursive* (looped, weight-tied) transformer
over a variable-length token sequence.

Tokenisation (nothing has a fixed size)
---------------------------------------
Every observation becomes one sequence:

    [CLS] [META] [SCALARS] card_1 ... card_N  event_1 ... event_T

* card tokens   = card(rank, suit | PAD | HIDDEN) + zone + relative owner + slot
* event tokens  = action (game adapter table) + relative actor + shown card
                  + relative owner and slot of that card (the same owner/slot
                  embeddings as card tokens, so an event can be matched with the
                  card it revealed); ordered either by a GRU run
                  over the history (default, `history_encoder="gru"`) or by
                  sinusoidal recency positions (`"positional"`)
* META          = game embedding + number-of-players embedding
* SCALARS       = per-game linear projection of the game's scalar features

Seats are *relative* to the observing player (see utils/obs_utils.py), so the
same weights handle 1..MAX_PLAYERS players.

Recursive transformer
---------------------
Instead of a deep stack of distinct layers, one small block of
`layers_per_block` layers is applied `n_recursions` times with shared
weights and input injection (as in Universal / looped transformers and the
Tiny Recursive Model, TRM):

    h_0 = 0
    h_{t+1} = Block(h_t + x)          (post-LN, so the scale stays bounded)

* Depth (= compute) is decoupled from parameter count: more recursions buy
  more "thinking" for the same weights, and can be raised at inference.
* `grad_recursions` = k backpropagates only through the last k recursions
  (earlier ones run under no_grad), as TRM does, to keep memory flat.
  Caution: TRM pairs this with deep supervision; without it, on Trio,
  k=2 of 4 cut imitation accuracy from ~0.7 to ~0.3, so the default is
  full backprop.
* `halt_tol` optionally stops early at inference once the [CLS] state has
  converged (relative change < tol).

Game adapters
-------------
Only the action space and the scalar features differ between games. They
live in a small `GameAdapter` (action embeddings, used both for history
tokens and for the policy head, plus a scalar projection and a game
embedding). One backbone can host many adapters, i.e. literal weight sharing
across games; policy logits are dot products between the state and the
game's action embeddings.
"""

import math
from dataclasses import dataclass, asdict
from typing import Optional

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from envs.base_env import (
    HIDDEN_CARD, MAX_PLAYERS, MAX_RANKS, MAX_SUITS, NUM_REAL_CARDS, NUM_ZONES,
)
from utils.obs_utils import Batch, NUM_SEAT_TOKENS

TYPE_CLS, TYPE_META, TYPE_SCALAR, TYPE_CARD, TYPE_EVENT = range(5)


@dataclass
class BackboneConfig:
    d_model: int = 128
    n_heads: int = 4
    layers_per_block: int = 2       # distinct layers inside the recursive block
    n_recursions: int = 4           # times the block is applied
    grad_recursions: Optional[int] = None   # backprop through the last k only (None = all)
    ff_mult: int = 4
    dropout: float = 0.0            # keep 0 for PPO (rollout and update must match)
    history_encoder: str = "gru"    # "gru" | "positional"
    max_history: Optional[int] = 256  # keep only the last N events (None = all)
    max_slots: int = 32
    halt_tol: Optional[float] = None  # inference-only early stop
    amp: bool = False               # bf16 autocast for the transformer core (CUDA only)
    norm: str = "post"              # "post": post-LN layers | "pre": pre-LN layers + LayerNorm per recursion

    def to_dict(self):
        return asdict(self)


class CardEmbedding(nn.Module):
    """Factorised card embedding: rank + suit for real cards, dedicated
    vectors for PAD and HIDDEN."""

    def __init__(self, d: int):
        super().__init__()
        self.rank = nn.Embedding(MAX_RANKS, d)
        self.suit = nn.Embedding(MAX_SUITS, d)
        self.special = nn.Embedding(2, d)  # 0 = PAD, 1 = HIDDEN

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        real = ids < NUM_REAL_CARDS
        safe = torch.where(real, ids, torch.zeros_like(ids))
        real_e = self.rank(safe // MAX_SUITS) + self.suit(safe % MAX_SUITS)
        special_idx = (ids == HIDDEN_CARD).long()
        special_e = self.special(special_idx)
        return torch.where(real.unsqueeze(-1), real_e, special_e)


class GameAdapter(nn.Module):
    """The only game-specific parameters."""

    def __init__(self, d: int, num_actions: int, scalar_dim: int):
        super().__init__()
        self.num_actions = num_actions
        self.scalar_dim = scalar_dim
        self.action_emb = nn.Embedding(num_actions, d)
        self.action_bias = nn.Parameter(torch.zeros(num_actions))
        self.game_emb = nn.Parameter(torch.randn(d) * 0.02)
        self.scalar_proj = nn.Linear(scalar_dim, d) if scalar_dim > 0 else None

    def scalar_token(self, scalars: torch.Tensor) -> torch.Tensor:
        if self.scalar_proj is None:
            return torch.zeros(scalars.size(0), self.game_emb.numel(), device=scalars.device)
        return self.scalar_proj(scalars)


def sinusoidal(positions: torch.Tensor, d: int) -> torch.Tensor:
    half = d // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=positions.device) / half)
    ang = positions.float().unsqueeze(-1) * freqs
    pe = torch.cat([ang.sin(), ang.cos()], dim=-1)
    if d % 2:
        pe = torch.cat([pe, torch.zeros_like(pe[..., :1])], dim=-1)
    return pe


class RecursiveTransformer(nn.Module):
    """A weight-tied block applied repeatedly with input injection."""

    def __init__(self, cfg: BackboneConfig):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d, nhead=cfg.n_heads, dim_feedforward=d * cfg.ff_mult,
                dropout=cfg.dropout, activation="gelu", batch_first=True,
                norm_first=(cfg.norm == "pre"),
            )
            for _ in range(cfg.layers_per_block)
        ])
        assert cfg.norm in ("post", "pre")
        # pre-LN layers leave the residual stream unnormalised: normalise once per
        # recursion so the looped state cannot grow with the number of recursions
        self.block_norm = nn.LayerNorm(d) if cfg.norm == "pre" else None

    def _block(self, z: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            z = layer(z, src_key_padding_mask=pad_mask)
        return self.block_norm(z) if self.block_norm is not None else z

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor,
                n_recursions: Optional[int] = None, grad_recursions: Optional[int] = None,
                halt_tol: Optional[float] = None, return_trajectory: bool = False):
        n = n_recursions if n_recursions is not None else self.cfg.n_recursions
        g = grad_recursions if grad_recursions is not None else self.cfg.grad_recursions
        n_nograd = max(0, n - g) if g is not None else 0
        assert n >= 1
        h = torch.zeros_like(x)
        trajectory = []
        steps = 0
        for t in range(n):
            if t < n_nograd:
                with torch.no_grad():
                    h_new = self._block(h + x, pad_mask)
            else:
                h_new = self._block(h + x, pad_mask)
            steps += 1
            converged = False
            if halt_tol is not None and t > 0 and not torch.is_grad_enabled():
                delta = (h_new[:, 0] - h[:, 0]).norm(dim=-1) / (h[:, 0].norm(dim=-1) + 1e-8)
                converged = bool((delta < halt_tol).all())
            h = h_new
            if return_trajectory:
                trajectory.append(h[:, 0])
            if converged:
                break
        info = {"steps": steps}
        if return_trajectory:
            info["trajectory"] = torch.stack(trajectory, dim=1)  # (B, steps, d)
        return h, info


class CardGameBackbone(nn.Module):
    def __init__(self, cfg: Optional[BackboneConfig] = None):
        super().__init__()
        cfg = cfg or BackboneConfig()
        assert cfg.history_encoder in ("gru", "positional")
        self.cfg = cfg
        d = cfg.d_model

        self.card_emb = CardEmbedding(d)
        self.zone_emb = nn.Embedding(NUM_ZONES, d)
        self.owner_emb = nn.Embedding(NUM_SEAT_TOKENS, d)
        self.actor_emb = nn.Embedding(NUM_SEAT_TOKENS, d)
        self.slot_emb = nn.Embedding(cfg.max_slots, d)
        self.type_emb = nn.Embedding(5, d)
        self.nplayers_emb = nn.Embedding(MAX_PLAYERS + 1, d)
        self.cls = nn.Parameter(torch.randn(d) * 0.02)
        if cfg.history_encoder == "gru":
            self.history_rnn = nn.GRU(d, d, batch_first=True)
        self.input_norm = nn.LayerNorm(d)

        self.core = RecursiveTransformer(cfg)
        self.out_norm = nn.LayerNorm(d)
        self.policy_query = nn.Linear(d, d)
        self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    # -- tokenisation ------------------------------------------------------
    def _card_tokens(self, b: Batch) -> torch.Tensor:
        slots = b.card_slots.clamp(0, self.cfg.max_slots - 1)
        return (self.card_emb(b.card_ids) + self.zone_emb(b.card_zones)
                + self.owner_emb(b.card_owners) + self.slot_emb(slots)
                + self.type_emb.weight[TYPE_CARD])

    def _event_tokens(self, b: Batch, adapter: GameAdapter) -> torch.Tensor:
        acts = b.hist_actions.clamp(0, adapter.num_actions - 1)
        slots = b.hist_slots.clamp(0, self.cfg.max_slots - 1)
        tok = (adapter.action_emb(acts) + self.actor_emb(b.hist_actors)
               + self.card_emb(b.hist_cards) + self.owner_emb(b.hist_owners)
               + self.slot_emb(slots))
        if self.cfg.history_encoder == "gru":
            lengths = b.hist_lengths.clamp(min=1).cpu()
            packed = pack_padded_sequence(tok, lengths, batch_first=True, enforce_sorted=False)
            out, _ = self.history_rnn(packed)
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=tok.size(1))
            tok = tok + out
        else:
            # recency: 0 = most recent event
            idx = torch.arange(tok.size(1), device=tok.device).unsqueeze(0)
            recency = (b.hist_lengths.unsqueeze(1) - 1 - idx).clamp(min=0)
            tok = tok + sinusoidal(recency, tok.size(-1))
        return tok + self.type_emb.weight[TYPE_EVENT]

    def tokenize(self, b: Batch, adapter: GameAdapter):
        B = b.batch_size
        nplayers = b.num_players.clamp(0, MAX_PLAYERS)
        cls = (self.cls + self.type_emb.weight[TYPE_CLS]).expand(B, 1, -1)
        meta = (adapter.game_emb + self.nplayers_emb(nplayers)
                + self.type_emb.weight[TYPE_META]).unsqueeze(1)
        scal = (adapter.scalar_token(b.scalars) + self.type_emb.weight[TYPE_SCALAR]).unsqueeze(1)
        x = torch.cat([cls, meta, scal, self._card_tokens(b), self._event_tokens(b, adapter)], dim=1)
        always = torch.ones(B, 3, dtype=torch.bool, device=x.device)
        valid = torch.cat([always, b.card_mask, b.hist_mask], dim=1)
        return self.input_norm(x), valid

    # -- forward -------------------------------------------------------------
    def forward(self, b: Batch, adapter: GameAdapter, n_recursions: Optional[int] = None,
                halt_tol: Optional[float] = None, return_trajectory: bool = False):
        """Returns (masked logits (B, A), value (B,), info dict)."""
        use_amp = self.cfg.amp and b.card_ids.is_cuda
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x, valid = self.tokenize(b, adapter)
            h, info = self.core(x, ~valid, n_recursions=n_recursions,
                                halt_tol=halt_tol if halt_tol is not None else self.cfg.halt_tol,
                                return_trajectory=return_trajectory)
        if "trajectory" in info:
            info["trajectory"] = info["trajectory"].float()
        state = self.out_norm(h[:, 0].float())   # heads stay in float32
        q = self.policy_query(state)
        logits = q @ adapter.action_emb.weight.t() / math.sqrt(q.size(-1)) + adapter.action_bias
        logits = logits.masked_fill(~b.legal_action_mask, torch.finfo(logits.dtype).min)
        value = self.value_head(state).squeeze(-1)
        info["state"] = state
        return logits, value, info

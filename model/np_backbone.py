"""
NumPy-only inference for trained agents (no PyTorch).

A line-by-line port of `CardGameBackbone.forward` (and the collate step) for
a single observation, so trained agents can run where PyTorch cannot, e.g.
in the browser through Pyodide (docs/). Weights come from
`python -m evaluation.export_web`, which writes one .npz per game.
tests/test_web.py checks that it matches PyTorch.

    agent = NumpyAgent.load("docs/models/trio.npz")
    probs, value = agent.action_probs(obs)
"""

import io
import json
import math
from typing import Optional, Tuple

import numpy as np

from envs.base_env import HIDDEN_CARD, MAX_PLAYERS, NO_OWNER, NUM_REAL_CARDS, PAD_CARD, \
    ZONE_HAND, ZONE_TABLE

MAX_SUITS = 8
REL_NO_OWNER = MAX_PLAYERS
TYPE_CLS, TYPE_META, TYPE_SCALAR, TYPE_CARD, TYPE_EVENT = range(5)


def _erf(x: np.ndarray) -> np.ndarray:
    # Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7): numpy has no erf
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
               + 0.254829592) * t * np.exp(-a * a)
    return s * y


def gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def layer_norm(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class NumpyAgent:
    def __init__(self, weights: dict, config: dict, spec: dict, game: str):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        # older checkpoints predate some options: fill in BackboneConfig's defaults
        self.cfg = {"norm": "post", "history_encoder": "gru", "max_history": 256,
                    "max_slots": 32, **config}
        self.spec = spec
        self.game = game
        self.d = config["d_model"]

    @classmethod
    def load(cls, path_or_bytes) -> "NumpyAgent":
        src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) \
            else path_or_bytes
        with np.load(src, allow_pickle=False) as z:
            meta = json.loads(str(z["__meta__"]))
            weights = {k: z[k] for k in z.files if k != "__meta__"}
        return cls(weights, meta["config"], meta["spec"], meta["game"])

    # -- tokenisation -------------------------------------------------------
    def _card(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        real = ids < NUM_REAL_CARDS
        safe = np.where(real, ids, 0)
        real_e = self.w["backbone.card_emb.rank.weight"][safe // MAX_SUITS] \
            + self.w["backbone.card_emb.suit.weight"][safe % MAX_SUITS]
        special = self.w["backbone.card_emb.special.weight"][(ids == HIDDEN_CARD).astype(np.int64)]
        return np.where(real[:, None], real_e, special)

    def _tokens(self, obs):
        w, cfg = self.w, self.cfg
        me, n = obs.current_player, obs.num_players

        def rel(s):
            return REL_NO_OWNER if s is None or s == NO_OWNER else (s - me) % max(n, 1)

        def slots(s):
            return np.clip(np.asarray(s, dtype=np.int64), 0, cfg["max_slots"] - 1)

        np_ = len(obs.public_cards)
        pz = obs.public_zones if obs.public_zones is not None else [ZONE_TABLE] * np_
        po = obs.public_owners if obs.public_owners is not None else [NO_OWNER] * np_
        ps = obs.public_slots if obs.public_slots is not None else list(range(np_))
        nh = len(obs.hand_cards)
        c_ids = list(obs.hand_cards) + list(obs.public_cards)
        c_zone = [ZONE_HAND] * nh + list(pz)
        c_owner = [0] * nh + [rel(s) for s in po]
        c_slot = list(range(nh)) + list(ps)

        T = len(obs.history_actions)
        start = 0 if cfg["max_history"] is None else max(0, T - cfg["max_history"])
        hc = obs.history_cards if obs.history_cards is not None else [PAD_CARD] * T
        ho = obs.history_owners if obs.history_owners is not None else [NO_OWNER] * T
        hs = obs.history_slots if obs.history_slots is not None else [0] * T

        type_emb = w["backbone.type_emb.weight"]
        cls = w["backbone.cls"] + type_emb[TYPE_CLS]
        meta = w["adapter.game_emb"] + w["backbone.nplayers_emb.weight"][min(max(n, 0), MAX_PLAYERS)] \
            + type_emb[TYPE_META]
        if self.spec["scalar_dim"] > 0:
            scal = np.asarray(obs.scalars, dtype=np.float32) @ w["adapter.scalar_proj.weight"].T \
                + w["adapter.scalar_proj.bias"]
        else:
            scal = np.zeros(self.d, dtype=np.float32)
        scal = scal + type_emb[TYPE_SCALAR]
        parts = [cls[None], meta[None], scal[None]]

        if c_ids:
            parts.append(self._card(c_ids) + w["backbone.zone_emb.weight"][c_zone]
                         + w["backbone.owner_emb.weight"][c_owner]
                         + w["backbone.slot_emb.weight"][slots(c_slot)] + type_emb[TYPE_CARD])
        E = T - start
        if E > 0:
            acts = np.clip(np.asarray(obs.history_actions[start:]), 0, self.spec["num_actions"] - 1)
            tok = (w["adapter.action_emb.weight"][acts]
                   + w["backbone.actor_emb.weight"][[rel(s) for s in obs.history_actors[start:]]]
                   + self._card(hc[start:])
                   + w["backbone.owner_emb.weight"][[rel(s) for s in ho[start:]]]
                   + w["backbone.slot_emb.weight"][slots(hs[start:])])
            if cfg["history_encoder"] == "gru":
                tok = tok + self._gru(tok)
            else:
                tok = tok + _sinusoidal(np.arange(E - 1, -1, -1), self.d)
            parts.append(tok + type_emb[TYPE_EVENT])
        x = np.concatenate(parts, axis=0).astype(np.float32)
        return layer_norm(x, w["backbone.input_norm.weight"], w["backbone.input_norm.bias"])

    def _gru(self, seq):
        w, d = self.w, self.d
        gi = seq @ w["backbone.history_rnn.weight_ih_l0"].T + w["backbone.history_rnn.bias_ih_l0"]
        Whh, bhh = w["backbone.history_rnn.weight_hh_l0"].T, w["backbone.history_rnn.bias_hh_l0"]
        h = np.zeros(d, dtype=np.float32)
        out = np.empty_like(seq)
        for t in range(seq.shape[0]):
            gh = h @ Whh + bhh
            g = gi[t]
            r = _sigmoid(g[:d] + gh[:d])
            z = _sigmoid(g[d:2 * d] + gh[d:2 * d])
            nn_ = np.tanh(g[2 * d:] + r * gh[2 * d:])
            h = (1.0 - z) * nn_ + z * h
            out[t] = h
        return out

    # -- transformer ----------------------------------------------------------
    def _attention(self, x, p):
        w, d, H = self.w, self.d, self.cfg["n_heads"]
        hd = d // H
        L = x.shape[0]
        qkv = x @ w[p + "self_attn.in_proj_weight"].T + w[p + "self_attn.in_proj_bias"]
        q, k, v = (qkv[:, i * d:(i + 1) * d].reshape(L, H, hd).transpose(1, 0, 2) for i in range(3))
        s = q @ k.transpose(0, 2, 1) / math.sqrt(hd)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        ctx = (s @ v).transpose(1, 0, 2).reshape(L, d)
        return ctx @ w[p + "self_attn.out_proj.weight"].T + w[p + "self_attn.out_proj.bias"]

    def _ff(self, x, p):
        w = self.w
        h = gelu(x @ w[p + "linear1.weight"].T + w[p + "linear1.bias"])
        return h @ w[p + "linear2.weight"].T + w[p + "linear2.bias"]

    def _layer(self, x, i):
        p = f"backbone.core.layers.{i}."
        w = self.w
        n1 = (w[p + "norm1.weight"], w[p + "norm1.bias"])
        n2 = (w[p + "norm2.weight"], w[p + "norm2.bias"])
        if self.cfg["norm"] == "pre":
            x = x + self._attention(layer_norm(x, *n1), p)
            return x + self._ff(layer_norm(x, *n2), p)
        x = layer_norm(x + self._attention(x, p), *n1)
        return layer_norm(x + self._ff(x, p), *n2)

    def forward(self, obs, n_recursions: Optional[int] = None):
        """Returns (masked logits (A,), value)."""
        w, cfg = self.w, self.cfg
        x = self._tokens(obs)
        h = np.zeros_like(x)
        for _ in range(n_recursions or cfg["n_recursions"]):
            z = h + x
            for i in range(cfg["layers_per_block"]):
                z = self._layer(z, i)
            if cfg["norm"] == "pre":
                z = layer_norm(z, w["backbone.core.block_norm.weight"], w["backbone.core.block_norm.bias"])
            h = z
        state = layer_norm(h[0], w["backbone.out_norm.weight"], w["backbone.out_norm.bias"])
        q = state @ w["backbone.policy_query.weight"].T + w["backbone.policy_query.bias"]
        logits = (w["adapter.action_emb.weight"] @ q / math.sqrt(self.d)
                  + w["adapter.action_bias"]).astype(np.float64)
        mask = np.full(self.spec["num_actions"], -np.inf)
        mask[list(obs.legal_actions)] = 0.0
        logits = logits + mask
        v = gelu(state @ w["backbone.value_head.0.weight"].T + w["backbone.value_head.0.bias"])
        value = float(v @ w["backbone.value_head.2.weight"][0] + w["backbone.value_head.2.bias"][0])
        return logits, value

    def action_probs(self, obs, device=None, n_recursions: Optional[int] = None
                     ) -> Tuple[np.ndarray, float]:
        logits, value = self.forward(obs, n_recursions)
        e = np.exp(logits - logits.max())
        return e / e.sum(), value


def _sinusoidal(positions, d):
    half = d // 2
    freqs = np.exp(-math.log(10000.0) * np.arange(half) / half)
    ang = positions[:, None].astype(np.float64) * freqs
    pe = np.concatenate([np.sin(ang), np.cos(ang)], axis=-1)
    if d % 2:
        pe = np.concatenate([pe, np.zeros_like(pe[:, :1])], axis=-1)
    return pe.astype(np.float32)

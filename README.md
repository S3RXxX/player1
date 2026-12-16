# player1 — a game-agnostic backbone for card games

One neural network backbone for different card games (different decks,
different numbers of players), trained by self-play PPO.

```
envs/
  base_env.py     # CardGameEnv, Observation, card/zone/seat conventions
  kuhn_poker.py   # 2 players, history-driven poker
  blackjack.py    # 1 seat vs scripted dealer, growing hand
  trio.py         # Trio, 3-6 players, memory game (not trained/tested yet)
model/
  backbone.py     # tokeniser + recursive (looped) transformer + heads
  agent.py        # PPOAgent: shared backbone + one GameAdapter per game
utils/obs_utils.py  # Observation list -> padded Batch, absolute -> relative seats
training/         # rollout.py (credit assignment), ppo.py (GAE + PPO), train.py (CLI)
evaluation/       # evaluate.py (vs random / vs checkpoint), play_human.py (CLI)
tests/            # behaviour tests (no training)
```

## Install / test

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

## Observations: everything is variable-size

An `Observation` is a list of **card tokens** plus a list of **history events**:

| field | meaning |
|---|---|
| `hand_cards` | your private cards |
| `public_cards` + `public_zones/owners/slots` | every other card token: table cards, other players' face-down cards (`HIDDEN_CARD`), revealed cards, won cards... |
| `history_actions/actors` (+ optional `history_cards/owners`) | chronological events, optionally with the card an event showed and whose it was |
| `scalars` | small per-game feature vector |
| `num_players`, `current_player`, `legal_actions`, `game` | |

* **Cards** are `(rank, suit)` packed into one int (`make_card`). Rank and
  suit are embedded separately, so a standard deck, Kuhn's J/Q/K and Trio's
  suit-less 1..12 share one embedding space.
* **Seats** are given in absolute ids by the env and converted to
  **relative** seats (0 = me, 1 = next player...) at collate time, so the same
  weights play with 1..`MAX_PLAYERS` (8) players and can mix table sizes in one batch.

## Model: recursive transformer

Each observation becomes one sequence
`[CLS] [META] [SCALARS] card tokens... event tokens...`:

* card token = card + zone + relative owner + slot embeddings
* event token = action + relative actor + shown card + owner, ordered by a
  **GRU** over the history (default) or by sinusoidal recency (`--history-encoder positional`)

The core is a **recursive (looped) transformer**: one small block of
`layers_per_block` layers applied `n_recursions` times with shared weights
and input injection, `h ← Block(h + x)` (Universal Transformer / Tiny
Recursive Model style). Consequences:

* compute depth is independent of parameter count; `n_recursions` can be
  raised at inference (`agent(obs, device, n_recursions=16)`)
* `grad_recursions=k` backpropagates only through the last k recursions (TRM trick)
* `halt_tol` stops early at inference when the [CLS] state has converged

The policy is a dot product between the state and the game's **action
embeddings** (the same table used for history events). Only the action
embeddings, a scalar projection and a game embedding are game specific
(`GameAdapter`), so one `PPOAgent([env_a, env_b])` shares the whole backbone
across games.

Key `BackboneConfig` fields: `d_model=128, n_heads=4, layers_per_block=2,
n_recursions=4, grad_recursions=None, history_encoder="gru",
max_history=256, dropout=0.0` (keep dropout at 0 for PPO).

## Training (PPO self-play)

```bash
python -m training.train --env kuhn_poker --iterations 2000
python -m training.train --env blackjack  --iterations 2000
python -m training.train --env trio --num-players 3-6 --iterations 5000 --n-recursions 6
```

* One shared policy plays every seat. Rewards are accumulated per player
  and assigned to that player's previous decision, and GAE runs per
  (env, episode, player) sub-trajectory, for any number of players.
* At the end of a rollout batch, unfinished episodes are **bootstrapped**
  with `V(env.observe(player))` when the env implements `observe()` (all
  included games do; required for long games like Trio), otherwise they are
  played to the end.
* Rollouts run in eval mode; the update recomputes identical log-probs (tested).
* Checkpoints store the backbone config, game specs and env kwargs:
  `PPOAgent.from_checkpoint(path)`.

## Evaluation

```bash
python -m evaluation.evaluate --env kuhn_poker --checkpoint checkpoints/kuhn_poker_best.pt
python -m evaluation.play_human --env trio --num-players 4 --checkpoint checkpoints/trio_best.pt
```

## Trio

36 cards (1..12, three copies). 3p: 9 each + 9 middle, 4p: 7 + 8, 5p: 6 + 6,
6p: 5 + 6. On your turn you reveal, one at a time, someone's (yourself
included) lowest or highest card, or a middle card; a card that differs from
the first one ends the turn and everything goes back; three identical cards
win the trio. Win with 3 trios or the trio of 7s. 21 actions:
`2k/2k+1` = lowest/highest of the player k seats after you, `12+j` = flip middle card j.
Reward: winner +1, others −1/(n−1); `max_turns` (300) → draw.

## Notes

* Checkpoints from the old GRU+MLP backbone cannot be loaded; retrain.
* `max_history=256` keeps the most recent events only; raise it for very
  long Trio games if memory of early reveals matters.

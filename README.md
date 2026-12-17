# player1 — a game-agnostic backbone for card games

One neural network backbone for different card games (different decks,
different numbers of players), trained by self-play PPO.

```
envs/
  base_env.py     # CardGameEnv, Observation, card/zone/seat conventions
  kuhn_poker.py   # 2 players, history-driven poker
  blackjack.py    # 1 seat vs scripted dealer, growing hand
  trio.py         # Trio, 3-6 players, memory game
model/
  backbone.py     # tokeniser + recursive (looped) transformer + heads
  agent.py        # PPOAgent: shared backbone + one GameAdapter per game
  np_backbone.py  # NumPy-only inference (same outputs), used in the browser
utils/obs_utils.py  # Observation list -> padded Batch, absolute -> relative seats
training/         # rollout.py (credit assignment), ppo.py (GAE + PPO), train.py (CLI),
                  # imitate.py (behaviour cloning from a scripted player)
evaluation/       # evaluate.py (batched matches), kuhn_exploitability.py (exact),
                  # trio_heuristic.py (rule-based Trio player),
                  # play_session.py (you vs. agents), play_human.py (terminal),
                  # web_app.py (browser table), export_web.py (builds docs/)
agents/           # the best trained agent per game
docs/             # play in the browser (Pyodide); publishable on GitHub Pages
tests/            # behaviour tests (no training)
report/           # LaTeX report (one file per section) + make_figures.py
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
| `history_actions/actors` (+ optional `history_cards/owners/slots`) | chronological events, optionally with the card an event showed, whose it was and which slot it came from (same owner/slot embeddings as card tokens, so attention can match an event to the card it revealed) |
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
* `grad_recursions=k` backpropagates only through the last k recursions (TRM trick).
  Without TRM's deep supervision this badly hurt learning on Trio, so keep the
  default (full backprop) unless memory-bound
* `halt_tol` stops early at inference when the [CLS] state has converged

The policy is a dot product between the state and the game's **action
embeddings** (the same table used for history events). Only the action
embeddings, a scalar projection and a game embedding are game specific
(`GameAdapter`), so one `PPOAgent([env_a, env_b])` shares the whole backbone
across games.

Key `BackboneConfig` fields: `d_model=128, n_heads=4, layers_per_block=2,
n_recursions=4, grad_recursions=None, history_encoder="gru",
max_history=256, dropout=0.0, norm="post", amp=False` (keep dropout at 0 for PPO).

## Training (PPO self-play)

```bash
python -m training.train --env kuhn_poker --iterations 500 --num-envs 64 --lr 1e-4 \
    --epochs 2 --minibatch-size 1024 --entropy-coef 0.05
python -m training.train --env blackjack --iterations 400 --num-envs 64 --lr 3e-4 \
    --epochs 4 --minibatch-size 1024 --entropy-coef 0.003
# Trio: imitate the rule-based player first, then fine-tune with PPO
python -m training.imitate --env trio --num-players 3-6 --env-kwargs '{"trio_reward": 0.2}' \
    --teacher trio_heuristic --games 3500 --epochs 4 --batch-size 128 --amp --out runs/trio_bc/trio.pt
python -m training.train --env trio --num-players 3-6 --env-kwargs '{"trio_reward": 0.2}' \
    --init-checkpoint runs/trio_bc/trio.pt --iterations 400 --num-envs 64 --steps-per-iter 32 \
    --lr 5e-5 --epochs 2 --minibatch-size 256 --entropy-coef 0.005 --gpu-mem-fraction 0.7
```

* One shared policy plays every seat. Rewards are accumulated per player
  and assigned to that player's previous decision, and GAE runs per
  (env, episode, player) sub-trajectory, for any number of players.
* At the end of a rollout batch, unfinished episodes are **bootstrapped**
  with `V(env.observe(player))` (all included games implement `observe()`).
* Rollouts run in eval mode; the update recomputes identical log-probs (tested).
* Useful flags: `--lr-schedule linear` (default; Adam needs a decaying lr to settle),
  `--amp` (bf16), `--gpu-mem-fraction` (on Windows, prevents GPU memory spilling
  into system RAM, which slows training ~7x), `--threads`, `--env-kwargs` (JSON),
  `--init-checkpoint`.
* Checkpoints store the backbone config, game specs and env kwargs:
  `PPOAgent.from_checkpoint(path)`.

## Results (details in `report/main.pdf`)

| game | result |
|---|---|
| Blackjack | -0.047 per hand = the exact optimum (DP) |
| Kuhn Poker | best exploitability 0.120 (uniform 0.458); self-play PPO cycles |
| Trio | imitation + PPO fine-tune: wins 68/52/37/29% vs rule-based players at 3/4/5/6 players (fair share 33/25/20/17%) |

## Play against the agents

**Terminal** (uses `agents/<game>.pt` by default; `h` toggles the agent's hints):

```bash
python -m evaluation.play_human --env trio --num-players 4
python -m evaluation.play_human --env kuhn_poker
python -m evaluation.play_human --env blackjack
```

**Browser**: `docs/` is a static site that runs Python in the page with
[Pyodide](https://pyodide.org): the game code from `envs/`, the session logic
and a NumPy copy of the network (`model/np_backbone.py`, identical outputs to
PyTorch, tested). No server-side code, so it works on GitHub Pages:

```bash
python -m http.server -d docs 8000          # local: open http://localhost:8000
```

To publish: push the repo to GitHub, then *Settings → Pages → Deploy from a
branch → `main` / `/docs`*. The page appears at
`https://<user>.github.io/<repo>/`. (For a `<user>.github.io` repo, copy the
contents of `docs/` there instead.) After retraining, or after editing the
game/session code, rebuild the folder:

```bash
python -m evaluation.export_web               # weights from agents/*.pt + Python sources
python -m evaluation.export_web --sources-only
```

Kuhn Poker: you vs. the agent, alternating seats. Blackjack: the agent replays
each hand from the same shuffled shoe, so you can compare. Trio: you and
2-5 agents. "Show agent hints" displays the agent's move probabilities.
Agent moves wait for a "Next action" click (or Space) unless "Auto-play agents"
is on. Trio has no move log: you see only what a player at the table would,
so remembering the revealed cards is up to you.

## Evaluation

```bash
python -m evaluation.evaluate --env kuhn_poker --checkpoint agents/kuhn_poker.pt
python -m evaluation.kuhn_exploitability --checkpoint agents/kuhn_poker.pt
```

## Trio

36 cards (1..12, three copies). 3p: 9 each + 9 middle, 4p: 7 + 8, 5p: 6 + 6,
6p: 5 + 6. On your turn you reveal, one at a time, someone's (yourself
included) lowest or highest card, or a middle card; a card that differs from
the first one ends the turn and everything goes back; three identical cards
win the trio. Win with 3 trios or the trio of 7s. 21 actions:
`2k/2k+1` = lowest/highest of the player k seats after you, `12+j` = flip middle card j.
Reward: winner +1, others −1/(n−1); `max_turns` (300) → draw. Optional zero-sum
shaping `trio_reward` (taker +β, others −β/(n−1)), used for training only.

## Notes

* Checkpoints from the old GRU+MLP backbone cannot be loaded; retrain.
* Training outputs go to `runs/` (git-ignored); `report/data/*.csv` keeps the curves.
* `max_history=256` keeps the most recent events only; raise it for very
  long Trio games if memory of early reveals matters.

"""
Abstract base class for turn-based, (possibly) multi-agent card-game
environments.

Design goals
------------
1.  Gym-like API (`reset` / `step`) tailored to turn-based games where only
    one player acts at a time and the "current player" can change every step.
2.  Observations are *structured* and of *variable size*: a variable number
    of card tokens (own hand, table, other players' face-down cards, ...)
    and a variable-length history of past events. The network
    (`model/backbone.py`) reads them as one token sequence, so nothing about
    hand size, table size, history length or number of players is fixed.
3.  Rewards are a `{player_id: reward}` dict on *every* step, so the generic
    self-play loop (`training/rollout.py`) does correct per-player credit
    assignment for any number of players.
4.  Seats are reported in *absolute* ids by the environment; the collate
    function converts them to seats *relative to the observing player*
    (0 = me, 1 = next player, ...). That is what lets the same weights play
    with 2, 3, ... `MAX_PLAYERS` players.

Card encoding (shared by every game in this package)
-----------------------------------------------------
A card is a (rank, suit) pair packed into one int:

    card_id = rank * MAX_SUITS + suit     (rank < MAX_RANKS, suit < MAX_SUITS)

Standard 52-card decks use ranks 0..12 (A..K) and suits 0..3 (C, D, H, S).
Decks without suits (e.g. Trio's numbered cards 1..12) use `SUIT_NONE`.
The network embeds rank and suit separately, so different decks share
structure (e.g. "rank 7" means the same embedding everywhere).

Special tokens on top of the real cards:
    PAD_CARD    -> padding / "no card" (e.g. a history event that shows no card)
    HIDDEN_CARD -> a card that exists but whose face is unknown to the observer
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Shared card vocabulary
# ---------------------------------------------------------------------------
MAX_RANKS = 16
MAX_SUITS = 8
SUIT_NONE = 4                      # "deck without suits"
SUIT_JOKER = 5                     # jokers (rank JOKER_RANK)
JOKER_RANK = 13
NUM_REAL_CARDS = MAX_RANKS * MAX_SUITS
PAD_CARD = NUM_REAL_CARDS
HIDDEN_CARD = NUM_REAL_CARDS + 1
NUM_CARD_TOKENS = NUM_REAL_CARDS + 2

# Largest table size the relative-seat embeddings support.
MAX_PLAYERS = 8
NO_OWNER = -1                      # card / event that belongs to no seat (table, dealer)

# Card zones: where a card token lives. Games pick the ones that make sense.
ZONE_HAND = 0              # observer's own private hand
ZONE_TABLE = 1             # face-up shared card (board, dealer up-card, ...)
ZONE_TABLE_HIDDEN = 2      # face-down shared card (deck slot, middle of the table, ...)
ZONE_PLAYER_HIDDEN = 3     # face-down card held by another player
ZONE_PLAYER_FACEUP = 4     # face-up card in front of a player
ZONE_REVEALED = 5          # card temporarily revealed this turn
ZONE_COLLECTED = 6         # card won / scored by a player
ZONE_OTHER = 7
NUM_ZONES = 8


def make_card(rank: int, suit: int = SUIT_NONE) -> int:
    assert 0 <= rank < MAX_RANKS and 0 <= suit < MAX_SUITS, (rank, suit)
    return rank * MAX_SUITS + suit


def card_rank(card_id: int) -> int:
    return card_id // MAX_SUITS


def card_suit(card_id: int) -> int:
    return card_id % MAX_SUITS


def card_str(card_id: int) -> str:
    """Human readable representation of a card id, for rendering/CLI play."""
    if card_id == PAD_CARD:
        return "--"
    if card_id == HIDDEN_CARD:
        return "??"
    rank, suit = card_rank(card_id), card_suit(card_id)
    if suit == SUIT_JOKER:
        return "JK"
    if suit >= 4:  # suit-less deck: show the raw number
        return str(rank)
    ranks = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
    suits = ["C", "D", "H", "S"]
    r = ranks[rank] if rank < len(ranks) else str(rank)
    return f"{r}{suits[suit]}"


# ---------------------------------------------------------------------------
# Observation / step result containers
# ---------------------------------------------------------------------------
@dataclass
class Observation:
    """A single player's view of the game state.

    All list fields are variable length; `utils/obs_utils.py` pads/masks
    them into batched tensors. Seat ids are absolute (0..num_players-1) or
    NO_OWNER; they are made relative to `current_player` at collate time.
    """

    current_player: int             # seat this observation belongs to
    num_players: int
    hand_cards: List[int]           # this player's private cards
    public_cards: List[int]         # every other visible / known-to-exist card token
    history_actions: List[int]      # chronological past action ids
    history_actors: List[int]       # seat that took each history action
    scalars: List[float]            # fixed-size (per game) vector of extra features
    legal_actions: List[int]        # legal action ids (empty if it is not this seat's turn)
    # Optional per-public-card metadata (defaults: ZONE_TABLE / NO_OWNER / index)
    public_zones: Optional[List[int]] = None
    public_owners: Optional[List[int]] = None
    public_slots: Optional[List[int]] = None
    # Optional per-history-event metadata (defaults: PAD_CARD / NO_OWNER)
    history_cards: Optional[List[int]] = None    # card shown by the event
    history_owners: Optional[List[int]] = None   # seat the shown card belonged to
    history_slots: Optional[List[int]] = None    # slot the shown card came from (same
                                                 # convention as public_slots, so events
                                                 # can be matched with card tokens)
    game: str = ""                               # env name (selects the action head)
    done: bool = False


@dataclass
class StepResult:
    """Result of taking an action in the environment."""

    obs: Optional[Observation]         # next observation (None if the episode has ended)
    rewards: Dict[int, float]          # reward accrued by each player on THIS step
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Abstract environment
# ---------------------------------------------------------------------------
class CardGameEnv(ABC):
    """Abstract interface every game environment must implement."""

    name: str = "abstract_game"
    num_players: int = 2          # may change between episodes (read it after reset())
    num_actions: int = 0          # fixed size of the discrete action space
    scalar_dim: int = 0           # length of Observation.scalars
    action_names: List[str] = []  # len == num_actions

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> Observation:
        raise NotImplementedError

    @abstractmethod
    def step(self, action: int) -> StepResult:
        raise NotImplementedError

    @abstractmethod
    def legal_actions(self) -> List[int]:
        raise NotImplementedError

    @abstractmethod
    def current_player(self) -> int:
        raise NotImplementedError

    def observe(self, player: int) -> Observation:
        """Observation of the current state from `player`'s point of view
        (legal_actions is empty when it is not their turn). Optional: the
        rollout collector uses it to bootstrap values of unfinished
        episodes; without it, unfinished episodes are played to the end."""
        raise NotImplementedError

    @property
    def supports_observe(self) -> bool:
        return type(self).observe is not CardGameEnv.observe

    def render(self) -> str:
        """Omniscient rendering (debugging)."""
        return "<render() not implemented for this environment>"

    def render_for(self, viewer: int) -> str:
        """What seat `viewer` is allowed to see (used by human play).
        Override in games with hidden information."""
        return self.render()

    def clone(self) -> "CardGameEnv":
        import copy

        return copy.deepcopy(self)

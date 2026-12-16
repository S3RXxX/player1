from .base_env import (
    CardGameEnv,
    Observation,
    StepResult,
    MAX_PLAYERS,
    NO_OWNER,
    NUM_CARD_TOKENS,
    PAD_CARD,
    HIDDEN_CARD,
    NUM_REAL_CARDS,
    card_str,
    make_card,
)
from .kuhn_poker import KuhnPokerEnv
from .blackjack import BlackjackEnv
from .trio import TrioEnv

ENV_REGISTRY = {
    "kuhn_poker": KuhnPokerEnv,
    "blackjack": BlackjackEnv,
    "trio": TrioEnv,
}


def make_env(name: str, **kwargs) -> CardGameEnv:
    if name not in ENV_REGISTRY:
        raise ValueError(f"Unknown env '{name}'. Available: {list(ENV_REGISTRY)}")
    return ENV_REGISTRY[name](**kwargs)


__all__ = [
    "CardGameEnv", "Observation", "StepResult", "MAX_PLAYERS", "NO_OWNER",
    "NUM_CARD_TOKENS", "PAD_CARD", "HIDDEN_CARD", "NUM_REAL_CARDS", "card_str", "make_card",
    "KuhnPokerEnv", "BlackjackEnv", "TrioEnv", "ENV_REGISTRY", "make_env",
]

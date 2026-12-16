"""
PPOAgent: one shared `CardGameBackbone` plus one small `GameAdapter` per
game. Exposes what the PPO trainer and evaluators need (sample actions,
re-evaluate stored actions, value estimates) and save/load helpers that
store the architecture config inside the checkpoint.
"""

from typing import Dict, Iterable, List, Optional, Union

import torch
import torch.nn as nn
from torch.distributions import Categorical

from envs.base_env import CardGameEnv, Observation
from model.backbone import BackboneConfig, CardGameBackbone, GameAdapter
from utils.obs_utils import collate_observations


class PPOAgent(nn.Module):
    def __init__(self, envs: Union[CardGameEnv, Iterable[CardGameEnv], None] = None,
                 config: Optional[BackboneConfig] = None, **config_kwargs):
        super().__init__()
        if config is None:
            config = BackboneConfig(**config_kwargs)
        elif config_kwargs:
            raise ValueError("pass either `config` or keyword overrides, not both")
        self.config = config
        self.backbone = CardGameBackbone(config)
        self.adapters = nn.ModuleDict()
        self.game_specs: Dict[str, Dict[str, int]] = {}
        self.default_game: Optional[str] = None
        if envs is not None:
            if isinstance(envs, CardGameEnv):
                envs = [envs]
            for env in envs:
                self.add_game(env.name, env.num_actions, env.scalar_dim)

    # -- games -------------------------------------------------------------
    def add_game(self, name: str, num_actions: int, scalar_dim: int):
        if name in self.adapters:
            spec = self.game_specs[name]
            assert spec == {"num_actions": num_actions, "scalar_dim": scalar_dim}, \
                f"game '{name}' already registered with a different spec"
            return
        self.adapters[name] = GameAdapter(self.config.d_model, num_actions, scalar_dim)
        self.game_specs[name] = {"num_actions": num_actions, "scalar_dim": scalar_dim}
        if self.default_game is None:
            self.default_game = name
        # keep the new adapter on the same device as the backbone
        self.adapters[name].to(next(self.backbone.parameters()).device)

    def _game_of(self, obs_list: List[Observation]) -> str:
        names = {o.game or self.default_game for o in obs_list}
        assert len(names) == 1, f"a batch must contain a single game, got {names}"
        name = names.pop()
        assert name in self.adapters, f"unknown game '{name}', registered: {list(self.adapters)}"
        return name

    # -- core forward --------------------------------------------------------
    def forward(self, obs_list: List[Observation], device, n_recursions: Optional[int] = None,
                halt_tol: Optional[float] = None, return_trajectory: bool = False):
        game = self._game_of(obs_list)
        spec = self.game_specs[game]
        batch = collate_observations(obs_list, spec["num_actions"], spec["scalar_dim"],
                                     max_history=self.config.max_history).to(device)
        return self.backbone(batch, self.adapters[game], n_recursions=n_recursions,
                             halt_tol=halt_tol, return_trajectory=return_trajectory)

    @torch.no_grad()
    def act(self, obs_list: List[Observation], device, deterministic: bool = False):
        """Returns actions (B,), log_probs (B,), values (B,)."""
        logits, values, _ = self(obs_list, device)
        dist = Categorical(logits=logits, validate_args=False)
        actions = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return actions, dist.log_prob(actions), values

    def evaluate_actions(self, obs_list: List[Observation], actions: torch.Tensor, device):
        """With gradients: log-probs, entropy and values of stored actions."""
        logits, values, _ = self(obs_list, device)
        dist = Categorical(logits=logits, validate_args=False)
        return dist.log_prob(actions), dist.entropy(), values

    @torch.no_grad()
    def value(self, obs_list: List[Observation], device) -> torch.Tensor:
        _, values, _ = self(obs_list, device)
        return values

    @torch.no_grad()
    def action_probs(self, obs: Observation, device, n_recursions: Optional[int] = None):
        logits, value, _ = self([obs], device, n_recursions=n_recursions)
        return torch.softmax(logits, dim=-1)[0].cpu(), value.item()

    # -- checkpoints ---------------------------------------------------------
    def checkpoint_dict(self, **extra) -> dict:
        return {"config": self.config.to_dict(), "game_specs": dict(self.game_specs),
                "default_game": self.default_game, "model_state": self.state_dict(), **extra}

    @classmethod
    def from_checkpoint(cls, ckpt: Union[str, dict], device="cpu") -> "PPOAgent":
        if isinstance(ckpt, str):
            ckpt = torch.load(ckpt, map_location=device, weights_only=False)
        if "config" not in ckpt:
            raise ValueError("checkpoint predates the recursive-transformer backbone "
                             "(no 'config' key); retrain it with training/train.py")
        agent = cls(config=BackboneConfig(**ckpt["config"]))
        default = ckpt.get("default_game")
        names = sorted(ckpt["game_specs"], key=lambda n: n != default)
        for name in names:
            agent.add_game(name, **ckpt["game_specs"][name])
        agent.load_state_dict(ckpt["model_state"])
        return agent.to(device)

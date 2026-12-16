"""
Generic self-play rollout collector.

Credit assignment for turn-based games with one shared policy:

  * Per env and per player we keep `pending_reward[player]`; every step's
    `rewards[p]` is added to it (whoever acted).
  * When a player is about to act again, or the episode ends, we "flush":
    that player's previous transition gets `reward = pending_reward[player]`
    and `next_value` = value of their new decision state (0 if terminal).
  * So each transition's reward is everything that player received between
    two of *their own* decisions, and GAE runs independently on each
    (env, episode, player) sub-trajectory, treating the other seats as part
    of the environment. Works for any number of players.

End of a rollout batch: transitions still waiting for a flush are either
  * bootstrapped with V(env.observe(player)) when the env supports
    `observe()` (needed for long games such as Trio), or
  * completed by playing their episodes to the end (short games without
    `observe()`).
"""

from dataclasses import dataclass, field
from typing import Dict, List

from envs.base_env import CardGameEnv, Observation
from model.agent import PPOAgent


@dataclass
class Transition:
    obs: Observation
    action: int
    log_prob: float
    value: float
    player: int
    env_idx: int
    episode_id: int
    reward: float = 0.0
    is_last_in_episode: bool = False   # this player's final decision of the episode
    next_value: float = 0.0            # bootstrap value (0 if terminal for this player)


@dataclass
class RolloutBuffer:
    transitions: List[Transition] = field(default_factory=list)
    episode_returns: List[Dict[int, float]] = field(default_factory=list)  # finished episodes

    def clear(self):
        self.transitions = []
        self.episode_returns = []


class EnvRunner:
    """Drives `num_envs` copies of a game, collecting `num_steps` decision
    rounds (one decision per env per round) per `collect()` call."""

    def __init__(self, env_factory, num_envs: int, bootstrap: bool = True):
        self.envs: List[CardGameEnv] = [env_factory() for _ in range(num_envs)]
        self.num_envs = num_envs
        self.bootstrap = bootstrap and all(e.supports_observe for e in self.envs)
        self._episode_counter = 0
        self._obs: List[Observation] = [None] * num_envs
        self._episode_id = [0] * num_envs
        self._pending_reward: List[Dict[int, float]] = [{} for _ in range(num_envs)]
        self._ep_return: List[Dict[int, float]] = [{} for _ in range(num_envs)]
        self._last_idx: List[Dict[int, int]] = [{} for _ in range(num_envs)]
        for i in range(num_envs):
            self._reset_one(i)

    def _reset_one(self, i: int):
        self._obs[i] = self.envs[i].reset()
        self._episode_id[i] = self._episode_counter
        self._episode_counter += 1
        self._pending_reward[i] = {}
        self._ep_return[i] = {}
        self._last_idx[i] = {}

    def _flush(self, buffer: RolloutBuffer, env_idx: int, player: int,
               terminal_for_player: bool, next_value: float):
        acc = self._pending_reward[env_idx].pop(player, 0.0)
        idx = self._last_idx[env_idx].pop(player, None)
        if idx is not None:
            tr = buffer.transitions[idx]
            tr.reward = acc
            tr.is_last_in_episode = terminal_for_player
            tr.next_value = next_value

    def _step_envs(self, agent: PPOAgent, env_ids: List[int], buffer: RolloutBuffer, device):
        obs_list = [self._obs[i] for i in env_ids]
        # one forward per game (a runner may mix games only if they share a name)
        actions, log_probs, values = agent.act(obs_list, device=device)
        actions, log_probs, values = actions.tolist(), log_probs.tolist(), values.tolist()

        for k, i in enumerate(env_ids):
            env = self.envs[i]
            player = env.current_player()
            if player in self._last_idx[i]:
                self._flush(buffer, i, player, terminal_for_player=False, next_value=values[k])
            else:
                # Rewards received before this player's first decision (or after a
                # bootstrapped truncation) are not caused by this new decision.
                self._pending_reward[i].pop(player, None)
            buffer.transitions.append(Transition(
                obs=obs_list[k], action=actions[k], log_prob=log_probs[k], value=values[k],
                player=player, env_idx=i, episode_id=self._episode_id[i],
            ))
            self._last_idx[i][player] = len(buffer.transitions) - 1

            result = env.step(actions[k])
            for p, r in result.rewards.items():
                self._pending_reward[i][p] = self._pending_reward[i].get(p, 0.0) + r
                self._ep_return[i][p] = self._ep_return[i].get(p, 0.0) + r

            if result.done:
                for p in list(self._last_idx[i].keys()):
                    self._flush(buffer, i, p, terminal_for_player=True, next_value=0.0)
                buffer.episode_returns.append(dict(self._ep_return[i]))
                self._reset_one(i)
            else:
                self._obs[i] = result.obs

    def collect(self, agent: PPOAgent, num_steps: int, device) -> RolloutBuffer:
        buffer = RolloutBuffer()
        was_training = agent.training
        agent.eval()  # deterministic forward (no dropout) while acting
        try:
            for _ in range(num_steps):
                self._step_envs(agent, list(range(self.num_envs)), buffer, device)

            if self.bootstrap:
                self._bootstrap_pending(agent, buffer, device)
            else:
                guard = 0
                while any(self._last_idx) and guard < 100_000:
                    guard += 1
                    active = [i for i in range(self.num_envs) if self._last_idx[i]]
                    self._step_envs(agent, active, buffer, device)
        finally:
            agent.train(was_training)
        return buffer

    def _bootstrap_pending(self, agent: PPOAgent, buffer: RolloutBuffer, device):
        """Close every in-flight transition with V(observe(player)); the
        episode itself continues in the next collect() call. Rewards that
        arrive later belong to transitions of the next buffer."""
        pending = [(i, p) for i in range(self.num_envs) for p in self._last_idx[i]]
        if not pending:
            return
        obs = [self.envs[i].observe(p) for i, p in pending]
        values = agent.value(obs, device).tolist()
        for (i, p), v in zip(pending, values):
            self._flush(buffer, i, p, terminal_for_player=False, next_value=v)

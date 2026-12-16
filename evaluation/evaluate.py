"""
Numerical evaluation.

- `evaluate_vs_random`: the agent plays one seat (rotating every episode),
  every other seat plays uniformly at random; returns the agent's average
  total reward per episode.
- `evaluate_vs_agent`: agent A in one seat (rotating), agent B in all the
  others; returns A's win/draw/loss rates. Works for any number of players.
- `action_frequency_report`: average action probabilities per
  (hand, history) state, for small games like Kuhn Poker.

    python -m evaluation.evaluate --env kuhn_poker --checkpoint checkpoints/kuhn_poker_best.pt
"""

import argparse
import random
from collections import defaultdict
from typing import Callable, Dict, List, Tuple

import torch

from envs.base_env import CardGameEnv
from model.agent import PPOAgent


@torch.no_grad()
def play_batched(env_factory: Callable[[], CardGameEnv], num_episodes: int, seat_policies,
                 device, deterministic: bool = False, num_envs: int = 64,
                 max_steps: int = 100_000) -> List[Tuple[Dict[int, float], int]]:
    """Play `num_episodes` games, `num_envs` at a time, batching every agent
    decision into one forward pass per agent.

    seat_policies(episode_index, num_players) -> (list of per-seat policies,
    focus seat); a policy is an agent (anything with `.act`) or None for
    uniform random. Returns [(episode returns {seat: reward}, focus seat)].
    """
    envs = [env_factory() for _ in range(min(num_envs, num_episodes))]
    state = [None] * len(envs)          # (episode idx, obs, policies, focus, returns, steps)
    results = []
    next_ep = 0

    def start(i):
        nonlocal next_ep
        if next_ep >= num_episodes:
            state[i] = None
            return
        obs = envs[i].reset()
        policies, focus = seat_policies(next_ep, envs[i].num_players)
        state[i] = [next_ep, obs, policies, focus, {}, 0]
        next_ep += 1

    def apply(i, action):
        st = state[i]
        result = envs[i].step(action)
        for p, r in result.rewards.items():
            st[4][p] = st[4].get(p, 0.0) + r
        st[5] += 1
        if result.done or st[5] >= max_steps:
            results.append((st[4], st[3]))
            start(i)
        else:
            st[1] = result.obs

    for i in range(len(envs)):
        start(i)
    while any(st is not None for st in state):
        groups: Dict[int, Tuple[object, List[int]]] = {}
        for i, st in enumerate(state):
            if st is None:
                continue
            pol = st[2][envs[i].current_player()]
            if pol is None:
                apply(i, random.choice(envs[i].legal_actions()))
            else:
                groups.setdefault(id(pol), (pol, []))[1].append(i)
        for pol, idxs in groups.values():
            actions, _, _ = pol.act([state[i][1] for i in idxs], device=device,
                                    deterministic=deterministic)
            for i, a in zip(idxs, actions.tolist()):
                apply(i, int(a))
    return results


def _set_eval(*agents):
    modes = [a.training for a in agents]
    for a in agents:
        a.eval()
    return modes


def _restore(agents, modes):
    for a, m in zip(agents, modes):
        a.train(m)


@torch.no_grad()
def evaluate_vs_random(agent: PPOAgent, env_factory: Callable[[], CardGameEnv],
                       num_episodes: int, device, deterministic: bool = False,
                       num_envs: int = 64, max_steps: int = 100_000) -> float:
    """Agent in one seat (rotating each episode), uniform random elsewhere.
    Rewards are counted whoever's move produced them."""
    modes = _set_eval(agent)

    def seats(ep, n):
        focus = ep % n
        return [agent if s == focus else None for s in range(n)], focus

    res = play_batched(env_factory, num_episodes, seats, device, deterministic, num_envs, max_steps)
    _restore([agent], modes)
    return sum(r.get(f, 0.0) for r, f in res) / num_episodes


@torch.no_grad()
def evaluate_vs_agent(agent_a: PPOAgent, agent_b: PPOAgent, env_factory: Callable[[], CardGameEnv],
                      num_episodes: int, device, num_envs: int = 64,
                      max_steps: int = 100_000) -> dict:
    """Agent A in one seat (rotating), agent B in every other seat."""
    modes = _set_eval(agent_a, agent_b)

    def seats(ep, n):
        assert n >= 2, "evaluate_vs_agent needs at least 2 players"
        focus = ep % n
        return [agent_a if s == focus else agent_b for s in range(n)], focus

    res = play_batched(env_factory, num_episodes, seats, device, False, num_envs, max_steps)
    _restore([agent_a, agent_b], modes)
    rets = [r.get(f, 0.0) for r, f in res]
    n = num_episodes
    return {"win_rate": sum(x > 0 for x in rets) / n, "draw_rate": sum(x == 0 for x in rets) / n,
            "loss_rate": sum(x < 0 for x in rets) / n, "avg_reward": sum(rets) / n}


@torch.no_grad()
def action_frequency_report(agent: PPOAgent, env_factory: Callable[[], CardGameEnv],
                            num_samples: int, device) -> dict:
    """{(hand_cards, history_actions): (mean action probs, visits)}"""
    was_training = agent.training
    agent.eval()
    env = env_factory()
    sums = {}
    counts = defaultdict(int)
    for _ in range(num_samples):
        obs = env.reset()
        done = False
        while not done:
            probs, _ = agent.action_probs(obs, device)
            key = (tuple(obs.hand_cards), tuple(obs.history_actions))
            sums[key] = sums.get(key, torch.zeros_like(probs)) + probs
            counts[key] += 1
            result = env.step(int(torch.multinomial(probs, 1).item()))
            done = result.done
            obs = result.obs
    agent.train(was_training)
    return {k: (sums[k] / counts[k], counts[k]) for k in sums}


def main():
    from envs import ENV_REGISTRY, make_env

    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=list(ENV_REGISTRY.keys()), required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--opponent-checkpoint", type=str, default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    env_kwargs = ckpt.get("env_kwargs", {})
    env_factory = lambda: make_env(args.env, **env_kwargs)
    agent = PPOAgent.from_checkpoint(ckpt, device)
    print(f"Loaded checkpoint from iter {ckpt.get('iter')} "
          f"(recorded avg_reward_vs_random={ckpt.get('avg_reward_vs_random')})")

    score = evaluate_vs_random(agent, env_factory, args.episodes, device)
    print(f"Average reward vs. random opponents over {args.episodes} episodes: {score:.4f}")

    if args.opponent_checkpoint:
        agent_b = PPOAgent.from_checkpoint(args.opponent_checkpoint, device)
        result = evaluate_vs_agent(agent, agent_b, env_factory, args.episodes, device)
        print(f"Head-to-head vs {args.opponent_checkpoint}: {result}")


if __name__ == "__main__":
    main()

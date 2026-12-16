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
from typing import Callable

import torch

from envs.base_env import CardGameEnv
from model.agent import PPOAgent


@torch.no_grad()
def evaluate_vs_random(agent: PPOAgent, env_factory: Callable[[], CardGameEnv],
                       num_episodes: int, device, deterministic: bool = False,
                       max_steps: int = 100_000) -> float:
    was_training = agent.training
    agent.eval()
    env = env_factory()
    total = 0.0
    for ep in range(num_episodes):
        obs = env.reset()
        agent_seat = ep % max(env.num_players, 1)
        ep_reward = 0.0
        for _ in range(max_steps):
            player = env.current_player()
            if player == agent_seat:
                a, _, _ = agent.act([obs], device=device, deterministic=deterministic)
                action = int(a.item())
            else:
                action = random.choice(env.legal_actions())
            result = env.step(action)
            # rewards can land on another seat's move (e.g. the opponent folds)
            ep_reward += result.rewards.get(agent_seat, 0.0)
            if result.done:
                break
            obs = result.obs
        total += ep_reward
    agent.train(was_training)
    return total / num_episodes


@torch.no_grad()
def evaluate_vs_agent(agent_a: PPOAgent, agent_b: PPOAgent, env_factory: Callable[[], CardGameEnv],
                      num_episodes: int, device, max_steps: int = 100_000) -> dict:
    modes = (agent_a.training, agent_b.training)
    agent_a.eval()
    agent_b.eval()
    wins = draws = losses = 0
    total_a = 0.0
    env = env_factory()
    for ep in range(num_episodes):
        obs = env.reset()
        assert env.num_players >= 2, "evaluate_vs_agent needs at least 2 players"
        a_seat = ep % env.num_players
        ret_a = 0.0
        for _ in range(max_steps):
            acting = agent_a if env.current_player() == a_seat else agent_b
            a, _, _ = acting.act([obs], device=device)
            result = env.step(int(a.item()))
            ret_a += result.rewards.get(a_seat, 0.0)
            if result.done:
                break
            obs = result.obs
        total_a += ret_a
        if ret_a > 0:
            wins += 1
        elif ret_a < 0:
            losses += 1
        else:
            draws += 1
    agent_a.train(modes[0])
    agent_b.train(modes[1])
    n = num_episodes
    return {"win_rate": wins / n, "draw_rate": draws / n, "loss_rate": losses / n,
            "avg_reward": total_a / n}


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

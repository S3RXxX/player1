"""
Train a PPOAgent via self-play on a chosen card game.

Usage (run from the project root):
    python -m training.train --env kuhn_poker --iterations 2000
    python -m training.train --env blackjack  --iterations 2000
    python -m training.train --env trio --num-players 3-6 --iterations 5000
"""

import argparse
import os
import random
import time

import numpy as np
import torch

from envs import ENV_REGISTRY, make_env
from evaluation.evaluate import evaluate_vs_random
from model.agent import PPOAgent
from model.backbone import BackboneConfig
from training.ppo import PPOConfig, ppo_update
from training.rollout import EnvRunner


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(force_cpu: bool = False) -> torch.device:
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_num_players(s):
    """'4' -> 4, '3-6' -> (3, 6), None -> None."""
    if s is None:
        return None
    if "-" in s:
        lo, hi = s.split("-")
        return (int(lo), int(hi))
    return int(s)


def env_kwargs_from_args(args) -> dict:
    kw = {}
    np_ = parse_num_players(args.num_players)
    if np_ is not None:
        kw["num_players"] = np_
    return kw


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=list(ENV_REGISTRY.keys()), default="kuhn_poker")
    p.add_argument("--num-players", type=str, default=None,
                   help="games with a variable table size: '4' or a range '3-6' (sampled per episode)")
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--steps-per-iter", type=int, default=64,
                   help="decision rounds collected per env per iteration")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    # PPO
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--target-kl", type=float, default=None)
    # backbone
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--layers-per-block", type=int, default=2)
    p.add_argument("--n-recursions", type=int, default=4)
    p.add_argument("--grad-recursions", type=int, default=None)
    p.add_argument("--history-encoder", choices=["gru", "positional"], default="gru")
    p.add_argument("--max-history", type=int, default=256)
    return p


def main():
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = get_device(args.cpu)
    print(f"[train] env={args.env} device={device}")

    env_kwargs = env_kwargs_from_args(args)
    env_factory = lambda: make_env(args.env, **env_kwargs)

    cfg = BackboneConfig(
        d_model=args.d_model, n_heads=args.n_heads, layers_per_block=args.layers_per_block,
        n_recursions=args.n_recursions, grad_recursions=args.grad_recursions,
        history_encoder=args.history_encoder, max_history=args.max_history,
    )
    agent = PPOAgent(env_factory(), config=cfg).to(device)
    print(f"[train] parameters: {sum(p.numel() for p in agent.parameters()):,}")
    ppo_cfg = PPOConfig(lr=args.lr, epochs=args.epochs, minibatch_size=args.minibatch_size,
                        entropy_coef=args.entropy_coef, target_kl=args.target_kl)
    optimizer = torch.optim.Adam(agent.parameters(), lr=ppo_cfg.lr)
    runner = EnvRunner(env_factory, num_envs=args.num_envs)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(args.checkpoint_dir, f"{args.env}.pt")
    best_path = os.path.join(args.checkpoint_dir, f"{args.env}_best.pt")
    meta = {"env": args.env, "env_kwargs": env_kwargs}

    best_score = -float("inf")
    t0 = time.time()
    for it in range(1, args.iterations + 1):
        buffer = runner.collect(agent, num_steps=args.steps_per_iter, device=device)
        stats = ppo_update(agent, optimizer, buffer, ppo_cfg, device)

        if it % 10 == 0 or it == 1:
            print(f"[iter {it:5d}] n={len(buffer.transitions):5d} "
                  f"episodes={len(buffer.episode_returns):4d} "
                  f"pi_loss={stats.get('policy_loss', 0):.4f} v_loss={stats.get('value_loss', 0):.4f} "
                  f"entropy={stats.get('entropy', 0):.3f} kl={stats.get('approx_kl', 0):.4f} "
                  f"elapsed={time.time() - t0:.1f}s")

        if it % args.eval_every == 0 or it == args.iterations:
            score = evaluate_vs_random(agent, env_factory, num_episodes=args.eval_episodes, device=device)
            print(f"[iter {it:5d}] eval avg_reward_vs_random={score:.4f}")
            torch.save(agent.checkpoint_dict(iter=it, avg_reward_vs_random=score, **meta), ckpt_path)
            if score > best_score:
                best_score = score
                torch.save(agent.checkpoint_dict(iter=it, avg_reward_vs_random=score, **meta), best_path)

    print(f"[train] done. checkpoints saved to {args.checkpoint_dir}/")


if __name__ == "__main__":
    main()

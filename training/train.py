"""
Train a PPOAgent via self-play on a chosen card game.

Usage (run from the project root):
    python -m training.train --env kuhn_poker --iterations 2000
    python -m training.train --env blackjack  --iterations 2000
    python -m training.train --env trio --num-players 3-6 --iterations 5000
    python -m training.train --env cambio --num-players 2-6 --iterations 2000
"""

import argparse
import json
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
    kw = json.loads(args.env_kwargs) if args.env_kwargs else {}
    np_ = parse_num_players(args.num_players)
    if np_ is not None:
        kw["num_players"] = np_
    return kw


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=list(ENV_REGISTRY.keys()), default="kuhn_poker")
    p.add_argument("--num-players", type=str, default=None,
                   help="games with a variable table size: '4' or a range '3-6' (sampled per episode)")
    p.add_argument("--env-kwargs", type=str, default=None,
                   help='extra env constructor kwargs as JSON, e.g. \'{"trio_reward": 0.2}\'')
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--steps-per-iter", type=int, default=64,
                   help="decision rounds collected per env per iteration")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    p.add_argument("--gpu-mem-fraction", type=float, default=None,
                   help="cap this process's share of GPU memory (e.g. 0.5)")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--init-checkpoint", type=str, default=None,
                   help="start from these weights (e.g. a behaviour-cloning checkpoint)")
    # PPO
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-schedule", choices=["linear", "constant"], default="linear",
                   help="linear: decay the learning rate to 0 over --iterations")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--target-kl", type=float, default=None)
    # backbone
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--layers-per-block", type=int, default=2)
    p.add_argument("--n-recursions", type=int, default=4)
    p.add_argument("--grad-recursions", type=int, default=None,
                   help="backprop only through the last k recursions (saves memory; on Trio it "
                        "badly slowed learning, so leave unset unless memory-bound)")
    p.add_argument("--history-encoder", choices=["gru", "positional"], default="gru")
    p.add_argument("--max-history", type=int, default=256)
    p.add_argument("--amp", action="store_true", help="bf16 autocast for the transformer (CUDA)")
    return p


def main():
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = get_device(args.cpu)
    torch.set_num_threads(args.threads)
    if device.type == "cuda" and args.gpu_mem_fraction:
        # keep the caching allocator inside a budget instead of spilling to system RAM
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    print(f"[train] env={args.env} device={device}")

    env_kwargs = env_kwargs_from_args(args)
    env_factory = lambda: make_env(args.env, **env_kwargs)

    cfg = BackboneConfig(
        d_model=args.d_model, n_heads=args.n_heads, layers_per_block=args.layers_per_block,
        n_recursions=args.n_recursions, grad_recursions=args.grad_recursions,
        history_encoder=args.history_encoder, max_history=args.max_history, amp=args.amp,
    )
    if args.init_checkpoint:
        agent = PPOAgent.from_checkpoint(args.init_checkpoint, device)
        template = env_factory()
        agent.add_game(template.name, template.num_actions, template.scalar_dim)
        print(f"[train] initialised from {args.init_checkpoint} (its backbone config is kept)")
    else:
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
        if args.lr_schedule == "linear":
            for group in optimizer.param_groups:
                group["lr"] = ppo_cfg.lr * (1.0 - (it - 1) / args.iterations)
        buffer = runner.collect(agent, num_steps=args.steps_per_iter, device=device)
        stats = ppo_update(agent, optimizer, buffer, ppo_cfg, device)

        if it % 10 == 0 or it == 1:
            print(f"[iter {it:5d}] n={len(buffer.transitions):5d} "
                  f"episodes={len(buffer.episode_returns):4d} "
                  f"pi_loss={stats.get('policy_loss', 0):.4f} v_loss={stats.get('value_loss', 0):.4f} "
                  f"entropy={stats.get('entropy', 0):.3f} kl={stats.get('approx_kl', 0):.4f} "
                  f"elapsed={time.time() - t0:.1f}s", flush=True)

        if it % args.eval_every == 0 or it == args.iterations:
            score = evaluate_vs_random(agent, env_factory, num_episodes=args.eval_episodes, device=device)
            extra = ""
            if args.env == "kuhn_poker" and not env_kwargs:
                from evaluation.kuhn_exploitability import exploitability
                expl = exploitability(agent, device)
                extra = f" exploitability={expl:.4f}"
                score_for_best = -expl
            elif args.env in ("trio", "cambio"):
                from evaluation.evaluate import evaluate_vs_agent
                from evaluation.cambio_heuristic import CambioHeuristic
                from evaluation.trio_heuristic import TrioHeuristic
                rule_based = {"trio": TrioHeuristic, "cambio": CambioHeuristic}[args.env]
                h2h = evaluate_vs_agent(agent, rule_based(seed=it), env_factory,
                                        num_episodes=args.eval_episodes, device=device)
                extra = (f" vs_heuristic: reward={h2h['avg_reward']:.3f} win={h2h['win_rate']:.2f} "
                         f"draw={h2h['draw_rate']:.2f}")
                score_for_best = h2h["avg_reward"]
            else:
                score_for_best = score
            print(f"[iter {it:5d}] eval avg_reward_vs_random={score:.4f}{extra}", flush=True)
            torch.save(agent.checkpoint_dict(iter=it, avg_reward_vs_random=score, **meta), ckpt_path)
            if score_for_best > best_score:
                best_score = score_for_best
                torch.save(agent.checkpoint_dict(iter=it, avg_reward_vs_random=score, **meta), best_path)

    print(f"[train] done. checkpoints saved to {args.checkpoint_dir}/")


if __name__ == "__main__":
    main()

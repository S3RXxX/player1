"""
Behaviour cloning: pre-train a PPOAgent to imitate a scripted player, then
fine-tune it with PPO (`training/train.py --init-checkpoint ...`).

For games where self-play PPO from scratch rarely sees a reward (e.g. Trio,
where random play almost never finishes a game), imitating a reasonable
scripted player gives the policy and the value head a good starting point.

Loss = cross-entropy(policy, teacher action)
     + value_coef * MSE(value, discounted return of the acting player)

    python -m training.imitate --env trio --num-players 3-6 --teacher trio_heuristic \
        --games 3000 --epochs 3 --out runs/trio_bc/trio.pt
    python -m training.imitate --env cambio --num-players 2-6 --teacher cambio_heuristic \
        --games 20000 --epochs 3 --out runs/cambio_bc/cambio.pt
"""

import argparse
import os
import random
import time
from typing import Callable, List, Tuple

import torch
import torch.nn.functional as F

from envs import ENV_REGISTRY, make_env
from envs.base_env import CardGameEnv, Observation
from model.agent import PPOAgent
from model.backbone import BackboneConfig

TEACHERS = {}


def _register_teachers():
    from evaluation.cambio_heuristic import CambioHeuristic
    from evaluation.trio_heuristic import TrioHeuristic
    TEACHERS["trio_heuristic"] = TrioHeuristic
    TEACHERS["cambio_heuristic"] = CambioHeuristic


def generate(env_factory: Callable[[], CardGameEnv], teacher, num_games: int, gamma: float,
             max_steps: int = 100_000) -> List[Tuple[Observation, int, float]]:
    """Teacher plays every seat. Returns (obs, action, return-to-go of the actor)."""
    data = []
    env = env_factory()
    for _ in range(num_games):
        obs = env.reset()
        episode = []          # (obs, action, actor)
        rewards = []          # per step: {seat: reward}
        for _ in range(max_steps):
            a = teacher.choose(obs)
            actor = env.current_player()
            r = env.step(a)
            episode.append((obs, a, actor))
            rewards.append(r.rewards)
            if r.done:
                break
            obs = r.obs
        # discounted return-to-go for the acting player, counted in that player's own decisions
        # (matches the PPO value target: rewards between own decisions, gamma per own decision)
        running = {p: 0.0 for p in range(env.num_players)}
        pending = {p: 0.0 for p in range(env.num_players)}
        rets = [0.0] * len(episode)
        for t in reversed(range(len(episode))):
            for p, v in rewards[t].items():
                pending[p] += v
            _, _, actor = episode[t]
            running[actor] = pending[actor] + gamma * running[actor]
            pending[actor] = 0.0
            rets[t] = running[actor]
        data += [(o, a, g) for (o, a, _), g in zip(episode, rets)]
    return data


def train_bc(agent: PPOAgent, data, device, epochs: int, batch_size: int, lr: float,
             value_coef: float = 0.5, log_every: int = 200, warmup: int = 0):
    opt = torch.optim.Adam(agent.parameters(), lr=lr)
    total_steps = epochs * ((len(data) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup if warmup else 1.0) * (1 - s / max(total_steps, 1)))
    agent.train()
    step = 0
    for ep in range(epochs):
        random.shuffle(data)
        acc_n = acc_hit = 0
        acc_loss = 0.0
        for start in range(0, len(data), batch_size):
            mb = data[start:start + batch_size]
            obs = [d[0] for d in mb]
            acts = torch.tensor([d[1] for d in mb], device=device)
            rets = torch.tensor([d[2] for d in mb], dtype=torch.float32, device=device)
            logits, values, _ = agent(obs, device)
            loss = F.cross_entropy(logits, acts) + value_coef * F.mse_loss(values, rets)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            acc_n += len(mb)
            acc_hit += (logits.argmax(-1) == acts).sum().item()
            acc_loss += loss.item() * len(mb)
            if step % log_every == 0:
                print(f"[bc] epoch {ep + 1} step {step}/{total_steps} loss={acc_loss / acc_n:.4f} "
                      f"teacher_agreement={acc_hit / acc_n:.3f}", flush=True)
        print(f"[bc] epoch {ep + 1} done: loss={acc_loss / acc_n:.4f} "
              f"teacher_agreement={acc_hit / acc_n:.3f}", flush=True)


def main():
    from training.train import env_kwargs_from_args

    _register_teachers()
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=list(ENV_REGISTRY), required=True)
    p.add_argument("--num-players", type=str, default=None)
    p.add_argument("--env-kwargs", type=str, default=None)
    p.add_argument("--teacher", choices=sorted(TEACHERS), required=True)
    p.add_argument("--games", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--gpu-mem-fraction", type=float, default=None)
    # backbone (same flags as training/train.py)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--layers-per-block", type=int, default=2)
    p.add_argument("--n-recursions", type=int, default=4)
    p.add_argument("--grad-recursions", type=int, default=None)
    p.add_argument("--history-encoder", choices=["gru", "positional"], default="gru")
    p.add_argument("--max-history", type=int, default=256)
    p.add_argument("--amp", action="store_true")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda" and args.gpu_mem_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    env_kwargs = env_kwargs_from_args(args)
    env_factory = lambda: make_env(args.env, **env_kwargs)

    t0 = time.time()
    data = generate(env_factory, TEACHERS[args.teacher](seed=args.seed), args.games, args.gamma)
    print(f"[bc] {len(data)} samples from {args.games} teacher games in {time.time() - t0:.0f}s",
          flush=True)

    cfg = BackboneConfig(
        d_model=args.d_model, n_heads=args.n_heads, layers_per_block=args.layers_per_block,
        n_recursions=args.n_recursions, grad_recursions=args.grad_recursions,
        history_encoder=args.history_encoder, max_history=args.max_history, amp=args.amp,
    )
    agent = PPOAgent(env_factory(), config=cfg).to(device)
    train_bc(agent, data, device, args.epochs, args.batch_size, args.lr)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(agent.checkpoint_dict(env=args.env, env_kwargs=env_kwargs, iter=0,
                                     teacher=args.teacher), args.out)
    print(f"[bc] saved {args.out} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()

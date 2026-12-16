"""
Play interactively against a trained agent from the command line.

    python -m evaluation.play_human --env kuhn_poker --checkpoint checkpoints/kuhn_poker_best.pt
    python -m evaluation.play_human --env trio --num-players 4 --checkpoint checkpoints/trio_best.pt
"""

import argparse

import torch

from envs import ENV_REGISTRY, make_env
from model.agent import PPOAgent
from training.train import parse_num_players


def _prompt_human_action(env, obs) -> int:
    legal = obs.legal_actions
    names = env.action_names
    while True:
        options = ", ".join(f"{a}={names[a]}" for a in legal)
        raw = input(f"Your move [{options}]: ").strip().lower()
        for a in legal:
            if raw == str(a) or raw == names[a].lower():
                return a
        print("Invalid input, try again.")


def play(env_name: str, checkpoint: str, human_seat: int, device, env_kwargs=None):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    env_kwargs = env_kwargs if env_kwargs is not None else ckpt.get("env_kwargs", {})
    env = make_env(env_name, **env_kwargs)
    agent = PPOAgent.from_checkpoint(ckpt, device)
    agent.eval()

    print(f"Playing {env_name} vs. agent (checkpoint iter {ckpt.get('iter')}). "
          f"You are seat {human_seat}. Type an action name or id.\n")

    while True:
        obs = env.reset()
        print(env.render_for(human_seat))
        while True:
            player = env.current_player()
            probs, value = agent.action_probs(obs, device)
            if player != human_seat:
                action = int(torch.multinomial(probs, 1).item())
                print(f"Agent (seat {player}) plays {env.action_names[action]} (value~{value:.2f})")
            else:
                if env.num_players == 1:
                    best = int(torch.argmax(probs).item())
                    print(f"[agent would play: {env.action_names[best]}, value~{value:.2f}]")
                action = _prompt_human_action(env, obs)
            result = env.step(action)
            print(env.render_for(human_seat))
            if result.done:
                print(f"Episode finished. Rewards: {result.rewards} {result.info}\n")
                break
            obs = result.obs
        if not input("Play again? [y/n]: ").strip().lower().startswith("y"):
            break
    print("Thanks for playing!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=list(ENV_REGISTRY.keys()), required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--human-seat", type=int, default=0)
    parser.add_argument("--num-players", type=str, default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    np_ = parse_num_players(args.num_players)
    play(args.env, args.checkpoint, args.human_seat, device,
         env_kwargs=None if np_ is None else {"num_players": np_})


if __name__ == "__main__":
    main()

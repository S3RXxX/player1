"""
Build the self-contained browser table in docs/ (runs Python via Pyodide).

* docs/models/<game>.npz : agent weights + architecture, read by
  model/np_backbone.py (NumPy port of the backbone; PyTorch cannot run in
  the browser).
* docs/py/...            : copies of the Python sources the page imports
  (envs/, model/np_backbone.py, evaluation/play_session.py, web_app.py),
  so the folder can be published as-is, e.g. on GitHub Pages.

    python -m evaluation.export_web                                   # agents/<game>.pt
    python -m evaluation.export_web --checkpoint runs/trio_ft/trio.pt --game trio
    python -m http.server -d docs 8000                                 # then open localhost:8000
"""

import argparse
import json
import os
import shutil

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "docs")
GAMES = ("kuhn_poker", "blackjack", "trio", "cambio")

# files the page loads into Pyodide's file system (source -> path under docs/py/)
PY_SOURCES = {
    "envs/__init__.py": "envs/__init__.py",
    "envs/base_env.py": "envs/base_env.py",
    "envs/kuhn_poker.py": "envs/kuhn_poker.py",
    "envs/blackjack.py": "envs/blackjack.py",
    "envs/trio.py": "envs/trio.py",
    "envs/cambio.py": "envs/cambio.py",
    "model/np_backbone.py": "model/np_backbone.py",
    "evaluation/play_session.py": "evaluation/play_session.py",
    "evaluation/cambio_heuristic.py": "evaluation/cambio_heuristic.py",
    "evaluation/web_app.py": "web_app.py",
}
EMPTY_PACKAGES = ("model/__init__.py", "evaluation/__init__.py")  # torch-free package roots


def export_weights(checkpoint: str, game: str, out_dir: str) -> str:
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "config" not in ck:
        raise ValueError(f"{checkpoint}: pre-backbone checkpoint, cannot export")
    if game not in ck["game_specs"]:
        raise ValueError(f"{checkpoint} has no adapter for '{game}' ({list(ck['game_specs'])})")
    arrays = {}
    for name, t in ck["model_state"].items():
        if name.startswith("adapters."):
            if not name.startswith(f"adapters.{game}."):
                continue
            name = name.replace(f"adapters.{game}.", "adapter.")
        arrays[name] = t.detach().float().cpu().numpy()
    meta = {"game": game, "config": ck["config"], "spec": ck["game_specs"][game],
            "source": os.path.relpath(checkpoint, ROOT).replace("\\", "/"), "iter": ck.get("iter")}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{game}.npz")
    np.savez_compressed(path, __meta__=np.array(json.dumps(meta)), **arrays)
    return path


def copy_sources(web_dir: str = WEB) -> list:
    out = []
    for src, dst in PY_SOURCES.items():
        target = os.path.join(web_dir, "py", dst)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, src), target)
        out.append(dst)
    for pkg in EMPTY_PACKAGES:
        target = os.path.join(web_dir, "py", pkg)
        with open(target, "w") as f:
            f.write("")
        out.append(pkg)
    with open(os.path.join(web_dir, "py", "manifest.json"), "w") as f:
        json.dump(sorted(out), f, indent=1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None, help="default: agents/<game>.pt for every game")
    p.add_argument("--game", choices=GAMES, default=None)
    p.add_argument("--sources-only", action="store_true", help="only refresh docs/py/")
    args = p.parse_args()
    if not args.sources_only:
        # games without agents/<game>.pt (Cambio until it is trained) are skipped: the page
        # then plays the rule-based player
        jobs = [(args.checkpoint, args.game)] if args.checkpoint else \
            [(os.path.join(ROOT, "agents", f"{g}.pt"), g) for g in GAMES
             if os.path.exists(os.path.join(ROOT, "agents", f"{g}.pt"))]
        for ck, game in jobs:
            print("wrote", os.path.relpath(export_weights(ck, game, os.path.join(WEB, "models")), ROOT))
    print("copied", len(copy_sources()), "python files to docs/py/")


if __name__ == "__main__":
    main()

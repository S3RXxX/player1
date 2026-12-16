"""
Extract the training curves from runs/*.log into report/data/*.csv and draw
the report figures into report/figures/*.pdf.

    python report/make_figures.py        (from the project root)

The CSVs are committed, so the figures can be redrawn without the runs/ folder
(which is git-ignored): pass --from-csv.
"""

import csv
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "report", "data")
FIGS = os.path.join(ROOT, "report", "figures")

EVAL_RE = re.compile(r"\[iter\s+(\d+)\] eval avg_reward_vs_random=([-\d.]+)(.*)")
EXPL_RE = re.compile(r"exploitability=([-\d.]+)")
HEUR_RE = re.compile(r"vs_heuristic: reward=([-\d.]+) win=([\d.]+) draw=([\d.]+)")
BC_RE = re.compile(r"\[bc\] epoch (\d+) step (\d+)/(\d+) loss=([\d.]+) teacher_agreement=([\d.]+)")

KUHN_RUNS = [  # (log, label)
    ("kuhn_default", "lr 3e-4, 4 epochs, ent 0.01"),
    ("kuhn_lowlr", "lr 1e-4, target KL 0.02"),
    ("kuhn_bigmb", "lr 1e-4, 2 epochs, mb 1024, ent 0.02"),
    ("kuhn_ent005", "as above, ent 0.05"),
    ("kuhn_ent01", "as above, ent 0.1"),
    ("kuhn_anneal", "ent 0.05 + linear lr decay"),
]


def _read(name):
    path = os.path.join(RUNS, name + ".log")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read().splitlines()


def _write_csv(name, header, rows):
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _load_csv(name):
    path = os.path.join(DATA, name + ".csv")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        r = csv.reader(f)
        next(r)
        return [[float(x) if re.fullmatch(r"[-\d.eE]+", x) else x for x in row] for row in r]


def extract():
    rows = []
    for log, label in KUHN_RUNS:
        for line in _read(log):
            m = EVAL_RE.search(line)
            if m and EXPL_RE.search(m.group(3)):
                rows.append([log, label, int(m.group(1)), float(m.group(2)),
                             float(EXPL_RE.search(m.group(3)).group(1))])
    _write_csv("kuhn_exploitability", ["run", "label", "iteration", "reward_vs_random", "exploitability"], rows)

    rows = []
    for log in ("blackjack3",):
        for line in _read(log):
            m = EVAL_RE.search(line)
            if m:
                rows.append([log, int(m.group(1)), float(m.group(2))])
    _write_csv("blackjack_ev", ["run", "iteration", "ev"], rows)

    rows = []
    for log, label in (("trio_bc2", "truncated backprop (last 2 of 4 recursions)"),
                       ("trio_bc3", "full backprop")):
        for line in _read(log):
            m = BC_RE.search(line)
            if m:
                rows.append([log, label, int(m.group(2)), float(m.group(4)), float(m.group(5))])
    _write_csv("trio_bc", ["run", "label", "step", "loss", "agreement"], rows)

    rows = []
    for log, label in (("trio_lr1e-4", "PPO from scratch, lr 1e-4, truncated backprop"),
                       ("trio3", "PPO from scratch, lr 3e-4, truncated backprop"),
                       ("trio_ft", "imitation + PPO fine-tune, full backprop")):
        for line in _read(log):
            m = EVAL_RE.search(line)
            if m:
                h = HEUR_RE.search(m.group(3))
                rows.append([log, label, int(m.group(1)), float(m.group(2)),
                             float(h.group(1)) if h else "", float(h.group(2)) if h else ""])
    _write_csv("trio_ppo", ["run", "label", "iteration", "reward_vs_random", "reward_vs_heuristic",
                            "win_vs_heuristic"], rows)


def plot():
    os.makedirs(FIGS, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # Kuhn
    rows = _load_csv("kuhn_exploitability")
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for log, label in KUHN_RUNS:
        pts = [(r[2], r[4]) for r in rows if r[0] == log]
        if pts:
            ax.plot(*zip(*pts), marker="o", ms=2.5, lw=1.2, label=label)
    ax.axhline(0.4583, color="gray", ls="--", lw=1)
    ax.text(0.01, 0.4583, "uniform random policy", color="gray", fontsize=7, va="bottom",
            transform=ax.get_yaxis_transform())
    ax.axhline(0.0, color="black", lw=0.6)
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("exploitability")
    ax.set_ylim(0, 0.55)
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "kuhn_exploitability.pdf"))
    plt.close(fig)

    # Blackjack
    rows = _load_csv("blackjack_ev")
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    if rows:
        ax.plot([r[1] for r in rows], [r[2] for r in rows], marker="o", ms=3, label="PPO agent")
    for y, lab, st in ((-0.0466, "optimal policy (exact DP)", "-"), (-0.0793, "hit below 17", "--"),
                       (-0.1864, "always stand", ":")):
        ax.axhline(y, color="gray", ls=st, lw=1)
        ax.text(400, y + 0.004, lab, color="gray", fontsize=7, ha="right")
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("expected reward per hand")
    ax.set_ylim(-0.2, 0.0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "blackjack_ev.pdf"))
    plt.close(fig)

    # Trio imitation
    rows = _load_csv("trio_bc")
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for log in ("trio_bc2", "trio_bc3"):
        pts = [(r[2], r[4]) for r in rows if r[0] == log]
        if pts:
            ax.plot(*zip(*pts), lw=1.4, label=[r[1] for r in rows if r[0] == log][0])
    ax.axhline(0.798, color="gray", ls="--", lw=1)
    ax.text(100, 0.81, "ceiling (teacher's random moves)", color="gray", fontsize=7)
    ax.set_xlabel("gradient step (batch 128)")
    ax.set_ylabel("agreement with teacher")
    ax.set_ylim(0, 0.9)
    ax.legend(fontsize=7, frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "trio_imitation.pdf"))
    plt.close(fig)

    # Trio PPO
    rows = _load_csv("trio_ppo")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    for log in ("trio_lr1e-4", "trio3", "trio_ft"):
        pts = [r for r in rows if r[0] == log]
        if not pts:
            continue
        lab = {"trio_lr1e-4": "from scratch, lr 1e-4", "trio3": "from scratch, lr 3e-4",
               "trio_ft": "imitation + PPO fine-tune"}[log]
        axes[0].plot([r[2] for r in pts], [r[3] for r in pts], marker="o", ms=3, label=lab)
        h = [(r[2], r[5]) for r in pts if r[5] != ""]
        if h:
            axes[1].plot(*zip(*h), marker="o", ms=3, label=lab)
    axes[0].set_title("vs. random players", fontsize=9)
    axes[1].set_title("vs. rule-based players", fontsize=9)
    fair = sum(1 / n for n in (3, 4, 5, 6)) / 4
    axes[1].axhline(fair, color="gray", ls="--", lw=1)
    axes[1].text(0.02, fair, "fair share", color="gray", fontsize=7, va="bottom",
                 transform=axes[1].get_yaxis_transform())
    axes[1].set_ylim(-0.02, 0.6)
    for ax in axes:
        ax.set_xlabel("PPO iteration")
    axes[0].set_ylabel("average reward (shaped)")
    axes[1].set_ylabel("win rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, ncol=3, frameon=False, loc="lower center")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(os.path.join(FIGS, "trio_ppo.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    if "--from-csv" not in sys.argv:
        extract()
    plot()
    print("figures written to", FIGS)

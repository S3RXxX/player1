"""
Play against the trained agents in the terminal.

    python -m evaluation.play_human --env trio --num-players 4
    python -m evaluation.play_human --env kuhn_poker
    python -m evaluation.play_human --env blackjack --checkpoint runs/blackjack3/blackjack.pt
    python -m evaluation.play_human --env cambio --num-players 3

Cambio without agents/cambio.pt (or with --rule-based) plays the rule-based player.

Defaults to the curated agents in agents/<game>.pt. Type the number of a
move; `h` toggles the agent's hints, `l` shows the move log, `q` quits.
The browser version of the same tables lives in docs/ (evaluation/web_app.py).
"""

import argparse
import os
import sys
import time

from evaluation.play_session import (
    GAME_TITLES, GAMES, MULTIPLAYER, GameSession, default_checkpoint, load_agent,
)

if os.name == "nt":
    os.system("")                         # enable ANSI colours in the Windows console
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

BOLD, DIM, RED, GREEN, YELLOW, CYAN, RESET = (
    "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[33m", "\033[36m", "\033[0m")


def card(c) -> str:
    if c is None:
        return f"{DIM}[??]{RESET}"
    txt = c["rank"] + c.get("suit", "")
    return f"[{RED if c.get('red') else ''}{txt}{RESET}]"


def tcard(value, up=False, mine=False) -> str:
    if value is None:
        return f"{DIM}##{RESET}"
    s = f"{value:>2}"
    if up:
        return f"{YELLOW}{BOLD}{s}{RESET}"
    return f"{CYAN}{s}{RESET}" if mine else s


def render(v: dict) -> str:
    out = [f"\n{BOLD}== {v['title']} | hand {v['hand_no']} =={RESET}"]
    if v["game"] == "kuhn_poker":
        out.append(f"  Agent: {card(v['agent']['card'])}  ({v['agent']['chips_in']} in)")
        out.append(f"  Pot: {v['pot']}")
        out.append(f"  You:   {card(v['you']['card'])}  ({v['you']['chips_in']} in, {v['you']['position']})")
    elif v["game"] == "blackjack":
        d = v["dealer"]
        out.append(f"  Dealer: {' '.join(card(c) for c in d['cards'])}"
                   + (f"  = {d['total']}" if d["total"] else ""))
        out.append(f"  You:    {' '.join(card(c) for c in v['you']['cards'])}  = {v['you']['total']}")
        if "agent" in v:
            a = v["agent"]
            out.append(f"  Agent (same shoe): {' '.join(card(c) for c in a['cards'])}  = {a['total']}"
                       f"   [{', '.join(a['moves'])}]")
    elif v["game"] == "cambio":
        for p in v["players"]:
            cells = []
            for s, c in enumerate(p["cards"]):
                txt = card(c["card"]) if c["card"] else f"{DIM}[??]{RESET}"
                if c["shown"] == "peek":
                    txt = f"{YELLOW}{BOLD}{txt}{RESET}"
                cells.append(f"{s + 1}:{txt}")
            arrow = f"{GREEN}>{RESET}" if p["to_act"] else " "
            extra = " CAMBIO!" if p["caller"] else ""
            if p["total"] is not None:
                extra += f"  total {p['total']}" + (" (winner)" if p["winner"] else "")
            out.append(f" {arrow} {p['name']:<8} {' '.join(cells[:2])}  /  {' '.join(cells[2:])}{extra}")
        top = card(v["discard"]) if v["discard"] else "--"
        line = f"   Deck: {v['deck']}   Discard: {top}"
        if v["held"]:
            line += f"   {v['held']['by']} holding {card(v['held']['card'])}"
        out.append(line + "   (cards 1 2 on top, 3 4 at the bottom)")
        for label, items in (("Previous turn", v["prev_turn"]), ("This turn", v["this_turn"])):
            if items:
                out.append(f"   {DIM}{label}: {'; '.join(items)}{RESET}")
        if v["prompt"]:
            out.append(f"   {v['prompt']}")
    else:
        for p in v["players"]:
            cards = " ".join(tcard(c["value"], c["revealed"], p["name"] == "You") for c in p["cards"])
            trios = ",".join(map(str, p["trios"])) or "-"
            arrow = f"{GREEN}>{RESET}" if p["to_act"] else " "
            out.append(f" {arrow} {p['name']:<8} {cards}   trios: {trios}")
        mid = []
        for j, m in enumerate(v["middle"]):
            if m["state"] == "gone":
                mid.append(" .")
            elif m["state"] == "revealed":
                mid.append(tcard(m["value"], up=True))
            else:
                mid.append(tcard(m.get("value")))
        out.append(f"   Middle:  {' '.join(mid)}   (numbered 1..{len(mid)} left to right)")
        if v.get("last_turn"):
            lt = v["last_turn"]
            seq = ", ".join(f"{c['value']} ({c['from']})" for c in lt["cards"])
            out.append(f"   {DIM}Last turn: {lt['who']} revealed {seq}: "
                       f"{'trio' if lt['outcome'] == 'trio' else 'no match'}{RESET}")
    return "\n".join(out)


def score_line(v) -> str:
    s = v["score"]
    if v["game"] == "kuhn_poker":
        return f"Score after {s['hands']} hands: you {s['human']:+g} chips"
    if v["game"] == "blackjack":
        return f"Score after {s['hands']} hands: you {s['human']:+g}, agent (same shoes) {s['agent']:+g}"
    draws = "ties" if v["game"] == "cambio" else "draws"
    return f"After {s['hands']} games: you won {s['wins']}, agents won {s['losses']}, {draws} {s['draws']}"


def play(session: GameSession, delay: float = 0.6):
    hints = False
    while True:
        v = session.view()
        print(render(v))
        while not session.done() and not session.human_to_act():
            session.agent_step()
            print(f"  {DIM}{session.log[-1]}{RESET}")
            time.sleep(delay)
            if session.game == "trio" and session.last_event in ("mismatch", "trio") or \
                    session.game == "cambio" and not session.this_turn:
                print(render(session.view()))
        if session.done():
            v = session.view()
            print(render(v))
            print(f"\n{BOLD}{v['result']['text']}{RESET}   {score_line(v)}")
            if input("Play again? [Y/n] ").strip().lower().startswith("n"):
                return
            session.new_hand()
            continue
        v = session.view()
        hint = session.hint() if hints else {}
        print(f"\n{GREEN}Your move.{RESET}" +
              (f"  {DIM}(agent's value estimate for you: {hint['value']:+.2f}){RESET}" if hint else ""))
        for i, a in enumerate(v["actions"], 1):
            pct = f"  {DIM}agent: {100 * hint['probs'][a['id']]:.0f}%{RESET}" if hint else ""
            print(f"  {i:>2}. {a['label']}{pct}")
        raw = input("Choose a number (h = hints, l = log, q = quit): ").strip().lower()
        if raw == "q":
            return
        if raw == "h":
            hints = not hints
            continue
        if raw == "l":
            print("\n".join("  " + line for line in session.log[-30:]))
            continue
        if raw.isdigit() and 1 <= int(raw) <= len(v["actions"]):
            session.human_step(v["actions"][int(raw) - 1]["id"])
            print(f"  {session.log[-1]}")
        else:
            print("  Invalid choice.")


def main():
    p = argparse.ArgumentParser(description="Play against a trained agent in the terminal.")
    p.add_argument("--env", choices=GAMES, default="trio")
    p.add_argument("--checkpoint", default=None, help="default: agents/<env>.pt")
    p.add_argument("--num-players", type=int, default=4, choices=(2, 3, 4, 5, 6),
                   help="Trio (3-6) and Cambio (2-6)")
    p.add_argument("--rule-based", action="store_true",
                   help="Cambio: play the rule-based player even if a checkpoint exists")
    p.add_argument("--deterministic", action="store_true", help="agents play their most likely move")
    p.add_argument("--delay", type=float, default=0.6, help="seconds between agent moves")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.env in MULTIPLAYER:
        lo, hi = MULTIPLAYER[args.env]
        if not lo <= args.num_players <= hi:
            sys.exit(f"{GAME_TITLES[args.env]} is for {lo}-{hi} players")
    ck = None if args.rule_based else (args.checkpoint or default_checkpoint(args.env))
    if ck is None and args.env == "cambio":
        from evaluation.cambio_heuristic import CambioHeuristic
        agent, ck = CambioHeuristic(seed=args.seed), "the rule-based player"
    elif ck is None:
        sys.exit(f"no checkpoint for {args.env}: pass --checkpoint")
    else:
        agent = load_agent(ck, "cpu")
    print(f"{BOLD}{GAME_TITLES[args.env]}{RESET} vs. {ck}")
    session = GameSession(args.env, agent, num_players=args.num_players,
                          deterministic=args.deterministic, seed=args.seed)
    try:
        play(session, args.delay)
    except (KeyboardInterrupt, EOFError):
        pass
    print("\n" + score_line(session.view()) + "\nThanks for playing!")


if __name__ == "__main__":
    main()

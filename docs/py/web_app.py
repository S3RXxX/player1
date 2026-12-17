"""
Browser front-end for playing the trained agents, written in Python.

Runs inside Pyodide (docs/index.html): this module keeps the app state,
renders the whole page as HTML and handles every click. The page's
JavaScript only boots Pyodide, forwards clicks (`data-cmd` / `data-arg`
attributes) to `App.handle` and, when auto-play is on, schedules agent moves.

By default agent moves wait for a "Next action" click, so you can follow each
reveal at your own pace. Trio and Cambio have no move log: remembering what
was revealed is the game, so the page shows only what a player at a real
table would see (Cambio: the moves of the current and the previous turn).
Cambio's opponent is the rule-based player until docs/models/cambio.npz exists.

It is also importable with plain CPython (tests/test_web.py drives it).
"""

import html
from typing import Awaitable, Callable, Dict, Optional

from evaluation.play_session import GAME_TITLES, GAMES, MULTIPLAYER, GameSession
from model.np_backbone import NumpyAgent

RULE_BASED = {}            # game -> factory of a rule-based fallback opponent


def _rule_based(game: str):
    if not RULE_BASED:
        from evaluation.cambio_heuristic import CambioHeuristic
        RULE_BASED["cambio"] = CambioHeuristic
    return RULE_BASED.get(game)

Loader = Callable[[str], Awaitable[bytes]]   # game name -> .npz bytes

RULES = {
    "kuhn_poker": (
        "Three cards: J &lt; Q &lt; K. Both players ante 1 chip and get one card. "
        "Players may check or bet 1; facing a bet you call or fold. If nobody folds, "
        "the higher card wins the pot. You alternate between acting first and second."),
    "blackjack": (
        "Get closer to 21 than the dealer without going over. Aces count 1 or 11, "
        "faces 10. The dealer draws to 17. The agent then plays the same shuffled "
        "shoe from the same start, so you can compare decisions: cards you draw "
        "are cards its dealer gets instead, and vice versa."),
    "trio": (
        "Cards 1&ndash;12, three of each. On your turn reveal cards one at a time: the "
        "lowest or highest card of any player (yourself included) or a face-down card "
        "in the middle. Reveal three equal cards to win a trio; a different card ends "
        "your turn and everything goes back. Win with three trios or the trio of 7s. "
        "Remember what was revealed!"),
    "cambio": (
        "Get the lowest total. Each player has four face-down cards; at the start you see "
        "your two bottom cards once. Values: Joker 0, red King &minus;1, Ace 1, 2&ndash;10 face "
        "value, J 11, Q 12, black King 13. On your turn draw from the deck (then keep it in "
        "place of one of your cards, or discard it) or take the top discard (and keep it). "
        "Discarding a card you just drew from the deck uses its power: 7/8 look at one of "
        "your cards, 9/10 look at another player's card, J/Q swap one of your cards with "
        "another player's without looking, black King look at another player's card and "
        "then you may swap it with one of yours. Instead of playing, call <b>Cambio</b> "
        "(after the first round): everyone else plays one last turn and your cards are "
        "locked, then all cards are shown and the lowest total wins. Remember what you "
        "see: cards are shown only for a moment (or turn on the memory aid)."),
}

AGENT_DELAY_MS = {"kuhn_poker": 700, "blackjack": 700, "trio": 650, "cambio": 800}
TURN_END_DELAY_MS = 1500


def esc(x) -> str:
    return html.escape(str(x))


def btn(label: str, cmd: str, arg="", cls="", disabled=False, title="") -> str:
    return (f'<button class="{cls}" data-cmd="{cmd}" data-arg="{esc(arg)}"'
            f'{" disabled" if disabled else ""}{f" title={chr(34)}{esc(title)}{chr(34)}" if title else ""}>'
            f'{label}</button>')


def playing_card(c: Optional[dict], extra="") -> str:
    if c is None:
        return f'<div class="card back {extra}"></div>'
    red = " red" if c.get("red") else ""
    suit = f'<span class="suit">{c["suit"]}</span>' if "suit" in c else ""
    return f'<div class="card{red} {extra}"><span class="rank">{esc(c["rank"])}</span>{suit}</div>'


def trio_card(value: Optional[int], extra="") -> str:
    if value is None:
        return f'<div class="tcard back {extra}"></div>'
    return f'<div class="tcard v{value} {extra}">{value}</div>'


class App:
    def __init__(self, loader: Loader):
        self.loader = loader
        self.agents: Dict[str, NumpyAgent] = {}
        self.game = "trio"
        self.players = {"trio": 4, "cambio": 4}   # table size per multiplayer game
        self.rule_based = set()       # games played against the rule-based fallback
        self.memory_aid = False       # Cambio: show the cards you have seen
        self.show_hints = False
        self.show_log = True          # Kuhn Poker / Blackjack only
        self.auto_play = False        # False: agents wait for "Next action"
        self.session: Optional[GameSession] = None
        self.error: Optional[str] = None

    # -- state ----------------------------------------------------------------
    async def _agent(self, game: str) -> NumpyAgent:
        if game not in self.agents:
            try:
                self.agents[game] = NumpyAgent.load(await self.loader(game))
            except Exception:
                fallback = _rule_based(game)
                if fallback is None:
                    raise
                self.agents[game] = fallback()
                self.rule_based.add(game)
        return self.agents[game]

    async def start(self, game: Optional[str] = None):
        game = game or self.game
        agent = await self._agent(game)         # may fail: keep the current table then
        self.game = game
        self.session = GameSession(self.game, agent, num_players=self.players.get(self.game, 4),
                                   pause_at_turn_end=True)
        self.session.memory_aid = self.memory_aid

    def agent_pending(self) -> bool:
        s = self.session
        return s is not None and not s.done() and (s.paused is not None or not s.human_to_act())

    def auto_pending(self) -> bool:
        """True if the page should play the next agent move by itself."""
        return self.auto_play and self.agent_pending()

    def next_delay(self) -> int:
        """Milliseconds to wait before the next agent move."""
        s = self.session
        if s and (s.paused or s.last_event in ("mismatch", "trio")):
            return TURN_END_DELAY_MS
        if s and self.game == "cambio" and (any(u == "next" for _, u in s.peek.values())
                                             or not s.this_turn):
            return TURN_END_DELAY_MS          # a card you looked at, or a new turn
        return AGENT_DELAY_MS[self.game]

    async def handle(self, cmd: str, arg: str = "") -> str:
        self.error = None
        try:
            if cmd == "game":
                await self.start(arg)
            elif cmd == "players":
                self.players[self.game] = int(arg)
                await self.start()
            elif cmd == "memory":
                self.memory_aid = not self.memory_aid
                self.session.memory_aid = self.memory_aid
            elif cmd == "new":
                await self.start()
            elif cmd == "next":
                self.session.new_hand()
            elif cmd == "act":
                self.session.human_step(int(arg))
            elif cmd == "agent":
                self.session.agent_step()
            elif cmd == "hints":
                self.show_hints = not self.show_hints
            elif cmd == "log":
                self.show_log = not self.show_log
            elif cmd == "auto":
                self.auto_play = not self.auto_play
            elif cmd != "render":
                raise ValueError(f"unknown command {cmd!r}")
        except Exception as e:                      # show, don't crash the page
            self.error = f"{type(e).__name__}: {e}"
        return self.render()

    # -- rendering --------------------------------------------------------------
    def render(self) -> str:
        if self.session is None:
            return '<p class="muted">Loading…</p>'
        v = self.session.view()
        hint = self.session.hint() if self.show_hints else {}
        parts = [self._header(), self._scoreboard(v)]
        if self.error:
            parts.append(f'<div class="error">{esc(self.error)}</div>')
        parts.append(getattr(self, f"_table_{self.game}")(v, hint))
        parts.append(self._status(v, hint))
        if self.game not in MULTIPLAYER and self.show_log and v["log"]:
            items = "".join(f"<li>{esc(line)}</li>" for line in reversed(v["log"][-60:]))
            parts.append(f'<div class="log"><h3>Moves (newest first)</h3><ul>{items}</ul></div>')
        parts.append(f'<details class="rules"><summary>Rules</summary><p>{RULES[self.game]}</p></details>')
        return "\n".join(parts)

    def _header(self) -> str:
        tabs = "".join(btn(GAME_TITLES[g], "game", g, "tab active" if g == self.game else "tab")
                       for g in GAMES)
        extra = ""
        if self.game in MULTIPLAYER:
            lo, hi = MULTIPLAYER[self.game]
            cur = self.players[self.game]
            extra = '<span class="label">Players</span>' + "".join(
                btn(str(n), "players", n, "small active" if n == cur else "small")
                for n in range(lo, hi + 1))
        if self.game in self.rule_based:
            extra += '<span class="label muted">Opponents: rule-based player</span>'
        toggles = (btn("Auto-play agents: " + ("on" if self.auto_play else "off"), "auto",
                       cls="small active" if self.auto_play else "small",
                       title="Off: click Next action (or press Space) for each agent move")
                   + btn(("Hide" if self.show_hints else "Show") + " agent hints", "hints", cls="small"))
        if self.game == "cambio":
            toggles += btn("Memory aid: " + ("on" if self.memory_aid else "off"), "memory",
                           cls="small active" if self.memory_aid else "small",
                           title="Show every card you have seen, kept up to date through swaps")
        if self.game not in MULTIPLAYER:
            toggles += btn(("Hide" if self.show_log else "Show") + " move log", "log", cls="small")
        toggles += btn("Restart", "new", cls="small")
        return (f'<nav class="tabs">{tabs}</nav>'
                f'<div class="options">{extra}<span class="spacer"></span>{toggles}</div>')

    def _scoreboard(self, v) -> str:
        s = v["score"]
        if self.game == "kuhn_poker":
            items = [("Hands", s["hands"]), ("Your chips", f'{s["human"]:+g}'),
                     ("Won", s["wins"]), ("Lost", s["losses"])]
        elif self.game == "blackjack":
            items = [("Hands", s["hands"]), ("You", f'{s["human"]:+g}'),
                     ("Agent, same shoe", f'{s["agent"]:+g}')]
        else:
            items = [("Games", s["hands"]), ("Your wins", s["wins"]),
                     ("Agent wins", s["losses"]),
                     ("Ties" if self.game == "cambio" else "Draws", s["draws"])]
        cells = "".join(f'<div><span class="k">{k}</span><span class="v">{esc(val)}</span></div>'
                        for k, val in items)
        return f'<div class="score">{cells}</div>'

    def _status(self, v, hint) -> str:
        if v["done"]:
            label = "Next game" if self.game in MULTIPLAYER else "Next hand"
            return (f'<div class="status done"><strong>{esc(v["result"]["text"])}</strong>'
                    f'{btn(label, "next", cls="primary")}</div>')
        if v["your_turn"]:
            val = f' <span class="muted">(agent\'s value estimate for you: {hint["value"]:+.2f})</span>' \
                if hint else ""
            return f'<div class="status yours">Your move.{val}</div>'
        if v.get("paused"):
            lt = v["last_turn"]
            what = f"won a trio of {lt['cards'][-1]['value']}s" if lt["outcome"] == "trio" \
                else "no match, the cards go back"
            whose = "Your" if lt["who"] == "You" else esc(lt["who"]) + "&rsquo;s"
            msg = f"{whose} turn is over: {what}."
            if self.auto_play:
                return f'<div class="status wait">{msg}</div>'
            return (f'<div class="status wait">{msg}'
                    f'{btn("Next", "agent", cls="primary", title="Shortcut: Space")}</div>')
        if self.auto_play:
            return f'<div class="status wait">{esc(v["to_act"])} is thinking…</div>'
        return (f'<div class="status wait">{esc(v["to_act"])} to act.'
                f'{btn("Next action", "agent", cls="primary", title="Shortcut: Space")}</div>')

    def _action_buttons(self, v, hint) -> str:
        probs = hint.get("probs", {}) if hint else {}
        out = []
        for a in v["actions"]:
            badge = f' <span class="pct">{100 * probs[a["id"]]:.0f}%</span>' if a["id"] in probs else ""
            out.append(btn(esc(a["label"]) + badge, "act", a["id"], "primary"))
        return f'<div class="actions">{"".join(out)}</div>' if out else ""

    # -- per game ---------------------------------------------------------------
    def _table_kuhn_poker(self, v, hint) -> str:
        you, ag = v["you"], v["agent"]
        return f"""
<div class="felt">
  <div class="seat"><h3>Agent</h3>{playing_card(ag["card"])}
    <div class="chips">{ag["chips_in"]} chip(s) in</div></div>
  <div class="pot">Pot: <strong>{v["pot"]}</strong></div>
  <div class="seat"><h3>You <span class="muted">({esc(you["position"])})</span></h3>
    {playing_card(you["card"])}<div class="chips">{you["chips_in"]} chip(s) in</div></div>
  {self._action_buttons(v, hint)}
</div>"""

    def _table_blackjack(self, v, hint) -> str:
        d, you = v["dealer"], v["you"]
        dtot = f' <span class="total">{esc(d["total"])}</span>' if d["total"] else ""
        agent = ""
        if "agent" in v:
            a = v["agent"]
            agent = f"""
  <div class="seat agentcopy"><h3>Agent with the same shoe <span class="total">{esc(a["total"])}</span></h3>
    <div class="cards">{"".join(playing_card(c) for c in a["cards"])}</div>
    <div class="muted">Agent: {esc(", ".join(a["moves"]))}</div></div>"""
        return f"""
<div class="felt">
  <div class="seat"><h3>Dealer{dtot}</h3><div class="cards">{"".join(playing_card(c) for c in d["cards"])}</div></div>
  <div class="seat"><h3>You <span class="total">{esc(you["total"])}</span></h3>
    <div class="cards">{"".join(playing_card(c) for c in you["cards"])}</div></div>
  {self._action_buttons(v, hint)}{agent}
</div>"""

    def _table_trio(self, v, hint) -> str:
        probs = hint.get("probs", {}) if hint else {}
        mine = v["your_turn"]

        def pct(a):
            return f'<span class="pct">{100 * probs[a]:.0f}%</span>' if a in probs else ""

        def ask(a, label):
            if not mine or a is None or a not in {x["id"] for x in v["actions"]}:
                return ""
            return btn(f"{label} {pct(a)}", "act", a, "ask")

        def player(p, me=False):
            cards = "".join(
                trio_card(c["value"], ("up" if c["revealed"] else "") + (" mine" if me else ""))
                for c in p["cards"]) or '<span class="muted">no cards</span>'
            trios = "".join(trio_card(t, "small up") for t in p["trios"]) or \
                '<span class="muted">none</span>'
            cls = "player" + (" active" if p["to_act"] else "") + (" me" if me else "")
            return f"""
<div class="{cls}">
  <div class="pname">{esc(p["name"])}{' <span class="turn">to act</span>' if p["to_act"] else ""}</div>
  <div class="hand">{ask(p["low_action"], "&#9664; lowest")}<div class="cards">{cards}</div>{ask(p["high_action"], "highest &#9654;")}</div>
  <div class="trios">Trios: {trios}</div>
</div>"""

        others = "".join(player(p) for p in v["players"][1:])
        mid = []
        for j, m in enumerate(v["middle"]):
            if m["state"] == "gone":
                mid.append('<div class="tcard gone"></div>')
            elif m["state"] == "revealed":
                mid.append(trio_card(m["value"], "up"))
            elif mine:
                a = m["action"]
                mid.append(f'<button class="tcard back clickable" data-cmd="act" data-arg="{a}" '
                           f'title="Flip middle card {j + 1}">{pct(a)}</button>')
            else:
                mid.append(trio_card(m["value"], "back-peek" if m["value"] else ""))
        cur = v["revealed_this_turn"]
        now = (f'<div class="now">This turn: {" ".join(trio_card(x, "small up") for x in cur)}</div>'
               if cur else "")
        last = ""
        lt = v.get("last_turn")
        if lt and v.get("paused"):                 # only while the finished turn is on show
            seq = ", ".join(f'{c["value"]} ({esc(c["from"])})' for c in lt["cards"])
            what = "won a trio" if lt["outcome"] == "trio" else "no match"
            last = f'<div class="last">Last turn: {esc(lt["who"])} revealed {seq}: <strong>{what}</strong></div>'
        return f"""
<div class="felt trio">
  <div class="others">{others}</div>
  <div class="middle"><div class="mlabel">Middle</div><div class="cards">{"".join(mid)}</div>{now}</div>
  {last}
  {player(v["players"][0], me=True)}
  <div class="muted small">Turn {v["turn_count"]} / {v["max_turns"]}</div>
</div>"""

    def _table_cambio(self, v, hint) -> str:
        probs = hint.get("probs", {}) if hint else {}
        clickable = {(a["seat"], a["slot"]): a for a in v["actions"] if "seat" in a}
        buttons = {a["id"]: a for a in v["actions"] if "seat" not in a}

        def pct(a):
            return f' <span class="pct">{100 * probs[a]:.0f}%</span>' if a in probs else ""

        def face(cj, value=None, extra="", action=None):
            """A card (None = face down); a button if `action` (an actions() item) is given."""
            cls = "card" + (" back" if cj is None else "") + \
                (" red" if cj and cj.get("red") else "") + (f" {extra}" if extra else "")
            inner = ""
            if cj is not None:
                rank = "&#127183;" if cj.get("joker") else esc(cj["rank"])
                suit = f'<span class="suit">{cj["suit"]}</span>' if "suit" in cj else ""
                val = f'<span class="cval">{value}</span>' if value is not None else ""
                inner = f'<span class="rank">{rank}</span>{suit}{val}'
            if action is None:
                return f'<div class="{cls}">{inner}</div>'
            return (f'<button class="{cls} clickable" data-cmd="act" data-arg="{action["id"]}" '
                    f'title="{esc(action["label"])}">{inner}{pct(action["id"])}</button>')

        def player(p, me=False):
            grid = "".join(face(c["card"], c["value"], c["shown"] or "",
                                clickable.get((p["seat"], s)))
                           for s, c in enumerate(p["cards"]))
            tags = ""
            if p["to_act"]:
                tags += ' <span class="turn">to act</span>'
            if p["caller"]:
                tags += ' <span class="turn caller">Cambio!</span>'
            total = ""
            if p["total"] is not None:
                total = f'<div class="ctotal{" win" if p["winner"] else ""}">Total: {p["total"]}</div>'
            cls = "player" + (" active" if p["to_act"] else "") + (" me" if me else "")
            return f"""
<div class="{cls}">
  <div class="pname">{esc(p["name"])}{tags}</div>
  <div class="cgrid">{grid}</div>{total}
</div>"""

        others = "".join(player(p) for p in v["players"][1:])
        piles = [f'<div class="pile"><div class="mlabel">Deck ({v["deck"]})</div>'
                 f'{face(None, action=buttons.get(0))}</div>']
        disc = face(v["discard"], action=buttons.get(1)) if v["discard"] else \
            '<div class="card gone"></div>'
        piles.append(f'<div class="pile"><div class="mlabel">Discard</div>{disc}</div>')
        if v["held"]:
            h = v["held"]
            piles.append(f'<div class="pile"><div class="mlabel">{esc(h["by"])} holding</div>'
                         f'{face(h["card"], extra="held")}</div>')
        btns = "".join(btn(esc(a["label"]) + pct(i), "act", i,
                           "primary" + (" cambio-call" if i == 2 else ""))
                       for i, a in buttons.items() if i not in (0, 1))
        prompt = f'<div class="prompt">{esc(v["prompt"])}</div>' if v["prompt"] else ""
        moves = ""
        if v["prev_turn"] or v["this_turn"]:
            moves = '<div class="moves">'
            for label, items in (("Previous turn", v["prev_turn"]), ("This turn", v["this_turn"])):
                if items:
                    lis = "".join(f"<li>{esc(x)}</li>" for x in items)
                    moves += f'<div><span class="muted">{label}</span><ul>{lis}</ul></div>'
            moves += "</div>"
        return f"""
<div class="felt cambio">
  <div class="others">{others}</div>
  <div class="middle cambio-mid">{"".join(piles)}</div>
  {moves}
  {player(v["players"][0], me=True)}
  {prompt}<div class="actions">{btns}</div>
  <div class="muted small">Turn {v["turn_count"]} / {v["max_turns"]}</div>
</div>"""

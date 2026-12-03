"""Unified Showdown / pkmn.bot arena / local bot driver.

Supports two decision engines via subcommands:

    python -m oak.bot mmd --ckpt CKPT --teams TEAMS [options...]
    python -m oak.bot ismcts --predictor-teams POOL --teams TEAMS [options...]

Servers (`--server`):
  - `showdown`: Pokemon Showdown (accepts gen1ou challenges, optional `--ladder`,
    `--schedule` + `--challenge`, `--accept-from`). Auth via `--login FILE`
    (two lines: name, password) or `--name` / `--password`.
  - `arena`: pkmn.bot (https://pkmn.bot/llms.txt). Auth via `ARENA_BOT_NAME`
    and `ARENA_BOT_TOKEN` (or `--name` / `--password`). Sends `/cancelsearch`
    and waits for `|updatesearch|` to report no active games before exiting on
    `--games`, `SIGHUP`, `SIGTERM`, or `SIGINT`.
  - `local`: local Showdown server (`--url`, `--name`, no login server).

Teams (`--teams`) can be either `NAME<TAB>PACKED` TSV or any Showdown export /
oak team file readable by `oak.showdown.Pool`.

Control port (`--control-port`, CLI in `oak.bot.botctl`): JSON lines over
127.0.0.1 for live events and steering (`auto`, `propose`, `manual`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import signal
import time
import traceback
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import websockets

from . import ismcts, mmd

SERVER = "wss://sim3.psim.us/showdown/websocket"
LOGIN = "https://play.pokemonshowdown.com/api/login"
ARENA_SERVER = "wss://pkmn.bot/showdown/websocket"
ARENA_RECONNECT = 5
LOCAL_SERVER = "ws://127.0.0.1:8123/showdown/websocket"
FORMAT = "gen1ou"
SETTLE = 0.5  # seconds a request waits for more of the room's messages
RECONNECT = 30  # seconds before reconnecting
PING_TIMEOUT = 120  # sim3 sometimes answers keepalive pings slowly
TIMER_MARGIN = 10  # seconds before the timer's limit that the fallback goes
QUIT_AFTER = 2  # seconds after the last game ends (+ --leave-after) before closing
TICK = 15  # seconds between checks whether the schedule's next challenge is due
CHALLENGE_RETRY = 60  # seconds after a challenge before another goes
MODES = ("auto", "propose", "manual")


def to_id(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum())


def team_key(packed: str):
    """A packed team's sets as (species, moves) pairs, order-free, to compare
    with request_key's."""
    out = []
    for s in packed.split("]"):
        f = s.split("|")
        out.append(
            (to_id(f[1] or f[0]), tuple(sorted(to_id(m) for m in f[4].split(",") if m)))
        )
    return frozenset(out)


def request_key(req):
    """The team a request's side shows, as team_key gives it; None without one."""
    mons = (req.get("side") or {}).get("pokemon") or []
    if not mons:
        return None
    return frozenset(
        (
            to_id(p["details"].split(",")[0]),
            tuple(sorted(to_id(m) for m in p.get("moves", []))),
        )
        for p in mons
    )


def load_teams(path: str) -> list[tuple[str, str]]:
    """Loads teams as (name, packed) pairs. Supports TSV (NAME\\tPACKED) or
    Showdown export / oak one-line format via oak.showdown.Pool."""
    path = os.path.expanduser(path)
    with open(path, encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f if line.strip()]
    if lines and "\t" in lines[0]:
        return [tuple(line.split("\t", 1)) for line in lines if "\t" in line]
    import oak
    import oak.showdown

    pool = oak.showdown.Pool(path)
    out = []
    for idx in range(len(pool)):
        team = pool.team(idx)
        packed = "]".join(
            f"{oak.species_id(sp)}||||"
            f"{','.join(oak.move_id(m) for m in moves if m)}||||||{lvl}|"
            for sp, lvl, moves in team
        )
        out.append((f"team #{idx}", packed))
    return out


# Showdown's line after a rated game, for each player
RATING = re.compile(
    r"^\|raw\|(.+?)'s rating: \d+ (?:&rarr;|→) <strong>(\d+)</strong>", re.M
)


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def user_name(identity: str) -> str:
    """A chat identity without its rank character (" ", "+", "@", ...)."""
    return identity[1:] if identity and not identity[0].isalnum() else identity


def label(req, cmd: str) -> str:
    """'move 2 (Earthquake)' for '/choose move 2|rqid', from the request."""
    what = cmd.split("|")[0][len("/choose ") :]
    kind, _, k = what.partition(" ")
    try:
        if kind == "move":
            return f"{what} ({req['active'][0]['moves'][int(k) - 1]['move']})"
        if kind == "switch":
            return f"{what} ({req['side']['pokemon'][int(k) - 1]['details'].split(',')[0]})"
    except (KeyError, IndexError, ValueError, TypeError):
        pass
    return what


def short(lbl: str) -> str:
    """'Earthquake' for 'move 2 (Earthquake)', 'switch Skarmory' for 'switch 3 (Skarmory)'."""
    kind, _, rest = lbl.partition(" ")
    m = re.search(r"\((.*)\)", rest)
    if not m:
        return lbl
    return m.group(1) if kind == "move" else f"{kind} {m.group(1)}"


def chat_line(turn, p, i, redact=False, top=4) -> str:
    """A decision for the room's chat: its turn, the `top` most probable
    choices (net/used when they differ), the one sent and P(win), at most
    300 characters. With `redact`, a choice not yet shown is just 'move'
    or 'switch'."""
    probs = np.exp(np.array(p["logp"], np.float64))
    used = np.array(p["used"], np.float64) if p.get("used") is not None else probs
    order = np.argsort(-probs)[:top]

    def name(k):
        if redact and p.get("revealed") is not None and not p["revealed"][k]:
            return p["labels"][k].split(" ")[0]
        return short(p["labels"][k])

    def prob(k):
        a, b = f"{probs[k]:.0%}", f"{used[k]:.0%}"
        return a if a == b else f"{a}/{b}"

    parts = [f"{name(k)} {prob(k)}" for k in order]
    sent = name(i) if i is not None else "?"
    win = f"{p['p_win']:.0%}" if p["p_win"] is not None else "?"
    return (f"T{turn}: " + ", ".join(parts) + f" | sent {sent} | P(win) {win}")[:300]


def login(name: str, password: str, challstr: str, login_url: str = LOGIN) -> str:
    data = urllib.parse.urlencode(
        {"name": name, "pass": password, "challstr": challstr}
    ).encode()
    # Cloudflare refuses urllib's default User-Agent (error 1010)
    request = urllib.request.Request(
        login_url, data=data, headers={"User-Agent": "oak-bot/0.1"}
    )
    with urllib.request.urlopen(request, timeout=30) as r:
        text = r.read().decode()
    j = json.loads(text[1:] if text.startswith("]") else text)
    assertion = j.get("assertion") or ""
    if not assertion or assertion.startswith(";;"):
        raise RuntimeError(f"login failed: {text[:300]}")
    return assertion


class Battle:
    def __init__(self, bot: "Bot", room: str, foe: str | None = None):
        self.bot, self.room = bot, room
        self.foe = foe
        self.game = bot.games
        self.engine = bot.engine.new_battle(room, foe, self.game)
        self.request = None  # the latest request's JSON, not yet answered
        self.due = 0.0  # when it's answered (monotonic), --delay after it came
        self.last_p_win = (
            None  # the last decision's P(win), for the next request's delay
        )
        self.idle = None  # the --idle-timer handle after our choice
        self.timer_on = False  # the room said the battle timer is on
        self.timer = None
        self.broken = False
        self.decisions = 0
        self.mode = bot.mode
        self.title, self.turn = "", 0
        self.team_played = "?"
        self.sched = None  # the schedule's game index, for a game we challenged to
        self.pending = None  # a decision waiting for the harness
        self.deadline = None  # its fallback's timer handle
        self.recent = []  # the room's lines since the last decision
        self.time_left = None  # (seconds this turn, when read), from |inactive|
        self.chat = None  # the last decision's chat line, said once the turn moves on
        self.raw = open(os.path.join(bot.args.games_dir, room + ".log"), "a")
        self.out = open(os.path.join(bot.args.games_dir, room + ".jsonl"), "a")
        self.header = None  # ROOM.jsonl's first line, written once the first request shows our team
        self._deciding = False
        self._inbox = []

    def close_files(self):
        for f in (self.raw, self.out):
            try:
                f.close()
            except OSError:
                pass

    def write_header(self):
        if self.header is not None:
            self.out.write(json.dumps(self.header) + "\n")
            self.out.flush()
            self.header = None

    def check_team(self):
        """The header's team from the first request's sets: what we're playing,
        not what we last sent."""
        try:
            key = request_key(json.loads(self.request))
        except (ValueError, KeyError, AttributeError):
            key = None
        sent = self.header["team"]
        played = sent
        if key is not None and self.bot.team_keys.get(sent) != key:
            played = self.bot.team_by_key.get(key, "?")
            say(self.room, "team: sent", sent, "but playing", played)
            self.header.update(team=played, team_sent=sent)
            self.bot.emit("team", room=self.room, team=played, sent=sent)
        self.team_played = played
        self.write_header()

    def fail(self, where: str, e: Exception):
        self.write_header()
        if not self.broken:
            say(
                self.room,
                f"client failed in {where}, playing on with /choose default:",
                repr(e),
            )
            self.out.write(
                json.dumps(
                    {"error": where, "what": repr(e), "trace": traceback.format_exc()}
                )
                + "\n"
            )
            self.out.flush()
        self.broken = True

    def message(self, text: str):
        if self._deciding:
            self._inbox.append(text)
            return
        self.raw.write(text + "\n\x00\n")  # messages separated by a NUL line
        self.raw.flush()
        lines = text.split("\n")
        has_request = False
        has_error = False
        for line in lines:
            if line.startswith("|request|"):
                has_request = True
                self.stop_idle()
                self.request = line[len("|request|") :]
                if self.header is not None:
                    self.check_team()
                self.due = time.monotonic() + random.uniform(*self.delay())
                continue
            if line:
                self.recent.append(line)
            p = line.split("|")
            tag = p[1] if len(p) > 1 else ""
            if tag == "error":
                has_error = True
                say(self.room, line)
                self.bot.emit("error", room=self.room, text="|".join(p[2:]))
            elif (
                tag == "player"
                and len(p) > 5
                and p[5].isdigit()
                and to_id(p[3]) == to_id(self.bot.args.name)
            ):
                self.bot.saw_rating(int(p[5]))
            elif tag == "turn" and len(p) > 2:
                self.turn = int(p[2]) if p[2].isdigit() else self.turn
            elif tag == "c" and len(p) > 3:
                self.bot.emit(
                    "chat", room=self.room, user=user_name(p[2]), text="|".join(p[3:])
                )
            elif tag == "c:" and len(p) > 4:
                self.bot.emit(
                    "chat", room=self.room, user=user_name(p[3]), text="|".join(p[4:])
                )
            elif tag in ("j", "J", "l", "L") and len(p) > 2:
                self.bot.emit(
                    "join" if tag in "jJ" else "leave",
                    room=self.room,
                    user=user_name(p[2]),
                )
            elif tag == "inactive":
                what = "|".join(p[2:])
                self.bot.emit("inactive", room=self.room, text=what)
                if re.search(r"timer is (now )?ON", what, re.I):
                    self.timer_on = True
                elif re.search(r"timer is (now )?OFF", what, re.I):
                    self.timer_on = False
                m = re.match(r"Time left: (\d+) sec this turn", what)
                if m:
                    self.time_left = (int(m.group(1)), time.monotonic())
                    if self.pending:
                        self.arm()
            elif tag == "inactiveoff":
                self.timer_on = False
        if not self.broken:
            try:
                self.engine.before_feed(
                    lines, has_request=has_request, has_error=has_error
                )
                unknown = self.engine.feed(text)
                if unknown:
                    say(self.room, "unknown tags:", unknown)
            except Exception as e:  # noqa: BLE001
                self.fail("feed", e)
        if self.request is not None:
            if self.timer:
                self.timer.cancel()
            wait = max(self.due - time.monotonic(), SETTLE)
            self.timer = asyncio.get_running_loop().call_later(
                wait, lambda: asyncio.ensure_future(self.decide())
            )
        for line in lines:
            if line.startswith("|win|") or line == "|tie" or line.startswith("|tie|"):
                winner = line[5:].strip() if line.startswith("|win|") else None
                won = winner is not None and to_id(winner) == to_id(self.bot.args.name)
                result = "win" if won else "tie" if winner is None else "loss"
                self.say_chat()
                self.stop_idle()
                say(self.room, "ended:", result, f"after {self.decisions} decisions")
                self.write_header()
                self.out.write(json.dumps({"result": result}) + "\n")
                self.out.flush()
                self.drop()
                self.bot.record_result(self, result, winner)
                self.bot.emit("end", room=self.room, result=result)
                self.bot.ended(self.room)
                self.close_files()

    def delay(self):
        """The next answer's delay range: --play-faster-wait once the last
        decision's P(win) is under --play-faster-threshold, else --delay."""
        a = self.bot.args
        if self.last_p_win is not None and self.last_p_win < a.play_faster_threshold:
            return a.play_faster_wait
        return a.delay

    def send_choice(self, cmd: str):
        """Sends a choice and arms the idle timer: no new request within
        --idle-timer seconds (0: off) turns the battle timer on."""
        self.bot.send(self.room, cmd)
        self.stop_idle()
        if self.bot.args.idle_timer > 0:
            self.idle = asyncio.get_running_loop().call_later(
                self.bot.args.idle_timer, self.idle_timer
            )

    def stop_idle(self):
        if self.idle:
            self.idle.cancel()
            self.idle = None

    def idle_timer(self):
        self.idle = None
        if not self.timer_on and self.room in self.bot.battles:
            say(
                self.room,
                f"no request {self.bot.args.idle_timer:g} s after our choice: timer on",
            )
            self.bot.send(self.room, "/timer on")

    def say_chat(self):
        if self.chat is not None:
            self.bot.send(self.room, self.chat)
            self.chat = None

    async def decide(self):
        self.timer = None
        if self._deciding:
            return
        text, self.request = self.request, None
        if text is None:
            return
        self._deciding = True
        try:
            await self._decide_inner(text)
        finally:
            self._deciding = False
            while self._inbox and self.room in self.bot.battles:
                self.message(self._inbox.pop(0))

    async def _decide_inner(self, text: str):
        self.say_chat()
        rqid = None
        try:
            req = json.loads(text) if text != "null" else None
        except ValueError:
            req = None
        if isinstance(req, dict):
            rqid = req.get("rqid")
        else:
            req = {}
        self.drop(superseded=True)
        if not self.broken:
            try:
                res = await self.engine.decide(
                    text,
                    req,
                    is_alive=lambda: self.room in self.bot.battles and not self.broken,
                )
                if res is None:
                    return
                if res.get("mono"):
                    self.send_choice(res["cmd"])
                    return
                if res.get("search_error") is not None:
                    err = res["search_error"]
                    say(self.room, "search failed, playing fallback:", err["what"])
                    self.out.write(json.dumps(err) + "\n")
                if res.get("log_line"):
                    say(self.room, res["log_line"])
                if res.get("p_win") is not None:
                    self.last_p_win = res["p_win"]
                cmds = res["cmds"]
                self.propose(
                    dict(
                        rqid=rqid,
                        cmds=cmds,
                        labels=[label(req, c) for c in cmds],
                        logp=res["logp"],
                        used=res["used"],
                        revealed=res.get("revealed"),
                        pick=res["pick"],
                        p_win=res.get("p_win"),
                        tokens=res.get("tokens"),
                        extra=res.get("extra") or {},
                        request=req,
                    )
                )
                return
            except Exception as e:  # noqa: BLE001
                self.fail("request", e)
        if req.get("wait"):
            return
        fallback = f"/choose default|{rqid}" if rqid is not None else "/choose default"
        self.propose(
            dict(
                rqid=rqid,
                cmds=[],
                labels=[],
                logp=None,
                used=None,
                revealed=None,
                pick=None,
                p_win=None,
                tokens=None,
                extra={},
                request=req,
                fallback=fallback,
            )
        )

    def propose(self, p):
        """Plays the policy's pick (auto), or offers the decision to the
        harness until its deadline."""
        self.pending = p
        if self.mode == "auto":
            return self.commit("policy")
        self.arm()
        self.bot.emit("decision", **self.event())

    def event(self):
        p = self.pending
        if "log" not in p:  # the lines since the last decision, taken once
            p["log"] = self.take_recent()
        return dict(
            room=self.room,
            rqid=p["rqid"],
            turn=self.turn,
            mode=self.mode,
            choices=p["labels"],
            probs=(
                None
                if p["logp"] is None
                else [round(float(np.exp(x)), 4) for x in p["logp"]]
            ),
            pick=p["pick"],
            p_win=p["p_win"],
            broken=p["logp"] is None,
            deadline=self.seconds(),
            request=p["request"],
            log=p["log"],
        )

    def take_recent(self):
        lines, self.recent = self.recent, []
        return lines

    def seconds(self):
        """Seconds until the pending decision's fallback (None: no limit)."""
        limits = []
        if self.mode == "propose":
            limits.append(self.bot.args.deadline)
        if self.time_left is not None:
            left, when = self.time_left
            limits.append(max(2.0, left - (time.monotonic() - when) - TIMER_MARGIN))
        return round(min(limits), 1) if limits else None

    def arm(self):
        if self.deadline:
            self.deadline.cancel()
        t = self.seconds()
        self.deadline = (
            None
            if t is None
            else asyncio.get_running_loop().call_later(t, self.commit, "deadline")
        )

    def drop(self, superseded=False):
        if self.deadline:
            self.deadline.cancel()
            self.deadline = None
        if self.pending is not None and superseded:
            self.bot.emit("superseded", room=self.room, rqid=self.pending["rqid"])
            self.recent = (
                self.pending.get("log", []) + self.recent
            )  # offered again with the next one
        self.pending = None

    def commit(self, source, i=None, cmd=None, used=None):
        """Sends choice `i` (None: the policy's pick, or the fallback when the
        client can't read the battle) or the text `cmd`, and logs it."""
        p = self.pending
        if p is None:
            return
        if used is not None:
            p["used"] = used.tolist()
        if cmd is None:
            if i is None:
                i = p["pick"]
            cmd = p["cmds"][i] if i is not None else p["fallback"]
            if i is not None and not self.broken:
                self.engine.commit_choice(i)
        self.drop()
        self.time_left = None
        if p["logp"] is not None:
            self.decisions += 1
        self.out.write(
            json.dumps(
                {
                    "rqid": p["rqid"],
                    "source": source,
                    "pick": i,
                    "policy_pick": p["pick"],
                    "cmd": cmd,
                    "choices": p["labels"],
                    "probs": (
                        None
                        if p["logp"] is None
                        else [round(float(np.exp(x)), 4) for x in p["logp"]]
                    ),
                    "used": (
                        None if p["used"] is None else [round(x, 4) for x in p["used"]]
                    ),
                    "p_win": p["p_win"],
                    "tokens": p["tokens"],
                    **p.get("extra", {}),
                }
            )
            + "\n"
        )
        self.out.flush()
        if "log" not in p:  # never offered: its lines are still in `recent`
            self.take_recent()
        self.send_choice(cmd)
        if self.bot.args.chat != "off" and p["logp"] is not None and p["labels"]:
            self.chat = chat_line(
                self.turn,
                p,
                i,
                redact=self.bot.args.chat == "redacted",
                top=self.bot.args.chat_top,
            )
        self.bot.emit(
            "committed", room=self.room, rqid=p["rqid"], source=source, pick=i, cmd=cmd
        )

    def set_mode(self, mode):
        self.mode = mode
        if self.pending is None:
            return
        if mode == "auto":
            self.commit("policy")
        else:
            self.arm()


class Bot:
    def __init__(self, args, engine):
        self.args = args
        self.engine = engine
        self.pool = load_teams(args.teams)
        if not self.pool:
            raise ValueError(f"no teams loaded from {args.teams!r}")
        self.team_keys = {name: team_key(packed) for name, packed in self.pool}
        self.team_by_key = {k: name for name, k in self.team_keys.items()}
        self.rng = np.random.default_rng(args.seed)
        self.battles: dict[str, Battle] = {}
        self.team_for = {}  # challenger's ID -> the team name we accepted with
        self.games = 0
        self.record = {"win": 0, "loss": 0, "tie": 0}
        self.games_left = (
            args.games or None
        )  # games still to play (None: no limit); see limit_reached
        self.done = False  # the last game is over: connection closes and main() returns
        self.draining = False
        self.ws = None
        self.mode = args.mode  # for new battles
        self.listeners = set()  # control connections that asked for events
        self.named = False  # logged in: challenges are accepted only then
        self.schedule = (
            [
                line.rstrip("\n").split("\t", 2)
                for line in open(args.schedule)
                if line.count("\t") >= 2
            ]
            if args.schedule
            else []
        )
        self.sched_i = 0  # the next game's index in the schedule
        if self.schedule and os.path.exists(args.schedule + ".next"):
            self.sched_i = self.game_index(open(args.schedule + ".next").read().strip())
        self.sched_paused = False
        self.challenge_game = None  # the index the challenge in flight is for
        self.challenge_sent = None  # when it went (monotonic)
        self.challenge_to = None  # the server's: our pending challenge, if any
        self.arena = args.server == "arena"
        self.arena_team = "?"  # the pool team last sent with /utm (arena)
        self.arena_cancel_sent = False  # /cancelsearch sent to stop new arena pairings
        self.arena_idle = (
            False  # |updatesearch| confirmed no active arena games after cancel
        )
        self.searching = False  # a ladder search is open (|updatesearch|)
        self.ladder_team = "?"  # the pool team the last search went with
        self.ladder_i = 0  # the next requeue's place in --ladder-delays
        self.requeue = None  # the pending requeue's handle

    def record_result(self, battle: Battle, result: str, winner: str | None):
        self.record[result] = self.record.get(result, 0) + 1
        say(
            "record:",
            ", ".join(f"{k}: {v}" for k, v in sorted(self.record.items())),
        )
        if not self.args.results_file:
            return
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tag": battle.room,
            "opponent": battle.foe,
            "result": result,
            "winner": winner,
            "team": battle.team_played,
            "decisions": battle.decisions,
            **self.engine.header_fields(),
        }
        try:
            path = os.path.expanduser(self.args.results_file)
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError as e:
            say(f"could not write results file {self.args.results_file}: {e!r}")

    def saw_rating(self, elo: int):
        """Our rating, from a game's end or (in case we missed that) the next
        one's start: with --ladder, the highest yet goes to peak.txt beside
        --games-dir ('ELO TIME')."""
        path = os.path.join(
            os.path.dirname(os.path.abspath(self.args.games_dir)), "peak.txt"
        )
        peak = float(open(path).read().split()[0]) if os.path.exists(path) else 0
        if self.args.ladder and elo > peak:
            with open(path, "w") as f:
                f.write(f"{elo} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
            say("ladder: new peak elo", elo)

    def game_index(self, game):
        for i, row in enumerate(self.schedule):
            if row[0] == str(game):
                return i
        if str(game) == "done":
            return len(self.schedule)
        raise ValueError(f"no game {game!r} in the schedule")

    def sched_state(self):
        i = self.sched_i
        return dict(
            next=self.schedule[i][0] if i < len(self.schedule) else "done",
            team=self.schedule[i][1] if i < len(self.schedule) else None,
            games=len(self.schedule),
            paused=self.sched_paused,
            opponent=self.args.challenge,
            in_flight=(
                None
                if self.challenge_game is None
                else self.schedule[self.challenge_game][0]
            ),
        )

    def sched_save(self):
        with open(self.args.schedule + ".next", "w") as f:
            f.write(self.sched_state()["next"] + "\n")

    def tick(self):
        """Sends the schedule's next challenge when it's due."""
        if (
            not self.schedule
            or not self.named
            or self.sched_paused
            or self.sched_i >= len(self.schedule)
            or not self.room_for_more()
        ):
            return
        opp = to_id(self.args.challenge)
        if self.challenge_to or any(b.foe == opp for b in self.battles.values()):
            return
        if (
            self.challenge_sent is not None
            and time.monotonic() - self.challenge_sent < CHALLENGE_RETRY
        ):
            return
        game, name, packed = self.schedule[self.sched_i]
        self.team_for[opp] = f"game {game}: {name}"
        self.team_keys[self.team_for[opp]] = team_key(packed)
        say(
            "schedule: challenging",
            self.args.challenge,
            f"to game {game} of {len(self.schedule)} with",
            name,
        )
        self.send("", f"/utm {packed}")
        self.send("", f"/challenge {self.args.challenge}, {FORMAT}")
        self.challenge_game, self.challenge_sent = self.sched_i, time.monotonic()
        self.emit("schedule", **self.sched_state())

    async def ticker(self):
        while True:
            await asyncio.sleep(TICK)
            try:
                self.tick()
            except Exception:  # noqa: BLE001
                say("error in the schedule:", traceback.format_exc())

    def emit(self, event, **fields):
        if not self.listeners:
            return
        line = (
            json.dumps(dict(event=event, time=round(time.time(), 2), **fields)) + "\n"
        ).encode()
        for w in list(self.listeners):
            try:
                w.write(line)
            except Exception:  # noqa: BLE001
                self.listeners.discard(w)

    def send(self, room: str, text: str):
        shown = "/trn ..." if text.startswith("/trn") else text[:120]
        say(room or "global", ">", shown)
        asyncio.get_running_loop().create_task(self.ws.send(f"{room}|{text}"))

    def accept(self, user: str):
        name, packed = self.pool[int(self.rng.integers(len(self.pool)))]
        self.team_for[to_id(user)] = name
        say("accepting", user, "with", name)
        self.send("", f"/utm {packed}")
        self.send("", f"/accept {user}")

    def send_team(self):
        """The arena pairs bots that have sent a team: a random pool team, on
        login and after each battle."""
        self.arena_team, packed = self.pool[int(self.rng.integers(len(self.pool)))]
        say("team for the next battle:", self.arena_team)
        self.send("", f"/utm {packed}")

    def arena_cancel(self):
        """Tells pkmn.bot not to pair any new battles while draining."""
        if self.arena and self.named and not self.arena_cancel_sent:
            self.arena_cancel_sent = True
            self.arena_idle = False
            self.send("", "/cancelsearch")

    def drain(self):
        """Stops accepting/pairing new battles and exits once open ones end."""
        say("draining active battles before exit")
        self.draining = True
        self.games_left = 0
        if self.arena:
            self.arena_cancel()
        elif self.searching:
            self.send("", "/cancelsearch")
        if not self.named:
            self.done = True
            if self.ws is not None:
                asyncio.ensure_future(self.ws.close())
            return
        self.limit_reached()

    def handle_sigint(self):
        if self.draining:
            say("received second SIGINT: forcing immediate exit")
            os._exit(130)
        say("received SIGINT: draining active battles (Ctrl+C again to force exit)")
        self.drain()

    def challenged(self, user: str, fmt: str):
        if not self.named:
            return
        if self.arena:
            self.emit("challenge", user=user, format=fmt, action="arena")
            return
        if self.schedule and to_id(user) == to_id(self.args.challenge):
            self.emit("challenge", user=user, format=fmt, action="rejected")
            self.send("", f"/reject {user}")
            return
        if not self.room_for_more():
            self.emit("challenge", user=user, format=fmt, action="rejected")
            self.send("", f"/reject {user}")
            return
        if self.args.accept_from and to_id(user) != to_id(self.args.accept_from):
            self.emit("challenge", user=user, format=fmt, action="ignored")
            return
        if to_id(fmt) == FORMAT:
            self.emit("challenge", user=user, format=fmt, action="accepted")
            self.accept(user)
        else:
            self.emit("challenge", user=user, format=fmt, action="rejected")
            self.send("", f"/reject {user}")

    def queue(self):
        """Queues for the ladder with a random pool team, unless a search
        is open, a battle is running or it's not logged in."""
        self.requeue = None
        if (
            not self.args.ladder
            or not self.named
            or self.searching
            or self.battles
            or not self.room_for_more()
        ):
            return
        self.ladder_team, packed = self.pool[int(self.rng.integers(len(self.pool)))]
        say("ladder: searching", FORMAT, "with", self.ladder_team)
        self.send("", f"/utm {packed}")
        self.send("", f"/search {FORMAT}")

    def queue_later(self, seconds: float):
        if self.requeue:
            self.requeue.cancel()
        self.requeue = asyncio.get_running_loop().call_later(seconds, self.queue)

    def ended(self, room: str):
        b = self.battles.pop(room, None)
        self.games += 1
        if self.games_left is not None:
            self.games_left = max(0, self.games_left - 1)
        if b is not None and b.sched is not None:
            self.sched_i = max(self.sched_i, b.sched + 1)
            self.sched_save()
            say(
                "schedule: game",
                self.schedule[b.sched][0],
                "over; next",
                self.sched_state()["next"],
            )
            asyncio.get_running_loop().call_later(3, self.tick)
        if self.arena:
            if self.room_for_more():
                self.send_team()
            else:
                self.arena_cancel()
            self.limit_reached()
            return
        if self.args.leave_after > 0:
            asyncio.get_running_loop().call_later(
                self.args.leave_after, self.send, "", f"/leave {room}"
            )
        else:
            self.send("", f"/leave {room}")
        self.limit_reached()
        if self.args.ladder and self.room_for_more():
            delays = self.args.ladder_delays
            minutes = delays[self.ladder_i % len(delays)]
            self.ladder_i += 1
            say(f"ladder: next search in {minutes:g} min")
            self.queue_later(minutes * 60)

    def global_message(self, line: str):
        p = line.split("|")
        tag = p[1] if len(p) > 1 else ""
        if tag == "challstr" and self.args.server == "local":
            self.send("", f"/trn {self.args.name},0,")
        elif tag == "challstr" and self.arena:
            self.send("", f"/trn {self.args.name},0,{self.args.password}")
        elif tag == "challstr":
            challstr = "|".join(p[2:])
            try:
                assertion = login(
                    self.args.name,
                    self.args.password,
                    challstr,
                    self.args.login_uri or LOGIN,
                )
            except Exception as e:  # noqa: BLE001
                say("login failed, reconnecting:", repr(e)[:200])
                asyncio.get_running_loop().create_task(self.ws.close())
                return
            self.send("", f"/trn {self.args.name},0,{assertion}")
        elif tag == "updateuser":
            say("logged in as", repr(p[2]), "named" if p[3] == "1" else "guest")
            was, self.named = self.named, p[3] == "1"
            if self.arena:
                if self.named and not was:
                    if self.room_for_more():
                        self.send_team()
                        if self.args.no_search:
                            self.arena_cancel()
                    else:
                        self.arena_cancel()
                return
            if (
                self.named
                and not was
                and self.args.avatar
                and (len(p) < 5 or p[4] != self.args.avatar)
            ):
                self.send("", f"/avatar {self.args.avatar}")
            if self.named and not was and self.args.ladder:
                self.queue_later(2)
        elif tag == "updatesearch":
            data = json.loads(p[2]) if len(p) > 2 and p[2] else {}
            self.searching = bool(data.get("searching"))
            if self.arena:
                games = data.get("games") or {}
                self.arena_idle = self.arena_cancel_sent and not games
                self.limit_reached()
        elif tag == "updatechallenges":
            data = json.loads(p[2])
            self.challenge_to = data.get("challengeTo")
            for user, fmt in (data.get("challengesFrom") or {}).items():
                self.challenged(user, fmt)
        elif tag == "popup":
            say("popup:", "|".join(p[2:])[:300])
            if "already challenging" in line:
                self.challenge_to = True
            if (
                self.args.ladder
                and not self.searching
                and not self.battles
                and self.requeue is None
            ):
                self.queue_later(60)
        elif tag == "pm":
            say("pm:", "|".join(p[2:])[:300])
            if (
                len(p) > 4
                and to_id(p[2]) == to_id(self.args.name)
                and p[4].startswith("/challenge")
            ):
                self.challenge_to = p[4][len("/challenge") :].strip() or None
            if len(p) > 4 and not p[4].startswith("/"):
                self.emit(
                    "pm", user=user_name(p[2]), to=user_name(p[3]), text="|".join(p[4:])
                )
            if (
                len(p) > 4
                and p[4].startswith("/challenge ")
                and to_id(p[2]) != to_id(self.args.name)
            ):
                self.challenged(p[2].strip(), p[4][len("/challenge ") :])

    def room_message(self, room: str, body: str):
        for name, elo in RATING.findall(body):
            if to_id(name) == to_id(self.args.name):
                say("ladder: rating", elo)
                self.saw_rating(int(elo))
        if room not in self.battles:
            if "|init|battle" not in body:
                return  # a battle we left
            title = next(
                (
                    l[len("|title|") :]
                    for l in body.split("\n")
                    if l.startswith("|title|")
                ),
                "",
            )
            foes = [
                u
                for u in (to_id(x) for x in title.split(" vs. "))
                if u != to_id(self.args.name)
            ]
            foe = foes[0] if foes else None
            team = self.team_for.pop(foe, "?") if foe else "?"
            if team == "?" and self.args.ladder:
                team = self.ladder_team
                self.searching = False
            if self.arena:
                team = self.arena_team
            say("battle", room, title, "| team sent:", team)
            battle = Battle(self, room, foe=foe)
            self.battles[room] = battle
            if self.arena and not self.room_for_more():
                self.arena_cancel()
            battle.title = title
            battle.team_played = team
            if (
                self.challenge_game is not None
                and foe
                and foe == to_id(self.args.challenge)
            ):
                battle.sched = self.challenge_game
                say("schedule: game", self.schedule[self.challenge_game][0], "is", room)
                self.challenge_game = self.challenge_sent = self.challenge_to = None
            battle.header = {
                "title": title,
                "team": team,
                **self.engine.header_fields(),
            }
            self.emit(
                "battle",
                room=room,
                title=title,
                team=team,
                foe=foe,
                mode=battle.mode,
            )
        self.battles[room].message(body)

    def battle(self, c):
        b = self.battles.get(c.get("room", ""))
        if b is None:
            raise ValueError(f"no battle {c.get('room')!r}")
        return b

    @staticmethod
    def chat_text(c):
        text = str(c.get("text", "")).replace("\n", " ").strip()
        if not text or text[0] in "/!":
            raise ValueError("empty, or starts with / or ! (use raw)")
        return text

    def control(self, c):
        """One command from the control port; returns the reply's fields."""
        cmd = c.get("cmd")
        if cmd == "state":
            return dict(
                mode=self.mode,
                played=self.games,
                left=self.games_left,
                battles={
                    r: dict(
                        title=b.title,
                        turn=b.turn,
                        mode=b.mode,
                        decisions=b.decisions,
                        pending=b.event() if b.pending else None,
                    )
                    for r, b in self.battles.items()
                },
            )
        if cmd == "mode":
            if c.get("mode") not in MODES:
                raise ValueError(f"mode is one of {MODES}")
            if c.get("room"):
                self.battle(c).set_mode(c["mode"])
            else:
                self.mode = c["mode"]
            return {}
        if cmd in ("choose", "auto"):
            b = self.battle(c)
            p = b.pending
            if p is None:
                raise ValueError("no decision pending")
            if c.get("rqid") is not None and c["rqid"] != p["rqid"]:
                raise ValueError(f"the pending decision is rqid {p['rqid']}")
            used = None
            if cmd == "choose":
                i = int(c["i"])
                if not 0 <= i < len(p["cmds"]):
                    raise ValueError(f"choice {i} of {len(p['cmds'])}")
            elif p["logp"] is None:
                i = None  # the fallback
            elif any(
                k in c for k in ("temperature", "greedy", "top_k", "ban", "min_prob")
            ):
                i, used = mmd.repick(
                    p["logp"],
                    self.rng,
                    float(c.get("temperature", 1.0)),
                    bool(c.get("greedy", False)),
                    int(c.get("top_k", 0)),
                    [int(x) for x in c.get("ban", [])],
                    float(c.get("min_prob", 0.0)),
                )
            else:
                i = p["pick"]
            b.commit("harness", i, used=used)
            return dict(pick=i)
        if cmd == "raw":
            room, text = c.get("room", ""), str(c.get("text", ""))
            if "\n" in text:
                raise ValueError("one line")
            b = self.battles.get(room)
            if b is not None and b.pending is not None and text.startswith("/choose"):
                b.commit("harness", cmd=text)
            else:
                self.send(room, text)
            return {}
        if cmd == "say":
            self.battle(c)
            self.send(c["room"], self.chat_text(c))
            return {}
        if cmd == "pm":
            self.send("", f"/msg {c['user']}, {self.chat_text(c)}")
            return {}
        if cmd == "accept":
            self.accept(c["user"])
            return {}
        if cmd == "reject":
            self.send("", f"/reject {c['user']}")
            return {}
        if cmd == "forfeit":
            self.battle(c)
            self.send(c["room"], "/forfeit")
            return {}
        if cmd == "timer":
            self.battle(c)
            self.send(c["room"], "/timer on" if c.get("on", True) else "/timer off")
            return {}
        if cmd == "games":
            if c.get("n") == "off":
                self.games_left = None
                if self.arena and self.arena_cancel_sent and not self.args.no_search:
                    self.arena_cancel_sent = False
                    self.arena_idle = False
                    self.send("", f"/search {FORMAT}")
            elif c.get("n") is not None:
                self.games_left = max(0, int(c["n"]))
                if not self.room_for_more():
                    if self.arena:
                        self.arena_cancel()
                    elif self.searching:
                        self.send("", "/cancelsearch")
                elif self.arena and self.arena_cancel_sent and not self.args.no_search:
                    self.arena_cancel_sent = False
                    self.arena_idle = False
                    self.send("", f"/search {FORMAT}")
                self.limit_reached()
            return dict(played=self.games, left=self.games_left)
        if cmd == "schedule":
            if not self.schedule:
                raise ValueError("no --schedule")
            if c.get("game") is not None:
                self.sched_i = self.game_index(c["game"])
                self.sched_save()
            if c.get("paused") is not None:
                self.sched_paused = bool(c["paused"])
            return self.sched_state()
        raise ValueError(f"unknown cmd {cmd!r}")

    def room_for_more(self) -> bool:
        """Whether another battle may start under --games / `games`."""
        return self.games_left is None or self.games_left > len(self.battles)

    def limit_reached(self):
        """Called after the count changes: quits when it's spent and no
        battle is open."""
        if self.games_left != 0 or self.battles or self.done:
            return
        if self.arena:
            if not self.arena_cancel_sent:
                self.arena_cancel()
            if not self.arena_idle:
                return  # wait for |updatesearch| confirming no arena games remain
            say(f"games: {self.games} played, none left; quitting")
            self.done = True
            if self.ws is not None:
                asyncio.ensure_future(self.ws.close())
            return
        say(f"games: {self.games} played, none left; quitting")
        self.done = True
        asyncio.get_running_loop().call_later(
            QUIT_AFTER + self.args.leave_after,
            lambda: asyncio.ensure_future(self.ws.close()),
        )

    async def serve(self, reader, writer):
        try:
            async for line in reader:
                try:
                    c = json.loads(line)
                    if c.get("cmd") == "events":
                        for b in self.battles.values():
                            if b.pending is not None:
                                writer.write(
                                    (
                                        json.dumps(
                                            dict(
                                                event="decision",
                                                replay=True,
                                                **b.event(),
                                            )
                                        )
                                        + "\n"
                                    ).encode()
                                )
                        self.listeners.add(writer)
                        continue
                    reply = dict(ok=True, **self.control(c))
                except Exception as e:  # noqa: BLE001
                    reply = dict(ok=False, error=repr(e))
                writer.write((json.dumps(reply) + "\n").encode())
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            self.listeners.discard(writer)
            writer.close()

    async def run(self):
        self.engine.start_loop()
        loop = asyncio.get_running_loop()
        for sig, handler in (
            (signal.SIGINT, self.handle_sigint),
            (signal.SIGHUP, self.drain),
            (signal.SIGTERM, self.drain),
        ):
            try:
                loop.add_signal_handler(sig, handler)
            except NotImplementedError:
                pass
        server = None
        if self.args.control_port:
            server = await asyncio.start_server(
                self.serve, "127.0.0.1", self.args.control_port, reuse_address=True
            )
        try:
            await self.connect()
        finally:
            self.listeners.clear()
            if server:
                server.close()

    async def connect(self):
        if self.args.url:
            url = self.args.url
        elif self.arena:
            url = ARENA_SERVER
        elif self.args.server == "local":
            url = LOCAL_SERVER
        else:
            url = SERVER
        ws_kw = {"max_size": None}
        if self.arena:
            ws_kw.update(ping_interval=30, ping_timeout=30)
        else:
            ws_kw.update(ping_timeout=PING_TIMEOUT)
        async with websockets.connect(url, **ws_kw) as ws:
            self.ws = ws
            if self.done:
                return
            ticker = asyncio.get_running_loop().create_task(self.ticker())
            try:
                await self.receive(ws)
            finally:
                ticker.cancel()

    async def receive(self, ws):
        async for text in ws:
            try:
                if text.startswith(">"):
                    room, _, body = text[1:].partition("\n")
                    if room.startswith("battle-"):
                        self.room_message(room, body)
                    continue
                for line in text.split("\n"):
                    if line.startswith("|"):
                        self.global_message(line)
            except Exception:  # noqa: BLE001
                say("error handling a message:", traceback.format_exc())


def _build_common_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument(
        "--teams",
        required=True,
        help="team pool: NAME<TAB>PACKED TSV, Showdown export, or oak team file",
    )
    ap.add_argument(
        "--server",
        default="showdown",
        choices=["showdown", "arena", "local"],
        help="arena: pkmn.bot ($ARENA_BOT_NAME / $ARENA_BOT_TOKEN); "
        "local: local server with no login (--url, --name)",
    )
    ap.add_argument(
        "--url",
        default="",
        help="websocket URI override (defaults to Showdown / pkmn.bot / local)",
    )
    ap.add_argument(
        "--login",
        default="",
        help="two-line file: username, then password (showdown)",
    )
    ap.add_argument(
        "--login-uri",
        default="",
        help="Showdown login endpoint override",
    )
    ap.add_argument(
        "--name",
        "--ps-username",
        dest="name",
        default="",
        help="account name (local, or override for showdown/arena)",
    )
    ap.add_argument(
        "--password",
        "--ps-password",
        dest="password",
        default="",
        help="account password or arena token (overrides --login / $ARENA_BOT_TOKEN)",
    )
    ap.add_argument(
        "--avatar", default="", help="the avatar set on login (empty: leave it)"
    )
    ap.add_argument(
        "--accept-from",
        default="",
        help="accept only this user's challenges (none: anyone's)",
    )
    ap.add_argument(
        "--schedule",
        default="",
        help="games to challenge --challenge to: NUMBER, NAME, packed team",
    )
    ap.add_argument(
        "--challenge", default="", help="the user the schedule's games are against"
    )
    ap.add_argument(
        "--no-search",
        action="store_true",
        help="arena: /cancelsearch on each login, so no battle starts until "
        "`botctl raw '' '/search gen1ou'`",
    )
    ap.add_argument(
        "--ladder",
        action="store_true",
        help="queue for the gen1ou ladder, one game at a time, --ladder-delays minutes apart",
    )
    ap.add_argument(
        "--ladder-delays",
        type=lambda v: [float(x) for x in v.split(",")],
        default=[0.1],
        help="minutes before each requeue after a game, comma-separated, repeating",
    )
    ap.add_argument(
        "--delay",
        type=lambda v: tuple(float(x) for x in v.split(",")),
        default=(0.0, 0.0),
        help="seconds, MIN,MAX uniform, from a request's arrival to its answer (at least SETTLE)",
    )
    ap.add_argument(
        "--leave-after",
        type=float,
        default=0.0,
        help="seconds after a game ends before its room is left",
    )
    ap.add_argument(
        "--idle-timer",
        type=float,
        default=0.0,
        help="seconds after our choice with no new request before /timer on (0: off)",
    )
    ap.add_argument(
        "--play-faster-threshold",
        type=float,
        default=0.0,
        help="answer within --play-faster-wait once the last decision's P(win) is under this (0: off)",
    )
    ap.add_argument(
        "--play-faster-wait",
        type=lambda v: tuple(float(x) for x in v.split(",")),
        default=(1.0, 2.0),
        help="seconds, MIN,MAX uniform, before each answer while P(win) is under the threshold",
    )
    ap.add_argument(
        "--games",
        type=int,
        default=0,
        help="play this many games, then exit 0 once no battle is open (0: no limit)",
    )
    ap.add_argument("--games-dir", default="games")
    ap.add_argument(
        "--results-file",
        default="",
        help="append one JSON line per finished battle (optional)",
    )
    ap.add_argument(
        "--chat",
        default="off",
        choices=["off", "full", "redacted"],
        help="say each decision's policy and P(win) in the room",
    )
    ap.add_argument(
        "--chat-top",
        type=int,
        default=4,
        help="the most probable choices the chat line names",
    )
    ap.add_argument(
        "--control-port",
        type=int,
        default=0,
        help="the harness's port on 127.0.0.1 (0: none)",
    )
    ap.add_argument(
        "--mode", default="auto", choices=MODES, help="how new battles decide"
    )
    ap.add_argument(
        "--deadline",
        type=float,
        default=60.0,
        help="seconds a proposed decision waits before the policy's pick goes",
    )
    ap.add_argument("--seed", type=int, default=None, help="RNG seed")
    return ap


def build_parser() -> argparse.ArgumentParser:
    common = _build_common_parser()
    ap = argparse.ArgumentParser(
        prog="python -m oak.bot",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="engine", required=True)

    p_mmd = sub.add_parser(
        "mmd",
        parents=[common],
        help="Causal-net policy with optional MMD search",
    )
    mmd.add_args(p_mmd)

    p_ismcts = sub.add_parser(
        "ismcts",
        parents=[common],
        help="IS-MCTS over determinized worlds with oak.search",
    )
    ismcts.add_args(p_ismcts)

    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if bool(args.schedule) != bool(args.challenge):
        ap.error("--schedule and --challenge go together")
    if args.server == "arena":
        if args.schedule:
            ap.error("the arena pairs bots itself: no --schedule")
        args.name = args.name or os.environ.get("ARENA_BOT_NAME", "")
        args.password = args.password or os.environ.get("ARENA_BOT_TOKEN", "")
        if not args.name or not args.password:
            ap.error(
                "arena needs ARENA_BOT_NAME and ARENA_BOT_TOKEN (or --name / --password)"
            )
    elif args.server == "local":
        if not args.name:
            ap.error("--name is needed for local")
        args.password = ""
    else:
        if args.login:
            lines = open(os.path.expanduser(args.login)).read().split("\n")
            if not args.name and len(lines) > 0:
                args.name = lines[0]
            if not args.password and len(lines) > 1:
                args.password = lines[1]
        if not args.name or not args.password:
            ap.error("--login (or --name and --password) is needed for showdown")

    os.makedirs(args.games_dir, exist_ok=True)
    engine = mmd.Engine(args) if args.engine == "mmd" else ismcts.Engine(args)
    bot = Bot(args, engine)
    say(
        f"{engine.summary()}; {len(bot.pool)} teams; server={args.server}; "
        f"accepting {FORMAT} challenges from {args.accept_from or 'anyone'}; mode {args.mode}"
        + (
            f"; schedule {args.schedule} against {args.challenge}, next game {bot.sched_state()['next']}"
            if bot.schedule
            else ""
        )
        + (f", control on 127.0.0.1:{args.control_port}" if args.control_port else "")
        + (f"; stopping after {args.games} games" if args.games else "")
    )
    while True:
        try:
            asyncio.run(bot.run())
            if bot.done:
                return
            close_code = getattr(bot.ws, "close_code", None)
            close_reason = getattr(bot.ws, "close_reason", "") or ""
            if bot.arena and close_code == 4001:
                say("another connection logged in as the bot (4001): exiting")
                return
            if bot.arena and close_code == 1008 and "revoked" in close_reason.lower():
                say(f"connection closed with 1008 ({close_reason}): exiting")
                return
            say("disconnected")
        except Exception:  # noqa: BLE001
            say("connection failed:", traceback.format_exc())
        for b in bot.battles.values():
            b.close_files()
        bot.battles.clear()
        bot.named = False
        bot.arena_cancel_sent = False
        bot.arena_idle = False
        bot.challenge_game = bot.challenge_sent = bot.challenge_to = None
        time.sleep(ARENA_RECONNECT if args.server != "showdown" else RECONNECT)

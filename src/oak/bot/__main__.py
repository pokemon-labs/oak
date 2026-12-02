"""The bot's driver (safari's run.py on oak.showdown): the websocket, login,
the modes (challenge_user, accept_challenge, search_ladder, and pkmn.bot's
arena: several battles at once, reconnects, SIGHUP to stop pairing), and one
oak.showdown.Client per battle.

Each room message goes to the battle's Client whole (it reads past the lines
it doesn't model, |request| among them); a request's JSON then goes to
Client.request, and when it wants a choice the search picks one (in a
thread, so other battles and the keepalive carry on). Our choice is told to
the bookkeeping (Client.choose) when the next message isn't an |error|, as
the command may be refused. If the client can't read a battle, the rest of
it is played with /choose default.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import signal
import time
import traceback
from collections import defaultdict
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from enum import Enum, auto

import requests
import websockets
import websockets.asyncio.client

import oak
import oak.search
import oak.showdown

from .config import BotModes, Config, Format, init_logging
from .search import choose, thread_eval

logger = logging.getLogger(__name__)

# sim3 sometimes answers a keepalive ping after 15 s or more (websockets' default
# timeout is 20 s); a slow pong is not a dead connection. pkmn.bot recommends a
# ~30 s ping so dead connections are noticed within its 45 s turn clock.
PING_TIMEOUT = 120
ARENA_PING_INTERVAL = 30
ARENA_PING_TIMEOUT = 30

WIN_STRING = "|win|"
TIE_STRING = "|tie"

type Recv = Callable[[], Awaitable[str]]

# a set: (species, level, (move, move, move, move)), libpkmn's IDs
type Set = tuple[int, int, tuple[int, ...]]
type Team = list[Set]
type TeamKey = tuple[tuple[str, frozenset[str]], ...]


def _ws_connect_kwargs() -> dict:
    if Config.bot_mode == BotModes.arena:
        return {
            "ping_interval": ARENA_PING_INTERVAL,
            "ping_timeout": ARENA_PING_TIMEOUT,
        }
    return {"ping_timeout": PING_TIMEOUT}


def normalize_name(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


def team_key(team: Team) -> TeamKey:
    return tuple(
        (
            normalize_name(oak.species_id(species)),
            frozenset(normalize_name(oak.move_id(m)) for m in moves if m),
        )
        for species, _, moves in team
    )


def request_team_key(req: dict) -> TeamKey | None:
    mons = req.get("side", {}).get("pokemon")
    if not mons:
        return None
    return tuple(
        (
            normalize_name(p.get("details", "").split(",")[0]),
            frozenset(normalize_name(m) for m in p.get("moves", [])),
        )
        for p in mons
    )


class TeamIndex:
    """Matches a battle's first |request| team back to our user_teams index."""

    def __init__(self, teams: list[Team]) -> None:
        self.teams = teams
        self.by_order: dict[TeamKey, int] = {}
        self.by_set: dict[frozenset[tuple[str, frozenset[str]]], int] = {}
        for i, t in enumerate(teams):
            k = team_key(t)
            self.by_order.setdefault(k, i)
            self.by_set.setdefault(frozenset(k), i)

    def match(self, req: dict) -> tuple[int | None, Team | None]:
        k = request_team_key(req)
        if k is None:
            return None, None
        idx = self.by_order.get(k)
        if idx is None:
            idx = self.by_set.get(frozenset(k))
        if idx is None:
            return None, None
        return idx, self.teams[idx]


def set_to_packed(s: Set) -> str:
    species, level, moves = s
    moves = ",".join(oak.move_id(m) for m in moves if m)
    return f"{oak.species_id(species)}||||{moves}||||||{level}|"


def to_packed(team: Team) -> str:
    """Showdown's packed format, for /utm."""
    return "]".join(set_to_packed(s) for s in team)


def team_to_string(team: Team) -> str:
    return "; ".join(
        oak.species_id(species) + " " + " ".join(oak.move_id(m) for m in moves if m)
        for species, _, moves in team
    )


class LoginError(Exception):
    pass


class PSWebsocketClient:
    def __init__(self) -> None:
        self.websocket: websockets.asyncio.client.ClientConnection | None = None
        self.address: str = ""
        self.login_uri: str = ""
        self.username: str = ""
        self.password: str | None = None
        self.last_message: str = ""
        self.last_challenge_time: float = 0.0

    @classmethod
    async def create(
        cls,
        username: str,
        password: str | None,
        address: str,
        login_address: str | None,
    ) -> "PSWebsocketClient":
        self = cls()
        self.username = username
        self.password = password
        self.address = address
        self.websocket = await websockets.connect(address, **_ws_connect_kwargs())
        login_default = (
            "https://play.pokemonshowdown.com/api/login"
            if password
            else "https://play.pokemonshowdown.com/action.php?"
        )
        self.login_uri = login_address if login_address else login_default
        return self

    async def receive_message(self) -> str:
        assert self.websocket is not None
        raw = await self.websocket.recv()
        msg = raw if isinstance(raw, str) else raw.decode()
        logger.debug(f"recv: {msg}")
        return msg

    async def send_message(self, room: str, message_list: list[str]) -> None:
        assert self.websocket is not None
        msg = room + "|" + "|".join(message_list)
        logger.debug(
            f"send: {msg}" if not msg.startswith("|/trn") else "send: /trn ..."
        )
        await self.websocket.send(msg)
        self.last_message = msg

    async def join_room(self, room_name: str) -> None:
        await self.send_message("", [f"/join {room_name}"])

    async def close(self) -> None:
        assert self.websocket is not None
        await self.websocket.close()

    async def reconnect(self) -> None:
        # the arena drops every connection when it updates; battles survive it
        delay = 2.0
        while True:
            await asyncio.sleep(delay)
            try:
                if self.websocket is not None:
                    try:
                        await self.websocket.close()
                    except Exception:  # noqa: BLE001
                        pass
                self.websocket = await websockets.connect(
                    self.address, **_ws_connect_kwargs()
                )
                await self.login()
                return
            except (
                OSError,
                LoginError,
                requests.RequestException,
                websockets.WebSocketException,
            ) as e:
                logger.warning(f"reconnect failed: {e!r}, retrying in {delay}s")
                delay = min(2 * delay, 60.0)

    async def _get_challstr(self) -> tuple[str, str]:
        while True:
            msg = await self.receive_message()
            parts = msg.split("|")
            if len(parts) >= 4 and parts[1] == "challstr":
                return parts[2], parts[3]

    async def login(self) -> str:
        logger.info("logging in...")
        client_id, challstr = await self._get_challstr()
        if Config.no_login:
            # a local server with noguestsecurity takes the name as it is
            await self.send_message("", [f"/trn {self.username},0,"])
            await asyncio.sleep(1)
            logger.info(f"named {self.username} (no login server)")
            return normalize_name(self.username)
        combined = "|".join([client_id, challstr])
        if self.password is None:
            resp = requests.post(
                self.login_uri,
                data={
                    "act": "getassertion",
                    "userid": self.username,
                    "challstr": combined,
                },
            )
        else:
            resp = requests.post(
                self.login_uri,
                data={
                    "act": "login",
                    "name": self.username,
                    "pass": self.password,
                    "challstr": combined,
                },
            )
        if resp.status_code != 200:
            raise LoginError(f"HTTP {resp.status_code}: {resp.content}")
        if self.password is None:
            assertion = resp.text
        else:
            data = json.loads(resp.text[1:])
            if not data.get("actionsuccess") or not data.get("assertion"):
                raise LoginError(f"login failed: {data}")
            assertion = data["assertion"]
        await self.send_message("", [f"/trn {self.username},0,{assertion}"])
        await asyncio.sleep(3)
        logger.info(f"logged in as {self.username}")
        if self.password is None:
            return self.username
        return data.get("curuser", {}).get("userid", self.username)

    async def update_team(self, team: str) -> None:
        await self.send_message("", [f"/utm {team}"])

    async def avatar(self, avatar: str) -> None:
        await self.send_message("", [f"/avatar {avatar}"])
        await self.send_message("", [f"/cmd userdetails {self.username}"])
        while True:
            msg = await self.receive_message()
            for line in msg.splitlines():
                parts = line.split("|", 3)
                if (
                    len(parts) >= 4
                    and parts[1] == "queryresponse"
                    and parts[2] == "userdetails"
                ):
                    details = json.loads(parts[3])
                    if details.get("avatar") == avatar:
                        logger.info(f"avatar set to {avatar}")
                    else:
                        logger.warning(
                            f"could not set avatar to {avatar}, got {details.get('avatar')}"
                        )
                    return

    async def challenge_user(self, target: str, fmt: Format) -> None:
        logger.info(f"challenging {target}")
        await self.send_message("", [f"/challenge {target},{fmt.value}"])
        self.last_challenge_time = time.time()

    async def accept_challenge(self, fmt: Format, room_name: str | None) -> None:
        if room_name is not None:
            await self.join_room(room_name)
        logger.info(f"waiting for {fmt.value} challenge")
        username = None
        while username is None:
            msg = await self.receive_message()
            for line in msg.splitlines():
                parts = line.split("|")
                if (
                    len(parts) == 9
                    and parts[1] == "pm"
                    and normalize_name(parts[3]) == normalize_name(self.username)
                    and parts[4].startswith("/challenge")
                    and parts[5] == fmt.value
                ):
                    username = parts[2].strip()
                    break
        await self.send_message("", [f"/accept {username}"])

    async def search_for_match(self, fmt: Format) -> None:
        logger.info(f"searching ladder for {fmt.value}")
        await self.send_message("", [f"/search {fmt.value}"])

    async def leave_battle(self, tag: str) -> None:
        await self.send_message("", [f"/leave {tag}"])
        while True:
            msg = await self.receive_message()
            if tag in msg and "deinit" in msg:
                return

    async def save_replay(self, tag: str) -> None:
        await self.send_message(tag, ["/savereplay"])


def _battle_finished(tag: str, msg: str) -> str | None | bool:
    """The winner if msg ends the battle (None on a tie), else False. Whole
    lines only: "|tie" is also the start of "|tier|"."""
    if not msg.startswith(f">{tag}"):
        return False
    for line in msg.split("\n"):
        if line.startswith(WIN_STRING):
            return line[len(WIN_STRING) :].strip()
        if line == TIE_STRING or line.startswith(TIE_STRING + "|"):
            return None
    return False


async def _get_battle_tag_and_opponent(recv: Recv) -> tuple[str, str, str]:
    # also returns the message with the title: after a reconnect the whole
    # battle so far arrives in that one message
    while True:
        msg = await recv()
        if not msg.startswith(">"):
            continue
        header, *rest = msg.split("\n", 1)
        tag = header[1:].strip()
        if not tag.startswith("battle-"):
            continue
        lines = rest[0].split("\n") if rest else []
        p1 = p2 = None
        for line in lines:
            parts = line.split("|")
            if len(parts) >= 3 and parts[1] == "title" and " vs. " in parts[2]:
                p1, p2 = parts[2].split(" vs. ", 1)
        if p1 and p2:
            us = normalize_name(Config.username)
            return tag, p2 if normalize_name(p1) == us else p1, msg


class Battle:
    """One battle's Client, its game's side caches, and what's been sent."""

    def __init__(
        self,
        tag: str,
        opponent: str,
        pool: oak.showdown.Pool,
        rng: random.Random,
        team_index: TeamIndex | None = None,
    ) -> None:
        self.tag = tag
        self.opponent = opponent
        self.pool = pool
        self.rng = rng
        self.team_lookup = team_index
        self.team_idx: int | None = None
        self.team: Team | None = None
        self.client = oak.showdown.Client()
        # side caches live for one game
        self.caches = oak.search.CachePool() if Config.side_cache else None
        self.budget = Config.opponent_budget.get(opponent.strip().lower())
        if self.budget:
            logger.info(f"{tag}: searching {self.budget} per world against {opponent}")
        self.broken = False
        self.sent: int | None = None  # the option sent, not yet told to the bookkeeping
        self.decisions = 0
        self.timer_on = False
        self.last_progressed = False

    def fail(self, where: str, e: Exception) -> None:
        if not self.broken:
            logger.error(
                f"{self.tag}: client failed in {where}, playing on with /choose default: {e!r}"
            )
            logger.debug(traceback.format_exc())
        self.broken = True

    _PROGRESS_TAGS = frozenset(
        {"move", "switch", "drag", "cant", "faint", "turn", "upkeep", "win", "tie"}
    )

    def message(self, msg: str) -> str | None:
        """Feeds one room message; returns its request's JSON, if it has one."""
        request = None
        error = False
        progressed = False
        for line in msg.split("\n"):
            if line.startswith("|request|"):
                request = line[len("|request|") :]
            elif line.startswith("|error|"):
                error = True
                logger.warning(f"{self.tag}: {line}")
            elif line.startswith("|"):
                tag = line.split("|", 2)[1]
                if tag == "inactive":
                    self.timer_on = True
                elif tag == "inactiveoff":
                    self.timer_on = False
                elif tag in self._PROGRESS_TAGS or tag.startswith("-"):
                    progressed = True
        self.last_progressed = progressed or error or request is not None
        if self.sent is not None and not self.broken:
            if error:
                self.sent = None
            elif request is not None or progressed:
                try:
                    self.client.choose(self.sent)
                except Exception as e:  # noqa: BLE001
                    self.fail("choose", e)
                self.sent = None
        if not self.broken:
            try:
                self.client.feed(msg)
                unknown = self.client.unknown()
                if unknown:
                    logger.debug(f"{self.tag}: unknown tags {unknown}")
            except Exception as e:  # noqa: BLE001
                self.fail("feed", e)
        return request

    async def answer(self, request: str) -> str | None:
        """The command for a request, or None (a wait)."""
        if self.team is None and self.team_lookup is not None:
            try:
                req_obj = json.loads(request)
                if isinstance(req_obj, dict):
                    self.team_idx, self.team = self.team_lookup.match(req_obj)
                    if self.team_idx is not None:
                        logger.info(f"{self.tag}: playing team #{self.team_idx}")
            except ValueError:
                pass
        if not self.broken:
            try:
                if not self.client.request(request):
                    return None
                if self.client.n == 1 and Config.skip_monochoice:
                    i = 0
                else:
                    i = await asyncio.to_thread(self.decide)
                self.sent = i
                self.decisions += 1
                return self.client.choice(i)
            except Exception as e:  # noqa: BLE001
                self.fail("request", e)
        try:
            req = json.loads(request)
        except ValueError:
            return None
        if not isinstance(req, dict) or req.get("wait"):
            return None
        rqid = req.get("rqid")
        return "/choose default" + (f"|{rqid}" if rqid is not None else "")

    def decide(self) -> int:
        start = time.perf_counter()
        i, search = choose(self.client, self.pool, self.caches, self.rng, self.budget)
        logger.info(
            f"{self.tag}: {self.client.choice(i).split('|')[0]} "
            f"({time.perf_counter() - start:.2f}s; {search.summary()})"
        )
        return i


def _is_wait_request(request: str) -> bool:
    if not request:
        return False
    try:
        req = json.loads(request)
    except ValueError:
        return False
    return isinstance(req, dict) and bool(req.get("wait"))


async def _run_battle(
    client: PSWebsocketClient,
    pool: oak.showdown.Pool,
    rng: random.Random,
    recv: Recv | None = None,
    team_lookup: TeamIndex | None = None,
) -> tuple[str | None, Battle]:
    """Plays one battle; returns (winner, battle) (winner is None on a tie).
    recv yields this battle's messages (default: straight from the websocket)."""
    rejoin = recv is None
    recv = recv or client.receive_message
    tag, opponent, msg = await _get_battle_tag_and_opponent(recv)
    battle = Battle(tag, opponent, pool, rng, team_lookup)
    logger.info(f"{tag}: against {opponent}")

    timer_task: asyncio.Task | None = None

    def _cancel_timer() -> None:
        nonlocal timer_task
        if timer_task is not None:
            timer_task.cancel()
            timer_task = None

    async def _send_timer_on() -> None:
        if battle.timer_on:
            return
        logger.info(f"{tag}: turning on battle timer")
        try:
            await client.send_message(tag, ["/timer on"])
        except (OSError, websockets.ConnectionClosed):
            pass

    async def _arm_timer() -> None:
        nonlocal timer_task
        _cancel_timer()
        delay = Config.timer_after
        if delay is None or battle.timer_on:
            return
        if delay == 0:
            await _send_timer_on()
            return

        async def _wait_and_turn_on() -> None:
            try:
                await asyncio.sleep(delay)
                await _send_timer_on()
            except asyncio.CancelledError:
                pass

        timer_task = asyncio.create_task(_wait_and_turn_on())

    async def _rejoin(e: Exception) -> None:
        nonlocal battle
        _cancel_timer()
        while True:
            logger.warning(f"{tag}: connection lost: {e!r}, rejoining")
            await client.reconnect()
            try:
                await client.join_room(tag)
                battle = Battle(tag, opponent, pool, rng, team_lookup)
                return
            except (OSError, websockets.ConnectionClosed) as err:
                e = err

    if rejoin:
        # outside the arena (whose reader reconnects), a dropped connection
        # rejoins the room and starts over from the full log it sends again
        async def recv() -> str:
            while True:
                try:
                    return await client.receive_message()
                except (OSError, websockets.ConnectionClosed) as e:
                    await _rejoin(e)

    try:
        while True:
            if msg.split("\n", 1)[0].strip() != f">{tag}":
                msg = await recv()
                continue
            winner = _battle_finished(tag, msg)
            if winner is not False:
                logger.info(
                    f"{tag}: winner {winner} after {battle.decisions} decisions"
                )
                if Config.bot_mode != BotModes.arena:
                    # the arena has no /leave; its battles are all public
                    try:
                        await client.leave_battle(tag)
                    except (OSError, websockets.ConnectionClosed):
                        pass
                return winner, battle
            request = battle.message(msg)
            if battle.last_progressed or battle.timer_on:
                _cancel_timer()
            if request is not None:
                command = await battle.answer(request)
                if command is not None:
                    try:
                        await client.send_message(tag, [command])
                    except (OSError, websockets.ConnectionClosed) as e:
                        if not rejoin:
                            raise
                        await _rejoin(e)
                    else:
                        await _arm_timer()
                elif _is_wait_request(request):
                    await _arm_timer()
            msg = await recv()
    finally:
        _cancel_timer()


def _record_result(
    record: dict,
    winner: str | None,
    team: Team | None,
    *,
    team_idx: int | None = None,
    tag: str | None = None,
    opponent: str | None = None,
    decisions: int | None = None,
) -> None:
    label = f"team #{team_idx} " if team_idx is not None else ""
    which = f" with {label}{team_to_string(team)}" if team else ""
    if winner is not None and normalize_name(winner) == normalize_name(Config.username):
        outcome = "win"
        record["win"] += 1
        logger.info("won" + which)
    elif winner is None:
        outcome = "tie"
        record["tie"] += 1
        logger.info("tied" + which)
    else:
        outcome = "lose"
        record["lose"] += 1
        logger.info("lost" + which)
    logger.info(", ".join(f"{k}: {v}" for k, v in sorted(record.items())))
    if Config.results_file:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tag": tag,
            "opponent": opponent,
            "result": outcome,
            "winner": winner,
            "team_index": team_idx,
            "team": team_to_string(team) if team else None,
            "decisions": decisions,
        }
        try:
            parent = os.path.dirname(Config.results_file)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(Config.results_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError as e:
            logger.warning(f"could not write results file {Config.results_file}: {e!r}")


async def _run_arena(
    client: PSWebsocketClient,
    pool: oak.showdown.Pool,
    user_teams: list[Team],
    rng: random.Random,
    stop_requested: asyncio.Event,
    record: dict,
    hangup: asyncio.Event,
) -> None:
    """
    pkmn.bot pairs bots itself and can put one in several battles at once. One
    reader routes each room's messages to that battle's own task; searches share
    one thread pool, so --threads caps the total across battles.
    After hangup/SIGTERM we send /cancelsearch so nothing new is paired, finish
    the battles in progress (until |updatesearch| lists no games), and exit.
    """
    team_lookup = TeamIndex(user_teams)
    queues: dict[str, asyncio.Queue[str]] = {}
    tasks: dict[str, asyncio.Task] = {}
    battles_run = 0
    cancel_sent = False
    arena_idle = False

    def stopping() -> bool:
        return stop_requested.is_set() or (
            Config.run_count > 0 and battles_run >= Config.run_count
        )

    async def send_team() -> None:
        # the arena keeps the last team sent and uses it for the next pairing
        if hangup.is_set():
            return
        team = to_packed(rng.choice(user_teams))
        try:
            await client.update_team(team)
        except websockets.ConnectionClosed:
            pass  # the reader reconnects, then sends a team again

    async def cancel_search() -> None:
        nonlocal cancel_sent, arena_idle
        cancel_sent = True
        arena_idle = False
        try:
            await client.send_message("", ["/cancelsearch"])
        except websockets.ConnectionClosed:
            pass

    async def play(tag: str, queue: asyncio.Queue[str]) -> None:
        nonlocal battles_run
        try:
            winner, battle = await _run_battle(
                client, pool, rng, queue.get, team_lookup
            )
            battles_run += 1
            _record_result(
                record,
                winner,
                battle.team,
                team_idx=battle.team_idx,
                tag=battle.tag,
                opponent=battle.opponent,
                decisions=battle.decisions,
            )
            if (
                Config.run_count > 0
                and battles_run >= Config.run_count
                and not cancel_sent
            ):
                hangup.set()
                stop_requested.set()
                await cancel_search()
        except websockets.ConnectionClosed:
            pass  # the battle is sent again after the reconnect, to a new task
        except Exception:
            logger.error(f"{tag}: {traceback.format_exc()}")
        finally:
            if tasks.get(tag) is asyncio.current_task():
                del tasks[tag], queues[tag]
            if stopping() and not tasks and (not hangup.is_set() or arena_idle):
                await client.close()

    async def close_when_idle() -> None:
        await stop_requested.wait()
        if hangup.is_set():
            await cancel_search()
            return  # wait for |updatesearch| listing no games
        if not tasks:
            await client.close()

    def drop(tag: str) -> None:
        tasks.pop(tag).cancel()
        del queues[tag]

    idle_watch = asyncio.create_task(close_when_idle())
    await send_team()
    # battles that were in progress when the connection dropped
    stale: set[str] = set()
    while True:
        try:
            msg = await client.receive_message()
        except (OSError, websockets.ConnectionClosed) as e:
            close_code = (
                e.rcvd.code
                if isinstance(e, websockets.ConnectionClosed) and e.rcvd
                else None
            )
            close_reason = (
                e.rcvd.reason
                if isinstance(e, websockets.ConnectionClosed) and e.rcvd
                else ""
            )
            if close_code == 4001:
                logger.warning(
                    f"connection closed with 4001 ({close_reason}): another process logged in; exiting"
                )
                break
            if close_code == 1008 and "revoked" in close_reason.lower():
                logger.error(f"connection closed with 1008 ({close_reason}); exiting")
                break
            if stopping() and not tasks:
                break
            logger.warning(f"connection lost: {e!r}, reconnecting")
            # battles still going are sent again in full and get a new task then;
            # the old tasks may still hold messages to finish, such as a |win|
            stale = set(tasks)
            await client.reconnect()
            if hangup.is_set():
                await cancel_search()
            else:
                await send_team()
            continue

        if not msg.startswith(">"):
            for line in msg.splitlines():
                if line.startswith("|updateuser|"):
                    parts = line.split("|")
                    if len(parts) >= 4 and parts[3] == "1":
                        logger.info(f"arena auth confirmed: {line}")
                elif line.startswith(("|popup|", "|nametaken|")):
                    logger.warning(line)
                elif line.startswith("|updatesearch|"):
                    data = json.loads(line.split("|", 2)[2])
                    games = data.get("games") or {}
                    arena_idle = cancel_sent and not games
                    if stale:
                        # it lists the battles we are in: the rest ended while we were away
                        for tag in list(stale):
                            if tag in games or tag not in tasks:
                                stale.discard(tag)
                            elif queues[tag].empty():
                                logger.warning(f"{tag} ended while disconnected")
                                drop(tag)
                                stale.discard(tag)
                    if stopping() and arena_idle and not tasks:
                        logger.info("no active arena games remaining; exiting cleanly")
                        await client.close()
                        idle_watch.cancel()
                        return
            continue
        tag = msg.split("\n", 1)[0][1:].strip()
        if "|init|battle" in msg.splitlines()[1:]:
            if tag in tasks:
                # sent again after a reconnect: start over from the full log
                drop(tag)
            else:
                logger.info(f"battle started: {tag} ({len(tasks) + 1} in progress)")
            stale.discard(tag)
            queues[tag] = asyncio.Queue()
            tasks[tag] = asyncio.create_task(play(tag, queues[tag]))
            await send_team()
        elif tag not in queues:
            continue  # leftovers from a finished battle
        queues[tag].put_nowait(msg)
    idle_watch.cancel()


def load_teams(path: str) -> list[Team]:
    pool = oak.showdown.Pool(path)
    return [pool.team(i) for i in range(len(pool))]


async def main(argv=None) -> None:
    Config.configure(argv)
    init_logging(Config.log_level)
    rng = random.Random(Config.seed)

    stop_requested = asyncio.Event()
    hangup = asyncio.Event()

    def _handle_sigint():
        if stop_requested.is_set():
            logger.warning("received second SIGINT: forcing immediate exit")
            os._exit(130)  # 128 + SIGINT; hard stop, skips all cleanup on purpose
        logger.warning(
            "received SIGINT: finishing the current battle, then exiting "
            "(press Ctrl+C again to force an immediate exit)"
        )
        stop_requested.set()

    def _handle_sighup():
        logger.warning(
            "received SIGHUP/SIGTERM: sending /cancelsearch so no new battles are paired, "
            "finishing the current ones, then exiting"
        )
        hangup.set()
        stop_requested.set()

    try:
        asyncio.get_running_loop().add_signal_handler(signal.SIGINT, _handle_sigint)
        asyncio.get_running_loop().add_signal_handler(signal.SIGHUP, _handle_sighup)
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, _handle_sighup)
    except NotImplementedError:
        pass

    user_teams = load_teams(Config.teams)
    pool = oak.showdown.Pool(Config.predictor_teams, Config.predictor_ratio)
    logger.info(f"{len(user_teams)} teams of ours, a pool of {len(pool)}")
    if Config.side_cache and not oak.search.side_cache_thread_safe:
        raise SystemExit("oak's side caches aren't thread safe: use --no-side-cache")
    thread_eval()  # load the net before the first battle

    client = await PSWebsocketClient.create(
        Config.username, Config.password, Config.websocket_uri, Config.login_uri
    )
    Config.user_id = await client.login()
    if Config.avatar is not None:
        await client.avatar(Config.avatar)

    record: dict[str, int] = defaultdict(int)
    if Config.bot_mode == BotModes.arena:
        await _run_arena(client, pool, user_teams, rng, stop_requested, record, hangup)
        return

    battles_run = 0
    while True:
        team = rng.choice(user_teams)
        await client.update_team(to_packed(team))
        mode = Config.bot_mode
        if mode == BotModes.challenge_user:
            await client.challenge_user(Config.user_to_challenge, Config.format)
        elif mode == BotModes.accept_challenge:
            await client.accept_challenge(Config.format, Config.room_name)
        elif mode == BotModes.search_ladder:
            await client.search_for_match(Config.format)
        else:
            raise ValueError(f"unknown bot mode: {mode}")
        winner, battle = await _run_battle(client, pool, rng)
        _record_result(
            record,
            winner,
            team,
            tag=battle.tag,
            opponent=battle.opponent,
            decisions=battle.decisions,
        )
        battles_run += 1
        if stop_requested.is_set():
            logger.info("graceful stop requested: exiting after this battle")
            break
        if Config.run_count > 0 and battles_run >= Config.run_count:
            break
    await client.close()


def run() -> None:
    try:
        asyncio.run(main())
    except Exception:
        logger.error(traceback.format_exc())
        raise


if __name__ == "__main__":
    run()

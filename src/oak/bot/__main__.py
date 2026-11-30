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

WIN_STRING = "|win|"
TIE_STRING = "|tie"

type Recv = Callable[[], Awaitable[str]]

# a set: (species, level, (move, move, move, move)), libpkmn's IDs
type Set = tuple[int, int, tuple[int, ...]]
type Team = list[Set]


def normalize_name(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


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
        self.websocket = await websockets.connect(address)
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
                await self.websocket.close()
                self.websocket = await websockets.connect(self.address)
                await self.login()
                return
            except (OSError, LoginError, websockets.ConnectionClosed) as e:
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
            if "actionsuccess" not in data:
                raise LoginError(f"login failed: {data}")
            assertion = data["assertion"]
        await self.send_message("", [f"/trn {self.username},0,{assertion}"])
        await asyncio.sleep(3)
        logger.info(f"logged in as {self.username}")
        if self.password is None:
            return self.username
        return json.loads(resp.text[1:]).get("curuser", {}).get("userid", self.username)

    async def update_team(self, team: str) -> None:
        await self.send_message("", [f"/utm {team}"])

    async def avatar(self, avatar: str) -> None:
        await self.send_message("", [f"/avatar {avatar}"])
        await self.send_message("", [f"/cmd userdetails {self.username}"])
        while True:
            msg = await self.receive_message()
            parts = msg.split("|")
            if len(parts) >= 4 and parts[1] == "queryresponse":
                details = json.loads(parts[3])
                if details.get("avatar") == avatar:
                    logger.info(f"avatar set to {avatar}")
                else:
                    logger.warning(
                        f"could not set avatar to {avatar}, got {details.get('avatar')}"
                    )
                break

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
            parts = msg.split("|")
            if (
                len(parts) == 9
                and parts[1] == "pm"
                and normalize_name(parts[3]) == normalize_name(self.username)
                and parts[4].startswith("/challenge")
                and parts[5] == fmt.value
            ):
                username = parts[2].strip()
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
    tag = p1 = p2 = None
    while True:
        msg = await recv()
        if msg.startswith(">"):
            header, *rest = msg.split("\n", 1)
            tag = header[1:]
            lines = rest[0].split("\n") if rest else []
        else:
            lines = msg.split("\n")
        for line in lines:
            parts = line.split("|")
            if len(parts) >= 2 and parts[1] == "title":
                p1, p2 = parts[2].split(" vs. ")
        if tag and p1 and p2:
            us = normalize_name(Config.username)
            return tag, p2 if normalize_name(p1) == us else p1, msg


class Battle:
    """One battle's Client, its game's side caches, and what's been sent."""

    def __init__(
        self, tag: str, opponent: str, pool: oak.showdown.Pool, rng: random.Random
    ) -> None:
        self.tag = tag
        self.opponent = opponent
        self.pool = pool
        self.rng = rng
        self.client = oak.showdown.Client()
        # side caches live for one game
        self.caches = oak.search.CachePool() if Config.side_cache else None
        self.budget = Config.opponent_budget.get(opponent.strip().lower())
        if self.budget:
            logger.info(f"{tag}: searching {self.budget} per world against {opponent}")
        self.broken = False
        self.sent: int | None = None  # the option sent, not yet told to the bookkeeping
        self.decisions = 0

    def fail(self, where: str, e: Exception) -> None:
        if not self.broken:
            logger.error(
                f"{self.tag}: client failed in {where}, playing on with /choose default: {e!r}"
            )
            logger.debug(traceback.format_exc())
        self.broken = True

    def message(self, msg: str) -> str | None:
        """Feeds one room message; returns its request's JSON, if it has one."""
        request = None
        error = False
        for line in msg.split("\n"):
            if line.startswith("|request|"):
                request = line[len("|request|") :]
            elif line.startswith("|error|"):
                error = True
                logger.warning(f"{self.tag}: {line}")
        if self.sent is not None and not self.broken:
            if not error:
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


async def _run_battle(
    client: PSWebsocketClient,
    pool: oak.showdown.Pool,
    rng: random.Random,
    recv: Recv | None = None,
) -> str | None:
    """Plays one battle; returns the winner (None on a tie). recv yields this
    battle's messages (default: straight from the websocket)."""
    recv = recv or client.receive_message
    tag, opponent, msg = await _get_battle_tag_and_opponent(recv)
    battle = Battle(tag, opponent, pool, rng)
    logger.info(f"{tag}: against {opponent}")
    while True:
        winner = _battle_finished(tag, msg)
        if winner is not False:
            logger.info(f"{tag}: winner {winner} after {battle.decisions} decisions")
            if Config.bot_mode != BotModes.arena:
                # the arena has no /leave; its battles are all public
                await client.leave_battle(tag)
            return winner
        request = battle.message(msg)
        if request is not None:
            command = await battle.answer(request)
            if command is not None:
                await client.send_message(tag, [command])
        msg = await recv()


def _record_result(record: dict, winner: str | None, team: Team | None) -> None:
    which = f" with {team_to_string(team)}" if team else ""
    if winner is not None and normalize_name(winner) == normalize_name(Config.username):
        record["win"] += 1
        logger.info("won" + which)
    elif winner is None:
        record["tie"] += 1
        logger.info("tied" + which)
    else:
        record["lose"] += 1
        logger.info("lost" + which)
    logger.info(", ".join(f"{k}: {v}" for k, v in sorted(record.items())))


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
    After hangup we send an empty team, which the arena won't pair, finish the
    battles in progress and exit
    """
    queues: dict[str, asyncio.Queue[str]] = {}
    tasks: dict[str, asyncio.Task] = {}
    battles_run = 0

    def stopping() -> bool:
        return stop_requested.is_set() or battles_run >= Config.run_count

    async def send_team() -> None:
        # the arena keeps the last team sent and uses it for the next pairing
        team = "" if hangup.is_set() else to_packed(rng.choice(user_teams))
        try:
            await client.update_team(team)
        except websockets.ConnectionClosed:
            pass  # the reader reconnects, then sends a team again

    async def play(tag: str, queue: asyncio.Queue[str]) -> None:
        nonlocal battles_run
        try:
            winner = await _run_battle(client, pool, rng, queue.get)
            battles_run += 1
            _record_result(record, winner, None)
        except websockets.ConnectionClosed:
            pass  # the battle is sent again after the reconnect, to a new task
        except Exception:
            logger.error(f"{tag}: {traceback.format_exc()}")
        finally:
            if tasks.get(tag) is asyncio.current_task():
                del tasks[tag], queues[tag]
            if stopping() and not tasks:
                await client.close()

    async def close_when_idle() -> None:
        await stop_requested.wait()
        if hangup.is_set():
            await send_team()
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
            if stopping() and not tasks:
                break
            logger.warning(f"connection lost: {e!r}, reconnecting")
            # battles still going are sent again in full and get a new task then;
            # the old tasks may still hold messages to finish, such as a |win|
            stale = set(tasks)
            await client.reconnect()
            await send_team()
            continue

        if not msg.startswith(">"):
            if "|popup|" in msg or "|nametaken|" in msg:
                logger.warning(msg)
            if "|updatesearch|" in msg and stale:
                # it lists the battles we are in: the rest ended while we were away
                data = json.loads(msg.split("|updatesearch|", 1)[1])
                games = data.get("games") or {}
                for tag in list(stale):
                    if tag in games or tag not in tasks:
                        stale.discard(tag)
                    elif queues[tag].empty():
                        logger.warning(f"{tag} ended while disconnected")
                        drop(tag)
                        stale.discard(tag)
            continue
        tag = msg.split("\n", 1)[0][1:].strip()
        if "|init|battle" in msg:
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
            "received SIGHUP: sending an empty team so no new battles are paired, "
            "finishing the current ones, then exiting"
        )
        hangup.set()
        stop_requested.set()

    try:
        asyncio.get_running_loop().add_signal_handler(signal.SIGINT, _handle_sigint)
        asyncio.get_running_loop().add_signal_handler(signal.SIGHUP, _handle_sighup)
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
        winner = await _run_battle(client, pool, rng)
        _record_result(record, winner, team)
        battles_run += 1
        if stop_requested.is_set():
            logger.info("graceful stop requested: exiting after this battle")
            break
        if battles_run >= Config.run_count:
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

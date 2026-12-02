"""Shared runtime helpers for the Python `generate` and `vs` CLIs."""

from __future__ import annotations

import contextlib
import math
import os
import random
import signal
import sys
import threading

import oak
import oak.search

_NORMAL_TYPE = oak.move_data(oak.id_to_move("Tackle"))["type"]
_FIGHTING_TYPE = oak.move_data(oak.id_to_move("KarateChop"))["type"]
_GHOST_SPECIES = frozenset(
    (
        oak.id_to_species("Gastly"),
        oak.id_to_species("Haunter"),
        oak.id_to_species("Gengar"),
    )
)


class AtomicCounter:
    """Thread-safe integer counter."""

    def __init__(self, initial: int = 0) -> None:
        self._lock = threading.Lock()
        self._value = initial

    @property
    def value(self) -> int:
        with self._lock:
            return self._value

    def next(self) -> int:
        """Return the current value and increment by 1."""
        with self._lock:
            cur = self._value
            self._value = cur + 1
            return cur

    def add(self, delta: int = 1) -> int:
        """Add `delta` and return the new value."""
        with self._lock:
            self._value += delta
            return self._value


class TeamProvider:
    """Loads OU sample teams, a teams file, or generates Random Battles teams."""

    def __init__(self, teams_path: str = "") -> None:
        self.randbats = teams_path in ("random-battles", "randbats")
        if self.randbats:
            self.teams: list[list[oak.Set]] = []
        elif teams_path:
            self.teams = oak.load_teams(teams_path)
        else:
            self.teams = oak.ou_sample_teams()
        if not self.randbats and not self.teams:
            raise ValueError(f"TeamProvider: no teams loaded from {teams_path!r}")

    def sample_team(self, rng: random.Random) -> list[oak.Set]:
        if self.randbats:
            return oak.random_team(rng.getrandbits(64))
        return self.teams[rng.randrange(len(self.teams))]


def endless_battle_check(p1_team: list[oak.Set], p2_team: list[oak.Set]) -> bool:
    """Return True if neither side has a move that can damage a Ghost type."""

    def cant_hit_ghosts(team: list[oak.Set]) -> bool:
        for pkmn_set in team:
            if pkmn_set.species not in _GHOST_SPECIES:
                return False
            for move_id in pkmn_set.moves:
                if move_id == 0:
                    continue
                data = oak.move_data(move_id)
                if (
                    data["type"] not in (_NORMAL_TYPE, _FIGHTING_TYPE)
                    and data["bp"] != 0
                ):
                    return False
        return True

    return cant_hit_ghosts(p1_team) and cant_hit_ghosts(p2_team)


def build_bandit(bandit_str: str, matrix_ucb_str: str | None) -> oak.search.Bandit:
    """Parse bandit (and optional MatrixUCB wrapper) from CLI strings."""
    bandit = oak.search.parse_bandit(bandit_str)
    if matrix_ucb_str is not None:
        return oak.search.parse_matrix_ucb(bandit, matrix_ucb_str)
    return bandit


def sample_policy(
    side_output: oak.search.SideOutput,
    mode: str,
    temp: float,
    min_prob: float,
    rng: random.Random,
) -> int:
    """Compute policy probabilities from search side output and sample an index."""
    probs = oak.search.get_policy_from_side(side_output, mode, temp, min_prob)
    k = side_output.k
    u = rng.random()
    cumulative = 0.0
    last_positive = 0
    for i in range(k):
        p = probs[i]
        if p > 0.0:
            last_positive = i
        cumulative += p
        if u < cumulative:
            return i
    return last_positive


def _inverse_sigmoid(x: float) -> float:
    if x <= 0.0:
        return float("-inf")
    if x >= 1.0:
        return float("inf")
    return math.log(x) - math.log(1.0 - x)


def get_output_value(output: oak.search.Output, mode: str) -> float:
    """Return scalar value estimate using C++ `RuntimePolicy::get_value`."""
    return oak.search.get_value(output, mode)


class JointValueHistory:
    """Tracks both players' value estimates for consensus forfeit adjudication."""

    def __init__(self) -> None:
        self.data: list[tuple[float, float]] = []

    def update(
        self,
        p1_output: oak.search.Output,
        p1_mode: str,
        p2_output: oak.search.Output,
        p2_mode: str,
    ) -> None:
        if p1_output.iterations == 0 or p2_output.iterations == 0:
            return
        self.data.append(
            (
                get_output_value(p1_output, p1_mode),
                get_output_value(p2_output, p2_mode),
            )
        )

    def check_for_consensus(self, n: int, ff: float) -> int | None:
        if n == 0 or ff == 0.0 or len(self.data) < n:
            return None
        for v1, v2 in self.data[-n:]:
            a = _inverse_sigmoid(v1)
            b = _inverse_sigmoid(v2)
            if not ((a >= ff and b >= ff) or (a <= -ff and b <= -ff)):
                return None
        return oak.RESULT_WIN if self.data[-1][0] > 0.5 else oak.RESULT_LOSE


def flush_buffer(buf, directory: str, counter: AtomicCounter) -> None:
    """Flush a BattleFrameBuffer to `<counter>.battle.data` if non-empty."""
    if buf.size > 0:
        idx = counter.next()
        buf.flush(os.path.join(directory, f"{idx}.battle.data"))


def wait_if_suspended(terminated: threading.Event, suspended: threading.Event) -> None:
    """Block in 1s increments while suspended, waking early on termination."""
    while suspended.is_set() and not terminated.is_set():
        terminated.wait(1.0)


@contextlib.contextmanager
def signal_handlers(
    terminated: threading.Event,
    suspended: threading.Event,
    interrupted: threading.Event | None = None,
    suspend_msg: str = "Suspended.\n",
):
    """Install SIGINT / SIGTSTP handlers and restore originals on exit."""
    prev_int = signal.getsignal(signal.SIGINT)
    has_tstp = hasattr(signal, "SIGTSTP")
    prev_tstp = signal.getsignal(signal.SIGTSTP) if has_tstp else None

    def handle_terminate(_signum, _frame) -> None:
        if interrupted is not None:
            interrupted.set()
        terminated.set()
        suspended.clear()

    def handle_suspend(_signum, _frame) -> None:
        if suspended.is_set():
            suspended.clear()
            sys.stdout.write("Resumed.\n")
        else:
            suspended.set()
            sys.stdout.write(suspend_msg)
        sys.stdout.flush()

    signal.signal(signal.SIGINT, handle_terminate)
    if has_tstp:
        signal.signal(signal.SIGTSTP, handle_suspend)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, prev_int)
        if has_tstp and prev_tstp is not None:
            signal.signal(signal.SIGTSTP, prev_tstp)

"""The bot's settings (safari's src/config.py; the visualizer and replay
flags come back with vis/replay)."""

import argparse
import logging
import os
import sys
from enum import Enum, auto


# How the bot selects its final move from the search grid: the members of
# our type 0's strategies
class Policy(Enum):
    bayesian_nash = auto()
    empirical = auto()
    nash = auto()
    prior = auto()
    argmax = auto()


class Selection(Enum):
    sample = auto()
    argmax = auto()


class CustomFormatter(logging.Formatter):
    def format(self, record):
        lvl = "{}".format(record.levelname)
        return "{} {}".format(lvl.ljust(8), record.msg)


def init_logging(level):
    logging.getLogger("websockets").setLevel(logging.INFO)
    logging.getLogger("urllib3").setLevel(logging.INFO)
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(CustomFormatter())
    logger.addHandler(handler)


class BotModes(Enum):
    challenge_user = auto()
    accept_challenge = auto()
    search_ladder = auto()
    # pkmn.bot: the arena pairs bots itself, so just stay online with a team
    arena = auto()


class Format(Enum):
    ou = "gen1ou"


class _Config:
    websocket_uri: str
    login_uri: str | None
    no_login: bool
    username: str
    password: str | None
    user_id: str
    avatar: str | None
    bot_mode: BotModes
    format: Format
    budget: str
    eval: str | None
    quantize: bool
    bandit: str
    matrix_ucb: str
    parallelism: int
    run_count: int
    teams: str
    predictor_teams: str
    predictor_ratio: float
    our_types: int
    foe_types: int
    policy: Policy
    selection: Selection
    policy_min: float
    policy_temp: float
    policy_min_uniform: bool
    skip_bayes: bool
    skip_monochoice: bool
    side_cache: bool
    opponent_budget: dict[str, str]
    user_to_challenge: str | None
    room_name: str | None
    results_file: str | None
    timer_after: float | None
    log_level: str
    seed: int | None

    def configure(self, argv=None):
        parser = argparse.ArgumentParser(prog="python -m oak.bot")
        parser.add_argument(
            "--websocket-uri",
            default=None,
            help="The Showdown websocket URI (defaults to pkmn.bot in arena mode)",
        )
        parser.add_argument("--login-uri", type=str, default=None)
        parser.add_argument(
            "--no-login",
            action="store_true",
            help="Take the name with no login server (a local server with noguestsecurity)",
        )
        parser.add_argument(
            "--ps-username",
            default=os.environ.get("ARENA_BOT_NAME"),
            help="Defaults to $ARENA_BOT_NAME",
        )
        parser.add_argument(
            "--ps-password",
            default=os.environ.get("ARENA_BOT_TOKEN"),
            help="Defaults to $ARENA_BOT_TOKEN, so the token stays off the command line",
        )
        parser.add_argument("--ps-avatar", default=None)
        parser.add_argument(
            "--bot-mode", required=True, choices=[e.name for e in BotModes]
        )
        parser.add_argument(
            "--user-to-challenge",
            default=None,
            help="If bot_mode is `challenge_user`, this is required",
        )
        parser.add_argument("--format", type=Format, default=Format.ou)
        parser.add_argument(
            "--budget",
            type=str,
            default="1000ms",
            help="Search budget per world: iterations (4096) or time (1000ms)",
        )
        parser.add_argument(
            "--eval",
            type=str,
            default=None,
            help="Eval: a .battle.net path for a network, mc, or None (fp) for PokeEngine",
        )
        parser.add_argument(
            "--quantize",
            action="store_true",
            help="Quantize the network eval and its side caches",
        )
        parser.add_argument(
            "--bandit", type=str, default="ucb-1.0", help="Oak bandit algorithm"
        )
        parser.add_argument(
            "--matrix-ucb",
            type=str,
            default="",
            help="Matrix UCB C-INTERVAL-GROW, e.g. 1.0-1-1. Requires network eval",
        )
        parser.add_argument(
            "--run-count",
            type=int,
            default=None,
            help="Battles to play (0 = unlimited; defaults to 0 in arena mode, 1 otherwise)",
        )
        parser.add_argument(
            "--teams",
            type=str,
            required=True,
            help="Our teams (Showdown export or oak's one line a team); one is drawn per battle",
        )
        parser.add_argument(
            "--predictor-teams",
            type=str,
            required=True,
            help="The pool the foe's team is guessed from (e.g. ~/teams1500)",
        )
        parser.add_argument(
            "--predictor-ratio",
            type=float,
            default=0.1,
            help="The pool's last team's prior over its first's (rank decay; 1 is uniform)",
        )
        parser.add_argument(
            "--our-types",
            "--p1-types",
            dest="our_types",
            type=int,
            default=1,
            help="Our types: our real team, then guesses at what the foe could think we have",
        )
        parser.add_argument(
            "--foe-types",
            "--p2-types",
            dest="foe_types",
            type=int,
            default=1,
            help="Guesses at the foe's team (sampled from the pool by prior; repeats merge)",
        )
        parser.add_argument("--threads", type=int)
        parser.add_argument(
            "--policy",
            type=str,
            default=Policy.bayesian_nash.name,
            choices=[e.name for e in Policy],
        )
        parser.add_argument(
            "--selection",
            type=str,
            default=Selection.sample.name,
            choices=[e.name for e in Selection],
        )
        parser.add_argument("--policy-min", type=float, default=0)
        parser.add_argument(
            "--policy-min-uniform",
            action="store_true",
            help="--policy-min is in units of uniform (1/k): 1 drops less-than-uniform actions",
        )
        parser.add_argument("--policy-temp", type=float, default=1)
        parser.add_argument(
            "--skip-bayes",
            action="store_true",
            help="Skip the Bayes-Nash solve (then --policy can't be bayesian_nash)",
        )
        parser.add_argument(
            "--skip-monochoice",
            action="store_true",
            help="Do not search if only one action is possible",
        )
        parser.add_argument(
            "--no-side-cache",
            action="store_true",
            help="Don't precompute network side caches (they are kept per game and shared)",
        )
        parser.add_argument(
            "--opponent-budget",
            action="append",
            default=[],
            metavar="NAME=BUDGET",
            help="A different budget against an opponent (repeatable), e.g. cocoa=1000ms",
        )
        parser.add_argument(
            "--room-name",
            default=None,
            help="If bot_mode is `accept_challenge`, the room to join while waiting",
        )
        parser.add_argument(
            "--results-file",
            type=str,
            default=None,
            help="Append one JSON line per finished battle (with team, opponent, outcome)",
        )
        parser.add_argument(
            "--timer-after",
            type=float,
            default=None,
            metavar="SECONDS",
            help="Send /timer on if the opponent hasn't moved within this many seconds after our choice (0 = immediately; unset = never)",
        )
        parser.add_argument("--log-level", default="DEBUG", help="Python logging level")
        parser.add_argument("--seed", type=int, default=None, help="The bot's RNG seed")

        args = parser.parse_args(argv)
        self.bot_mode = BotModes[args.bot_mode]
        if self.bot_mode == BotModes.arena:
            self.websocket_uri = (
                args.websocket_uri or "wss://pkmn.bot/showdown/websocket"
            )
            self.login_uri = args.login_uri or "https://pkmn.bot/action.php?"
        else:
            assert args.websocket_uri is not None, "--websocket-uri is required"
            self.websocket_uri = args.websocket_uri
            self.login_uri = args.login_uri
        self.no_login = args.no_login
        assert args.ps_username, "--ps-username or ARENA_BOT_NAME is required"
        self.username = args.ps_username
        self.password = args.ps_password
        self.avatar = args.ps_avatar
        self.format = args.format
        self.budget = args.budget
        self.eval = args.eval
        self.quantize = args.quantize
        self.bandit = args.bandit
        self.matrix_ucb = args.matrix_ucb
        self.our_types = max(1, args.our_types)
        self.foe_types = max(1, args.foe_types)
        self.parallelism = args.threads or self.our_types * self.foe_types
        self.policy = Policy[args.policy]
        self.selection = Selection[args.selection]
        self.policy_min = args.policy_min
        self.policy_temp = args.policy_temp
        self.policy_min_uniform = args.policy_min_uniform
        self.skip_bayes = args.skip_bayes
        self.skip_monochoice = args.skip_monochoice
        # side caches only exist for network evals
        self.side_cache = not args.no_side_cache and self.eval not in (
            None,
            "fp",
            "mc",
            "montecarlo",
        )
        assert not (
            self.skip_bayes and self.policy == Policy.bayesian_nash
        ), "--skip-bayes with --policy bayesian_nash"
        self.opponent_budget = {}
        for item in args.opponent_budget:
            name, _, budget = item.partition("=")
            assert budget, f"--opponent-budget wants NAME=BUDGET, got {item}"
            self.opponent_budget[name.strip().lower()] = budget
        if args.run_count is None:
            self.run_count = 0 if self.bot_mode == BotModes.arena else 1
        else:
            self.run_count = args.run_count
        self.teams = os.path.expanduser(args.teams)
        self.predictor_teams = os.path.expanduser(args.predictor_teams)
        self.predictor_ratio = args.predictor_ratio
        assert 0 < self.predictor_ratio <= 1, "--predictor-ratio must be in (0, 1]"
        self.user_to_challenge = args.user_to_challenge
        self.room_name = args.room_name
        self.results_file = (
            os.path.expanduser(args.results_file) if args.results_file else None
        )
        if args.timer_after is not None:
            assert args.timer_after >= 0, "--timer-after must be >= 0"
        self.timer_after = args.timer_after
        self.log_level = args.log_level
        self.seed = args.seed
        if self.bot_mode == BotModes.challenge_user:
            assert (
                self.user_to_challenge is not None
            ), "challenge_user needs --user-to-challenge"


Config = _Config()

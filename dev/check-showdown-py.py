"""Smoke test of oak.showdown on Showdown's own battles.

Replays a dump from cpp/tests/showdown/play.cjs (Showdown's simulator, both
players' streams and requests) through one oak.showdown.Client per player.
At each decision with two or more options: a Sampler on the client, WORLDS
guesses and their worlds, and

- the options against each world's libpkmn choices (Client.engine_choices):
  counts the options a world doesn't allow (-1; the bookkeeping's known
  mismatches, rare);
- one decision in EVERY: oak.search.run on each world (Monte Carlo eval, a
  small budget), and every option that maps to a choice must be among the
  search output's choices for our side;
- our own types: a guess at our side as the foe has seen it, its battle
  searched once too;
- the choice Showdown's player made is sent (Client.choose).

    node cpp/tests/showdown/play.cjs 20 1 TEAMS.txt > dump.txt
    PYTHONPATH=src python3 dev/check-showdown-py.py dump.txt [POOL] [WORLDS] [EVERY]

POOL defaults to ~/teams1500. Exits nonzero on a failed check.
"""

import os
import random
import sys
from collections import Counter

import oak
import oak.search as search
import oak.showdown as sd


def main():
    dump = sys.argv[1]
    pool = sd.Pool(
        sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/teams1500")
    )
    worlds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    every = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    rng = random.Random(1)
    n = Counter()
    clients = [None, None]
    channel, text = -1, []
    eval_ = search.parse_eval("mc", False)
    bandit = search.parse_bandit("ucb-1.0")

    def decide(c):
        n["decisions"] += 1
        s = sd.Sampler(pool, c)
        n["matching teams"] += s.matches()
        for w in range(worlds):
            g = s.guess(rng.getrandbits(64))
            n["guess: " + g.source] += 1
            world = s.world(g, rng.getrandbits(64))
            ec = c.engine_choices(world.battle)
            if len(ec) != c.n:
                n["FAIL engine_choices length"] += 1
            n["options"] += c.n
            n["options a world doesn't allow"] += sum(x < 0 for x in ec)
            if n["decisions"] % every or w:
                continue
            out = search.run(
                world.battle,
                world.durations,
                search.Iterations(64),
                bandit,
                search.Node(),
                eval_,
            )
            ours = out.p1 if c.viewer == 0 else out.p2
            choices = list(ours.choices)[: ours.k]
            n["searches"] += 1
            for x in ec:
                if x >= 0 and x not in choices:
                    n["FAIL an option's choice not in the search's"] += 1
            own = world.own(pool)
            mine = own.guess(rng.getrandbits(64))
            b = own.battle(mine)
            search.run(
                b, world.durations, search.Iterations(16), bandit, search.Node(), eval_
            )
            n["own: searches"] += 1
            n["own: matching teams"] += own.matches()

    for line in open(dump):
        line = line.rstrip("\n")
        if channel >= 0:
            if line == ".":
                if channel > 0 and clients[channel - 1] is not None:
                    try:
                        clients[channel - 1].feed("\n".join(text) + "\n")
                    except Exception as e:  # noqa: BLE001
                        n["FAIL feed: " + str(e)[:60]] += 1
                        clients[channel - 1] = None
                text, channel = [], -1
            else:
                text.append(line)
            continue
        if line.startswith("B "):
            clients = [sd.Client(), sd.Client()]
            n["battles"] += 1
        elif line.startswith("U "):
            channel = int(line[2:])
        elif line.startswith("R "):
            c = clients[int(line[2])]
            if c is None:
                continue
            try:
                if c.request(line[4:]) and c.n > 1:
                    decide(c)
            except Exception as e:  # noqa: BLE001
                n["FAIL request: " + str(e)[:60]] += 1
                clients[int(line[2])] = None
        elif line.startswith("X "):
            c = clients[int(line[2])]
            if c is None:
                continue
            made = line[4:]
            for i in range(c.n):
                if c.choice(i).split(" ", 1)[1].split("|")[0] == made:
                    c.choose(i)
                    break
            else:
                n["FAIL Showdown's choice not among the options"] += 1
    for k, v in sorted(n.items()):
        print(f"  {k:45s} {v}")
    failed = sum(v for k, v in n.items() if k.startswith("FAIL"))
    print(f"check-showdown-py: {failed} failures")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

"""Showdown tracking and determinization (cpp/include/showdown, determinize).

    c = Client(); c.feed(room_text); if c.request(json): ...
    s = Sampler(pool, c); w = s.world(s.guess(seed), seed)
    oak.search.run(w.battle, w.durations, ...)  # then c.engine_choices(w.battle)

Battles and durations are oak.Battle / oak.Durations.
"""

import os

import oak  # noqa: F401 (registers oak.Battle and oak.Durations first)

if ("OAK_DEBUG" in os.environ) and (os.environ["OAK_DEBUG"] != "0"):
    from ._native.Debug.pyoakshowdown import *  # noqa: F401,F403
else:
    from ._native.Release.pyoakshowdown import *  # noqa: F401,F403

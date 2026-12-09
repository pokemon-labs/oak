"""Showdown-view self-play env, MMD rollouts, and tokenizing client (env)."""

import os

if ("OAK_DEBUG" in os.environ) and (os.environ["OAK_DEBUG"] != "0"):
    from ._native.Debug.env import *  # noqa: F401,F403
else:
    from ._native.Release.env import *  # noqa: F401,F403

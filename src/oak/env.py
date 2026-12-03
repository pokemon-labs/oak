"""Showdown-view self-play env, MMD rollouts, and tokenizing client (pyoakenv)."""

import os

if ("OAK_DEBUG" in os.environ) and (os.environ["OAK_DEBUG"] != "0"):
    from ._native.Debug.pyoakenv import *  # noqa: F401,F403
else:
    from ._native.Release.pyoakenv import *  # noqa: F401,F403

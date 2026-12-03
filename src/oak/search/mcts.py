"""C++ simultaneous-move MCTS bindings (pyoaksearch)."""

import os

if ("OAK_DEBUG" in os.environ) and (os.environ["OAK_DEBUG"] != "0"):
    from .._native.Debug.pyoaksearch import *  # noqa: F401,F403
else:
    from .._native.Release.pyoaksearch import *  # noqa: F401,F403

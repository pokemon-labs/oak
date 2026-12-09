"""C++ simultaneous-move MCTS bindings (mcts)."""

import os

if ("OAK_DEBUG" in os.environ) and (os.environ["OAK_DEBUG"] != "0"):
    from .._native.Debug.mcts import *  # noqa: F401,F403
else:
    from .._native.Release.mcts import *  # noqa: F401,F403

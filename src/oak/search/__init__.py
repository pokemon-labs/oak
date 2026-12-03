"""Search algorithms: oak.search.mcts (C++ simultaneous-move MCTS) and oak.search.mmd."""

import os

if os.environ.get("OAK_MINIMAL") != "1":
    from .mcts import *  # noqa: F401,F403

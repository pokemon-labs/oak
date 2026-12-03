"""Torch-free C++ / Apple Metal causal net forward pass (pyoaknet)."""

import os

if ("OAK_DEBUG" in os.environ) and (os.environ["OAK_DEBUG"] != "0"):
    from ..._native.Debug.pyoaknet import *  # noqa: F401,F403
else:
    from ..._native.Release.pyoaknet import *  # noqa: F401,F403

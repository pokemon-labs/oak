import os

if os.environ.get("OAK_MINIMAL") != "1":
    if ("OAK_DEBUG" in os.environ) and (os.environ["OAK_DEBUG"] != "0"):
        print("OAK DEBUG")
        from ._native.Debug.pyoak import *
    else:
        from ._native.Release.pyoak import *

    from . import util
    from . import common_args

__version__ = "1.2.0"

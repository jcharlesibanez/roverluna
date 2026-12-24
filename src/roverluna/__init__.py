"""roverluna: a lunar surface and cave training environment for autonomous roverlings."""

import os

import warp as wp

if not os.environ.get("ROVERLUNA_VERBOSE"):
    wp.config.log_level = wp.LOG_WARNING
# field initializes Warp when physics or rendering is loaded.
__version__ = "0.1.0"

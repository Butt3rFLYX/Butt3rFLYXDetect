"""Keeps the Ultralytics library from sending its anonymous usage statistics."""
from __future__ import annotations

import importlib

# Where the library keeps its sender: current versions first, then older ones.
_EVENT_MODULES = ("ultralytics.utils.events", "ultralytics.hub.utils")


def disable_usage_statistics() -> bool:
    """Switch the sender off for this run of the program. Call it before a model is used.

    The library's saved settings are not changed, because other programs on the computer use them too.
    Returns False if the sender was not found, for example after a change in a new library version.
    """
    for name in _EVENT_MODULES:
        try:
            events = importlib.import_module(name).events
        except (ImportError, AttributeError):
            continue
        if hasattr(events, "enabled"):
            events.enabled = False
            return True
    print("Warning: could not switch off the usage statistics of the Ultralytics library. "
          "Run 'yolo settings sync=False' to switch them off.")
    return False

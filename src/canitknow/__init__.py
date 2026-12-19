"""CanItKnow? - find the AI failures that a smarter model can't fix.

    canitknow run my_agent.py            # nothing to change: see what your tools sent
                                         # and the model never received

    from canitknow import watch          # or watch one function of your own

    @watch
    def your_function(result): ...       # then run your app, then: canitknow report

    from canitknow import check          # or check a few cases you wrote yourself

    print(check(cases, your_function))

See https://github.com/DevWebDJ/canitknow
"""
from .blind import BlindSpots, blind_spots
from .casefile import CaseFile, builtin, drop, keep, load
from .dropped import Dropped
from .traffic import Cut, Hidden, Recording, Traffic, assert_nothing_hidden, find_hidden, load_recordings, record, watch
from .core import Case, CaseError, Fix, Lost, Mixup, Report, Step, assert_can_know, check

__version__ = "1.0.0"


def __getattr__(name: str):
    if name == "watch_tool":            # loaded on first use: importing canitknow.auto starts the watching
        from .auto import watch_tool
        return watch_tool
    raise AttributeError(f"module 'canitknow' has no attribute {name!r}")

__all__ = [
    "check", "assert_can_know", "blind_spots",
    "watch", "record", "find_hidden", "load_recordings", "assert_nothing_hidden", "Traffic", "Hidden", "Cut", "Recording", "Dropped", "watch_tool",
    "Case", "Report", "Mixup", "Lost", "Fix", "Step", "BlindSpots", "CaseError",
    "CaseFile", "load", "builtin", "keep", "drop",
    "__version__",
]

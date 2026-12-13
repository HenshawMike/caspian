"""Project Caspian Test Suite (core/, phases_1_18/, phase19/)."""
from pathlib import Path as _Path

_HERE = _Path(__file__).resolve().parent
for _sub in ("core", "phases_1_18", "phase19", "phase20"):
    _p = str(_HERE / _sub)
    if _p not in __path__:
        __path__.append(_p)

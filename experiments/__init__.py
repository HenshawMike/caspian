"""Project Caspian Experiments Package.

Organized into clean subpackages:
  - experiments/core/                (shared logging, safe I/O, investigation, baselines)
  - experiments/phase19/             (Phase 19–19H runners and benchmarks)
  - experiments/archive_phases_1_18/ (historical Phase 1–18d runners)
  - experiments/analyzers/           (analysis and audit scripts)
  - experiments/report_generators/   (DOCX / PDF / curriculum generators)

Extends __path__ so both `experiments.<subpkg>.<mod>` and legacy `experiments.<mod>` imports work seamlessly.
"""
from pathlib import Path as _Path

_HERE = _Path(__file__).resolve().parent
for _sub in ("core", "phase19", "phase20", "archive_phases_1_18", "analyzers", "report_generators"):
    _p = str(_HERE / _sub)
    if _p not in __path__:
        __path__.append(_p)

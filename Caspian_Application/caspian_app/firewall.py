"""Runtime Semantic Firewall for Caspian Application telemetry payloads."""
from __future__ import annotations

import re
from typing import Any, Iterable

FORBIDDEN_SEMANTIC_TOKENS = (
    "food",
    "hazard",
    "danger",
    "reward",
    "beneficial",
    "harmful",
    "resource",
    "target_label",
    "enemy",
    "good",
    "bad",
    "positive",
    "negative",
    "expected_outcome",
    "goal",
    "threat",
)

_TOKEN_PATTERN = re.compile(
    r"(?:^|[^a-z0-9])(" + "|".join(re.escape(t) for t in FORBIDDEN_SEMANTIC_TOKENS) + r")(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


class SemanticFirewallViolation(ValueError):
    """Raised when forbidden human semantic tokens appear in telemetry fields."""


def _check_text(text: str, path: str) -> None:
    m = _TOKEN_PATTERN.search(text)
    if m:
        raise SemanticFirewallViolation(
            f"Forbidden semantic token {m.group(1)!r} detected at {path!r}: {text!r}"
        )


def assert_semantic_purity(payload: Any, path: str = "root") -> None:
    """Recursively verify that column names, dict keys, and string metadata contain no semantic labels."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            if isinstance(k, str):
                _check_text(k, f"{path}.key")
            assert_semantic_purity(v, f"{path}.{k}")
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            assert_semantic_purity(item, f"{path}[{idx}]")
    elif isinstance(payload, str):
        _check_text(payload, path)


def check_column_names(columns: Iterable[str]) -> None:
    """Verify CSV/JSON field headers against the Semantic Firewall."""
    for col in columns:
        _check_text(str(col), f"column:{col}")

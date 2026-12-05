"""Input validation helpers shared by all API routes.

Each helper reads one named value from a mapping (query string or JSON body),
checks its type and range, and raises ApiError with a clear message otherwise.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


class ApiError(Exception):
    """An input problem that should be reported to the client as HTTP 400."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def _raw(source: Mapping[str, Any], name: str) -> Any:
    value = source.get(name)
    if isinstance(value, str) and value.strip() == "":
        return None
    return value


def get_float(source: Mapping[str, Any], name: str, default: float | None,
              lo: float, hi: float) -> float:
    """Read a finite number between lo and hi (inclusive)."""
    value = _raw(source, name)
    if value is None:
        if default is None:
            raise ApiError(f"Missing parameter '{name}'.")
        return float(default)
    if isinstance(value, bool):
        raise ApiError(f"Parameter '{name}' must be a number.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ApiError(f"Parameter '{name}' must be a number.") from None
    if not math.isfinite(number):
        raise ApiError(f"Parameter '{name}' must be a finite number.")
    if number < lo or number > hi:
        raise ApiError(f"Parameter '{name}' must be between {lo:g} and {hi:g}.")
    return number


def get_int(source: Mapping[str, Any], name: str, default: int | None,
            lo: int, hi: int) -> int:
    """Read a whole number between lo and hi (inclusive)."""
    value = _raw(source, name)
    if value is None:
        if default is None:
            raise ApiError(f"Missing parameter '{name}'.")
        return int(default)
    if isinstance(value, bool):
        raise ApiError(f"Parameter '{name}' must be a whole number.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ApiError(f"Parameter '{name}' must be a whole number.") from None
    if not math.isfinite(number) or number != math.floor(number):
        raise ApiError(f"Parameter '{name}' must be a whole number.")
    if number < lo or number > hi:
        raise ApiError(f"Parameter '{name}' must be between {lo} and {hi}.")
    return int(number)


def get_choice(source: Mapping[str, Any], name: str, default: str,
               choices: Sequence[str]) -> str:
    """Read one value from a fixed list of words."""
    value = _raw(source, name)
    if value is None:
        return default
    if not isinstance(value, str) or value not in choices:
        raise ApiError(f"Parameter '{name}' must be one of: {', '.join(choices)}.")
    return value


def get_bool(source: Mapping[str, Any], name: str, default: bool) -> bool:
    """Read a true or false flag."""
    value = _raw(source, name)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("1", "true", "yes", "on"):
        return True
    if isinstance(value, str) and value.lower() in ("0", "false", "no", "off"):
        return False
    raise ApiError(f"Parameter '{name}' must be true or false.")


def json_body(request_json: Any) -> Mapping[str, Any]:
    """Return the JSON body as a mapping, or raise a clear error."""
    if not isinstance(request_json, dict):
        raise ApiError("The request body must be a JSON object.")
    return request_json

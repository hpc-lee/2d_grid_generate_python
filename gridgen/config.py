"""Configuration loading and validation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


class ConfigError(ValueError):
    """Raised when a configuration file is missing or invalid."""


def remove_comment_keys(data: Any) -> Any:
    """Recursively drop dictionary keys starting with ``#``."""
    if isinstance(data, dict):
        result = {}
        for key, value in data.items():
            if not str(key).startswith("#"):
                result[key] = remove_comment_keys(value)
        return result
    if isinstance(data, list):
        return [remove_comment_keys(item) for item in data]
    return data


def load_config(path: str | Path) -> Dict[str, Any]:
    """Read a JSON configuration, stripping comment keys."""
    cfg_path = Path(path)
    try:
        with cfg_path.open("r", encoding="utf-8") as fp:
            raw = json.load(fp)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {cfg_path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"invalid JSON in {cfg_path} (line {exc.lineno}, "
            f"column {exc.colno}): {exc.msg}"
        ) from exc
    except OSError as exc:
        raise ConfigError(f"cannot read config file {cfg_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"config file {cfg_path} must contain a JSON object")
    return remove_comment_keys(raw)


def require_keys(cfg: Mapping[str, Any], keys: Sequence[str],
                 section: str = "config") -> None:
    """Raise :class:`ConfigError` if any required key is missing."""
    missing = [key for key in keys if key not in cfg]
    if missing:
        raise ConfigError(
            f"{section}: missing required field(s): {', '.join(missing)}"
        )


def as_int(value: Any, path: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path}: expected an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{path}: must be >= {minimum}, got {value}")
    return int(value)


def as_float(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path}: expected a number, got {value!r}")
    return float(value)


def as_bool_int(value: Any, path: str) -> int:
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, int) and value in (0, 1):
        return value
    raise ConfigError(f"{path}: expected 0 or 1, got {value!r}")

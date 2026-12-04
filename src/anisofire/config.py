"""Configuration loading with YAML inheritance, dotted overrides, and path resolution."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml


class Section:
    """A read-only, attribute-accessible view over a nested mapping."""

    __slots__ = ("_data", "_root")

    def __init__(self, data: Mapping[str, Any], root: Path):
        object.__setattr__(self, "_data", dict(data))
        object.__setattr__(self, "_root", root)

    def __getattr__(self, name: str) -> Any:
        try:
            value = self._data[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
        return _wrap(value, self._root)

    def __getitem__(self, key: str) -> Any:
        return _wrap(self._data[key], self._root)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def get(self, dotted: str, default: Any = None) -> Any:
        """Get a nested value using a dotted path, e.g. ``get("h3.resolution")``."""
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return _wrap(node, self._root)

    def resolve(self, dotted_or_path: str | os.PathLike[str]) -> Path:
        """Resolve a path relative to the project root."""
        p = Path(dotted_or_path)
        return p if p.is_absolute() else (self._root / p).resolve()


def _wrap(value: Any, root: Path) -> Any:
    if isinstance(value, Mapping):
        return Section(value, root)
    if isinstance(value, list):
        return [_wrap(v, root) for v in value]
    return value


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` without mutating either."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in out
            and isinstance(out[key], Mapping)
            and isinstance(value, Mapping)
        ):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_raw(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    seen = seen or set()
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Circular config inheritance involving {path}")
    seen.add(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, Mapping):
        raise TypeError(f"Config root must be a mapping, got {type(raw)!r}")

    base_name = raw.pop("_base_", None)
    if base_name:
        base_path = (path.parent / str(base_name)).resolve()
        base = _load_raw(base_path, seen)
        raw = deep_merge(base, raw)
    return dict(raw)


def _apply_override(raw: dict[str, Any], item: str) -> None:
    if "=" not in item:
        raise ValueError(f"Override must be key=value, got {item!r}")
    dotted, value_text = item.split("=", 1)
    keys = [k.strip() for k in dotted.split(".") if k.strip()]
    if not keys:
        raise ValueError(f"Empty override key in {item!r}")
    node = raw
    for key in keys[:-1]:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            raise TypeError(f"Cannot set {dotted!r}: {key!r} is not a mapping")
    node[keys[-1]] = yaml.safe_load(value_text)


class Config(Section):
    """Project configuration. Attribute access works for nested sections."""

    def __init__(self, raw: Mapping[str, Any], path: Path | None = None):
        root = path.resolve().parent.parent if path is not None else Path.cwd().resolve()
        super().__init__(raw, root)
        object.__setattr__(self, "source_path", path.resolve() if path else None)

    @property
    def root(self) -> Path:
        return self._root

    def path_for(self, key: str) -> Path:
        """Resolve a path from the ``paths`` section, creating it if needed."""
        value = self.get(f"paths.{key}")
        if value is None:
            raise KeyError(f"paths.{key} is not configured")
        p = self.resolve(value)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def ensure_dirs(self) -> dict[str, Path]:
        out: dict[str, Path] = {}
        paths = self.get("paths")
        if isinstance(paths, Section):
            for key in paths:
                out[key] = self.path_for(key)
        return out

    def with_overrides(self, overrides: Iterable[str]) -> "Config":
        raw = self.as_dict()
        for item in overrides:
            _apply_override(raw, item)
        return Config(raw, self.source_path)

    def to_yaml(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.as_dict(), fh, sort_keys=False)


def load_config(
    path: str | os.PathLike[str] = "configs/default.yaml",
    overrides: Iterable[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Config:
    """Load a config file, apply ``_base_`` inheritance and dotted overrides.

    Environment variables (optional):
      ANISOFIRE_GEE_PROJECT   -> gee.project
      ANISOFIRE_DSN           -> db.dsn (not present by default)
      ANISOFIRE_GRASS         -> grass.executable
      ANISOFIRE_DATA          -> paths.data
    """
    env = env or os.environ
    p = Path(path)
    raw = _load_raw(p)
    for item in overrides or []:
        _apply_override(raw, item)

    env_map = {
        "ANISOFIRE_GEE_PROJECT": ("gee", "project"),
        "ANISOFIRE_DSN": ("db", "dsn"),
        "ANISOFIRE_GRASS": ("grass", "executable"),
        "ANISOFIRE_DATA": ("paths", "data"),
    }
    for env_key, (section, key) in env_map.items():
        value = env.get(env_key)
        if value:
            raw.setdefault(section, {})[key] = value

    return Config(raw, p)

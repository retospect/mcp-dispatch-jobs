"""Entry-point discovery for mcp-dispatch-jobs capability manifests."""

import importlib.metadata as _metadata
import logging as _logging
import re as _re
import threading as _threading
from collections.abc import Mapping as _Mapping
from dataclasses import dataclass as _dataclass
from types import MappingProxyType as _MappingProxyType
from typing import Any as _Any
from typing import cast as _cast

from mcp_dispatch_jobs import GROUP as _GROUP
from mcp_dispatch_jobs.declare import Capability as _Capability
from mcp_dispatch_jobs.testing import check_capability as _check_capability

_logger = _logging.getLogger(__name__)
_NORM_RE = _re.compile(r"[-_.]+")
_EMPTY: _Mapping[str, str] = _MappingProxyType({})
_EMPTY_SOURCES: _Mapping[str, tuple[str, str]] = _MappingProxyType({})
_MAX_REASON_LEN = 256
_FALLBACK_REASON = "<unformattable error>"
_ENUMERATION = "<enumeration>"
_LOCK = _threading.Lock()
_CACHE: dict[tuple[str, tuple[tuple[str, str], ...]], "Discovery"] = {}


@_dataclass(frozen=True)
class Discovery:
    found: _Mapping[str, _Capability]
    broken: _Mapping[str, str]
    sources: _Mapping[str, tuple[str, str]]


@_dataclass(frozen=True)
class _Outcome:
    """Plain values describing one entry point: ``reason`` is None or ``caps`` is None."""

    name: str | None  # None when the name itself could not be read
    sort_key: str
    dist: str
    caps: tuple[tuple[str, _Capability], ...] | None
    reason: str | None


class _Refused(Exception):
    """A rule violation whose message (built here, a plain str) is the reason itself."""


def _norm(name: str) -> str:
    return _NORM_RE.sub("-", name).lower()


def _truncate(text: str) -> str:
    return text if len(text) <= _MAX_REASON_LEN else text[: _MAX_REASON_LEN - 3] + "..."


def _reason(exc: BaseException) -> str:
    """Truncated repr() of a caught error, built inside its own guard."""
    try:
        if type(exc) is _Refused:
            return _truncate(str.__str__(exc.args[0]))
        raw = repr(exc)
        return _truncate(raw if type(raw) is str else str.__str__(raw))
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:
        return _FALLBACK_REASON


def _text(obj: object, attr: str) -> str:
    """Read ``obj.attr`` as a plain str; a raising or non-str attribute is a failure."""
    raw = getattr(obj, attr)
    if not issubclass(type(raw), str):
        raise TypeError(f"{attr} must be str, got {type(raw).__name__}")
    return str.__str__(raw)


def _inspect(ep: _Any, group: str, reserved: _Mapping[str, str]) -> _Outcome:
    """Everything that touches one entry point; returns plain values, never a callable."""
    name: str | None = None
    dist = ""
    try:
        name = _text(ep, "name")
        if not name:
            raise ValueError("entry point has an empty name")
        value = _text(ep, "value")
        ep_group = _text(ep, "group")
        raw_dist = ep.dist
        if raw_dist is None:
            raise ValueError("entry point has no distribution")
        dist = _text(raw_dist, "name")
        if not dist:
            raise ValueError("entry point's distribution has an empty name")
        if ep_group != group:
            raise ValueError(f"entry point group {ep_group!r} is not {group!r}")
        if _norm(name) != _norm(dist):
            raise ValueError(
                f"entry-point name {name!r} does not match distribution {dist!r}"
            )
        if ":" in value:
            raise ValueError(f"entry point {name!r} must name a module, got {value!r}")
        raw_caps = ep.load().CAPABILITIES
        if not issubclass(type(raw_caps), tuple):
            raise TypeError(
                f"CAPABILITIES must be a tuple, got {type(raw_caps).__name__}"
            )
        caps: list[tuple[str, _Capability]] = []
        for cap in tuple(raw_caps):
            _check_capability(cap)
            cap_name = _text(cap, "name")
            if any(cap_name == seen for seen, _ in caps):
                raise ValueError(f"duplicate declaration of {cap_name!r} in {name!r}")
            owner = reserved.get(cap_name)
            if owner is not None and _norm(dist) != _norm(owner):
                raise _Refused(f"name {cap_name} owned by {owner}")
            caps.append((cap_name, cap))
        return _Outcome(name, name, dist, tuple(caps), None)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        return _Outcome(name, name or "", dist, None, _reason(exc))


def _run(
    group: str, points: object, reserved: _Mapping[str, str]
) -> tuple[Discovery, bool]:
    try:
        raw = list(_metadata.entry_points(group=group) if points is None else points)  # type: ignore[call-overload]
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        reason = _reason(exc)
        _logger.error("Cannot enumerate capability entry points: %s", reason)
        return Discovery(
            _MappingProxyType({}),
            _MappingProxyType({_ENUMERATION: reason}),
            _EMPTY_SOURCES,
        ), False

    staged = sorted(
        ((_inspect(ep, group, reserved), pos) for pos, ep in enumerate(raw)),
        key=lambda item: (item[0].sort_key, item[1]),
    )
    broken: dict[str, str] = {}

    def fail(pos: int, name: str | None, reason: str) -> None:
        key = (
            f"#{pos}" if name is None else f"#{pos} {name}"
        )  # position is unique per entry
        _logger.error("Skipping broken capability entry %r: %s", key, reason)
        broken[key] = reason

    loaded = []
    for out, pos in staged:
        if out.caps is None:
            # Rule 4: a successfully formatted reason is used even when empty.
            fail(
                pos,
                out.name,
                out.reason if out.reason is not None else _FALLBACK_REASON,
            )
        else:
            loaded.append((out, pos))

    declared_by: dict[str, list[int]] = {}
    for i, (out, _) in enumerate(loaded):
        for cap_name, _ in out.caps or ():
            declared_by.setdefault(cap_name, []).append(i)
    clash: dict[int, str] = {}
    for cap_name, idxs in declared_by.items():
        if len(idxs) > 1:
            if cap_name in reserved:
                why = f"ambiguous duplicate declaration of {cap_name!r} from owner {reserved[cap_name]}"
            else:
                why = f"clashing declarations for {cap_name!r} ({', '.join(loaded[i][0].dist for i in idxs)})"
            for i in idxs:
                clash.setdefault(i, _truncate(why))

    found: dict[str, _Capability] = {}
    sources: dict[str, tuple[str, str]] = {}
    for i, (out, pos) in enumerate(loaded):
        if i in clash:
            fail(pos, out.name, clash[i])
            continue
        for cap_name, cap in out.caps or ():
            found[cap_name] = cap
            sources[cap_name] = (_cast(str, out.name), out.dist)
    return Discovery(
        _MappingProxyType(found), _MappingProxyType(broken), _MappingProxyType(sources)
    ), True


def discover(
    group: str = _GROUP,
    *,
    points: object = None,
    reserved: _Mapping[str, str] = _EMPTY,
) -> Discovery:
    """Discover and validate capability manifests registered under ``group``.

    Every entry point is hostile input. Enumerating them is guarded: if it
    fails, the result has no capabilities and one broken entry, ``"<enumeration>"``.
    Each entry is then handled by one function that reads its name, value,
    group and distribution (a raising attribute is a failure), loads it, and
    copies and validates ``CAPABILITIES``, returning plain values. Guards catch
    ``BaseException`` (so ``Exception`` and its subclasses too) except
    ``KeyboardInterrupt`` and ``SystemExit``, which propagate. Broken entries
    are logged at ``ERROR`` and recorded in ``Discovery.broken`` under a key the
    caller builds, ``"#<position> <name>"`` (``"#<position>"`` if the name was
    unreadable), with a truncated ``repr()`` reason and a constant fallback.
    """
    if points is not None:
        return _run(group, points, reserved)[0]
    cache_key = (group, tuple(sorted(reserved.items())))
    with _LOCK:
        cached = _CACHE.get(cache_key)
    if cached is not None:
        return cached
    result, cacheable = _run(group, None, reserved)
    if not cacheable:
        return result
    with _LOCK:
        return _CACHE.setdefault(cache_key, result)


def clear() -> None:
    """Drop the per-process discovery cache."""
    with _LOCK:
        _CACHE.clear()


__all__ = ["Discovery", "discover", "clear"]  # noqa: RUF022

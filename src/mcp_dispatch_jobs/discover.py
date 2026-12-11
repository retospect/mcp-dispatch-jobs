"""Entry-point discovery for mcp-dispatch-jobs capability manifests."""

from collections.abc import Mapping as _Mapping
from dataclasses import dataclass as _dataclass
import importlib.metadata as _metadata
import logging as _logging
import re as _re
import threading as _threading
from types import MappingProxyType as _MappingProxyType

from mcp_dispatch_jobs import GROUP as _GROUP
from mcp_dispatch_jobs.declare import Capability as _Capability
from mcp_dispatch_jobs.testing import check_capability as _check_capability

_logger = _logging.getLogger(__name__)
_NORM_RE = _re.compile(r"[-_.]+")
_EMPTY_RESERVED: _Mapping[str, str] = _MappingProxyType({})

_LOCK = _threading.Lock()
_CACHE: dict[tuple[str, tuple[tuple[str, str], ...]], "Discovery"] = {}


@_dataclass(frozen=True)
class Discovery:
    found: _Mapping[str, _Capability]
    broken: _Mapping[str, str]
    sources: _Mapping[str, tuple[str, str]]


def _normalize_dist(name: str) -> str:
    return _NORM_RE.sub("-", name).lower()


def _to_plain_str(value: object, field: str) -> str:
    if type(value) is str:
        return value
    if issubclass(type(value), str):
        return str.__str__(value)
    raise TypeError(f"entry point {field} must be str, got {type(value).__name__}")


def _inspect_entry(
    ep: object,
) -> tuple[tuple[str, str, str], str, str, str | None, str | None, object]:
    """Read entry-point metadata once inside per-entry guards.

    Returns ``(sort_key, ep_name, ep_value, dist_name, early_error, ep)``.
    Any ``Exception`` raised while reading ``ep.name``, ``ep.value``,
    ``ep.dist``, or ``ep.dist.name`` is captured as ``early_error`` and the
    failing sort-key component falls back to a safe plain ``str`` (``ep_name``
    where available, otherwise ``""``) so sorting never fails and sibling
    entries are unaffected.
    """
    ep_name = ""
    ep_value = ""
    dist_name: str | None = None
    early_error: str | None = None

    try:
        raw_name = getattr(ep, "name", None)
        if raw_name is not None:
            ep_name = _to_plain_str(raw_name, "name")
    except Exception as exc:
        early_error = _format_exception(exc)

    try:
        raw_value = getattr(ep, "value", None)
        if raw_value is not None:
            ep_value = _to_plain_str(raw_value, "value")
    except Exception as exc:
        if early_error is None:
            early_error = _format_exception(exc)

    if early_error is None:
        try:
            dist = getattr(ep, "dist", None)
            if dist is not None:
                raw_dist_name = getattr(dist, "name", None)
                if raw_dist_name is not None:
                    dist_name = _to_plain_str(raw_dist_name, "dist.name")
        except Exception as exc:
            early_error = _format_exception(exc)

    sort_key = (ep_name, dist_name or "", ep_value)
    return (sort_key, ep_name, ep_value, dist_name, early_error, ep)


def _format_exception(exc: Exception) -> str:
    """Format an exception as '<TypeName>: <detail>' without letting formatting raise."""
    exc_type = type(exc)
    try:
        type_name = str.__str__(str(exc_type.__name__))
    except Exception:
        type_name = "Exception"
    try:
        detail = str.__str__(str(exc))
    except Exception:
        try:
            detail = str.__str__(repr(exc_type))
        except Exception:
            detail = "<unformattable>"
    return f"{type_name}: {detail}"


def _format_broken(entries: list[tuple[str, str, str]]) -> _Mapping[str, str]:
    name_counts: dict[str, int] = {}
    for ep_name, _, _ in entries:
        name_counts[ep_name] = name_counts.get(ep_name, 0) + 1

    result: dict[str, str] = {}
    for ep_name, ep_value, reason in entries:
        if name_counts[ep_name] == 1:
            key = ep_name
        else:
            base = f"{ep_name} ({ep_value})" if ep_value else ep_name
            key = base
            suffix = 2
            while key in result:
                key = f"{base} #{suffix}"
                suffix += 1
        result[key] = reason
    return _MappingProxyType(result)


def _run_discover(
    group: str,
    points: object,
    reserved: _Mapping[str, str],
) -> Discovery:
    if points is None:
        raw_points = list(_metadata.entry_points(group=group))
    else:
        raw_points = list(points)

    inspected = [_inspect_entry(ep) for ep in raw_points]
    inspected.sort(key=lambda item: item[0])

    broken_entries: list[tuple[str, str, str]] = []
    # Valid entries surviving pass 1: (ep_name, ep_value, dist_name, ((cap_name, cap), ...))
    loaded_entries: list[tuple[str, str, str, tuple[tuple[str, _Capability], ...]]] = []

    for _, ep_name, ep_value, dist_name, early_error, ep in inspected:
        if early_error is not None:
            _logger.error("Skipping broken capability entry %r: %s", ep_name, early_error)
            broken_entries.append((ep_name, ep_value, early_error))
            continue

        if not dist_name:
            reason = "ValueError: entry point has no distribution"
            _logger.error("Skipping broken capability entry %r: %s", ep_name, reason)
            broken_entries.append((ep_name, ep_value, reason))
            continue

        if _normalize_dist(ep_name) != _normalize_dist(dist_name):
            reason = (
                f"ValueError: entry-point name {ep_name!r} does not match "
                f"distribution {dist_name!r}"
            )
            _logger.error("Skipping broken capability entry %r: %s", ep_name, reason)
            broken_entries.append((ep_name, ep_value, reason))
            continue

        if ":" in ep_value:
            reason = f"ValueError: entry point {ep_name!r} must name a module, got {ep_value!r}"
            _logger.error("Skipping broken capability entry %r: %s", ep_name, reason)
            broken_entries.append((ep_name, ep_value, reason))
            continue

        ownership_reason: str | None = None
        try:
            mod = ep.load()
            raw_caps = mod.CAPABILITIES
            if not isinstance(raw_caps, tuple):
                raise TypeError(
                    f"CAPABILITIES must be a tuple, got {type(raw_caps).__name__}"
                )
            caps = tuple(raw_caps)

            validated: list[tuple[str, _Capability]] = []
            seen_in_tuple: set[str] = set()
            for cap in caps:
                _check_capability(cap)
                cap_name = str.__str__(cap.name)
                if cap_name in seen_in_tuple:
                    raise ValueError(
                        f"duplicate declaration of {cap_name!r} in {ep_name!r}"
                    )
                seen_in_tuple.add(cap_name)
                validated.append((cap_name, cap))

            norm_dist = _normalize_dist(dist_name)
            for cap_name, _ in validated:
                if cap_name in reserved:
                    owner = reserved[cap_name]
                    if norm_dist != _normalize_dist(owner):
                        ownership_reason = f"name {cap_name} owned by {owner}"
                        break
        except Exception as exc:
            reason = _format_exception(exc)
            _logger.error("Skipping broken capability entry %r: %s", ep_name, reason)
            broken_entries.append((ep_name, ep_value, reason))
            continue

        if ownership_reason is not None:
            _logger.error("Skipping broken capability entry %r: %s", ep_name, ownership_reason)
            broken_entries.append((ep_name, ep_value, ownership_reason))
            continue

        loaded_entries.append((ep_name, ep_value, dist_name, tuple(validated)))

    # Pass 2: detect clashes across all surviving entries
    by_name: dict[str, list[int]] = {}
    for idx, (_, _, _, caps) in enumerate(loaded_entries):
        for cap_name, _ in caps:
            by_name.setdefault(cap_name, []).append(idx)

    clash_reasons: dict[int, str] = {}
    for cap_name, idxs in by_name.items():
        if len(idxs) > 1:
            if cap_name in reserved:
                owner = reserved[cap_name]
                reason = f"ambiguous duplicate declaration of {cap_name!r} from owner {owner}"
            else:
                dists = ", ".join(loaded_entries[i][2] for i in idxs)
                reason = f"clashing declarations for {cap_name!r} ({dists})"
            for i in idxs:
                if i not in clash_reasons:
                    clash_reasons[i] = reason

    found: dict[str, _Capability] = {}
    sources: dict[str, tuple[str, str]] = {}

    for idx, (ep_name, ep_value, dist_name, caps) in enumerate(loaded_entries):
        if idx in clash_reasons:
            reason = clash_reasons[idx]
            _logger.error("Skipping clashing capability entry %r: %s", ep_name, reason)
            broken_entries.append((ep_name, ep_value, reason))
            continue
        for cap_name, cap in caps:
            found[cap_name] = cap
            sources[cap_name] = (ep_name, dist_name)

    return Discovery(
        found=_MappingProxyType(found),
        broken=_format_broken(broken_entries),
        sources=_MappingProxyType(sources),
    )


def discover(
    group: str = _GROUP,
    *,
    points=None,
    reserved: _Mapping[str, str] = _EMPTY_RESERVED,
) -> Discovery:
    """Discover and validate capability manifests registered under ``group``.

    Everything that touches an entry point — reading its name, value, and
    distribution metadata for sorting, loading its manifest, copying and
    validating ``CAPABILITIES``, and formatting failures — runs inside an
    ``except Exception`` guard so no single broken entry point can abort
    discovery or drop another entry. Failed entries are logged at ``ERROR``
    and recorded in ``Discovery.broken``. ``BaseException`` subclasses that
    are not ``Exception`` (such as ``KeyboardInterrupt`` and ``SystemExit``)
    are not caught and propagate to the caller.
    """
    if points is not None:
        return _run_discover(group, points, reserved)

    cache_key = (group, tuple(sorted(reserved.items())))
    with _LOCK:
        cached = _CACHE.get(cache_key)
        if cached is not None:
            return cached

    result = _run_discover(group, None, reserved)

    with _LOCK:
        cached = _CACHE.get(cache_key)
        if cached is not None:
            return cached
        _CACHE[cache_key] = result
        return result


def clear() -> None:
    """Drop the per-process discovery cache."""
    with _LOCK:
        _CACHE.clear()


__all__ = [
    "Discovery",
    "discover",
    "clear",
]

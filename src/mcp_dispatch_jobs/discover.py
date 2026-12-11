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


def _sort_key(ep: object) -> tuple[str, str, str]:
    name = getattr(ep, "name", "") or ""
    dist = getattr(ep, "dist", None)
    dist_name = getattr(dist, "name", "") or "" if dist is not None else ""
    value = getattr(ep, "value", "") or ""
    return (name, dist_name, value)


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

    ordered = sorted(raw_points, key=_sort_key)

    broken_entries: list[tuple[str, str, str]] = []
    # Valid entries surviving pass 1: (ep_name, ep_value, dist_name, caps)
    loaded_entries: list[tuple[str, str, str, tuple[_Capability, ...]]] = []

    for ep in ordered:
        ep_name: str = getattr(ep, "name", "")
        ep_value: str = getattr(ep, "value", "") or ""
        dist = getattr(ep, "dist", None)
        dist_name: str | None = getattr(dist, "name", None) if dist is not None else None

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

        try:
            mod = ep.load()
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            _logger.error("Skipping broken capability entry %r: %s", ep_name, reason)
            broken_entries.append((ep_name, ep_value, reason))
            continue

        if not hasattr(mod, "CAPABILITIES"):
            reason = f"AttributeError: manifest {ep_name!r} has no CAPABILITIES"
            _logger.error("Skipping broken capability entry %r: %s", ep_name, reason)
            broken_entries.append((ep_name, ep_value, reason))
            continue

        caps = mod.CAPABILITIES
        if not isinstance(caps, tuple):
            reason = f"TypeError: CAPABILITIES must be a tuple, got {type(caps).__name__}"
            _logger.error("Skipping broken capability entry %r: %s", ep_name, reason)
            broken_entries.append((ep_name, ep_value, reason))
            continue

        failed_reason: str | None = None
        seen_in_tuple: set[str] = set()
        for cap in caps:
            try:
                _check_capability(cap)
            except Exception as exc:
                failed_reason = f"{type(exc).__name__}: {exc}"
                break
            if cap.name in seen_in_tuple:
                failed_reason = f"ValueError: duplicate declaration of {cap.name!r} in {ep_name!r}"
                break
            seen_in_tuple.add(cap.name)

        if failed_reason is not None:
            _logger.error("Skipping broken capability entry %r: %s", ep_name, failed_reason)
            broken_entries.append((ep_name, ep_value, failed_reason))
            continue

        ownership_reason: str | None = None
        norm_dist = _normalize_dist(dist_name)
        for cap in caps:
            if cap.name in reserved:
                owner = reserved[cap.name]
                if norm_dist != _normalize_dist(owner):
                    ownership_reason = f"name {cap.name} owned by {owner}"
                    break

        if ownership_reason is not None:
            _logger.error("Skipping broken capability entry %r: %s", ep_name, ownership_reason)
            broken_entries.append((ep_name, ep_value, ownership_reason))
            continue

        loaded_entries.append((ep_name, ep_value, dist_name, caps))

    # Pass 2: detect clashes across all surviving entries
    by_name: dict[str, list[int]] = {}
    for idx, (_, _, _, caps) in enumerate(loaded_entries):
        for cap in caps:
            by_name.setdefault(cap.name, []).append(idx)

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
        for cap in caps:
            found[cap.name] = cap
            sources[cap.name] = (ep_name, dist_name)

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
    """Discover and validate capability manifests registered under ``group``."""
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

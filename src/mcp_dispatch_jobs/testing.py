"""Validation helpers for capabilities and family manifest modules."""

import importlib as _importlib
import json as _json
import keyword as _keyword
import re as _re
import subprocess as _subprocess
import sys as _sys
from collections.abc import Mapping as _Mapping

from mcp_dispatch_jobs import API as _API
from mcp_dispatch_jobs import API_MIN as _API_MIN
from mcp_dispatch_jobs.declare import Capability as _Capability
from mcp_dispatch_jobs.declare import Cpu as _Cpu
from mcp_dispatch_jobs.declare import Endpoint as _Endpoint
from mcp_dispatch_jobs.declare import Every as _Every
from mcp_dispatch_jobs.declare import Gpu as _Gpu
from mcp_dispatch_jobs.declare import Health as _Health
from mcp_dispatch_jobs.declare import Kinds as _Kinds
from mcp_dispatch_jobs.declare import Mem as _Mem
from mcp_dispatch_jobs.declare import Resident as _Resident
from mcp_dispatch_jobs.declare import Secret as _Secret
from mcp_dispatch_jobs.declare import Tool as _Tool

_NAME_RE = _re.compile(r"[a-z][a-z0-9_]*", _re.ASCII)
_IDENT_RE = _re.compile(r"[A-Za-z_][A-Za-z0-9_]*", _re.ASCII)
_NEED_TYPES = frozenset({_Cpu, _Mem, _Gpu, _Tool, _Secret, _Kinds, _Endpoint})

_IMPORT_PROBE = """
import importlib, json, sys

extra_paths = json.loads(sys.argv[2])
for p in reversed(extra_paths):
    if p not in sys.path:
        sys.path.insert(0, p)

target = sys.argv[1]
before = set(sys.modules)
real_stdout = sys.stdout
sys.stdout = sys.stderr
try:
    importlib.import_module(target)
finally:
    sys.stdout = real_stdout
added = sorted(set(sys.modules) - before)
stdlib = sorted(sys.stdlib_module_names | frozenset(sys.builtin_module_names))
print(json.dumps({"added": added, "stdlib": stdlib}))
"""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_ident(segment: str) -> bool:
    return bool(_IDENT_RE.fullmatch(segment)) and not _keyword.iskeyword(segment)


def _valid_handler(handler: str) -> bool:
    mod_part, sep, attr_part = handler.partition(":")
    if sep != ":" or ":" in attr_part:
        return False
    mod_segments = mod_part.split(".")
    attr_segments = attr_part.split(".")
    if len(mod_segments) < 2 or len(attr_segments) < 1:
        return False
    return all(_is_ident(s) for s in mod_segments) and all(
        _is_ident(s) for s in attr_segments
    )


def _valid_module_path(module: str) -> bool:
    if not isinstance(module, str) or not module:
        return False
    return all(_is_ident(s) for s in module.split("."))


def check_capability(cap: _Capability) -> None:
    """Assert the five capability rules in order; raise AssertionError naming the first broken rule."""
    # Rule 1: name, summary, handler
    if not isinstance(cap, _Capability):
        raise AssertionError(f"rule 1: expected Capability, got {type(cap).__name__}")
    if not isinstance(cap.name, str) or not _NAME_RE.fullmatch(cap.name):
        raise AssertionError(
            f"rule 1: invalid capability name {cap.name!r}; must match [a-z][a-z0-9_]*"
        )
    if (
        not isinstance(cap.summary, str)
        or not cap.summary.strip()
        or cap.summary.splitlines() != [cap.summary]
    ):
        raise AssertionError(
            f"rule 1: summary must be one non-empty line, got {cap.summary!r}"
        )
    if not isinstance(cap.handler, str) or not _valid_handler(cap.handler):
        raise AssertionError(
            f"rule 1: handler must have syntax 'package.module:attr', got {cap.handler!r}"
        )

    # Rule 2: params JSON schema object shape
    if not isinstance(cap.params, _Mapping):
        raise AssertionError(
            f"rule 2: params must be a mapping, got {type(cap.params).__name__}"
        )
    if any(not isinstance(k, str) for k in cap.params):
        raise AssertionError("rule 2: params keys must all be strings")
    if cap.params.get("type") != "object":
        raise AssertionError(
            f"rule 2: params['type'] must be 'object', got {cap.params.get('type')!r}"
        )

    props: _Mapping[str, object] = {}
    if "properties" in cap.params:
        raw_props = cap.params["properties"]
        if not isinstance(raw_props, _Mapping):
            raise AssertionError(
                f"rule 2: params['properties'] must be a mapping, got {type(raw_props).__name__}"
            )
        for prop_name, prop_schema in raw_props.items():
            if not isinstance(prop_name, str):
                raise AssertionError(
                    f"rule 2: params['properties'] key must be str, got {prop_name!r}"
                )
            if type(prop_schema) is not bool and not isinstance(prop_schema, _Mapping):
                raise AssertionError(
                    f"rule 2: params['properties'][{prop_name!r}] must be a mapping or bool, "
                    f"got {type(prop_schema).__name__}"
                )
        props = raw_props

    if "required" in cap.params:
        req = cap.params["required"]
        if not isinstance(req, (list, tuple)):
            raise AssertionError(
                f"rule 2: params['required'] must be a list or tuple, got {type(req).__name__}"
            )
        seen_req: set[str] = set()
        for item in req:
            if not isinstance(item, str):
                raise AssertionError(
                    f"rule 2: params['required'] entries must be str, got {item!r}"
                )
            if item in seen_req:
                raise AssertionError(
                    f"rule 2: duplicate entry {item!r} in params['required']"
                )
            seen_req.add(item)
            if item not in props:
                raise AssertionError(
                    f"rule 2: params['required'] names undeclared property {item!r}"
                )

    # Rule 3: needs types, uniqueness, positive numbers, Kinds constraints
    if not isinstance(cap.needs, tuple):
        raise AssertionError(
            f"rule 3: needs must be a tuple, got {type(cap.needs).__name__}"
        )

    seen_keys: set[str] = set()
    kinds_count = 0
    for need in cap.needs:
        if type(need) not in _NEED_TYPES:
            raise AssertionError(
                f"rule 3: need {need!r} must be an instance of one of the seven built-in Need types"
            )
        if type(need.optional) is not bool:
            raise AssertionError(
                f"rule 3: need.optional must be bool, got {need.optional!r}"
            )

        if type(need) is _Cpu:
            if not _is_int(need.milli) or need.milli <= 0:
                raise AssertionError(
                    f"rule 3: Cpu.milli must be a positive int, got {need.milli!r}"
                )
        elif type(need) is _Mem:
            if not _is_int(need.mb) or need.mb <= 0:
                raise AssertionError(
                    f"rule 3: Mem.mb must be a positive int, got {need.mb!r}"
                )
        elif type(need) is _Gpu:
            if not _is_int(need.count) or need.count <= 0:
                raise AssertionError(
                    f"rule 3: Gpu.count must be a positive int, got {need.count!r}"
                )
            if not _is_int(need.vram_mb) or need.vram_mb < 0:
                raise AssertionError(
                    f"rule 3: Gpu.vram_mb must be a non-negative int, got {need.vram_mb!r}"
                )
        elif type(need) is _Tool:
            if not isinstance(need.name, str) or not need.name.strip():
                raise AssertionError(
                    f"rule 3: Tool.name must be a non-empty str, got {need.name!r}"
                )
            if need.version is not None and (
                not isinstance(need.version, str) or not need.version.strip()
            ):
                raise AssertionError(
                    f"rule 3: Tool.version must be None or a non-empty str, got {need.version!r}"
                )
            if type(need.login) is not bool:
                raise AssertionError(
                    f"rule 3: Tool.login must be bool, got {need.login!r}"
                )
        elif type(need) is _Secret:
            if not isinstance(need.name, str) or not need.name.strip():
                raise AssertionError(
                    f"rule 3: Secret.name must be a non-empty str, got {need.name!r}"
                )
        elif type(need) is _Endpoint:
            if not isinstance(need.name, str) or not need.name.strip():
                raise AssertionError(
                    f"rule 3: Endpoint.name must be a non-empty str, got {need.name!r}"
                )
            if type(need.local) is not bool:
                raise AssertionError(
                    f"rule 3: Endpoint.local must be bool, got {need.local!r}"
                )
        elif type(need) is _Kinds:
            kinds_count += 1
            if kinds_count > 1:
                raise AssertionError(
                    "rule 3: at most one Kinds need is allowed per capability"
                )
            if need.optional:
                raise AssertionError("rule 3: Kinds need must not be optional")
            if not isinstance(need.read, tuple) or not isinstance(need.write, tuple):
                raise AssertionError(
                    "rule 3: Kinds.read and Kinds.write must be tuples of str"
                )
            for k in (*need.read, *need.write):
                if not isinstance(k, str) or not _NAME_RE.fullmatch(k):
                    raise AssertionError(
                        f"rule 3: invalid Kinds name {k!r}; must match [a-z][a-z0-9_]*"
                    )

        for key in need.keys():  # noqa: SIM118  (Need.keys is a method)
            if key in seen_keys:
                raise AssertionError(f"rule 3: duplicate need key {key!r}")
            seen_keys.add(key)

    # Rule 4: API contract range
    if not _is_int(cap.api) or not (_API_MIN <= cap.api <= _API):
        raise AssertionError(
            f"rule 4: api {cap.api!r} out of supported range [{_API_MIN}, {_API}]"
        )

    # Rule 5: every / resident constraints
    if cap.every is not None and cap.resident is not None:
        raise AssertionError("rule 5: every and resident cannot both be set")
    if cap.every is not None:
        if not isinstance(cap.every, _Every):
            raise AssertionError(
                f"rule 5: every must be Every or None, got {type(cap.every).__name__}"
            )
        if not _is_int(cap.every.seconds) or cap.every.seconds < 1:
            raise AssertionError(
                f"rule 5: Every.seconds must be >= 1, got {cap.every.seconds!r}"
            )
        if cap.every.per not in ("fleet", "worker"):
            raise AssertionError(
                f"rule 5: Every.per must be 'fleet' or 'worker', got {cap.every.per!r}"
            )
        if type(cap.every.catch_up) is not bool:
            raise AssertionError(
                f"rule 5: Every.catch_up must be bool, got {cap.every.catch_up!r}"
            )
    if cap.resident is not None:
        if not isinstance(cap.resident, _Resident):
            raise AssertionError(
                f"rule 5: resident must be Resident or None, got {type(cap.resident).__name__}"
            )
        if (
            not isinstance(cap.resident.provides, str)
            or not cap.resident.provides.strip()
        ):
            raise AssertionError(
                f"rule 5: Resident.provides must be a non-empty str, got {cap.resident.provides!r}"
            )
        if not isinstance(cap.resident.health, _Health):
            raise AssertionError(
                f"rule 5: Resident.health must be Health, got {type(cap.resident.health).__name__}"
            )
        if type(cap.resident.managed) is not bool:
            raise AssertionError(
                f"rule 5: Resident.managed must be bool, got {cap.resident.managed!r}"
            )
        if cap.resident.per not in ("fleet", "worker"):
            raise AssertionError(
                f"rule 5: Resident.per must be 'fleet' or 'worker', got {cap.resident.per!r}"
            )
        if cap.resident.on_lease_loss not in ("keep", "stop"):
            raise AssertionError(
                "rule 5: Resident.on_lease_loss must be 'keep' or 'stop', "
                f"got {cap.resident.on_lease_loss!r}"
            )
        inst = cap.resident.instances
        if (
            not isinstance(inst, tuple)
            or len(inst) != 2
            or not _is_int(inst[0])
            or not _is_int(inst[1])
            or inst[0] < 0
            or inst[0] > inst[1]
        ):
            raise AssertionError(
                f"rule 5: Resident.instances must be a (min, max) tuple with 0 <= min <= max, got {inst!r}"
            )


def _ancestors(module: str) -> set[str]:
    parts = module.split(".")
    return {".".join(parts[:i]) for i in range(1, len(parts) + 1)}


def check_manifest(module: str) -> None:
    """Verify a manifest module's import hygiene in a subprocess, then validate CAPABILITIES."""
    if not _valid_module_path(module):
        raise AssertionError(f"invalid manifest module path {module!r}")

    proc = _subprocess.run(
        [_sys.executable, "-c", _IMPORT_PROBE, module, _json.dumps(_sys.path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (
            proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        )
        raise AssertionError(f"manifest {module!r} failed to import: {detail}")

    payload = _json.loads(proc.stdout)
    added: list[str] = payload["added"]
    stdlib: set[str] = set(payload["stdlib"])
    allowed = {"mcp_dispatch_jobs", "mcp_dispatch_jobs.declare"} | _ancestors(module)

    disallowed = [
        name
        for name in added
        if name not in allowed and name.split(".", 1)[0] not in stdlib
    ]
    if disallowed:
        raise AssertionError(
            f"manifest {module!r} imported disallowed module(s): {', '.join(disallowed)}"
        )

    _importlib.invalidate_caches()
    mod = _importlib.import_module(module)
    if not hasattr(mod, "CAPABILITIES"):
        raise AssertionError(f"manifest {module!r} has no CAPABILITIES attribute")
    caps = mod.CAPABILITIES
    if not isinstance(caps, tuple):
        raise AssertionError(
            f"manifest {module!r} CAPABILITIES must be a tuple, got {type(caps).__name__}"
        )

    seen_names: set[str] = set()
    for cap in caps:
        check_capability(cap)
        if cap.name in seen_names:
            raise AssertionError(
                f"manifest {module!r} has duplicate capability name {cap.name!r}"
            )
        seen_names.add(cap.name)


__all__ = [
    "check_capability",
    "check_manifest",
]

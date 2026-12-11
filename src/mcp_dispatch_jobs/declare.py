"""Declarative capability and need types.

Standard library only. This is the only module a family's manifest imports.
"""

from collections.abc import Mapping as _Mapping
from dataclasses import dataclass as _dataclass
from dataclasses import field as _field
from typing import Any as _Any
from typing import Literal as _Literal


@_dataclass(frozen=True)
class Need:
    """Base of the seven declared needs; not instantiated directly."""

    optional: bool = _field(default=False, kw_only=True)

    def keys(self) -> tuple[str, ...]:
        raise NotImplementedError(
            "Need is an abstract base; use one of the seven concrete Need types"
        )


@_dataclass(frozen=True)
class Cpu(Need):
    milli: int

    def keys(self) -> tuple[str, ...]:
        return ("cpu",)


@_dataclass(frozen=True)
class Mem(Need):
    mb: int

    def keys(self) -> tuple[str, ...]:
        return ("mem",)


@_dataclass(frozen=True)
class Gpu(Need):
    count: int = 1
    vram_mb: int = 0

    def keys(self) -> tuple[str, ...]:
        return ("gpu",)


@_dataclass(frozen=True)
class Tool(Need):
    name: str
    version: str | None = None
    login: bool = False

    def keys(self) -> tuple[str, ...]:
        if self.login:
            return (f"tool:{self.name}+login",)
        return (f"tool:{self.name}",)


@_dataclass(frozen=True)
class Secret(Need):
    name: str

    def keys(self) -> tuple[str, ...]:
        return (f"secret:{self.name}",)


@_dataclass(frozen=True)
class Kinds(Need):
    read: tuple[str, ...] = ()
    write: tuple[str, ...] = ()

    def keys(self) -> tuple[str, ...]:
        if not self.read and not self.write:
            return ("kinds:none",)
        return tuple(f"kind:{k}:r" for k in self.read) + tuple(
            f"kind:{k}:w" for k in self.write
        )


@_dataclass(frozen=True)
class Endpoint(Need):
    name: str
    local: bool = False

    def keys(self) -> tuple[str, ...]:
        return (f"endpoint:{self.name}",)


@_dataclass(frozen=True)
class Every:
    seconds: int
    per: _Literal["fleet", "worker"] = "fleet"
    catch_up: bool = True


@_dataclass(frozen=True)
class Health:
    http: str | None = None
    interval_s: int = 60
    timeout_s: int = 15
    grace_s: int = 240


@_dataclass(frozen=True)
class Resident:
    provides: str
    health: Health
    managed: bool
    per: _Literal["fleet", "worker"] = "worker"
    stop_grace_s: int = 30
    restarts_per_hour: int = 5
    instances: tuple[int, int] = (1, 1)
    idle_stop_s: int | None = None
    pinned_to: str | None = None
    on_lease_loss: _Literal["keep", "stop"] = "keep"
    serves_release: str | None = None


@_dataclass(frozen=True)
class Capability:
    name: str
    summary: str
    handler: str
    params: _Mapping[str, _Any]
    needs: tuple[Need, ...] = ()
    every: Every | None = None
    resident: Resident | None = None
    api: int = 1


__all__ = [  # noqa: RUF022
    "Need",
    "Cpu",
    "Mem",
    "Gpu",
    "Tool",
    "Secret",
    "Kinds",
    "Endpoint",
    "Every",
    "Health",
    "Resident",
    "Capability",
]

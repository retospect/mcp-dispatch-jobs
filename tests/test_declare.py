"""Tests for mcp_dispatch_jobs.declare dataclasses and derived keys."""

from dataclasses import FrozenInstanceError

import pytest

from mcp_dispatch_jobs.declare import (
    Capability,
    Cpu,
    Endpoint,
    Every,
    Gpu,
    Health,
    Kinds,
    Mem,
    Need,
    Resident,
    Secret,
    Tool,
)


def test_all_dataclasses_construct_as_written() -> None:
    cpu = Cpu(500)
    mem = Mem(2048)
    gpu_default = Gpu()
    gpu_custom = Gpu(2, 24576, optional=True)
    tool = Tool("claude", login=True)
    tool_ver = Tool("uv", version=">=0.5")
    secret = Secret("anthropic_key")
    kinds_empty = Kinds()
    kinds_rw = Kinds(read=("todo",), write=("todo", "gripe"))
    endpoint = Endpoint("embedder", local=True)
    every = Every(300)
    health = Health()
    resident = Resident(provides="embedder", health=health, managed=False)
    cap = Capability(
        name="plan_dispatch",
        summary="Dispatch planned tasks",
        handler="my_pkg.handlers:plan_dispatch",
        params={"type": "object"},
        needs=(cpu, mem, gpu_default, tool, secret, kinds_rw, endpoint),
        every=every,
    )

    assert cpu.milli == 500 and cpu.optional is False
    assert mem.mb == 2048 and mem.optional is False
    assert gpu_default == Gpu(count=1, vram_mb=0)
    assert gpu_custom == Gpu(count=2, vram_mb=24576, optional=True)
    assert tool == Tool(name="claude", version=None, login=True)
    assert tool_ver.version == ">=0.5"
    assert secret.name == "anthropic_key"
    assert kinds_empty == Kinds(read=(), write=())
    assert endpoint.local is True
    assert every == Every(seconds=300, per="fleet", catch_up=True)
    assert health == Health(http=None, interval_s=60, timeout_s=15, grace_s=240)
    assert resident.managed is False
    assert resident.per == "worker"
    assert resident.instances == (1, 1)
    assert resident.on_lease_loss == "keep"
    assert cap.api == 1
    assert cap.resident is None


def test_optional_is_keyword_only() -> None:
    with pytest.raises(TypeError):
        Cpu(500, True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Secret("tok", True)  # type: ignore[call-arg]
    assert Cpu(500, optional=True).optional is True
    assert Kinds(optional=True).optional is True


def test_resident_managed_has_no_default() -> None:
    with pytest.raises(TypeError):
        Resident(provides="embedder", health=Health())  # type: ignore[call-arg]


def test_dataclasses_are_frozen() -> None:
    cap = Capability(
        name="work",
        summary="Do work",
        handler="pkg.mod:run",
        params={"type": "object"},
    )
    with pytest.raises(FrozenInstanceError):
        cap.name = "other"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        Cpu(100).milli = 200  # type: ignore[misc]


def test_need_keys() -> None:
    with pytest.raises(NotImplementedError):
        Need().keys()

    assert Cpu(500).keys() == ("cpu",)
    assert Mem(1024).keys() == ("mem",)
    assert Gpu().keys() == ("gpu",)
    assert Tool("git").keys() == ("tool:git",)
    assert Tool("claude", version="1.2", login=True).keys() == ("tool:claude+login",)
    assert Secret("api_token").keys() == ("secret:api_token",)
    assert Kinds().keys() == ("kinds:none",)
    assert Kinds(read=("todo",)).keys() == ("kind:todo:r",)
    assert Kinds(read=("todo",), write=("todo", "gripe")).keys() == (
        "kind:todo:r",
        "kind:todo:w",
        "kind:gripe:w",
    )
    assert Endpoint("embedder").keys() == ("endpoint:embedder",)
    assert Endpoint("embedder", local=True).keys() == ("endpoint:embedder",)

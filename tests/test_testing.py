"""Tests for mcp_dispatch_jobs.testing (check_capability and check_manifest)."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import Mock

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
from mcp_dispatch_jobs.testing import check_capability, check_manifest


def _valid_cap(**overrides) -> Capability:
    base: dict[str, Any] = dict(
        name="run_job",
        summary="Run a job",
        handler="nonexistent_pkg.handlers:run_job",
        params={"type": "object"},
        needs=(Kinds(read=("todo",)),),
    )
    base.update(overrides)
    return Capability(**base)


def test_check_capability_valid_cases() -> None:
    # Minimal without Kinds (missing Kinds passes check_capability; host enforces it)
    check_capability(_valid_cap(needs=()))
    # Explicit reviewed empty Kinds()
    check_capability(_valid_cap(needs=(Kinds(),)))
    # All seven needs + Every
    check_capability(
        _valid_cap(
            params={
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                },
                "required": ["id"],
                "additionalProperties": False,
            },
            needs=(
                Cpu(500),
                Mem(1024),
                Gpu(1, 8192, optional=True),
                Tool("claude"),
                Tool("claude", login=True),
                Secret("api_key"),
                Kinds(read=("todo",), write=("todo", "gripe")),
                Endpoint("embedder", local=True),
            ),
            every=Every(60, per="worker", catch_up=False),
        )
    )
    # Resident capability (with scale-to-zero instances)
    check_capability(
        _valid_cap(
            handler="pkg.sub.mod:Handler.serve",
            resident=Resident(
                provides="embedder",
                health=Health(http="http://127.0.0.1:8000/health"),
                managed=False,
                instances=(0, 2),
            ),
        )
    )


def test_check_capability_accepts_boolean_property_schemas() -> None:
    check_capability(
        _valid_cap(
            params={"type": "object", "properties": {"payload": True}},
        )
    )
    check_capability(
        _valid_cap(
            params={
                "type": "object",
                "properties": {"payload": True, "forbidden": False},
                "required": ["payload"],
            },
        )
    )


def test_check_capability_rejects_spoofed_boolean_property_schemas() -> None:
    class FakeBool(int):
        @property  # type: ignore[misc]
        def __class__(self):
            return bool

    fake_true = FakeBool(1)
    assert isinstance(fake_true, bool)
    assert type(fake_true) is not bool
    assert json.dumps(fake_true) == "1"

    mock_bool = Mock(spec=bool)
    assert isinstance(mock_bool, bool)
    assert type(mock_bool) is not bool

    for bad_schema in (fake_true, mock_bool, 1, None):
        with pytest.raises(AssertionError, match="rule 2"):
            check_capability(
                _valid_cap(
                    params={"type": "object", "properties": {"payload": bad_schema}},
                )
            )


@pytest.mark.parametrize(
    "bad_name",
    ["", "RunJob", "1job", "_job", "run-job", "run job", "run_job\n", 123],
)
def test_rule_1_bad_name(bad_name) -> None:
    with pytest.raises(AssertionError, match="rule 1"):
        check_capability(_valid_cap(name=bad_name))


@pytest.mark.parametrize(
    "bad_summary",
    ["", "   ", "line 1\nline 2", "line 1\n", "line 1\r", "line 1\r\n", None],
)
def test_rule_1_bad_summary(bad_summary) -> None:
    with pytest.raises(AssertionError, match="rule 1"):
        check_capability(_valid_cap(summary=bad_summary))


@pytest.mark.parametrize(
    "bad_handler",
    [
        "",
        "pkg.mod",
        "mod:attr",
        ":attr",
        "pkg.mod:",
        "pkg..mod:attr",
        "pkg.mod:a:b",
        "pkg.1mod:attr",
        "pkg.mod:1attr",
        "pkg.def:attr",
        "pkg.mod:return",
        "pkg.mod:attr\n",
        123,
    ],
)
def test_rule_1_bad_handler(bad_handler) -> None:
    with pytest.raises(AssertionError, match="rule 1"):
        check_capability(_valid_cap(handler=bad_handler))


def test_rule_1_non_capability() -> None:
    with pytest.raises(AssertionError, match="rule 1"):
        check_capability("not a capability")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_params",
    [
        "not a mapping",
        {},
        {"type": "array"},
        {1: "bad_key", "type": "object"},
        {"type": "object", "properties": "bad"},
        {"type": "object", "properties": {1: {"type": "string"}}},
        {"type": "object", "properties": {"a": "not_a_schema"}},
        {"type": "object", "properties": {"a": 1}},
        {"type": "object", "properties": {"a": None}},
        {"type": "object", "properties": {"a": {}}, "required": "a"},
        {"type": "object", "properties": {"a": {}}, "required": [1]},
        {"type": "object", "properties": {"a": {}}, "required": ["a", "a"]},
        {"type": "object", "properties": {"a": {}}, "required": ["b"]},
        {"type": "object", "required": ["a"]},
    ],
)
def test_rule_2_bad_params(bad_params) -> None:
    with pytest.raises(AssertionError, match="rule 2"):
        check_capability(_valid_cap(params=bad_params))


def test_rule_3_rejects_non_builtin_needs_and_subclasses() -> None:
    @dataclass(frozen=True)
    class FamilyNeed(Need):
        tag: str

        def keys(self) -> tuple[str, ...]:
            return (f"family:{self.tag}",)

    @dataclass(frozen=True)
    class SubTool(Tool):
        extra: str = ""

    for bad_needs in [
        [Cpu(500)],  # list instead of tuple
        (Need(),),
        (FamilyNeed("x"),),
        (SubTool("git"),),
        ("cpu",),
    ]:
        with pytest.raises(AssertionError, match="rule 3"):
            check_capability(_valid_cap(needs=bad_needs))


@pytest.mark.parametrize(
    "bad_needs",
    [
        (Cpu(0),),
        (Cpu(-100),),
        (Cpu(True),),
        (Mem(0),),
        (Mem(-1),),
        (Gpu(0),),
        (Gpu(-1),),
        (Gpu(1, -1),),
        (Tool(""),),
        (Tool("  "),),
        (Tool("git", version=""),),
        (Secret(""),),
        (Endpoint(""),),
        (Cpu(500), Cpu(1000)),
        (Tool("git"), Tool("git")),
        (Kinds(read=("todo",)), Kinds(write=("gripe",))),
        (Kinds(read=("todo",), optional=True),),
        (Kinds(optional=True),),
        (Kinds(read=("legacy:chunks",)),),
        (Kinds(write=("BadKind",)),),
        (Kinds(read=("todo", "todo")),),
    ],
)
def test_rule_3_need_constraints(bad_needs) -> None:
    with pytest.raises(AssertionError, match="rule 3"):
        check_capability(_valid_cap(needs=bad_needs))


@pytest.mark.parametrize("bad_api", [0, 2, -1, True, "1"])
def test_rule_4_api_range(bad_api) -> None:
    with pytest.raises(AssertionError, match="rule 4"):
        check_capability(_valid_cap(api=bad_api))


@pytest.mark.parametrize(
    "overrides",
    [
        dict(
            every=Every(10),
            resident=Resident(provides="x", health=Health(), managed=False),
        ),
        dict(every=Every(0)),
        dict(every=Every(-1)),
        dict(every=Every(True)),
        dict(every=Every(10, per="node")),  # type: ignore[arg-type]
        dict(resident=Resident(provides="", health=Health(), managed=False)),
        dict(resident=Resident(provides="   ", health=Health(), managed=False)),
        dict(
            resident=Resident(
                provides="x", health=Health(), managed=False, instances=(2, 1)
            )
        ),
        dict(
            resident=Resident(
                provides="x", health=Health(), managed=False, instances=(-1, 1)
            )
        ),
        dict(
            resident=Resident(provides="x", health=Health(), managed=False, per="host")  # type: ignore[arg-type]
        ),
        dict(
            resident=Resident(
                provides="x",
                health=Health(),
                managed=False,
                on_lease_loss="kill",  # type: ignore[arg-type]
            )
        ),
    ],
)
def test_rule_5_every_and_resident(overrides) -> None:
    with pytest.raises(AssertionError, match="rule 5"):
        check_capability(_valid_cap(**overrides))


def test_rule_ordering_reports_first_violation() -> None:
    # Breaks rule 1 and rule 5 -> reports rule 1
    with pytest.raises(AssertionError, match="rule 1"):
        check_capability(_valid_cap(name="BAD", every=Every(0)))
    # Breaks rule 2 and rule 4 -> reports rule 2
    with pytest.raises(AssertionError, match="rule 2"):
        check_capability(_valid_cap(params={}, api=99))
    # Breaks rule 3 and rule 4 -> reports rule 3
    with pytest.raises(AssertionError, match="rule 3"):
        check_capability(_valid_cap(needs=(Cpu(0),), api=99))
    # Breaks rule 4 and rule 5 -> reports rule 4
    with pytest.raises(AssertionError, match="rule 4"):
        check_capability(_valid_cap(api=99, every=Every(0)))


def _write_pkg(tmp_path: Path, pkg_name: str, files: dict[str, str]) -> None:
    pkg_dir = tmp_path / pkg_name
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = pkg_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def test_check_manifest_valid_family_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_pkg(
        tmp_path,
        "good_family",
        {
            "__init__.py": "",
            "capabilities.py": (
                "import os\n"
                "from mcp_dispatch_jobs.declare import Capability, Cpu, Kinds\n"
                "print('stdout noise during import')\n"
                "CAPABILITIES = (\n"
                "    Capability(\n"
                "        name='fold',\n"
                "        summary='Fold a structure',\n"
                "        handler='good_family.worker:fold',\n"
                "        params={'type': 'object'},\n"
                "        needs=(Cpu(1000), Kinds()),\n"
                "    ),\n"
                ")\n"
            ),
        },
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        check_manifest("good_family.capabilities")
    finally:
        for mod in list(sys.modules):
            if mod == "good_family" or mod.startswith("good_family."):
                sys.modules.pop(mod, None)


def test_check_manifest_rejects_discover_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_pkg(
        tmp_path,
        "bad_import_discover",
        {
            "__init__.py": "",
            "capabilities.py": (
                "import mcp_dispatch_jobs.discover\nCAPABILITIES = ()\n"
            ),
        },
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(AssertionError, match=r"mcp_dispatch_jobs\.discover"):
        check_manifest("bad_import_discover.capabilities")


def test_check_manifest_rejects_third_party_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_pkg(
        tmp_path,
        "bad_import_third_party",
        {
            "__init__.py": "",
            "capabilities.py": ("import pytest\nCAPABILITIES = ()\n"),
        },
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(AssertionError, match="pytest"):
        check_manifest("bad_import_third_party.capabilities")


def test_check_manifest_rejects_sibling_and_init_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_pkg(
        tmp_path,
        "bad_sibling_pkg",
        {
            "__init__.py": "",
            "helper.py": "X = 1\n",
            "capabilities.py": (
                "from bad_sibling_pkg import helper\nCAPABILITIES = ()\n"
            ),
        },
    )
    _write_pkg(
        tmp_path,
        "bad_init_pkg",
        {
            "__init__.py": "from bad_init_pkg import runtime\n",
            "runtime.py": "HEAVY = True\n",
            "capabilities.py": "CAPABILITIES = ()\n",
        },
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(AssertionError, match=r"bad_sibling_pkg\.helper"):
        check_manifest("bad_sibling_pkg.capabilities")
    with pytest.raises(AssertionError, match=r"bad_init_pkg\.runtime"):
        check_manifest("bad_init_pkg.capabilities")


def test_check_manifest_rejects_bad_capabilities_attr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_pkg(
        tmp_path, "missing_attr_pkg", {"__init__.py": "", "capabilities.py": "X = 1\n"}
    )
    _write_pkg(
        tmp_path,
        "list_attr_pkg",
        {"__init__.py": "", "capabilities.py": "CAPABILITIES = []\n"},
    )
    _write_pkg(
        tmp_path,
        "dup_names_pkg",
        {
            "__init__.py": "",
            "capabilities.py": (
                "from mcp_dispatch_jobs.declare import Capability\n"
                "c = Capability('dup', 's', 'pkg.mod:fn', {'type': 'object'})\n"
                "CAPABILITIES = (c, c)\n"
            ),
        },
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with pytest.raises(AssertionError, match="CAPABILITIES"):
            check_manifest("missing_attr_pkg.capabilities")
        with pytest.raises(AssertionError, match="tuple"):
            check_manifest("list_attr_pkg.capabilities")
        with pytest.raises(AssertionError, match="duplicate"):
            check_manifest("dup_names_pkg.capabilities")
        with pytest.raises(AssertionError, match="failed to import"):
            check_manifest("definitely_does_not_exist_pkg.capabilities")
    finally:
        for prefix in ("missing_attr_pkg", "list_attr_pkg", "dup_names_pkg"):
            for mod in list(sys.modules):
                if mod == prefix or mod.startswith(f"{prefix}."):
                    sys.modules.pop(mod, None)

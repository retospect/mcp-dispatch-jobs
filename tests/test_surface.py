"""Public surface contract test (C6-DESIGN.md §1, slice 1)."""

import inspect
import tomllib
from collections.abc import Set as AbstractSet
from pathlib import Path

import mcp_dispatch_jobs
import mcp_dispatch_jobs.declare as declare
import mcp_dispatch_jobs.discover as discover
import mcp_dispatch_jobs.testing as testing

EXPECTED_ROOT = (
    "API",
    "API_MIN",
    "GROUP",
    "__version__",
)

EXPECTED_DECLARE = (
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
)

EXPECTED_DISCOVER = (
    "Discovery",
    "discover",
    "clear",
)

EXPECTED_TESTING = (
    "check_capability",
    "check_manifest",
)

EXPECTED_MODULES = frozenset({"__init__.py", "declare.py", "discover.py", "testing.py"})


def _public_names(
    mod, *, exclude_submodules: AbstractSet[str] = frozenset()
) -> set[str]:
    names = {
        k for k in vars(mod) if not k.startswith("_") and k not in exclude_submodules
    }
    if "__version__" in vars(mod):
        names.add("__version__")
    return names


def test_package_modules_match_slice_1() -> None:
    pkg_dir = Path(mcp_dispatch_jobs.__file__).parent
    py_files = {p.name for p in pkg_dir.glob("*.py")}
    assert py_files == EXPECTED_MODULES


def test_root_surface() -> None:
    assert tuple(mcp_dispatch_jobs.__all__) == EXPECTED_ROOT
    assert _public_names(
        mcp_dispatch_jobs, exclude_submodules={"declare", "discover", "testing"}
    ) == set(EXPECTED_ROOT)
    assert mcp_dispatch_jobs.API == 1
    assert mcp_dispatch_jobs.API_MIN == 1
    assert mcp_dispatch_jobs.GROUP == "mcp_dispatch_jobs.capabilities"
    assert isinstance(mcp_dispatch_jobs.__version__, str)

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    meta = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert mcp_dispatch_jobs.__version__ == meta["project"]["version"]


def test_declare_surface() -> None:
    assert tuple(declare.__all__) == EXPECTED_DECLARE
    assert _public_names(declare) == set(EXPECTED_DECLARE)


def test_discover_surface() -> None:
    assert tuple(discover.__all__) == EXPECTED_DISCOVER
    assert _public_names(discover) == set(EXPECTED_DISCOVER)


def test_testing_surface() -> None:
    assert tuple(testing.__all__) == EXPECTED_TESTING
    assert _public_names(testing) == set(EXPECTED_TESTING)


def test_signatures_match_design() -> None:
    sig_discover = inspect.signature(discover.discover)
    params = list(sig_discover.parameters.values())
    assert [p.name for p in params] == ["group", "points", "reserved"]
    assert params[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert params[0].default == mcp_dispatch_jobs.GROUP
    assert params[1].kind is inspect.Parameter.KEYWORD_ONLY
    assert params[1].default is None
    assert params[2].kind is inspect.Parameter.KEYWORD_ONLY
    assert params[2].default == {}

    sig_clear = inspect.signature(discover.clear)
    assert list(sig_clear.parameters) == []

    sig_check_cap = inspect.signature(testing.check_capability)
    assert list(sig_check_cap.parameters) == ["cap"]

    sig_check_manifest = inspect.signature(testing.check_manifest)
    assert list(sig_check_manifest.parameters) == ["module"]

    sig_resident = inspect.signature(declare.Resident)
    assert sig_resident.parameters["managed"].default is inspect.Parameter.empty

    sig_need = inspect.signature(declare.Need)
    assert sig_need.parameters["optional"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig_need.parameters["optional"].default is False

"""Import contract tests: declare uses stdlib only; no runtime dependencies."""

import ast
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import mcp_dispatch_jobs.declare as declare


def test_declare_ast_imports_stdlib_only() -> None:
    source_path = Path(declare.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    stdlib = sys.stdlib_module_names | frozenset(sys.builtin_module_names)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                assert top in stdlib, f"non-stdlib import in declare.py: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, (
                f"relative import forbidden in declare.py: level={node.level}"
            )
            assert node.module is not None
            top = node.module.split(".", 1)[0]
            assert top in stdlib, f"non-stdlib from-import in declare.py: {node.module}"


def test_import_declare_subprocess_loads_only_stdlib() -> None:
    probe = (
        "import importlib, json, sys; "
        "extra = json.loads(sys.argv[1]); "
        "[sys.path.insert(0, p) for p in reversed(extra) if p not in sys.path]; "
        "before = set(sys.modules); "
        "importlib.import_module('mcp_dispatch_jobs.declare'); "
        "added = sorted(set(sys.modules) - before); "
        "stdlib = sorted(sys.stdlib_module_names | frozenset(sys.builtin_module_names)); "
        "print(json.dumps({'added': added, 'stdlib': stdlib}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe, json.dumps(sys.path)],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    stdlib = set(data["stdlib"])
    non_stdlib = [name for name in data["added"] if name.split(".", 1)[0] not in stdlib]
    assert non_stdlib == ["mcp_dispatch_jobs", "mcp_dispatch_jobs.declare"]


def test_import_root_subprocess_loads_nothing_extra() -> None:
    probe = (
        "import importlib, json, sys; "
        "extra = json.loads(sys.argv[1]); "
        "[sys.path.insert(0, p) for p in reversed(extra) if p not in sys.path]; "
        "before = set(sys.modules); "
        "importlib.import_module('mcp_dispatch_jobs'); "
        "added = sorted(set(sys.modules) - before); "
        "stdlib = sorted(sys.stdlib_module_names | frozenset(sys.builtin_module_names)); "
        "print(json.dumps({'added': added, 'stdlib': stdlib}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe, json.dumps(sys.path)],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    stdlib = set(data["stdlib"])
    non_stdlib = [name for name in data["added"] if name.split(".", 1)[0] not in stdlib]
    assert non_stdlib == ["mcp_dispatch_jobs"]


def test_pyproject_has_no_runtime_dependencies_or_extras() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    meta = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = meta["project"]
    assert project.get("dependencies", []) == []
    assert "optional-dependencies" not in project
    assert project.get("requires-python") == ">=3.11"

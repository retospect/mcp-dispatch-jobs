"""Tests for mcp_dispatch_jobs.discover (discovery, ownership, clashes, caching)."""

from dataclasses import dataclass
import importlib.metadata
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import pytest

from mcp_dispatch_jobs import GROUP
from mcp_dispatch_jobs.declare import Capability, Kinds
from mcp_dispatch_jobs.discover import Discovery, clear, discover


@dataclass
class _FakeEP:
    name: str
    value: str
    dist: object | None
    loader: object

    def load(self):
        if callable(self.loader):
            return self.loader()
        return self.loader


def _cap(name: str, **overrides) -> Capability:
    base = dict(
        name=name,
        summary=f"Run {name}",
        handler=f"pkg.mod:{name}",
        params={"type": "object"},
        needs=(Kinds(),),
    )
    base.update(overrides)
    return Capability(**base)


def _mod(*caps: Capability) -> SimpleNamespace:
    return SimpleNamespace(CAPABILITIES=caps)


def _ep(name: str, *caps: Capability, dist_name: str | None = None, value: str | None = None) -> _FakeEP:
    dn = name if dist_name is None else dist_name
    dist = SimpleNamespace(name=dn) if dn != "__NONE__" else None
    val = f"{name.replace('-', '_')}.capabilities" if value is None else value
    return _FakeEP(name=name, value=val, dist=dist, loader=_mod(*caps))


def test_discover_empty_and_happy_path() -> None:
    empty = discover(points=[])
    assert isinstance(empty, Discovery)
    assert empty.found == {}
    assert empty.broken == {}
    assert empty.sources == {}

    c_fold = _cap("fold")
    c_relax = _cap("struct_relax")
    res = discover(
        points=[
            _ep("precis-chem", c_relax),
            _ep("precis-bio", c_fold, dist_name="Precis_Bio"),
        ]
    )
    assert res.broken == {}
    assert set(res.found) == {"fold", "struct_relax"}
    assert res.found["fold"] == c_fold
    assert res.sources["fold"] == ("precis-bio", "Precis_Bio")
    assert res.sources["struct_relax"] == ("precis-chem", "precis-chem")


def test_discover_results_are_read_only() -> None:
    res = discover(points=[_ep("pkg-a", _cap("alpha"))])
    with pytest.raises(TypeError):
        res.found["beta"] = _cap("beta")  # type: ignore[index]
    with pytest.raises(TypeError):
        res.broken["x"] = "y"  # type: ignore[index]
    with pytest.raises(TypeError):
        res.sources["beta"] = ("b", "b")  # type: ignore[index]


def test_discover_load_order_is_sorted_by_name() -> None:
    order: list[str] = []

    def make_loader(ep_name: str, cap_name: str):
        def _load():
            order.append(ep_name)
            return _mod(_cap(cap_name))

        return _load

    pts = [
        _FakeEP("pkg-z", "pkg_z.capabilities", SimpleNamespace(name="pkg-z"), make_loader("pkg-z", "z")),
        _FakeEP("pkg-a", "pkg_a.capabilities", SimpleNamespace(name="pkg-a"), make_loader("pkg-a", "a")),
        _FakeEP("pkg-m", "pkg_m.capabilities", SimpleNamespace(name="pkg-m"), make_loader("pkg-m", "m")),
    ]
    res = discover(points=pts)
    assert order == ["pkg-a", "pkg-m", "pkg-z"]
    assert list(res.found) == ["a", "m", "z"]


def test_discover_broken_entries_logged_and_skipped(caplog: pytest.LogCaptureFixture) -> None:
    def boom():
        raise ImportError("missing dependency")

    pts = [
        _ep("good-pkg", _cap("good_job")),
        _ep("wrong-name", _cap("bad1"), dist_name="other-dist"),
        _ep("no-dist", _cap("bad2"), dist_name="__NONE__"),
        _ep("has-attr", _cap("bad3"), value="has_attr.capabilities:CAPABILITIES"),
        _FakeEP("load-err", "load_err.capabilities", SimpleNamespace(name="load-err"), boom),
        _FakeEP("no-attr", "no_attr.capabilities", SimpleNamespace(name="no-attr"), SimpleNamespace()),
        _FakeEP(
            "bad-type",
            "bad_type.capabilities",
            SimpleNamespace(name="bad-type"),
            SimpleNamespace(CAPABILITIES=[]),
        ),
        _ep("bad-api", _cap("future_job", api=2)),
    ]
    with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
        res = discover(points=pts)

    assert set(res.found) == {"good_job"}
    assert set(res.broken) == {
        "wrong-name",
        "no-dist",
        "has-attr",
        "load-err",
        "no-attr",
        "bad-type",
        "bad-api",
    }
    assert res.broken["load-err"] == "ImportError: missing dependency"
    assert res.broken["bad-api"].startswith("AssertionError: rule 4:")
    assert res.broken["no-attr"].startswith("AttributeError:")
    assert res.broken["bad-type"].startswith("TypeError:")
    assert len(caplog.records) == 7
    assert all(r.levelno == logging.ERROR for r in caplog.records)


def test_discover_getattr_raising_on_capabilities_is_recorded_as_broken(
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[str] = []
    bad_mod = ModuleType("broken_getattr.capabilities")

    def _getattr(name: str):
        calls.append(name)
        raise ImportError(f"cannot lazily load {name}")

    bad_mod.__getattr__ = _getattr  # type: ignore[attr-defined]

    pts = [
        _FakeEP(
            "broken-getattr",
            "broken_getattr.capabilities",
            SimpleNamespace(name="broken-getattr"),
            bad_mod,
        ),
        _ep("healthy-pkg", _cap("healthy_job")),
    ]
    with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
        res = discover(points=pts)

    assert set(res.found) == {"healthy_job"}
    assert res.sources["healthy_job"] == ("healthy-pkg", "healthy-pkg")
    assert res.broken == {"broken-getattr": "ImportError: cannot lazily load CAPABILITIES"}
    assert calls == ["CAPABILITIES"]
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.ERROR


def test_discover_accepts_boolean_property_schema() -> None:
    cap = _cap(
        "passthrough",
        params={"type": "object", "properties": {"payload": True}},
    )
    res = discover(points=[_ep("schema-pkg", cap)])
    assert res.broken == {}
    assert res.found == {"passthrough": cap}
    assert res.sources == {"passthrough": ("schema-pkg", "schema-pkg")}


def test_discover_ownership_enforced_regardless_of_order() -> None:
    reserved = {"fold": "precis-bio", "mail_poll": "precis"}
    pts = [
        _ep("aaa-spoof", _cap("fold")),
        _ep("precis-bio", _cap("fold")),
        _ep("zzz-spoof", _cap("mail_poll")),
    ]
    res = discover(points=pts, reserved=reserved)
    assert set(res.found) == {"fold"}
    assert res.sources["fold"] == ("precis-bio", "precis-bio")
    assert res.broken["aaa-spoof"] == "name fold owned by precis-bio"
    assert res.broken["zzz-spoof"] == "name mail_poll owned by precis"


def test_discover_non_owner_rejected_even_when_owner_absent() -> None:
    res = discover(
        points=[_ep("other-pkg", _cap("fold"))],
        reserved={"fold": "precis-bio"},
    )
    assert res.found == {}
    assert res.broken == {"other-pkg": "name fold owned by precis-bio"}


def test_discover_clash_between_two_non_owners() -> None:
    res = discover(
        points=[
            _ep("pkg-a", _cap("shared_job")),
            _ep("pkg-b", _cap("shared_job")),
            _ep("pkg-c", _cap("unique_job")),
        ]
    )
    assert set(res.found) == {"unique_job"}
    assert set(res.broken) == {"pkg-a", "pkg-b"}


def test_discover_owner_duplicate_in_one_tuple_or_two_entry_points() -> None:
    # Twice in one tuple -> broken, held (not in found)
    res_tuple = discover(
        points=[_ep("precis-bio", _cap("fold"), _cap("fold"))],
        reserved={"fold": "precis-bio"},
    )
    assert res_tuple.found == {}
    assert "precis-bio" in res_tuple.broken

    # Under two entry points from the same owner -> both in broken, held (not in found)
    res_two = discover(
        points=[
            _ep("precis-bio", _cap("fold"), value="precis_bio.caps_a"),
            _ep("precis-bio", _cap("fold"), value="precis_bio.caps_b"),
        ],
        reserved={"fold": "precis-bio"},
    )
    assert res_two.found == {}
    assert len(res_two.broken) == 2
    assert set(res_two.broken) == {
        "precis-bio (precis_bio.caps_a)",
        "precis-bio (precis_bio.caps_b)",
    }


def test_discover_caching_and_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    clear()
    calls: list[str] = []

    def fake_entry_points(*, group: str):
        calls.append(group)
        return [_ep("pkg-a", _cap("alpha"))]

    monkeypatch.setattr(importlib.metadata, "entry_points", fake_entry_points)
    try:
        r1 = discover()
        r2 = discover()
        assert r1 is r2
        assert calls == [GROUP]

        # Different reserved gets a separate cache slot
        r3 = discover(reserved={"alpha": "pkg-a"})
        assert r3 is not r1
        assert calls == [GROUP, GROUP]

        # Explicit points bypass cache
        r_pts = discover(points=[])
        assert r_pts.found == {}
        assert calls == [GROUP, GROUP]

        clear()
        r4 = discover()
        assert r4 is not r1
        assert calls == [GROUP, GROUP, GROUP]
    finally:
        clear()


def test_discover_real_installed_metadata_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear()
    pkg_dir = tmp_path / "demo_family"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "capabilities.py").write_text(
        "from mcp_dispatch_jobs.declare import Capability, Cpu, Kinds\n"
        "CAPABILITIES = (\n"
        "    Capability(\n"
        "        name='demo_task',\n"
        "        summary='Run demo task',\n"
        "        handler='demo_family.worker:run',\n"
        "        params={'type': 'object'},\n"
        "        needs=(Cpu(250), Kinds(read=('todo',))),\n"
        "    ),\n"
        ")\n",
        encoding="utf-8",
    )

    dist_info = tmp_path / "demo_family-0.1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: demo-family\nVersion: 0.1.0\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        f"[{GROUP}]\ndemo-family = demo_family.capabilities\n",
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        res = discover()
        assert res.broken == {}
        assert "demo_task" in res.found
        assert res.sources["demo_task"] == ("demo-family", "demo-family")
    finally:
        clear()
        for mod in list(sys.modules):
            if mod == "demo_family" or mod.startswith("demo_family."):
                sys.modules.pop(mod, None)

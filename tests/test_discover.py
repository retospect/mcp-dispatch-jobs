"""Tests for mcp_dispatch_jobs.discover (discovery, ownership, clashes, caching)."""

from collections.abc import Mapping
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


def test_discover_capabilities_tuple_subclass_raising_on_iter_is_broken(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class RaisingIterTuple(tuple):
        def __iter__(self):
            raise ImportError("lazy dep missing on iteration")

    bad_mod = SimpleNamespace(CAPABILITIES=RaisingIterTuple((_cap("never_seen"),)))
    pts = [
        _FakeEP(
            "bad-tuple",
            "bad_tuple.capabilities",
            SimpleNamespace(name="bad-tuple"),
            bad_mod,
        ),
        _ep("zgood", _cap("good_job")),
    ]
    with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
        res = discover(points=pts)

    assert set(res.found) == {"good_job"}
    assert res.sources["good_job"] == ("zgood", "zgood")
    assert res.broken == {"bad-tuple": "ImportError: lazy dep missing on iteration"}
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.ERROR


def test_discover_capabilities_tuple_subclass_copied_once() -> None:
    class SingleUseTuple(tuple):
        def __init__(self, items):
            self.iter_count = 0

        def __iter__(self):
            self.iter_count += 1
            if self.iter_count > 1:
                raise ImportError("must not iterate CAPABILITIES more than once")
            return super().__iter__()

    cap = _cap("once_job")
    raw = SingleUseTuple((cap,))
    pts = [
        _FakeEP(
            "once-pkg",
            "once_pkg.capabilities",
            SimpleNamespace(name="once-pkg"),
            SimpleNamespace(CAPABILITIES=raw),
        )
    ]
    res = discover(points=pts, reserved={"once_job": "once-pkg"})
    assert res.broken == {}
    assert res.found == {"once_job": cap}
    assert res.sources == {"once_job": ("once-pkg", "once-pkg")}
    assert raw.iter_count == 1


def test_discover_unformattable_exception_int_str_limit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def boom():
        raise ValueError(10**5000)

    pts = [
        _FakeEP("huge-int", "huge_int.capabilities", SimpleNamespace(name="huge-int"), boom),
        _ep("zgood", _cap("good_job")),
    ]
    with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
        res = discover(points=pts)

    assert set(res.found) == {"good_job"}
    assert res.sources["good_job"] == ("zgood", "zgood")
    assert res.broken == {"huge-int": f"ValueError: {ValueError!r}"}
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.ERROR


def test_discover_unformattable_exception_bad_str(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class BadStrError(Exception):
        def __str__(self) -> str:
            raise RuntimeError("str exploded")

    class BadReprMeta(type):
        def __repr__(cls) -> str:
            raise RuntimeError("repr exploded")

    class BadStrAndReprError(Exception, metaclass=BadReprMeta):
        def __str__(self) -> str:
            raise RuntimeError("str exploded")

    def boom_str():
        raise BadStrError("hidden")

    def boom_both():
        raise BadStrAndReprError("hidden")

    pts = [
        _FakeEP("bad-str", "bad_str.capabilities", SimpleNamespace(name="bad-str"), boom_str),
        _FakeEP("bad-both", "bad_both.capabilities", SimpleNamespace(name="bad-both"), boom_both),
        _ep("zgood", _cap("good_job")),
    ]
    with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
        res = discover(points=pts)

    assert set(res.found) == {"good_job"}
    assert res.sources["good_job"] == ("zgood", "zgood")
    assert res.broken["bad-str"] == f"BadStrError: {BadStrError!r}"
    assert res.broken["bad-both"] == "BadStrAndReprError: <unformattable>"
    assert len(caplog.records) == 2
    assert all(r.levelno == logging.ERROR for r in caplog.records)


def _hostile_entry_cases() -> list[tuple[str, _FakeEP, str]]:
    class BadIterTuple(tuple):
        def __iter__(self):
            raise ImportError("iter failed")

    class MidIterHugeIntTuple(tuple):
        def __iter__(self):
            yield _cap("partial_job")
            raise ValueError(10**5000)

    class EvilClassObj:
        @property
        def __class__(self):
            raise RuntimeError("class check failed")

    class BadStrError(Exception):
        def __str__(self) -> str:
            raise RuntimeError("str failed")

    class EvilFormatStr(str):
        def __format__(self, spec: str) -> str:
            raise RuntimeError("format failed")

    class EvilFormatError(Exception):
        def __str__(self) -> str:
            return EvilFormatStr("formatted-payload")

    class BadParamsMapping(Mapping):
        def __getitem__(self, key):
            raise RuntimeError("getitem failed")

        def __iter__(self):
            raise RuntimeError("mapping iter failed")

        def __len__(self) -> int:
            return 1

    class BadNeedsTuple(tuple):
        def __iter__(self):
            raise ImportError("needs iter failed")

    class RaisingNameCap(Capability):
        def __getattribute__(self, attr: str):
            if attr == "name":
                raise RuntimeError("name property failed")
            return super().__getattribute__(attr)

    getattr_mod = ModuleType("hostile_getattr.capabilities")

    def _mod_getattr(name: str):
        raise ImportError(f"missing {name}")

    getattr_mod.__getattr__ = _mod_getattr  # type: ignore[attr-defined]

    def _make_ep(loader) -> _FakeEP:
        return _FakeEP(
            "mmm-hostile",
            "mmm_hostile.capabilities",
            SimpleNamespace(name="mmm-hostile"),
            loader,
        )

    return [
        ("load-import-error", _make_ep(lambda: (_ for _ in ()).throw(ImportError("no mod"))), "ImportError"),
        ("load-huge-int-value-error", _make_ep(lambda: (_ for _ in ()).throw(ValueError(10**5000))), "ValueError"),
        ("load-bad-str-error", _make_ep(lambda: (_ for _ in ()).throw(BadStrError("x"))), "BadStrError"),
        ("load-evil-format-str", _make_ep(lambda: (_ for _ in ()).throw(EvilFormatError("x"))), "EvilFormatError"),
        ("getattr-import-error", _make_ep(getattr_mod), "ImportError"),
        ("caps-tuple-sub-iter", _make_ep(SimpleNamespace(CAPABILITIES=BadIterTuple())), "ImportError"),
        (
            "caps-tuple-sub-mid-iter-huge-int",
            _make_ep(SimpleNamespace(CAPABILITIES=MidIterHugeIntTuple())),
            "ValueError",
        ),
        ("caps-evil-class-descriptor", _make_ep(SimpleNamespace(CAPABILITIES=EvilClassObj())), "RuntimeError"),
        (
            "validation-bad-params-mapping",
            _make_ep(SimpleNamespace(CAPABILITIES=(_cap("bad_p", params=BadParamsMapping()),))),
            "RuntimeError",
        ),
        (
            "validation-bad-needs-tuple",
            _make_ep(SimpleNamespace(CAPABILITIES=(_cap("bad_n", needs=BadNeedsTuple()),))),
            "ImportError",
        ),
        (
            "validation-raising-cap-name",
            _make_ep(
                SimpleNamespace(
                    CAPABILITIES=(
                        RaisingNameCap(
                            name="ignored",
                            summary="Run",
                            handler="pkg.mod:run",
                            params={"type": "object"},
                        ),
                    )
                )
            ),
            "RuntimeError",
        ),
    ]


@pytest.mark.parametrize(
    ("case_id", "hostile_ep", "expected_prefix"),
    _hostile_entry_cases(),
    ids=[c[0] for c in _hostile_entry_cases()],
)
def test_discover_entry_isolation_principle(
    case_id: str,
    hostile_ep: _FakeEP,
    expected_prefix: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No single entry point can abort discover() or drop another entry."""
    pts = [
        _ep("aaa-good", _cap("aaa_job")),
        hostile_ep,
        _ep("zzz-good", _cap("zzz_job")),
    ]
    with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
        res = discover(points=pts)

    assert set(res.found) == {"aaa_job", "zzz_job"}, case_id
    assert res.sources["aaa_job"] == ("aaa-good", "aaa-good")
    assert res.sources["zzz_job"] == ("zzz-good", "zzz-good")
    assert set(res.broken) == {"mmm-hostile"}, case_id
    reason = res.broken["mmm-hostile"]
    assert type(reason) is str
    assert reason.startswith(f"{expected_prefix}:")
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.ERROR


@pytest.mark.parametrize("exc_factory", [lambda: KeyboardInterrupt(), lambda: SystemExit(2)])
def test_discover_propagates_base_exceptions(exc_factory) -> None:
    expected_type = type(exc_factory())

    # 1. Raised at load time
    def boom_load():
        raise exc_factory()

    with pytest.raises(expected_type):
        discover(
            points=[
                _FakeEP("abort-ep", "abort_ep.capabilities", SimpleNamespace(name="abort-ep"), boom_load),
                _ep("zgood", _cap("good_job")),
            ]
        )

    # 2. Raised during CAPABILITIES iteration
    class AbortTuple(tuple):
        def __iter__(self):
            raise exc_factory()

    with pytest.raises(expected_type):
        discover(
            points=[
                _FakeEP(
                    "abort-ep",
                    "abort_ep.capabilities",
                    SimpleNamespace(name="abort-ep"),
                    SimpleNamespace(CAPABILITIES=AbortTuple()),
                ),
                _ep("zgood", _cap("good_job")),
            ]
        )

    # 3. Raised while formatting an exception
    class AbortStrError(Exception):
        def __str__(self) -> str:
            raise exc_factory()

    def boom_str():
        raise AbortStrError()

    with pytest.raises(expected_type):
        discover(
            points=[
                _FakeEP("abort-ep", "abort_ep.capabilities", SimpleNamespace(name="abort-ep"), boom_str),
                _ep("zgood", _cap("good_job")),
            ]
        )

    doc = discover.__doc__ or ""
    assert "Exception" in doc
    assert "BaseException" in doc
    assert "KeyboardInterrupt" in doc
    assert "SystemExit" in doc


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

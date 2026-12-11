"""Tests for mcp_dispatch_jobs.discover (discovery, ownership, clashes, caching)."""

import importlib.metadata
import logging
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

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
    group: str = GROUP

    def load(self):
        if callable(self.loader):
            return self.loader()
        return self.loader


def _cap(name: str, **overrides) -> Capability:
    base: dict[str, Any] = dict(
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


_KEY_RE = re.compile(r"#(\d+)(?: (.*))?", re.DOTALL)


def _by_name(broken: Mapping[str, str]) -> dict[str, str]:
    """Strip the caller-built ``#<position>`` prefix; refuse if two records share a name."""
    out: dict[str, str] = {}
    for key, reason in broken.items():
        m = _KEY_RE.fullmatch(key)
        assert m is not None, key
        name = m.group(2) or ""
        assert name not in out, (key, list(broken))
        out[name] = reason
    return out


def _ep(
    name: str, *caps: Capability, dist_name: str | None = None, value: str | None = None
) -> _FakeEP:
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
    assert _by_name(res.broken) == {}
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


def test_discover_loads_in_input_order_and_sorts_results() -> None:
    order: list[str] = []

    def make_loader(ep_name: str, cap_name: str):
        def _load():
            order.append(ep_name)
            return _mod(_cap(cap_name))

        return _load

    pts = [
        _FakeEP(
            "pkg-z",
            "pkg_z.capabilities",
            SimpleNamespace(name="pkg-z"),
            make_loader("pkg-z", "z"),
        ),
        _FakeEP(
            "pkg-a",
            "pkg_a.capabilities",
            SimpleNamespace(name="pkg-a"),
            make_loader("pkg-a", "a"),
        ),
        _FakeEP(
            "pkg-m",
            "pkg_m.capabilities",
            SimpleNamespace(name="pkg-m"),
            make_loader("pkg-m", "m"),
        ),
    ]
    res = discover(points=pts)
    # Loading happens inside the one per-entry function, so it runs in enumeration
    # order; the caller then sorts the returned plain-str keys, so results are by name.
    assert order == ["pkg-z", "pkg-a", "pkg-m"]
    assert list(res.found) == ["a", "m", "z"]
    assert list(res.sources) == ["a", "m", "z"]


def test_discover_broken_entries_logged_and_skipped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def boom():
        raise ImportError("missing dependency")

    pts = [
        _ep("good-pkg", _cap("good_job")),
        _ep("wrong-name", _cap("bad1"), dist_name="other-dist"),
        _ep("no-dist", _cap("bad2"), dist_name="__NONE__"),
        _ep("has-attr", _cap("bad3"), value="has_attr.capabilities:CAPABILITIES"),
        _FakeEP(
            "load-err", "load_err.capabilities", SimpleNamespace(name="load-err"), boom
        ),
        _FakeEP(
            "no-attr",
            "no_attr.capabilities",
            SimpleNamespace(name="no-attr"),
            SimpleNamespace(),
        ),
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
    assert set(_by_name(res.broken)) == {
        "wrong-name",
        "no-dist",
        "has-attr",
        "load-err",
        "no-attr",
        "bad-type",
        "bad-api",
    }
    assert _by_name(res.broken)["load-err"] == "ImportError('missing dependency')"
    assert _by_name(res.broken)["bad-api"].startswith("AssertionError('rule 4:")
    assert _by_name(res.broken)["no-attr"].startswith("AttributeError(")
    assert _by_name(res.broken)["bad-type"].startswith("TypeError(")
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

    bad_mod.__getattr__ = _getattr  # type: ignore[method-assign]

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
    assert _by_name(res.broken) == {
        "broken-getattr": "ImportError('cannot lazily load CAPABILITIES')"
    }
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
    assert _by_name(res.broken) == {
        "bad-tuple": "ImportError('lazy dep missing on iteration')"
    }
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
    assert _by_name(res.broken) == {}
    assert res.found == {"once_job": cap}
    assert res.sources == {"once_job": ("once-pkg", "once-pkg")}
    assert raw.iter_count == 1


def test_discover_unformattable_exception_int_str_limit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def boom():
        raise ValueError(10**5000)

    pts = [
        _FakeEP(
            "huge-int", "huge_int.capabilities", SimpleNamespace(name="huge-int"), boom
        ),
        _ep("zgood", _cap("good_job")),
    ]
    prev_limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
            res = discover(points=pts)
    finally:
        sys.set_int_max_str_digits(prev_limit)

    assert set(res.found) == {"good_job"}
    assert res.sources["good_job"] == ("zgood", "zgood")
    assert _by_name(res.broken) == {"huge-int": "<unformattable error>"}
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.ERROR

    # With digit limit disabled, repr() succeeds and is truncated to a bounded length.
    caplog.clear()
    sys.set_int_max_str_digits(0)
    try:
        with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
            res_unbounded = discover(points=pts)
    finally:
        sys.set_int_max_str_digits(prev_limit)

    assert set(res_unbounded.found) == {"good_job"}
    reason = _by_name(res_unbounded.broken)["huge-int"]
    assert reason.startswith("ValueError(")
    assert reason.endswith("...")
    assert len(reason) <= 256


def test_discover_unformattable_exception_bad_repr_and_truncation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class BadStrError(Exception):
        def __str__(self) -> str:
            raise RuntimeError("str exploded")

    class BadReprError(Exception):
        def __repr__(self) -> str:
            raise RuntimeError("repr exploded")

    class CustomBaseError(BaseException):
        pass

    class BadReprBaseError(Exception):
        def __repr__(self) -> str:
            raise CustomBaseError("repr base exploded")

    def boom_str():
        raise BadStrError("hidden")

    def boom_repr():
        raise BadReprError("hidden")

    def boom_repr_base():
        raise BadReprBaseError("hidden")

    def boom_long():
        raise ValueError("x" * 2000)

    pts = [
        _FakeEP(
            "bad-str", "bad_str.capabilities", SimpleNamespace(name="bad-str"), boom_str
        ),
        _FakeEP(
            "bad-repr",
            "bad_repr.capabilities",
            SimpleNamespace(name="bad-repr"),
            boom_repr,
        ),
        _FakeEP(
            "bad-repr-base",
            "bad_repr_base.capabilities",
            SimpleNamespace(name="bad-repr-base"),
            boom_repr_base,
        ),
        _FakeEP(
            "long-err",
            "long_err.capabilities",
            SimpleNamespace(name="long-err"),
            boom_long,
        ),
        _ep("zgood", _cap("good_job")),
    ]
    with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
        res = discover(points=pts)

    assert set(res.found) == {"good_job"}
    assert res.sources["good_job"] == ("zgood", "zgood")
    assert _by_name(res.broken)["bad-str"] == "BadStrError('hidden')"
    assert _by_name(res.broken)["bad-repr"] == "<unformattable error>"
    assert _by_name(res.broken)["bad-repr-base"] == "<unformattable error>"
    assert _by_name(res.broken)["long-err"].startswith("ValueError('xxx")
    assert _by_name(res.broken)["long-err"].endswith("...")
    assert len(_by_name(res.broken)["long-err"]) <= 256
    assert len(caplog.records) == 4
    assert all(r.levelno == logging.ERROR for r in caplog.records)


def test_discover_reads_dist_name_once_per_entry() -> None:
    class CountingDist:
        def __init__(self, name: str) -> None:
            self._name = name
            self.reads = 0

        @property
        def name(self) -> str:
            self.reads += 1
            return self._name

    dist = CountingDist("once-dist")
    cap = _cap("once_dist_job")
    ep = _FakeEP("once-dist", "once_dist.capabilities", dist, _mod(cap))
    res = discover(points=[ep])
    assert _by_name(res.broken) == {}
    assert res.found == {"once_dist_job": cap}
    assert res.sources == {"once_dist_job": ("once-dist", "once-dist")}
    assert dist.reads == 1


def _hostile_entry_cases() -> list[tuple[str, object, str, str]]:
    class BadIterTuple(tuple):
        def __iter__(self):
            raise ImportError("iter failed")

    class MidIterHugeIntTuple(tuple):
        def __iter__(self):
            yield _cap("partial_job")
            raise ValueError(10**5000)

    class EvilClassObj:
        @property  # type: ignore[misc]
        def __class__(self):
            raise RuntimeError("class check failed")

    class CustomBaseError(BaseException):
        pass

    class BadReprError(Exception):
        def __repr__(self) -> str:
            raise RuntimeError("repr failed")

    class BadReprBaseError(Exception):
        def __repr__(self) -> str:
            raise CustomBaseError("repr base failed")

    class EvilFormatStr(str):
        def __format__(self, spec: str) -> str:
            raise RuntimeError("format failed")

        def __len__(self) -> int:
            raise RuntimeError("len failed")

    class EvilFormatReprError(Exception):
        def __repr__(self) -> str:
            return EvilFormatStr("EvilFormatReprError('payload')")

    class BaseIterTuple(tuple):
        def __iter__(self):
            raise CustomBaseError("base iter failed")

    class RaisingBaseDistName:
        @property
        def name(self) -> str:
            raise CustomBaseError("base dist.name failed")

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

    class RaisingDistName:
        @property
        def name(self) -> str:
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    class RaisingDistPropEP:
        group = GROUP
        name = "mmm-hostile"
        value = "mmm_hostile.capabilities"

        @property
        def dist(self):
            raise RuntimeError("dist property failed")

    class RaisingNamePropEP:
        group = GROUP
        value = "mmm_hostile.capabilities"
        dist = SimpleNamespace(name="mmm-hostile")

        @property
        def name(self):
            raise RuntimeError("ep.name failed")

    class RaisingValuePropEP:
        group = GROUP
        name = "mmm-hostile"
        dist = SimpleNamespace(name="mmm-hostile")

        @property
        def value(self):
            raise RuntimeError("ep.value failed")

    class EvilSortStr(str):
        def __lt__(self, other: object) -> bool:
            raise RuntimeError("sort lt failed")

        def __str__(self) -> str:
            raise RuntimeError("str failed")

        def __repr__(self) -> str:
            raise RuntimeError("repr failed")

        def __hash__(self) -> int:
            raise RuntimeError("hash failed")

    getattr_mod = ModuleType("hostile_getattr.capabilities")

    def _mod_getattr(name: str):
        raise ImportError(f"missing {name}")

    getattr_mod.__getattr__ = _mod_getattr  # type: ignore[method-assign]

    def _make_ep(loader) -> _FakeEP:
        return _FakeEP(
            "mmm-hostile",
            "mmm_hostile.capabilities",
            SimpleNamespace(name="mmm-hostile"),
            loader,
        )

    return [
        (
            "meta-dist-name-unicode-error",
            _FakeEP(
                "mmm-hostile", "mmm_hostile.capabilities", RaisingDistName(), _mod()
            ),
            "mmm-hostile",
            "UnicodeDecodeError(",
        ),
        (
            "meta-dist-name-base-exception",
            _FakeEP(
                "mmm-hostile", "mmm_hostile.capabilities", RaisingBaseDistName(), _mod()
            ),
            "mmm-hostile",
            "CustomBaseError(",
        ),
        ("meta-dist-prop-error", RaisingDistPropEP(), "mmm-hostile", "RuntimeError("),
        ("meta-ep-name-error", RaisingNamePropEP(), "", "RuntimeError("),
        ("meta-ep-value-error", RaisingValuePropEP(), "mmm-hostile", "RuntimeError("),
        (
            "meta-non-str-dist-name",
            _FakeEP(
                "mmm-hostile",
                "mmm_hostile.capabilities",
                SimpleNamespace(name=123),
                _mod(),
            ),
            "mmm-hostile",
            "TypeError(",
        ),
        (
            "meta-non-str-ep-name",
            _FakeEP(
                123,  # type: ignore[arg-type]
                "mmm_hostile.capabilities",
                SimpleNamespace(name="mmm-hostile"),
                _mod(),
            ),
            "",
            "TypeError(",
        ),
        (
            "meta-evil-class-ep-name",
            _FakeEP(
                EvilClassObj(),  # type: ignore[arg-type]
                "mmm_hostile.capabilities",
                SimpleNamespace(name="mmm-hostile"),
                _mod(),
            ),
            "",
            "TypeError(",
        ),
        (
            "meta-evil-str-subclass-dist-name",
            _FakeEP(
                "mmm-hostile",
                "mmm_hostile.capabilities",
                SimpleNamespace(name=EvilSortStr("other-dist")),
                _mod(),
            ),
            "mmm-hostile",
            "ValueError(",
        ),
        (
            "load-import-error",
            _make_ep(lambda: (_ for _ in ()).throw(ImportError("no mod"))),
            "mmm-hostile",
            "ImportError(",
        ),
        (
            "load-custom-base-exception",
            _make_ep(
                lambda: (_ for _ in ()).throw(CustomBaseError("non-Exception base"))
            ),
            "mmm-hostile",
            "CustomBaseError(",
        ),
        (
            "load-generator-exit",
            _make_ep(lambda: (_ for _ in ()).throw(GeneratorExit())),
            "mmm-hostile",
            "GeneratorExit(",
        ),
        (
            "load-huge-int-value-error",
            _make_ep(lambda: (_ for _ in ()).throw(ValueError(10**5000))),
            "mmm-hostile",
            "",
        ),
        (
            "load-huge-msg-truncated",
            _make_ep(lambda: (_ for _ in ()).throw(ValueError("z" * 5000))),
            "mmm-hostile",
            "ValueError(",
        ),
        (
            "load-bad-repr-error",
            _make_ep(lambda: (_ for _ in ()).throw(BadReprError("x"))),
            "mmm-hostile",
            "<unformattable error>",
        ),
        (
            "load-bad-repr-base-exception",
            _make_ep(lambda: (_ for _ in ()).throw(BadReprBaseError("x"))),
            "mmm-hostile",
            "<unformattable error>",
        ),
        (
            "load-evil-format-repr-str",
            _make_ep(lambda: (_ for _ in ()).throw(EvilFormatReprError("x"))),
            "mmm-hostile",
            "EvilFormatReprError(",
        ),
        ("getattr-import-error", _make_ep(getattr_mod), "mmm-hostile", "ImportError("),
        (
            "caps-tuple-sub-iter",
            _make_ep(SimpleNamespace(CAPABILITIES=BadIterTuple())),
            "mmm-hostile",
            "ImportError(",
        ),
        (
            "caps-tuple-sub-base-exception",
            _make_ep(SimpleNamespace(CAPABILITIES=BaseIterTuple())),
            "mmm-hostile",
            "CustomBaseError(",
        ),
        (
            "caps-tuple-sub-mid-iter-huge-int",
            _make_ep(SimpleNamespace(CAPABILITIES=MidIterHugeIntTuple())),
            "mmm-hostile",
            "",
        ),
        (
            "caps-evil-class-descriptor",
            _make_ep(SimpleNamespace(CAPABILITIES=EvilClassObj())),
            "mmm-hostile",
            "TypeError(",
        ),
        (
            "caps-mock-tuple",
            _make_ep(SimpleNamespace(CAPABILITIES=Mock(spec=tuple))),
            "mmm-hostile",
            "TypeError(",
        ),
        (
            "validation-bad-params-mapping",
            _make_ep(
                SimpleNamespace(
                    CAPABILITIES=(_cap("bad_p", params=BadParamsMapping()),)
                )
            ),
            "mmm-hostile",
            "RuntimeError(",
        ),
        (
            "validation-bad-needs-tuple",
            _make_ep(
                SimpleNamespace(CAPABILITIES=(_cap("bad_n", needs=BadNeedsTuple()),))
            ),
            "mmm-hostile",
            "ImportError(",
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
            "mmm-hostile",
            "RuntimeError(",
        ),
    ]


@pytest.mark.parametrize(
    ("case_id", "hostile_ep", "expected_broken_key", "expected_prefix"),
    _hostile_entry_cases(),
    ids=[c[0] for c in _hostile_entry_cases()],
)
def test_discover_entry_isolation_principle(
    case_id: str,
    hostile_ep: object,
    expected_broken_key: str,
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
    assert set(_by_name(res.broken)) == {expected_broken_key}, case_id
    reason = _by_name(res.broken)[expected_broken_key]
    assert type(reason) is str
    assert len(reason) <= 256
    if expected_prefix:
        assert reason.startswith(expected_prefix), (case_id, reason)
    else:
        assert reason == "<unformattable error>" or reason.startswith("ValueError(")
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.ERROR


@pytest.mark.parametrize(
    "exc_factory", [lambda: KeyboardInterrupt(), lambda: SystemExit(2)]
)
def test_discover_propagates_base_exceptions(exc_factory) -> None:
    expected_type = type(exc_factory())

    # 0. Raised while reading distribution metadata / sort key
    class AbortDist:
        @property
        def name(self) -> str:
            raise exc_factory()

    with pytest.raises(expected_type):
        discover(
            points=[
                _FakeEP("abort-ep", "abort_ep.capabilities", AbortDist(), _mod()),
                _ep("zgood", _cap("good_job")),
            ]
        )

    # 1. Raised at load time
    def boom_load():
        raise exc_factory()

    with pytest.raises(expected_type):
        discover(
            points=[
                _FakeEP(
                    "abort-ep",
                    "abort_ep.capabilities",
                    SimpleNamespace(name="abort-ep"),
                    boom_load,
                ),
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

    # 3. Raised while formatting an exception via repr()
    class AbortReprError(Exception):
        def __repr__(self) -> str:
            raise exc_factory()

    def boom_repr():
        raise AbortReprError()

    with pytest.raises(expected_type):
        discover(
            points=[
                _FakeEP(
                    "abort-ep",
                    "abort_ep.capabilities",
                    SimpleNamespace(name="abort-ep"),
                    boom_repr,
                ),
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
    assert _by_name(res.broken) == {}
    assert res.found == {"passthrough": cap}
    assert res.sources == {"passthrough": ("schema-pkg", "schema-pkg")}


def test_discover_rejects_spoofed_boolean_schema_without_poisoning_healthy_entry() -> (
    None
):
    class FakeBool(int):
        @property  # type: ignore[misc]
        def __class__(self):
            return bool

    healthy = _cap("shared")
    for bad_schema in (FakeBool(1), Mock(spec=bool)):
        spoofed = _cap(
            "shared",
            params={"type": "object", "properties": {"payload": bad_schema}},
        )
        res = discover(points=[_ep("bad-schema", spoofed), _ep("good-pkg", healthy)])
        assert res.found == {"shared": healthy}
        assert res.sources == {"shared": ("good-pkg", "good-pkg")}
        assert set(_by_name(res.broken)) == {"bad-schema"}
        assert _by_name(res.broken)["bad-schema"].startswith("AssertionError(")
        assert "rule 2:" in _by_name(res.broken)["bad-schema"]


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
    assert _by_name(res.broken)["aaa-spoof"] == "name fold owned by precis-bio"
    assert _by_name(res.broken)["zzz-spoof"] == "name mail_poll owned by precis"


def test_discover_non_owner_rejected_even_when_owner_absent() -> None:
    res = discover(
        points=[_ep("other-pkg", _cap("fold"))],
        reserved={"fold": "precis-bio"},
    )
    assert res.found == {}
    assert _by_name(res.broken) == {"other-pkg": "name fold owned by precis-bio"}


def test_discover_clash_between_two_non_owners() -> None:
    res = discover(
        points=[
            _ep("pkg-a", _cap("shared_job")),
            _ep("pkg-b", _cap("shared_job")),
            _ep("pkg-c", _cap("unique_job")),
        ]
    )
    assert set(res.found) == {"unique_job"}
    assert set(_by_name(res.broken)) == {"pkg-a", "pkg-b"}


def test_discover_owner_duplicate_in_one_tuple_or_two_entry_points() -> None:
    # Twice in one tuple -> broken, held (not in found)
    res_tuple = discover(
        points=[_ep("precis-bio", _cap("fold"), _cap("fold"))],
        reserved={"fold": "precis-bio"},
    )
    assert res_tuple.found == {}
    assert "precis-bio" in _by_name(res_tuple.broken)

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
    assert set(res_two.broken) == {"#0 precis-bio", "#1 precis-bio"}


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
        assert _by_name(res.broken) == {}
        assert "demo_task" in res.found
        assert res.sources["demo_task"] == ("demo-family", "demo-family")
    finally:
        clear()
        for mod in list(sys.modules):
            if mod == "demo_family" or mod.startswith("demo_family."):
                sys.modules.pop(mod, None)


def test_discover_invalid_utf8_metadata_isolated_from_healthy_dist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Codex reproduction: invalid UTF-8 byte in one dist's METADATA must not abort discover()."""
    clear()
    good_dir = tmp_path / "good_family"
    good_dir.mkdir()
    (good_dir / "__init__.py").write_text("", encoding="utf-8")
    (good_dir / "capabilities.py").write_text(
        "from mcp_dispatch_jobs.declare import Capability, Kinds\n"
        "CAPABILITIES = (\n"
        "    Capability(\n"
        "        name='good_task',\n"
        "        summary='Run good task',\n"
        "        handler='good_family.worker:run',\n"
        "        params={'type': 'object'},\n"
        "        needs=(Kinds(),),\n"
        "    ),\n"
        ")\n",
        encoding="utf-8",
    )

    good_dist = tmp_path / "good_family-0.1.0.dist-info"
    good_dist.mkdir()
    (good_dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: good-family\nVersion: 0.1.0\n",
        encoding="utf-8",
    )
    (good_dist / "entry_points.txt").write_text(
        f"[{GROUP}]\ngood-family = good_family.capabilities\n",
        encoding="utf-8",
    )

    bad_dist = tmp_path / "bad_family-0.1.0.dist-info"
    bad_dist.mkdir()
    (bad_dist / "METADATA").write_bytes(
        b"Metadata-Version: 2.1\nName: bad-family\xff\nVersion: 0.1.0\n"
    )
    (bad_dist / "entry_points.txt").write_text(
        f"[{GROUP}]\nbad-family = bad_family.capabilities\n",
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
            res = discover()
        assert set(res.found) == {"good_task"}
        assert res.sources["good_task"] == ("good-family", "good-family")
        assert set(_by_name(res.broken)) == {"bad-family"}
        assert _by_name(res.broken)["bad-family"].startswith("UnicodeDecodeError(")
        assert len(caplog.records) == 1
        assert caplog.records[0].levelno == logging.ERROR
    finally:
        clear()
        for mod in list(sys.modules):
            if mod in ("good_family", "bad_family") or mod.startswith(
                ("good_family.", "bad_family.")
            ):
                sys.modules.pop(mod, None)


# --- Rewrite: codex round 4 findings (a) to (d) -------------------------------


def _write_family(
    root: Path, dist: str, entry_line: str, *, module: str | None = None
) -> None:
    if module is not None:
        pkg = root / module
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "capabilities.py").write_text(
            "from mcp_dispatch_jobs.declare import Capability, Kinds\n"
            f"CAPABILITIES = (Capability(name='{module}_task', summary='Run', "
            f"handler='{module}.worker:run', params={{'type': 'object'}}, needs=(Kinds(),)),)\n",
            encoding="utf-8",
        )
    info = root / f"{dist.replace('-', '_')}-0.1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {dist}\nVersion: 0.1.0\n", encoding="utf-8"
    )
    (info / "entry_points.txt").write_text(
        f"[{GROUP}]\n{entry_line}\n", encoding="utf-8"
    )


def test_rewrite_a_malformed_entry_points_line_guards_enumeration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """(a) A line without '=' makes stdlib enumeration raise; discover() still returns."""
    clear()
    _write_family(
        tmp_path,
        "okay-family",
        "okay-family = okay_family.capabilities",
        module="okay_family",
    )
    _write_family(tmp_path, "malformed-family", "missing-equals-line")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with pytest.raises(BaseException):  # noqa: B017  # the stdlib itself raises on this metadata
            list(importlib.metadata.entry_points(group=GROUP))
        with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
            res = discover()
        assert res.found == {}
        assert res.sources == {}
        assert list(res.broken) == ["<enumeration>"]
        reason = res.broken["<enumeration>"]
        assert type(reason) is str and 0 < len(reason) <= 256
        assert len(caplog.records) == 1 and caplog.records[0].levelno == logging.ERROR

        # A failed enumeration is not cached: repair the metadata and discover again.
        info = tmp_path / "malformed_family-0.1.0.dist-info" / "entry_points.txt"
        info.write_text(f"[{GROUP}]\n", encoding="utf-8")
        res2 = discover()
        assert set(res2.found) == {"okay_family_task"}
        assert res2.broken == {}
    finally:
        clear()
        for mod in list(sys.modules):
            if mod == "okay_family" or mod.startswith("okay_family."):
                sys.modules.pop(mod, None)


def test_rewrite_a_enumeration_guard_constant_fallback_and_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CustomBaseError(BaseException):
        def __repr__(self) -> str:
            raise RuntimeError("repr failed")

    def raising_entry_points(*, group: str):
        raise CustomBaseError()

    clear()
    monkeypatch.setattr(importlib.metadata, "entry_points", raising_entry_points)
    try:
        res = discover()
        assert dict(res.broken) == {"<enumeration>": "<unformattable error>"}
        assert res.found == {}

        # Supplied points are enumerated under the same guard.
        class RaisingIterable:
            def __iter__(self):
                raise ImportError("points iter failed")

        res_pts = discover(points=RaisingIterable())
        assert dict(res_pts.broken) == {
            "<enumeration>": "ImportError('points iter failed')"
        }

        for exc in (KeyboardInterrupt(), SystemExit(3)):

            def abort(*, group: str, _exc=exc):
                raise _exc

            monkeypatch.setattr(importlib.metadata, "entry_points", abort)
            with pytest.raises(type(exc)):
                discover()
    finally:
        clear()


class _RaisingValueEP:
    """Codex round 4: `value` raises AttributeError (getattr with a default would swallow it)."""

    group = GROUP

    def __init__(self, name: str, cap_name: str) -> None:
        self.name = name
        self.dist = SimpleNamespace(name=name)
        self.loads = 0
        self._cap_name = cap_name

    @property
    def value(self) -> str:
        raise AttributeError("value getter failed")

    def load(self):
        self.loads += 1
        return _mod(_cap(self._cap_name))


def test_rewrite_b_raising_value_getter_is_failure_not_none(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """(b) The raising getter fails the entry before load(); the healthy `shared` survives."""
    bad = _RaisingValueEP("aaa-bad", "shared")
    healthy = _cap("shared")
    with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
        res = discover(points=[bad, _ep("good-pkg", healthy)])
    assert bad.loads == 0
    assert res.found == {"shared": healthy}
    assert res.sources == {"shared": ("good-pkg", "good-pkg")}
    assert dict(res.broken) == {"#0 aaa-bad": "AttributeError('value getter failed')"}
    assert len(caplog.records) == 1


def test_rewrite_b_broken_entry_cannot_take_healthy_entrys_name() -> None:
    """(b) A broken entry sharing the healthy entry's name gets its own positional key."""
    healthy = _cap("alpha")
    bad = _RaisingValueEP("pkg-a", "alpha")
    res = discover(points=[bad, _ep("pkg-a", healthy)])
    assert bad.loads == 0
    assert res.found == {"alpha": healthy}
    assert res.sources == {"alpha": ("pkg-a", "pkg-a")}
    assert dict(res.broken) == {"#0 pkg-a": "AttributeError('value getter failed')"}


def _assert_plain_values(out: Any) -> None:
    import dataclasses

    assert dataclasses.is_dataclass(out) and not callable(out)
    out = cast(Any, out)
    for f in dataclasses.fields(out):
        assert not callable(getattr(out, f.name)), f.name
    assert out.name is None or type(out.name) is str
    assert type(out.sort_key) is str
    assert type(out.dist) is str
    if out.caps is None:
        assert type(out.reason) is str
    else:
        assert out.reason is None
        assert type(out.caps) is tuple
        for pair in out.caps:
            assert (
                type(pair) is tuple
                and type(pair[0]) is str
                and type(pair[1]) is Capability
            )


def test_rewrite_c_per_entry_function_returns_values() -> None:
    """(c) The one per-entry function returns plain values, success or failure."""
    from mcp_dispatch_jobs import discover as dmod

    cap = _cap("alpha")
    ok = dmod._inspect(_ep("pkg-a", cap), GROUP, {})
    _assert_plain_values(ok)
    assert (ok.name, ok.sort_key, ok.dist, ok.caps, ok.reason) == (
        "pkg-a",
        "pkg-a",
        "pkg-a",
        (("alpha", cap),),
        None,
    )

    def boom():
        raise ImportError("no mod")

    bad = dmod._inspect(
        _FakeEP("pkg-b", "pkg_b.capabilities", SimpleNamespace(name="pkg-b"), boom),
        GROUP,
        {},
    )
    _assert_plain_values(bad)
    assert (bad.name, bad.caps, bad.reason) == ("pkg-b", None, "ImportError('no mod')")

    wrong_group = dmod._inspect(_ep("pkg-c", cap), "other.group", {})
    _assert_plain_values(wrong_group)
    assert wrong_group.caps is None and (wrong_group.reason or "").startswith(
        "ValueError("
    )


def test_rewrite_c_caller_touches_nothing_on_the_entry_afterwards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(c) Once the per-entry function returns, the caller never reads or calls the entry."""
    from mcp_dispatch_jobs import discover as dmod

    violations: list[str] = []
    returned: list[object] = []

    class SealableEP:
        def __init__(self, name: str, *caps: Capability) -> None:
            self.sealed = False
            self.name = name
            self.value = f"{name.replace('-', '_')}.capabilities"
            self.group = GROUP
            self.dist = SimpleNamespace(name=name)
            self.loader = _mod(*caps)

        def __getattribute__(self, attr: str):
            if attr != "sealed" and object.__getattribute__(self, "sealed"):
                violations.append(attr)
            return object.__getattribute__(self, attr)

        def load(self):
            return self.loader

    real_inspect = dmod._inspect

    def sealing_inspect(ep, group, reserved):
        out = real_inspect(ep, group, reserved)
        object.__setattr__(ep, "sealed", True)
        returned.append(out)
        return out

    monkeypatch.setattr(dmod, "_inspect", sealing_inspect)
    pts = [
        SealableEP("pkg-z", _cap("z")),
        SealableEP("pkg-a", _cap("shared")),
        SealableEP("pkg-b", _cap("shared")),
    ]
    res = discover(points=pts)
    assert violations == []
    assert len(returned) == 3
    for out in returned:
        _assert_plain_values(out)
    assert set(res.found) == {"z"}
    assert set(res.broken) == {"#1 pkg-a", "#2 pkg-b"}


def test_rewrite_d_literal_disambiguated_name_cannot_overwrite_a_record(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """(d) Codex's three colliding display keys, plus a name that mimics the positional key."""

    def failing(name: str, msg: str) -> _FakeEP:
        def boom():
            raise ImportError(msg)

        return _FakeEP(name, "dup.capabilities", SimpleNamespace(name=name), boom)

    pts = [
        failing("dup", "first"),
        failing("dup", "second"),
        failing("dup (a)", "third"),
        failing("#0 dup", "fourth"),
        _ep("good-pkg", _cap("good_job")),
    ]
    with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
        res = discover(points=pts)
    assert set(res.found) == {"good_job"}
    assert dict(res.broken) == {
        "#0 dup": "ImportError('first')",
        "#1 dup": "ImportError('second')",
        "#2 dup (a)": "ImportError('third')",
        "#3 #0 dup": "ImportError('fourth')",
    }
    assert len(caplog.records) == len(res.broken) == 4


def test_rewrite_rule_reasons_are_truncated() -> None:
    """Round 4 follow-up: ownership and clash reasons are bounded too."""
    long_name = "n" * 300
    owned = discover(
        points=[_ep("other-pkg", _cap(long_name))], reserved={long_name: "owner-pkg"}
    )
    (reason,) = owned.broken.values()
    assert reason.startswith("name nnn") and len(reason) <= 256

    clash = discover(
        points=[_ep("pkg-a", _cap(long_name)), _ep("pkg-b", _cap(long_name))]
    )
    assert len(clash.broken) == 2
    assert all(
        r.startswith("clashing declarations") and len(r) <= 256
        for r in clash.broken.values()
    )


class _MemDist(importlib.metadata.Distribution):
    """In-memory distribution parsed by the stdlib (METADATA + entry_points.txt)."""

    def __init__(self, files: dict[str, str]) -> None:
        self._files = files

    def read_text(self, filename):
        return self._files.get(filename)

    def locate_file(self, path):
        raise FileNotFoundError(path)


def _mem_dist(dist_name: str, ep_name: str, module: str) -> _MemDist:
    return _MemDist(
        {
            "METADATA": f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: 1.0\n",
            "entry_points.txt": f"[{GROUP}]\n{ep_name} = {module}\n",
        }
    )


def test_fix1_empty_distribution_and_entry_names_cannot_remove_healthy_capability(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    healthy_mod = ModuleType("fix1_healthy_caps")
    healthy_mod.CAPABILITIES = (_cap("shared"),)  # type: ignore[attr-defined]
    empty_mod = ModuleType("fix1_empty_caps")
    empty_mod.CAPABILITIES = (_cap("shared"),)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fix1_healthy_caps", healthy_mod)
    monkeypatch.setitem(sys.modules, "fix1_empty_caps", empty_mod)

    healthy = _mem_dist("pkg-ok", "pkg-ok", "fix1_healthy_caps")
    empty = _mem_dist("", "", "fix1_empty_caps")
    (empty_ep,) = empty.entry_points
    assert (empty_ep.name, empty.name) == ("", "")  # the stdlib really parses it so
    pts = list(empty.entry_points) + list(healthy.entry_points)

    with caplog.at_level(logging.ERROR, logger="mcp_dispatch_jobs.discover"):
        res = discover(points=pts)

    assert dict(res.found) == {"shared": healthy_mod.CAPABILITIES[0]}
    assert dict(res.sources) == {"shared": ("pkg-ok", "pkg-ok")}
    assert dict(res.broken) == {"#0 ": "ValueError('entry point has an empty name')"}
    assert len(caplog.records) == 1

    # An empty distribution name alone (entry name non-empty) is broken by itself too.
    only_dist_empty = _FakeEP(
        "pkg-x", "fix1_empty_caps", SimpleNamespace(name=""), empty_mod
    )
    res2 = discover(points=[only_dist_empty, *healthy.entry_points])
    assert set(res2.found) == {"shared"}
    assert res2.sources["shared"] == ("pkg-ok", "pkg-ok")
    assert dict(res2.broken) == {
        "#0 pkg-x": 'ValueError("entry point\'s distribution has an empty name")'
    }


def test_fix1_successful_empty_repr_is_kept_not_replaced_by_fallback() -> None:
    class EmptyReprError(Exception):
        def __repr__(self) -> str:
            return ""

    def boom():
        raise EmptyReprError("hidden")

    pts = [
        _FakeEP(
            "empty-repr",
            "empty_repr.capabilities",
            SimpleNamespace(name="empty-repr"),
            boom,
        ),
        _ep("zgood", _cap("good_job")),
    ]
    res = discover(points=pts)
    assert set(res.found) == {"good_job"}
    assert dict(res.broken) == {"#0 empty-repr": ""}

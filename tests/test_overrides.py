from __future__ import annotations

import argparse
import dataclasses
import sys
import types
from argparse import Namespace
from dataclasses import dataclass
from typing import Annotated, Literal, Optional, Union

import pytest
import typing_extensions
from pydantic import Field, model_validator

from onefig import ConfigError, ConfigModel, tagged_union
from onefig._completion import completion_candidates
from onefig._union import field_types
from onefig.model import FrozenConfigError


class _Sub(ConfigModel):
    lr: float = 1e-4
    name: str = "x"


class _Cfg(ConfigModel):
    epochs: int = 10
    model: _Sub = _Sub()


def test_leaf_key_override() -> None:
    cfg = _Cfg()
    cfg.update_from_args(Namespace(lr=0.5, epochs=100))
    assert cfg.model.lr == 0.5
    assert cfg.epochs == 100


def test_dotted_path_override() -> None:
    cfg = _Cfg()
    cfg.update_from_args({"model.lr": 0.7})
    assert cfg.model.lr == 0.7


def test_skip_none_default() -> None:
    cfg = _Cfg()
    cfg.update_from_args(Namespace(lr=None, epochs=5))
    assert cfg.model.lr == 1e-4
    assert cfg.epochs == 5


def test_unknown_key_strict_raises() -> None:
    cfg = _Cfg()
    with pytest.raises(ValueError, match="not found"):
        cfg.update_from_args({"nope": 1})


def test_unknown_key_non_strict_skips() -> None:
    cfg = _Cfg()
    cfg.update_from_args({"nope": 1, "epochs": 3}, strict=False)
    assert cfg.epochs == 3


def test_ambiguous_leaf_key_raises() -> None:
    class A(ConfigModel):
        lr: float = 1e-4

    class B(ConfigModel):
        lr: float = 1e-3

    class C(ConfigModel):
        a: A = A()
        b: B = B()

    cfg = C()
    with pytest.raises(ValueError, match="Ambiguous"):
        cfg.update_from_args({"lr": 0.5})


def test_dotted_resolves_ambiguity() -> None:
    class A(ConfigModel):
        lr: float = 1e-4

    class B(ConfigModel):
        lr: float = 1e-3

    class C(ConfigModel):
        a: A = A()
        b: B = B()

    cfg = C()
    cfg.update_from_args({"a.lr": 0.9})
    assert cfg.a.lr == 0.9
    assert cfg.b.lr == 1e-3


def test_override_revalidates() -> None:
    cfg = _Cfg()
    with pytest.raises(ConfigError):
        cfg.update_from_args({"lr": "not_a_float"})


def test_overrides_apply_then_validate_once() -> None:
    """All overrides merge before one validation pass, so it's order-independent."""

    class _Rng(ConfigModel):
        lo: float = 0.1
        hi: float = 0.9

        @model_validator(mode="after")
        def _ordered(self) -> _Rng:
            if self.lo >= self.hi:
                raise ValueError("lo must be < hi")
            return self

    # The final state (0.95 < 0.99) is valid; both orders succeed even though an
    # intermediate (lo=0.95 while hi is still 0.9) would violate lo < hi per-field.
    for overrides in ({"lo": 0.95, "hi": 0.99}, {"hi": 0.99, "lo": 0.95}):
        cfg = _Rng()
        cfg.update_from_args(overrides)
        assert (cfg.lo, cfg.hi) == (0.95, 0.99)

    # A genuinely invalid final config still raises.
    with pytest.raises(ConfigError):
        _Rng().update_from_args({"lo": 0.99, "hi": 0.1})


def test_argparse_leaf_keys() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args(["--lr", "0.25"])

    cfg = _Cfg()
    cfg.update_from_args(args)
    assert cfg.model.lr == 0.25
    assert cfg.epochs == 10  # epochs was None; skip_none kept the default


def test_argparse_dotted_path_via_dest() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-lr", dest="model.lr", type=float)
    args = parser.parse_args(["--model-lr", "0.99"])

    cfg = _Cfg()
    cfg.update_from_args(args)
    assert cfg.model.lr == 0.99


def test_attribute_access_requires_full_path() -> None:
    # In code, only full attribute paths resolve; leaf shortcuts are CLI/env-only.
    cfg = _Cfg()
    cfg.model.lr = 0.5
    assert cfg.model.lr == 0.5
    with pytest.raises(AttributeError, match="full path"):
        cfg.lr = 0.5  # leaf write is rejected
    with pytest.raises(AttributeError, match="full path"):
        _ = cfg.lr  # leaf read is rejected


def test_attribute_unknown_name_raises() -> None:
    cfg = _Cfg()
    with pytest.raises(AttributeError):
        _ = cfg.totally_unknown
    with pytest.raises(AttributeError):
        cfg.totally_unknown = 1


def test_attribute_ambiguous_leaf_raises() -> None:
    class A(ConfigModel):
        lr: float = 1e-4

    class B(ConfigModel):
        lr: float = 1e-3

    class C(ConfigModel):
        a: A = A()
        b: B = B()

    cfg = C()
    with pytest.raises(AttributeError, match="ambiguous"):
        cfg.lr = 0.5
    with pytest.raises(AttributeError, match="ambiguous"):
        _ = cfg.lr


def test_frozen_config_rejects_overrides() -> None:
    cfg = _Cfg()
    cfg.freeze()
    with pytest.raises(FrozenConfigError, match="Cannot apply overrides"):
        cfg.update_from_args({"lr": 0.5})
    assert cfg.model.lr == _Cfg().model.lr


def test_cli_suffix_subpath_resolves() -> None:
    class Inner(ConfigModel):
        dropout: float = 0.0

    class Mid(ConfigModel):
        neck: Inner = Inner()

    class Outer(ConfigModel):
        objective: Mid = Mid()

    cfg = Outer()
    cfg.update_from_args({"neck.dropout": 0.3})  # a suffix subpath, not just the leaf
    assert cfg.objective.neck.dropout == 0.3
    cfg.update_from_args({"dropout": 0.5})  # the bare leaf still works
    assert cfg.objective.neck.dropout == 0.5
    cfg.update_from_args({"objective.neck.dropout": 0.7})  # and the full path
    assert cfg.objective.neck.dropout == 0.7


def test_top_level_full_path_beats_nested_leaf() -> None:
    class Inner(ConfigModel):
        lr: float = 0.1

    class Outer(ConfigModel):
        lr: float = 0.5
        inner: Inner = Inner()

    cfg = Outer()
    cfg.update_from_args({"lr": 0.9})  # matches top-level "lr" full path
    assert cfg.lr == 0.9
    assert cfg.inner.lr == 0.1


# ---- overrides into dataclass fields ---------------------------------------


@dataclass
class _Adam:
    lr: float = 1e-3

    def __post_init__(self) -> None:
        if self.lr <= 0:
            raise ValueError("lr must be > 0")


@dataclass
class _SGD:
    lr: float = 1e-2
    momentum: float = 0.9


_Optimizer = tagged_union(_Adam, _SGD)


class _Trainer(ConfigModel):
    optimizer: _Optimizer = _Adam()
    betas: tuple[float, float] = (0.9, 0.999)


class _HoldsPlainDataclass(ConfigModel):
    # A dataclass that is not part of a union, held directly by a field.
    optimizer: _Adam = _Adam()


def test_override_dataclass_field_via_dotted_path() -> None:
    cfg = _Trainer()
    cfg.update_from_args({"optimizer.lr": 0.5})
    assert isinstance(cfg.optimizer, _Adam)
    assert cfg.optimizer.lr == 0.5


def test_override_dataclass_field_via_leaf_shortcut() -> None:
    cfg = _Trainer()
    cfg.update_from_args({"lr": 0.25})
    assert cfg.optimizer.lr == 0.25


def test_override_dataclass_field_reruns_post_init_bounds() -> None:
    cfg = _Trainer()
    with pytest.raises(ConfigError):
        cfg.update_from_args({"optimizer.lr": -1.0})


def test_override_dataclass_field_coerces_value() -> None:
    cfg = _Trainer()
    cfg.update_from_args({"optimizer.lr": "0.5"})  # string, as CLI would supply
    assert cfg.optimizer.lr == 0.5
    assert isinstance(cfg.optimizer.lr, float)


def test_override_preserves_untouched_dataclass_fields() -> None:
    cfg = _Trainer()
    cfg.optimizer = _SGD()  # select the other variant
    cfg.update_from_args({"momentum": 0.5})
    assert isinstance(cfg.optimizer, _SGD)
    assert cfg.optimizer.momentum == 0.5
    assert cfg.optimizer.lr == 1e-2  # untouched default retained


def test_override_plain_dataclass_field() -> None:
    cfg = _HoldsPlainDataclass()
    cfg.update_from_args({"optimizer.lr": 0.5})
    assert cfg.optimizer.lr == 0.5


def test_dataclass_leaf_offered_as_attribute() -> None:
    cfg = _Trainer()
    cfg.optimizer.lr = 0.02  # direct write on the dataclass instance
    assert cfg.optimizer.lr == 0.02


# ---- switching a tagged-union variant --------------------------------------


@dataclass
class _Bucket:
    bucket: str  # required


class _Stores(ConfigModel):
    primary: tagged_union(_Adam, _Bucket) = _Adam()  # type: ignore[valid-type]
    backup: tagged_union(_SGD, _Bucket) = _SGD()  # type: ignore[valid-type]


def test_switch_variant_by_tag() -> None:
    cfg = _Trainer()
    cfg.update_from_cli(["optimizer.name=sgd"])
    assert isinstance(cfg.optimizer, _SGD)
    assert cfg.optimizer.momentum == 0.9  # new variant starts from its defaults


def test_switch_variant_with_a_field_in_either_order() -> None:
    for args in (
        ["optimizer.name=sgd", "momentum=0.5"],
        ["momentum=0.5", "optimizer.name=sgd"],
        ["optimizer.momentum=0.5"],  # a field only SGD has implies it
    ):
        cfg = _Trainer()
        cfg.update_from_cli(args)
        assert isinstance(cfg.optimizer, _SGD)
        assert cfg.optimizer.momentum == 0.5


def test_switch_to_variant_with_required_field() -> None:
    cfg = _Stores()
    cfg.update_from_cli(["primary.name=bucket", "primary.bucket=b"])
    assert isinstance(cfg.primary, _Bucket) and cfg.primary.bucket == "b"


def test_switch_to_variant_missing_required_field_raises() -> None:
    cfg = _Stores()
    with pytest.raises(ConfigError, match="bucket"):
        cfg.update_from_cli(["primary.name=bucket"])
    assert isinstance(cfg.primary, _Adam)  # unchanged on failure


def test_same_tag_keeps_current_values() -> None:
    cfg = _Trainer()
    cfg.update_from_cli(["lr=0.5"])
    cfg.update_from_cli(["optimizer.name=adam"])
    assert cfg.optimizer.lr == 0.5


def test_unknown_tag_raises_validation_error() -> None:
    cfg = _Trainer()
    with pytest.raises(ConfigError, match="'rmsprop' is not a valid name"):
        cfg.update_from_cli(["optimizer.name=rmsprop", "lr=0.1"])


def test_tag_shortcut_and_ambiguity() -> None:
    cfg = _Trainer()
    cfg.update_from_cli(["name=sgd"])  # the only union, so the bare key is unique
    assert isinstance(cfg.optimizer, _SGD)
    stores = _Stores()
    with pytest.raises(ValueError, match="Ambiguous override key 'name'"):
        stores.update_from_cli(["name=bucket"])


def test_switch_variant_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_OPTIMIZER__NAME", "sgd")
    monkeypatch.setenv("APP_OPTIMIZER__MOMENTUM", "0.1")
    cfg = _Trainer()
    cfg.update_from_env("APP_")
    assert isinstance(cfg.optimizer, _SGD) and cfg.optimizer.momentum == 0.1


def test_switch_on_a_frozen_config_raises_frozen_error() -> None:
    cfg = _Trainer().freeze()
    with pytest.raises(FrozenConfigError):
        cfg.update_from_args({"optimizer.name": "rmsprop"})


# ---- Literal-tagged unions: Pydantic's discriminated form, no onefig import ----
# This module's postponed annotations leave these dataclass fields as strings,
# which onefig resolves.


@dataclass
class _Ratio:
    ratio: float
    name: Literal["ratio"] = "ratio"


@dataclass
class _Steps:
    steps: int
    name: Literal["steps"] = "steps"


@dataclass
class _Hold:
    steps: int
    until: int = 0
    # Before Python 3.10.1 this is a different object from ``typing.Literal``.
    name: typing_extensions.Literal["hold"] = "hold"


@dataclass
class _Cosine:
    # Optional/Union, not ``|``: Python 3.9 cannot evaluate ``X | Y`` from text
    warmup: Optional[Union[_Ratio, _Steps]] = None  # noqa: UP007, UP045
    # Pydantic's explicit form; both variants have ``steps``.
    pause: Optional[  # noqa: UP045
        Annotated[Union[_Steps, _Hold], Field(discriminator="name")]  # noqa: UP007
    ] = None
    # Resolved through eval_type_backport on Python 3.9, as Pydantic does.
    note: str | None = None


class _Run(ConfigModel):
    scheduler: _Cosine = _Cosine()


@pytest.mark.parametrize(
    "args",
    [
        ["scheduler.warmup.name=steps", "scheduler.warmup.steps=50"],
        ["warmup.steps=50", "warmup.name=steps"],  # suffix keys, either order
    ],
)
def test_switch_a_literal_tagged_union(args: list[str]) -> None:
    cfg = _Run(scheduler=_Cosine(warmup=_Ratio(0.1)))
    cfg.update_from_cli(args)
    assert cfg.scheduler.warmup == _Steps(50)


def test_set_and_clear_an_optional_literal_tagged_union() -> None:
    cfg = _Run()
    cfg.update_from_cli(["warmup.name=ratio", "warmup.ratio=0.2"])
    assert cfg.scheduler.warmup == _Ratio(0.2)
    cfg.update_from_cli(["warmup.ratio=0.3"])  # a field of the current variant
    assert cfg.scheduler.warmup == _Ratio(0.3)
    cfg.update_from_cli(["scheduler.warmup=null"])
    assert cfg.scheduler.warmup is None


@pytest.mark.parametrize(
    ("start", "args"),
    [
        (_Ratio(0.1), ["warmup.steps=50"]),
        (_Ratio(0.1), ["scheduler.warmup.steps=50"]),
        (None, ["warmup.steps=50"]),
    ],
)
def test_a_field_of_one_variant_implies_it(
    start: _Ratio | None, args: list[str]
) -> None:
    cfg = _Run(scheduler=_Cosine(warmup=start))
    cfg.update_from_cli(args)
    assert cfg.scheduler.warmup == _Steps(50)


def test_a_field_of_several_variants_is_settled_by_the_others() -> None:
    cfg = _Run()
    with pytest.raises(ValueError, match="more than one variant.*'hold', 'steps'"):
        cfg.update_from_cli(["pause.steps=3"])
    with pytest.raises(ValueError, match="no variant has both"):
        cfg.update_from_cli(["warmup.steps=3", "warmup.ratio=0.3"])
    cfg.update_from_cli(["pause.steps=3", "pause.until=4"])  # only Hold has both
    assert cfg.scheduler.pause == _Hold(3, 4)
    cfg.update_from_cli(["pause.name=steps", "pause.steps=5"])
    assert cfg.scheduler.pause == _Steps(5)
    cfg.update_from_cli(["scheduler.pause=null"])
    assert cfg.scheduler.pause is None


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (["steps=5"], "'steps' not found"),  # implying needs the union's segment
        (["warmup.steps=5", "warmup.ratio=0.3"], "cannot be set together"),
        (["warmup.ratio=0.3", "warmup.steps=5"], "cannot be set together"),
        (["ratio=0.3", "warmup.steps=5"], "cannot be set together"),
        (["warmup.name=ratio", "warmup.steps=5"], "but scheduler.warmup.name="),
        (["warmup.name=steps", "warmup.ratio=0.3"], "but scheduler.warmup.name="),
        (["scheduler.warmup=null", "warmup.ratio=0.3"], "in the same command"),
        (["warmup.ratio=0.3", "scheduler.warmup=null"], "in the same command"),
        (["scheduler.warmup=null", "warmup.steps=5"], "in the same command"),
    ],
)
def test_an_unclear_variant_is_refused(args: list[str], match: str) -> None:
    cfg = _Run(scheduler=_Cosine(warmup=_Ratio(0.1)))
    with pytest.raises(ValueError, match=match):
        cfg.update_from_cli(args)
    assert cfg.scheduler.warmup == _Ratio(0.1)


def test_completion_offers_the_keys_that_imply_a_variant() -> None:
    offered = completion_candidates(_Run(scheduler=_Cosine(warmup=_Ratio(0.1))))
    assert {"warmup.steps=", "scheduler.warmup.steps=", "pause.until="} <= set(offered)
    assert "steps=" not in offered and "pause.steps=" not in offered
    # a full path beats the other unions' suffixes, as when it is applied
    assert "warmup.steps=" in completion_candidates(_Nested())


def test_field_types_resolve_a_name_defined_later(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = types.ModuleType("_later_names")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    source = """
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Early:
    later: Later
    count: int = 0
"""
    exec(source, vars(module))
    early = vars(module)["Early"]
    assert field_types(early) == {"later": "Later", "count": int}
    exec("class Later: ...", vars(module))
    assert field_types(early) == {"later": vars(module)["Later"], "count": int}


# ---- implied variants next to other paths -----------------------------------


@dataclass
class _X:
    xv: int = 0
    name: Literal["x"] = "x"


@dataclass
class _Y:
    yv: int = 0
    name: Literal["y"] = "y"


@dataclass
class _Z:
    zv: int = 0
    name: Literal["z"] = "z"


@dataclass
class _A:
    inner: Union[_X, _Y] = dataclasses.field(default_factory=_X)  # noqa: UP007
    name: Literal["a"] = "a"


@dataclass
class _B:
    inner: Union[_X, _Z] = dataclasses.field(default_factory=_X)  # noqa: UP007
    b_only: int = 0
    name: Literal["b"] = "b"


@dataclass
class _Count:
    warmup: Optional[int] = None  # noqa: UP045
    steps: int = 0


@dataclass
class _Tally:
    pause: _Count = dataclasses.field(default_factory=_Count)


class _Nested(ConfigModel):
    outer: Union[_A, _B] = _A()  # noqa: UP007
    pause: Union[_Ratio, _Hold] = _Ratio(0.1)  # noqa: UP007
    warmup: Optional[Union[_Ratio, _Steps]] = _Ratio(0.1)  # noqa: UP007, UP045
    tally: _Tally = _Tally()


class _Pair(ConfigModel):
    first: _Cosine = _Cosine()
    second: _Cosine = _Cosine()


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        # an inner tag only the new outer variant has
        (["outer.name=b", "outer.inner.name=z"], ("outer", _B(inner=_Z()))),
        (["outer.inner.name=z", "outer.name=b"], ("outer", _B(inner=_Z()))),
        # the tag names the variant; pause.steps is then its full path
        (["pause.name=hold", "pause.steps=2"], ("pause", _Hold(2))),
        # a full path beats the suffixes of the other unions' paths
        (["warmup.steps=5"], ("warmup", _Steps(5))),
        # an inner variant implied inside an outer one named explicitly
        (["outer.name=b", "outer.inner.zv=3"], ("outer", _B(inner=_Z(3)))),
        (["outer.inner.zv=3", "outer.name=b"], ("outer", _B(inner=_Z(3)))),
        (["outer.name=a", "outer.inner.yv=2"], ("outer", _A(inner=_Y(2)))),
    ],
)
def test_switches_resolve_outermost_first(
    args: list[str], expected: tuple[str, object]
) -> None:
    cfg = _Nested()
    cfg.update_from_cli(args)
    assert getattr(cfg, expected[0]) == expected[1]


def test_a_clearable_union_does_not_take_over_other_keys() -> None:
    cfg = _Nested()
    cfg.update_from_cli(["warmup=7"])  # the suffix of tally.pause.warmup
    assert cfg.tally.pause.warmup == 7 and cfg.warmup == _Ratio(0.1)
    cfg.update_from_cli(["warmup=null"])
    assert cfg.tally.pause.warmup is None and cfg.warmup == _Ratio(0.1)
    assert "Clear it with warmup=null" not in cfg.format_help()


@pytest.mark.parametrize(
    ("args", "match"),
    [
        # pause.steps is tally.pause.steps until pause.until switches ``pause``
        (["pause.until=4", "pause.steps=2"], "Use the full dotted path"),
        # an outer variant implied around another union being set
        (["outer.b_only=2", "outer.inner.name=z"], "Set outer.name=<tag> explicitly"),
        (["outer.inner.name=y", "outer.b_only=2"], "Set outer.name=<tag> explicitly"),
        (["outer.b_only=2", "outer.inner.xv=5"], "Set outer.name=<tag> explicitly"),
    ],
)
def test_an_implied_variant_is_refused_next_to_another_switch(
    args: list[str], match: str
) -> None:
    cfg = _Nested()
    with pytest.raises(ValueError, match=match):
        cfg.update_from_cli(args)
    assert cfg == _Nested()


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (["warmup.steps=5"], "Ambiguous override key 'warmup.steps'"),
        ([("first.warmup", {"name": "ratio", "ratio": 0.5})], "only accepts null"),
    ],
)
def test_unclear_union_keys_are_refused(args: list, match: str) -> None:
    cfg = _Pair()
    with pytest.raises(ValueError, match=match):
        if isinstance(args[0], tuple):
            cfg.update_from_args(dict(args))
        else:
            cfg.update_from_cli(args)

from __future__ import annotations

import dataclasses
import enum
import inspect
from typing import Literal, Optional, Union

import pytest
from pydantic import Field
from pydantic.fields import FieldInfo

from onefig import ConfigModel, field_docs, tagged_union
from onefig._help import format_help


class _Optimizer(ConfigModel):
    kind: Literal["sgd", "adam", "adamw"] = "sgd"
    """Which optimizer to use."""
    lr: float = 1e-4
    """Learning rate."""


class _Loss(str, enum.Enum):
    CE = "cross_entropy"
    MSE = "mse"


class _Cfg(ConfigModel):
    epochs: int = 10
    """Number of training epochs."""
    optimizer: _Optimizer = _Optimizer()
    loss: _Loss = _Loss.CE
    """Loss function."""
    tags: list[str] = []
    name: Optional[str] = None  # noqa: UP045 — pydantic evaluates this on py3.9
    explicit: int = Field(default=7, description="Explicit field description.")
    """This docstring should be ignored in favor of the explicit description."""


def test_help_includes_field_paths() -> None:
    out = format_help(_Cfg())
    assert "epochs" in out
    # Nested fields appear under their panel title with the leaf name only;
    # the full dotted path is implied by the panel header + entry combo.
    assert "╭─ optimizer " in out
    assert "kind : " in out
    assert "lr : float" in out


def test_head_uses_annotation_syntax_with_current_value() -> None:
    """Head reads as ``label : type = current``."""
    out = format_help(_Cfg())
    assert "epochs : int = 10" in out


def test_unchanged_field_omits_default_footnote() -> None:
    cfg = _Cfg()  # nothing overridden
    out = format_help(cfg)
    # No '(default: ...)' for fields that still match their declared default.
    assert "(default:" not in out


def test_overridden_field_shows_default_footnote() -> None:
    cfg = _Cfg()
    cfg.epochs = 99
    out = format_help(cfg)
    assert "epochs : int = 99" in out
    assert "(default: 10)" in out


def test_required_field_omits_default_footnote() -> None:
    class Req(ConfigModel):
        x: int  # required, no default

    out = format_help(Req(x=5))
    assert "x : int = 5" in out
    assert "(default:" not in out


def test_help_renders_literal_choices() -> None:
    out = format_help(_Cfg())
    assert "Literal['sgd', 'adam', 'adamw']" in out


def test_help_renders_enum_choices() -> None:
    out = format_help(_Cfg())
    # Enum types render as ``Name['v1', 'v2']`` to mirror Literal.
    assert "_Loss['cross_entropy', 'mse']" in out


def test_enum_current_value_renders_as_underlying_value() -> None:
    out = format_help(_Cfg())
    # Current Loss.CE shows as 'cross_entropy', not <_Loss.CE: 'cross_entropy'>.
    assert "loss : _Loss['cross_entropy', 'mse'] = 'cross_entropy'" in out


def test_help_includes_attribute_docstrings() -> None:
    out = format_help(_Cfg())
    assert "Number of training epochs." in out
    assert "Which optimizer to use." in out


def test_description_starts_on_a_new_indented_line() -> None:
    """Description always begins on its own hang-indented line below the head."""

    class Tiny(ConfigModel):
        epochs: int = 10
        """Number of epochs."""

    out = format_help(Tiny())
    lines = out.splitlines()
    head_idx = next(i for i, line in enumerate(lines) if "epochs : int = 10" in line)
    next_line = lines[head_idx + 1]
    inner = next_line.strip("│").rstrip()
    leading_spaces = len(inner) - len(inner.lstrip(" "))
    assert leading_spaces >= 6, next_line
    assert "Number of epochs." in next_line


def test_long_description_overflow_stays_tab_indented() -> None:
    """Each continuation line of a wrapped description keeps the tab indent."""

    class Verbose(ConfigModel):
        x: int = 1
        """A very long description that goes on and on with many words deliberately
        to force textwrap into producing more than one continuation line so we can
        verify the tab indent behavior on the second and third lines too."""

    out = format_help(Verbose())
    lines = out.splitlines()
    head_idx = next(i for i, line in enumerate(lines) if "x : int" in line)
    desc_lines = []
    for line in lines[head_idx + 1 :]:
        inner = line.strip("│").rstrip()
        if not inner:
            break
        desc_lines.append(line)
        leading = len(inner) - len(inner.lstrip(" "))
        assert leading >= 6, line
    # Verbose text should produce at least two wrapped description lines.
    assert len(desc_lines) >= 2, desc_lines


def test_field_description_takes_precedence_over_docstring() -> None:
    out = format_help(_Cfg())
    assert "Explicit field description." in out
    assert "This docstring should be ignored" not in out


def test_help_renders_optional_type() -> None:
    out = format_help(_Cfg())
    # Optional[str] -> "str | None"
    assert "str | None" in out


def test_help_renders_list_type() -> None:
    out = format_help(_Cfg())
    assert "list[str]" in out


def test_help_title_defaults_to_class_name() -> None:
    out = format_help(_Cfg())
    first_line = out.splitlines()[0]
    assert "_Cfg" in first_line
    assert first_line.startswith("╭")


def test_help_renders_panels_with_rounded_corners() -> None:
    out = format_help(_Cfg()).splitlines()
    assert out[0].startswith("╭") and out[0].endswith("╮")
    assert out[-1].startswith("╰") and out[-1].endswith("╯")
    # Non-empty body lines are bordered with │ or ├ on both ends; empty
    # lines are the blank separators between panels.
    body = out[1:-1]
    for line in body:
        if line == "":
            continue
        assert line.startswith(("│", "├", "╭", "╰")), line
        assert line.endswith(("│", "┤", "╮", "╯")), line


def test_nested_configs_render_as_their_own_panels() -> None:
    out = format_help(_Cfg())
    # The top panel and the nested optimizer panel each get their own banner.
    assert out.count("╭─ _Cfg ") == 1
    assert out.count("╭─ optimizer ") == 1
    assert out.count("╭─ flags ") == 1


def test_unique_leaf_shows_just_the_leaf_name() -> None:
    out = format_help(_Cfg())
    # 'kind' is unique to optimizer.kind, so the entry shows only "kind".
    # The panel title 'optimizer' already provides the parent context.
    assert "kind : Literal['sgd', 'adam', 'adamw']" in out
    assert "lr : float" in out
    # No annotated full-path suffix anywhere.
    assert "(optimizer.kind)" not in out
    assert "(optimizer.lr)" not in out


def test_top_level_field_does_not_repeat_path() -> None:
    out = format_help(_Cfg())
    assert "epochs : int" in out
    assert "epochs (epochs)" not in out


def test_ambiguous_leaf_shows_full_path() -> None:
    class A(ConfigModel):
        lr: float = 1e-4

    class B(ConfigModel):
        lr: float = 1e-3

    class TwoOpt(ConfigModel):
        a: A = A()
        b: B = B()

    out = format_help(TwoOpt())
    # 'lr' is ambiguous (matches a.lr and b.lr), so each entry uses its
    # full dotted path instead of the bare leaf.
    assert "a.lr : float" in out
    assert "b.lr : float" in out
    assert "(a.lr)" not in out
    assert "(b.lr)" not in out


def test_help_lists_special_flags() -> None:
    out = format_help(_Cfg())
    assert "--show" in out
    assert "--help" in out
    assert "-h" in out


def test_print_help_method(capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _Cfg()
    cfg.print_help()
    out = capsys.readouterr().out
    assert "epochs" in out
    assert "Number of training epochs." in out


def test_format_help_method_uses_config_name() -> None:
    cfg = _Cfg()
    cfg.config_name = "my_run"
    out = cfg.format_help()
    assert "my_run" in out.splitlines()[0]


def test_format_help_explicit_title_overrides_config_name() -> None:
    cfg = _Cfg()
    cfg.config_name = "my_run"
    out = cfg.format_help(title="Override")
    assert "Override" in out.splitlines()[0]
    assert "my_run" not in out.splitlines()[0]


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_help_flag_in_update_from_cli_exits(
    flag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _Cfg()
    with pytest.raises(SystemExit) as exc_info:
        cfg.update_from_cli([flag])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "epochs" in out
    assert "╭─ optimizer " in out
    assert "kind : " in out


def test_help_flag_short_circuits_overrides(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _Cfg()
    # 'nope' would normally raise; --help prints help before any override applies.
    cfg.update_from_cli(["epochs=99", "nope=1", "--help"], exit_on_help=False)
    assert cfg.epochs == 10
    assert "epochs" in capsys.readouterr().out


# ---- tagged unions ---------------------------------------------------------


class _InformativeConfig(ConfigModel):
    severity_slope: float = 0.8
    """How strongly missingness rises with severity."""


class _MCARConfig(ConfigModel):
    rate: float = 0.1


class _Site(ConfigModel):
    missingness: tagged_union(_InformativeConfig, _MCARConfig) = _InformativeConfig()  # type: ignore[valid-type]


def test_union_panel_lists_variant_choices() -> None:
    out = format_help(_Site())
    assert "╭─ missingness " in out
    assert "name : Literal['informative', 'mcar'] = 'informative'" in out
    assert "missingness.name=<tag>" in out
    assert "severity_slope : float = 0.8" in out


def test_union_panel_follows_the_current_variant() -> None:
    cfg = _Site.from_dict({"missingness": {"name": "mcar"}})
    out = format_help(cfg)
    assert "name : Literal['informative', 'mcar'] = 'mcar'" in out
    assert "(default: 'informative')" in " ".join(out.replace("│", " ").split())
    assert "rate : float = 0.1" in out
    assert "severity_slope" not in out


class _Mean(ConfigModel):
    name: Literal["mean"] = "mean"


class _Max(ConfigModel):
    name: Literal["max"] = "max"
    k: int = 1


class _Pooled(ConfigModel):
    pooling: Union[_Mean, _Max] = _Max()  # noqa: UP007 (Python 3.9 reads no `|`)


def test_a_literal_tagged_union_lists_its_tag_once() -> None:
    out = format_help(_Pooled())
    assert "name : Literal['mean', 'max'] = 'max'" in out
    assert out.count("name : ") == 1
    assert "k : int = 1" in out


@dataclasses.dataclass
class _Ratio:
    ratio: float = dataclasses.field(
        default=0.1, metadata={"description": "Fraction of the run."}
    )
    name: Literal["ratio"] = "ratio"


@dataclasses.dataclass
class _Steps:
    steps: int = 10
    """Steps to warm up over."""
    name: Literal["steps"] = "steps"


@dataclasses.dataclass
class _Cosine:
    warmup: Optional[Union[_Ratio, _Steps]] = None  # noqa: UP007, UP045


class _Scheduled(ConfigModel):
    scheduler: _Cosine = _Cosine()


def test_dataclasses_and_their_unions_get_panels() -> None:
    out = format_help(_Scheduled(scheduler=_Cosine(warmup=_Ratio())))
    assert "╭─ scheduler.warmup " in out
    assert "name : Literal['ratio', 'steps'] | None = 'ratio'" in out
    assert "ratio : float = 0.1" in out and "Fraction of the run." in out
    out = format_help(_Scheduled(scheduler=_Cosine(warmup=_Steps())))
    assert "steps : int = 10" in out and "Steps to warm up over." in out
    unset = format_help(_Scheduled())  # listed by its tag in the parent's panel
    assert "╭─ scheduler " in unset and "╭─ scheduler.warmup" not in unset
    assert "warmup.name : Literal['ratio', 'steps'] | None = None" in unset


@dataclasses.dataclass
class _Derived:
    size: int = 3
    double: int = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        self.double = 2 * self.size


class _Sized(ConfigModel):
    n: int = 3
    derived: _Derived = _Derived()
    warmup: Union[_Ratio, _Steps] = Field(  # noqa: UP007
        default_factory=lambda data: _Steps(steps=data["n"])
    )


@pytest.mark.skipif(
    not hasattr(FieldInfo, "default_factory_takes_validated_data"),
    reason="default factories take validated data from pydantic 2.10",
)
def test_help_shows_a_union_whose_default_needs_the_other_fields() -> None:
    out = format_help(_Sized())
    assert "steps : int = 3" in out
    assert "double" not in out  # an init=False field cannot be overridden


class _Base(ConfigModel):
    genes: tuple[str, ...] = ()
    """Genes with published evidence."""
    size: int = 1
    """How many."""


class _Specific(_Base):
    genes: tuple[str, ...] = ("TTN",)
    size: int = 2
    """Its own docstring wins."""


def test_a_redeclared_field_keeps_the_description_of_its_base() -> None:
    fields = _Specific.model_fields
    assert fields["genes"].description == "Genes with published evidence."
    assert fields["size"].description == "Its own docstring wins."
    schema = _Specific.model_json_schema()["properties"]
    assert schema["genes"]["description"] == "Genes with published evidence."
    assert "Genes with published evidence." in format_help(_Specific())
    assert field_docs(_Specific)["genes"] == "Genes with published evidence."


def test_help_writes_a_variadic_tuple_with_an_ellipsis() -> None:
    out = format_help(_Specific())
    assert "tuple[str, ...]" in out and "Ellipsis" not in out


@pytest.mark.parametrize("where", ["class", "instance"])
def test_help_methods_keep_their_docstrings_and_signatures(where: str) -> None:
    owner = _Cfg if where == "class" else _Cfg()
    for name in ("format_help", "print_help"):
        method = getattr(owner, name)
        assert method.__doc__ == ConfigModel.__dict__[name].func.__doc__
        assert list(inspect.signature(method).parameters) == ["title"]

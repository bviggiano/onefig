from __future__ import annotations

from typing import Literal

import pytest

from onefig import ConfigModel, tagged_union
from onefig._completion import (
    completion_candidates,
    python_completion_script,
    shell_script,
)


class _Sched(ConfigModel):
    name: Literal["cosine", "linear"] = "cosine"
    warmup: int = 100


class _Opt(ConfigModel):
    kind: Literal["sgd", "adam"] = "sgd"
    lr: float = 1e-4
    sched: _Sched = _Sched()


class _Cfg(ConfigModel):
    epochs: int = 10
    name: str = "default"  # makes 'name' ambiguous with sched.name
    opt: _Opt = _Opt()


def test_full_paths_are_offered_with_equals_suffix() -> None:
    cands = completion_candidates(_Cfg())
    assert "epochs=" in cands
    assert "opt.kind=" in cands
    assert "opt.lr=" in cands
    assert "opt.sched.name=" in cands
    assert "opt.sched.warmup=" in cands


def test_unambiguous_leaf_shorthands_are_offered() -> None:
    cands = completion_candidates(_Cfg())
    assert "kind=" in cands  # only path is opt.kind
    assert "lr=" in cands  # only path is opt.lr
    assert "warmup=" in cands  # only path is opt.sched.warmup


def test_ambiguous_leaves_are_omitted_from_shortcuts() -> None:
    cands = completion_candidates(_Cfg())
    # 'name' is both top-level (name=) and nested (opt.sched.name=). The
    # top-level full path 'name=' appears, but no extra shorthand entry.
    name_entries = [c for c in cands if c == "name="]
    assert len(name_entries) == 1, name_entries


def test_special_flags_appended() -> None:
    cands = completion_candidates(_Cfg())
    assert cands[-3:] == ["--show", "--help", "-h"]


def test_completions_flag_filters_by_prefix(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _Cfg()
    cfg.update_from_cli(["--onefig-completions", "opt."], exit_on_completion=False)
    out = capsys.readouterr().out.splitlines()
    assert "opt.kind=" in out
    assert "opt.lr=" in out
    assert "opt.sched.name=" in out
    assert "epochs=" not in out  # filtered out by prefix


def test_completions_flag_with_no_prefix_emits_all(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _Cfg()
    cfg.update_from_cli(["--onefig-completions"], exit_on_completion=False)
    out = capsys.readouterr().out.splitlines()
    assert "epochs=" in out
    assert "--show" in out


def test_completions_flag_exits_when_requested() -> None:
    cfg = _Cfg()
    with pytest.raises(SystemExit) as exc:
        cfg.update_from_cli(["--onefig-completions"])
    assert exc.value.code == 0


def test_completions_flag_short_circuits_overrides() -> None:
    cfg = _Cfg()
    # 'nope' would normally raise; --onefig-completions short-circuits.
    cfg.update_from_cli(
        ["nope=1", "--onefig-completions", "epoch"], exit_on_completion=False
    )
    assert cfg.epochs == 10  # overrides not applied


@pytest.mark.parametrize(
    ("shell", "expected"),
    [
        ("bash", ["_onefig_complete_", "complete -o nospace -F"]),
        ("zsh", ["compdef _onefig_complete_", "compadd"]),
        ("fish", ["function __onefig_complete_", "complete -c "]),
    ],
)
def test_install_completion_emits_the_shell_script(
    shell: str, expected: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    _Cfg().update_from_cli(
        ["--onefig-install-completion", shell], exit_on_completion=False
    )
    out = capsys.readouterr().out
    for text in [*expected, "--onefig-completions"]:
        assert text in out


def test_install_completion_unknown_shell_raises() -> None:
    cfg = _Cfg()
    with pytest.raises(ValueError, match="Unsupported shell"):
        cfg.update_from_cli(
            ["--onefig-install-completion", "tcsh"], exit_on_completion=False
        )


def test_shell_script_quotes_prog_with_special_chars() -> None:
    # Shell-special chars in prog should be safely quoted.
    out = shell_script("bash", prog="my script.py")
    assert "'my script.py'" in out
    # Function name uses identifier-safe suffix.
    assert "_onefig_complete_my_script_py" in out


def test_shell_completion_script_method_uses_argv0_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sys.argv", ["/usr/local/bin/train.py"])
    cfg = _Cfg()
    out = cfg.shell_completion_script("bash")
    # Default uses basename of sys.argv[0].
    assert "train.py" in out


def test_shell_completion_script_method_accepts_explicit_prog() -> None:
    cfg = _Cfg()
    out = cfg.shell_completion_script("bash", prog="my-cmd")
    assert "my-cmd" in out


@pytest.mark.parametrize(
    ("shell", "expected"),
    [
        (
            "bash",
            [
                "complete -o nospace -F _onefig_python_complete python python3",
                "compgen -f",  # file completion while the script is still typed
            ],
        ),
        ("zsh", ["compdef _onefig_python_complete python python3", "_files"]),
        ("fish", ["function __onefig_python_complete", "-c python", "-c python3"]),
    ],
)
def test_python_wrapper_targets_python(shell: str, expected: list[str]) -> None:
    out = python_completion_script(shell)
    # Every wrapper calls back into the script, and greps for "onefig" first so a
    # non-onefig script's import-time side effects don't fire on TAB.
    for text in [*expected, "--onefig-completions", "grep -qw onefig"]:
        assert text in out


def test_python_wrapper_unknown_shell_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported shell"):
        python_completion_script("tcsh")


def test_install_python_completion_via_cli_flag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _Cfg()
    cfg.update_from_cli(
        ["--onefig-install-python-completion", "bash"], exit_on_completion=False
    )
    out = capsys.readouterr().out
    assert "_onefig_python_complete" in out


class _AdamConfig(ConfigModel):
    lr: float = 1e-3


class _SGDConfig(ConfigModel):
    momentum: float = 0.9


class _UnionCfg(ConfigModel):
    optimizer: tagged_union(_AdamConfig, _SGDConfig) = _AdamConfig()  # type: ignore[valid-type]


def test_union_tag_path_is_offered() -> None:
    out = completion_candidates(_UnionCfg())
    assert "optimizer.name=" in out
    assert "name=" in out  # unique here, so the bare shortcut is offered

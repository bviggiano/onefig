from __future__ import annotations

import pytest

from onefig._cli_entry import main


@pytest.mark.parametrize(
    ("shell", "expected"),
    [
        ("bash", ["_onefig_complete_train_py", "complete -o nospace -F", "train.py"]),
        ("zsh", ["compdef _onefig_complete_train_py train.py"]),
        ("fish", ["complete -c train.py"]),
    ],
)
def test_install_completion_prints_the_shell_snippet(
    shell: str, expected: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["install-completion", shell, "--prog", "train.py"]) == 0
    out = capsys.readouterr().out
    for text in expected:
        assert text in out


def test_install_completion_requires_prog() -> None:
    with pytest.raises(SystemExit):
        main(["install-completion", "bash"])


def test_install_completion_rejects_unknown_shell() -> None:
    with pytest.raises(SystemExit):
        main(["install-completion", "tcsh", "--prog", "x"])


def test_install_python_completion_prints_wrapper(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(["install-python-completion", "bash"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "_onefig_python_complete" in out
    assert "complete -o nospace -F _onefig_python_complete python python3" in out


def test_no_subcommand_errors() -> None:
    with pytest.raises(SystemExit):
        main([])

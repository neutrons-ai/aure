"""The version is declared once, by the git tag.

It used to be declared twice. ``cli.py`` carried ``version="0.1.0"`` in its
``--version`` option and never moved, so every release from 0.1 onwards
reported 0.1.0 from the command line while the package metadata said something
else. nr-workbench felt that downstream: its provenance module records the
*commit* rather than the version precisely because "the version string does not
identify a build".

A version that disagrees with the package it names is worse than no version,
because it gets recorded into provenance and believed.

Then it was declared once, as a literal in ``pyproject.toml`` bumped by hand
before each tag. ``v1.1.0`` was tagged without the bump, so the 1.1.0 release
reported 1.0.2. setuptools-scm now derives it from the tag, so there is no
literal left to forget.
"""

import subprocess
from importlib import metadata
from pathlib import Path

import pytest
from click.testing import CliRunner
from packaging.version import Version

import aure
from aure.cli import cli


def test_the_package_reports_the_installed_version():
    assert aure.__version__ == metadata.version("aure")


def test_the_cli_reports_the_same_version():
    """`--version` is the copy that drifted, so this is the one that matters."""
    result = CliRunner().invoke(cli, ["--version"])

    assert result.exit_code == 0
    assert aure.__version__ in result.output


def test_the_version_is_not_a_literal_in_the_cli():
    """Pinned because a literal is how the drift happened, not a style rule."""
    source = (Path(aure.__file__).parent / "cli.py").read_text()

    assert 'version_option(version="' not in source


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_declares_no_version_literal():
    """Pinned because a hand-bumped literal is how 1.1.0 came to report 1.0.2."""
    try:
        import tomllib
    except ImportError:  # pragma: no cover - Python 3.10
        pytest.skip("tomllib needs Python 3.11+")

    pyproject = REPO_ROOT / "pyproject.toml"
    if not pyproject.is_file():  # pragma: no cover - installed, not a checkout
        pytest.skip("not a source checkout")

    project = tomllib.loads(pyproject.read_text())["project"]

    assert "version" not in project
    assert "version" in project.get("dynamic", [])


def _latest_tag() -> str | None:
    """The newest ``v*`` tag reachable from HEAD, or ``None`` without one."""
    try:
        result = subprocess.run(
            ["git", "describe", "--tags", "--abbrev=0", "--match", "v*"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):  # pragma: no cover - no git
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def test_the_installed_version_is_not_older_than_the_latest_tag():
    """Catches an editable install made before the latest release.

    An editable install records its version when it is installed, so it lags
    every commit after that; an exact match would fail all the time. Lagging
    behind a *release* is the case that matters: the install would record the
    previous release's version for code that includes the new one.

    Skipped without a tag in reach: not a git checkout, or a shallow clone.
    """
    tag = _latest_tag()
    if tag is None:
        pytest.skip("no v* tag reachable from HEAD")

    assert Version(aure.__version__) >= Version(tag.removeprefix("v")), (
        f"installed metadata says {aure.__version__}, but {tag} is in this "
        "checkout — reinstall with `pip install -e . --no-deps`"
    )

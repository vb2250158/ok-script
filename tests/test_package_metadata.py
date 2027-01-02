import runpy
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("explicit, archived, checkout, expected", [
    (None, None, True, "3.0.40+g0123456789ab"),
    (None, None, False, "3.0.40+source"),
    (None, "3.0.37", False, "3.0.37"),
    ("3.0.38", "3.0.37", False, "3.0.38"),
    ("0.0.0.dev42", None, True, "0.0.0.dev42"),
])
def test_build_version_without_project_imports_or_network(tmp_path, monkeypatch, explicit, archived, checkout, expected):
    import setuptools

    setup_py = tmp_path / "setup.py"
    setup_py.write_bytes((ROOT / "setup.py").read_bytes())
    if checkout:
        (tmp_path / ".git").mkdir()
    if archived:
        (tmp_path / "PKG-INFO").write_text(f"Name: ok-script\nVersion: {archived}\n\n", encoding="utf-8")
    monkeypatch.delenv("OK_SCRIPT_BUILD_NATIVE", raising=False)
    monkeypatch.delenv("OK_SCRIPT_BUILD_VERSION", raising=False)
    if explicit:
        monkeypatch.setenv("OK_SCRIPT_BUILD_VERSION", explicit)
    monkeypatch.setitem(sys.modules, "get_pypi_latest_version", None)
    monkeypatch.setitem(sys.modules, "requests", None)
    git = Mock(return_value="0123456789abcdef0123456789abcdef01234567\n")
    monkeypatch.setattr(subprocess, "check_output", git)
    setup = Mock()
    monkeypatch.setattr(setuptools, "setup", setup)
    runpy.run_path(str(setup_py))
    assert setup.call_args.kwargs["version"] == expected
    if checkout and not explicit:
        assert git.call_args.args[0] == ["git", "--git-dir", str(tmp_path.resolve() / ".git"),
                                         "rev-parse", "--verify", "HEAD"]
    else:
        git.assert_not_called()


def test_pyproject_profiles_are_consistent_and_headless_by_default():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = metadata["project"]
    extras = project["optional-dependencies"]
    groups = metadata["dependency-groups"]

    assert set(extras) == {"default", "qt", "adb", "ocr", "dev", "macos"}
    assert extras["macos"] and all(
        dep.startswith("pyobjc-framework-") and dep.endswith("sys_platform == 'darwin'")
        for dep in extras["macos"])
    assert extras == groups
    assert extras["adb"] == ["adbutils>=2.2.1"]
    assert extras["ocr"] == ["onnxocr-ppocrv6"]
    assert not any(
        requirement.startswith(("fastapi", "PySide6"))
        for requirement in extras["default"]
    )
    assert any(requirement.startswith("pytest") for requirement in extras["dev"])
    assert not any(requirement.startswith("pytest") for requirement in project["dependencies"])
    assert "pynput>=1.8.1" in project["dependencies"]
    assert "mcp==2.3.0" in project["dependencies"]
    assert not any(requirement.startswith("packaging") for requirement in project["dependencies"])

    managed_requirements = [
        *project["dependencies"],
        *(requirement for profile in extras.values() for requirement in profile),
    ]
    assert not any("opencv" in requirement.lower() for requirement in managed_requirements)


def test_legacy_requirements_files_are_replaced_by_pyproject_groups():
    assert not (ROOT / "requirements.txt").exists()
    assert not (ROOT / "requirements-docs.txt").exists()

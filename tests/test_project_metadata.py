"""Project metadata regression tests."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_top_level_python_requirement_is_312_plus() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text()
    assert 'requires-python = ">=3.12"' in pyproject
    assert 'target-version = "py312"' in pyproject


def test_vendored_sdk_python_requirement_is_312_plus() -> None:
    vendored_pyproject = (REPO_ROOT / "third_party" / "ftservo_python" / "pyproject.toml").read_text()
    assert 'requires-python = ">=3.12"' in vendored_pyproject


def test_docs_no_longer_refer_to_python_310_setup() -> None:
    readme = (REPO_ROOT / "README.md").read_text()
    claude = (REPO_ROOT / "CLAUDE.md").read_text()

    assert "uv venv --python 3.10" not in readme
    assert "uv venv --python 3.10" not in claude
    assert "- Python 3.10" not in readme
    assert "**Python Version**: 3.10" not in claude

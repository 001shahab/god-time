"""House style: no em dashes and no en dashes in the app, the backend or the README."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EM_DASH = "\u2014"
EN_DASH = "\u2013"
BINARY = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2", ".pyc"}


def files_to_check():
    paths = [ROOT / "README.md"]
    for folder in (ROOT / "frontend" / "src", ROOT / "backend"):
        paths.extend(p for p in sorted(folder.rglob("*"))
                     if p.is_file() and p.suffix.lower() not in BINARY
                     and "__pycache__" not in p.parts)
    return paths


def test_there_are_files_to_check():
    paths = files_to_check()
    assert (ROOT / "README.md") in paths
    assert any(p.suffix == ".tsx" for p in paths)
    assert any(p.suffix == ".py" for p in paths)
    assert any(p.suffix == ".json" for p in paths)


@pytest.mark.parametrize("path", files_to_check(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_em_or_en_dashes(path):
    text = path.read_text(encoding="utf-8")
    for number, line in enumerate(text.splitlines(), start=1):
        assert EM_DASH not in line, f"em dash (U+2014) in {path.relative_to(ROOT)} line {number}"
        assert EN_DASH not in line, f"en dash (U+2013) in {path.relative_to(ROOT)} line {number}"

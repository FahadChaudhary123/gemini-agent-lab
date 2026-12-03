import sys
from pathlib import Path

import pytest

# Let tests import the project's modules (auth, tools, ...) from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def private_lessons_dir(tmp_path, monkeypatch):
    """No test may write the agent's real memory (data/lessons/)."""
    import dev_tools
    import lessons
    folder = tmp_path / "lessons"
    monkeypatch.setattr(lessons, "LESSONS_DIR", folder)
    monkeypatch.setattr(dev_tools, "LESSONS_DIR", folder)
    return folder

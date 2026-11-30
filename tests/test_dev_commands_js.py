"""JavaScript/TypeScript support in dev_tools.py, incl. a repo with backend/ + frontend/."""

import asyncio
import shutil
from pathlib import Path

import pytest

from dev_tools import Workspace

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")


@pytest.fixture
def mono(tmp_path):
    root = tmp_path / "fullstack"
    shutil.copytree(EXAMPLES / "buggy_cart_js", root / "frontend")
    shutil.copytree(EXAMPLES / "buggy_shop", root / "backend")
    return Workspace(root)


def test_detects_both_stacks(mono):
    assert "Python" in mono.stack_summary()
    assert "JavaScript/Node in 'frontend'" in mono.stack_summary()
    assert "npm run test" in mono.allowed_summary()


def test_js_only_repo_does_not_offer_pytest():
    ws = Workspace(EXAMPLES / "buggy_cart_js")
    assert "pytest" not in ws.allowed_summary()


@pytest.mark.parametrize("command", [
    "npm install lodash", "npm i", "npm exec x", "npm run deploy",   # installs / unknown script
    "npx cowsay hi",                                                 # npx would DOWNLOAD it
    "node app.js", "node -e 1", "node --test --import ./evil.js",    # node running any code
    "npm test ^& calc",                                              # cmd.exe escape trick
])
def test_dangerous_node_commands_are_refused(mono, command):
    with pytest.raises(PermissionError):
        mono.check_command(command, mono.root / "frontend")


def test_npm_needs_a_package_json_in_that_folder(mono):
    with pytest.raises(PermissionError, match="no package.json"):
        mono.check_command("npm test", mono.root / "backend")


def test_folder_cannot_escape_the_repo(mono):
    with pytest.raises(PermissionError):
        asyncio.run(mono.run_command("node --test", folder="../"))


def test_js_test_files_are_protected(mono):
    with pytest.raises(PermissionError):
        mono.edit_file("frontend/tests/cart.test.js", "import", "x")


def test_runs_each_test_suite_in_its_own_folder(mono):
    front = asyncio.run(mono.run_command("npm test", folder="frontend"))
    back = asyncio.run(mono.run_command("python -m pytest -q", folder="backend"))
    assert "exit code: 1" in front and "# fail 5" in front
    assert "4 failed, 2 passed" in back

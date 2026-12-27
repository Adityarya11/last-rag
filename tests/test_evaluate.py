import subprocess

import pytest

from lastrag.evaluate import git_sha


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A clean one-commit git repo with a code file and a saved run."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    (tmp_path / "code.py").write_text("a = 1")
    (tmp_path / "runs" / "one.json").write_text("{}")
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", "init", "-q"], check=True)
    subprocess.run(["git", "add", "-A"], check=True)
    subprocess.run(["git", *identity, "commit", "-qm", "first"], check=True)
    return tmp_path


def test_writing_a_run_does_not_mark_the_next_run_dirty(repo):
    (repo / "runs" / "one.json").write_text('{"changed": 1}')
    assert not git_sha().endswith("-dirty")


def test_changed_code_marks_the_run_dirty(repo):
    (repo / "code.py").write_text("a = 2")
    assert git_sha().endswith("-dirty")

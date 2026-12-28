"""The bot knows which version of the code it runs."""
import pytest

from src.core import build_info


@pytest.fixture(autouse=True)
def fresh():
    build_info.get_build_info.cache_clear()
    yield
    build_info.get_build_info.cache_clear()


def test_the_image_says_which_commit_it_holds(monkeypatch):
    monkeypatch.setenv("BOT_BUILD_REVISION", "303CE5C0D31ADB03C9A88C399172377DCA6CBDC6")
    build = build_info.get_build_info()
    assert (build["commit"], build["short"], build["source"]) == (
        "303ce5c0d31adb03c9a88c399172377dca6cbdc6", "303ce5c0d3", "image")
    assert "commit=303ce5c0d3 src=image" in build_info.build_banner()


@pytest.mark.parametrize(("commit", "expected"), [("a" * 40, ("a" * 40, "git")), ("", ("unknown", "unknown"))])
def test_without_an_image_it_asks_git(monkeypatch, commit, expected):
    monkeypatch.setenv("BOT_BUILD_REVISION", "unknown")
    monkeypatch.setattr(build_info, "_local_git_commit", lambda: commit)
    build = build_info.get_build_info()
    assert (build["commit"], build["source"]) == expected and "BUILD" in build_info.build_banner()

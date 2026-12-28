"""The bot's running parts, for the dashboard's routes.

The boot sequence in :mod:`src.core.subsystem_registry` hands them over once they are built.  They are kept here
and not in ``app.state``, because several test clients can build an app of their own.
"""
from types import SimpleNamespace
from typing import Any


class Components(SimpleNamespace):
    """Parts by the names they have in the bot.  One that was never started is None."""

    def __getattr__(self, name: str) -> None:
        if name.startswith("__"):
            raise AttributeError(name)
        return None


_components = Components()


def set_components(**parts: Any) -> None:
    """Add or replace parts."""
    vars(_components).update(parts)


def get_components() -> Components:
    return _components


def reset_components() -> None:
    """Test-only: forget all parts."""
    vars(_components).clear()

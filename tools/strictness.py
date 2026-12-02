"""Lock policy. Development (the default) records version drift and warns; ABENCH_STRICT=1 (release) enforces it.

Host-side only: the agent's environment is built from an explicit list (agents/workspace.py:agent_env)."""
from __future__ import annotations

import os
import sys

_warned: set[str] = set()


def strict() -> bool:
    return os.environ.get('ABENCH_STRICT') == '1'


def policy_name() -> str:
    return 'strict' if strict() else 'development'


def warn(message: str) -> str:
    """Write the message once per process to stderr and return it."""
    if message not in _warned:
        _warned.add(message)
        print(f'abench: warning ({policy_name()} lock policy): {message}', file=sys.stderr, flush=True)
    return message


def enforce(message: str) -> str:
    """Raise ValueError in strict mode; otherwise warn once and return the message for the record."""
    if strict():
        raise ValueError(message)
    return warn(message)

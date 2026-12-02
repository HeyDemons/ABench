"""Container-only: install the Antigravity login privately, then execute agy.

The runner copies this file into the control volume only for Antigravity subscription runs. The login cache arrives
base64-encoded in ABENCH_AGY_AUTH_B64 (its format is opaque to ABench) and becomes agy's token file with mode 0600.
"""
import base64
import os
from pathlib import Path
import sys


def main():
    name = 'ABENCH_AGY_AUTH_B64'
    home = Path(os.environ['HOME'])
    path = home / '.gemini/antigravity-cli/antigravity-oauth-token'
    # Preflight and the agent share this file, including any token refresh agy writes into it.
    if not path.exists():
        data = base64.b64decode(os.environ[name], validate=True)
        if not data.strip():
            raise SystemExit('expected an Antigravity login cache')
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
    os.environ.pop(name, None)
    for key in ('GEMINI_API_KEY', 'GOOGLE_API_KEY'):       # never fall back to an API key
        os.environ.pop(key, None)
    try:        # against accidental edits only: the agent owns HOME (the trajectory summary detects tool use)
        (home / '.gemini/config/hooks.json').chmod(0o444)
    except OSError:
        pass
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == '__main__':
    main()

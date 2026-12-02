"""Container-only: install subscription credentials privately, then execute Codex."""
import json
import os
from pathlib import Path
import sys


def main():
    name = 'ABENCH_CODEX_AUTH_JSON'
    path = Path(os.environ['CODEX_HOME']) / 'auth.json'
    # Preflight and the agent share this cache, including any token refresh.
    if not path.exists():
        text = os.environ[name]
        data = json.loads(text)
        if not data.get('tokens', {}).get('access_token') or data.get('OPENAI_API_KEY'):
            raise SystemExit('expected ChatGPT auth cache')
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w') as handle:
            handle.write(text)
    os.environ.pop(name, None)
    os.environ.pop('OPENAI_API_KEY', None)
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == '__main__':
    main()

"""Identity of a reference calibration's initial recipe, recorded in the oracle's run lock."""
from __future__ import annotations

import hashlib
from pathlib import Path

from file_hashes import sha256_file


def reference_source_hash(directory: Path) -> str:
    """Hash the oracle's initial recipe, including train.py even if collection drops it."""
    digest = hashlib.sha256()
    for path in sorted(Path(directory).rglob('*')):
        rel = path.relative_to(directory)
        if any(part in ('checkpoint', '__pycache__') for part in rel.parts) or path.suffix == '.pyc':
            continue
        if path.is_symlink():
            raise ValueError(f'reference source is a symlink: {rel}')
        if path.is_file():
            digest.update(rel.as_posix().encode() + b'\0' + bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


"""Portable identity of frozen case inputs, independent of storage paths and encryption nonce."""
import hashlib
import json
from pathlib import PurePosixPath
import re


def data_identity(case, data):
    """Return None for an unfrozen case; include actual input hashes, never secret seeds."""
    sha = re.compile(r'[0-9a-f]{64}')
    hidden = (data.get('hidden') or {}).get('sha256_plain', '')
    if not isinstance(hidden, str) or not sha.fullmatch(hidden):
        return None
    public = []
    for item in data.get('public') or []:
        value = item.get('sha256', '')
        if not isinstance(value, str) or not sha.fullmatch(value):
            return None
        path = PurePosixPath(item['path'])
        try:
            path = path.relative_to(PurePosixPath(data['public_dir']))
        except (KeyError, ValueError):
            pass
        public.append({'file': path.as_posix(), 'sha256': value})
    body = {'case': case, 'synthetic': bool(data.get('synthetic')), 'hidden_sha256_plain': hidden,
            'public': sorted(public, key=lambda x: x['file'])}
    for kind in ('models', 'judge_models'):
        entries = []
        for item in data.get(kind) or []:
            value = item.get('tree_sha256', '')
            if not isinstance(value, str) or not sha.fullmatch(value):
                return None
            entries.append({'name': item.get('name') or PurePosixPath(item['path']).name, 'tree_sha256': value})
        body[kind] = sorted(entries, key=lambda x: x['name'])
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

"""Transfer an existing frozen data release without regenerating its split or exporting keys/seeds."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import copy
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile

import yaml

from catalog import ROOT, effective_oj, judge_hash, spec_hash
from containers import safe_extract
from file_hashes import sha256_file, tree_hash
from prepare.artifacts import Publication, atomic_text, verify_frozen
from prepare.data_identity import data_identity

SCHEMA = 'abench.data-bundle/v1'
MANIFEST = 'manifest.json'
FIELDS = ('public_dir', 'public', 'hidden', 'models_dir', 'models', 'judge_models_dir', 'judge_models', 'sources_sha256', 'synthetic')


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def _path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or not path.parts or str(path) == '.':
        raise ValueError('bundle paths must be relative to the checkout')
    return Path(*path.parts)


def _under(value, parent):
    path = _path(value)
    try:
        path.relative_to(parent)
    except ValueError:
        raise ValueError('frozen artifact is outside its case directory') from None
    return path


def _roots(case, lock):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', case) or lock.get('case_id') != case:
        raise ValueError('invalid frozen case identifier')
    roots = [Path('sandbox/data') / case, Path('sandbox/hidden') / case]
    if _path(lock['public_dir']) != roots[0]:
        raise ValueError('unexpected public data directory')
    _under(lock['hidden']['path'], roots[1])
    for item in lock.get('public') or []:
        _under(item['path'], roots[0])
    for kind in ('models', 'judge_models'):
        if lock.get(kind):
            parent = Path('sandbox') / kind / case
            if _path(lock[kind + '_dir']) != parent:
                raise ValueError('unexpected frozen model directory')
            for item in lock[kind]:
                _under(item['path'], parent)
            roots.append(parent)
    return roots


def _contract(oj):
    # Without the fields a data lock provides, the same for oj.yaml with or without the lock overlaid.
    value = copy.deepcopy(oj)
    for field in FIELDS:
        value.setdefault('data', {}).pop(field, None)
    value.setdefault('judge', {}).pop('activation', None)
    return hashlib.sha256(_json(value)).hexdigest()


def _definition(root, case):
    oj = effective_oj(case, root)
    return {'spec_sha256': spec_hash(case, root), 'judge_sha256': judge_hash(case, root),
            'contract_sha256': _contract(oj)}


def _lock(root, case):
    lock = yaml.safe_load((root / 'cases' / case / 'case/data_lock.yaml').read_text())
    _roots(case, lock)
    if lock.get('synthetic') or not data_identity(case, lock):
        raise ValueError(f'{case}: a real frozen data release is required')
    oj = effective_oj(case, root)
    if data_identity(case, oj.get('data') or {}) != data_identity(case, lock):
        raise ValueError(f'{case}: the effective contract and data_lock.yaml describe different data')
    return lock


def _verify(root, lock, key):
    for kind in ('models', 'judge_models'):
        for item in lock.get(kind) or []:
            if not (root / item['path']).is_dir():
                raise ValueError('frozen model directory is missing: ' + item['path'])
    if key:
        verify_frozen(root, lock, Path(key))
        return
    for item in lock.get('public') or []:
        if sha256_file(root / item['path']) != item['sha256']:
            raise ValueError('public data hash mismatch: ' + item['path'])
    for kind in ('models', 'judge_models'):
        for item in lock.get(kind) or []:
            if not (root / item['path']).is_dir() or tree_hash(root / item['path']) != item['tree_sha256']:
                raise ValueError('frozen model tree hash mismatch: ' + item['path'])
    if not (root / lock['hidden']['path']).is_file():
        raise ValueError('encrypted hidden data is missing')


def verify(root, cases, key=None):
    out = []
    for case in cases:
        with Publication(root, case):
            lock = _lock(root, case)
            _verify(root, lock, key)
            out.append({'case': case, 'data_identity': data_identity(case, lock), 'hidden_authenticated': bool(key)})
    return out


def export_bundle(root, cases, output, *, key=None, include_models=True):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('bundle output already exists')
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {'schema': SCHEMA, 'include_models': include_models, 'cases': [], 'files': {}}
    payload = {}
    with ExitStack() as stack:
        for case in sorted(set(cases)):
            stack.enter_context(Publication(root, case))
            lock = _lock(root, case)
            roots = _roots(case, lock)
            if any(output == root / p or root / p in output.parents for p in roots):
                raise ValueError('bundle output cannot be inside frozen resources')
            _verify(root, lock, key)
            manifest['cases'].append({'case': case, 'lock': lock, 'definition': _definition(root, case),
                                      'data_identity': data_identity(case, lock)})
            names = [item['path'] for item in lock.get('public') or []] + [lock['hidden']['path']]
            if include_models:
                for kind in ('models', 'judge_models'):
                    for item in lock.get(kind) or []:
                        names += [str(p.relative_to(root)) for p in (root / item['path']).rglob('*')
                                  if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
            for name in sorted(set(names)):
                path = root / _path(name)
                if path.is_symlink() or any(parent.is_symlink() for parent in path.parents if parent != root):
                    raise ValueError('bundle source traverses a symlink')
                manifest['files'][name] = {'size': path.stat().st_size, 'sha256': sha256_file(path)}
                payload[name] = path
        manifest['data_release_id'] = _release_id(manifest)
        with tempfile.TemporaryDirectory(prefix='.abench-data-', dir=output.parent) as raw:
            temporary = Path(raw) / 'bundle.tar.gz'
            with tarfile.open(temporary, 'w:gz', compresslevel=1, dereference=True) as archive:
                body = _json(manifest)
                info = tarfile.TarInfo(MANIFEST); info.size = len(body); info.mode = 0o600
                archive.addfile(info, io.BytesIO(body))
                for name, path in sorted(payload.items()):
                    info = archive.gettarinfo(str(path), arcname=name)
                    info.uid = info.gid = 0; info.uname = info.gname = ''; info.mode = 0o600
                    with path.open('rb') as handle:
                        archive.addfile(info, handle)
                    entry = manifest['files'][name]
                    if path.stat().st_size != entry['size'] or sha256_file(path) != entry['sha256']:
                        raise ValueError('source changed while exporting the data bundle')
            temporary.chmod(0o600)
            temporary.replace(output)
    return {'bundle': str(output), 'data_release_id': manifest['data_release_id'],
            'cases': [{k: c[k] for k in ('case', 'data_identity')} for c in manifest['cases']]}


def _release_id(manifest):
    value = sorted((c['case'], c['data_identity']) for c in manifest['cases'])
    return hashlib.sha256(_json(value)).hexdigest()


def import_bundle(root, bundle, key, *, expected_id=None):
    root = Path(root).resolve()
    if not key:
        raise ValueError('a hidden-set key is required to authenticate a data bundle')
    staging_parent = root / 'sandbox/.prepare'
    staging_parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix='bundle-', dir=staging_parent) as raw:
        unpacked = Path(raw)
        with Path(bundle).open('rb') as source:
            safe_extract(source, unpacked, max_bytes=1024**4, max_members=1_000_000)
        manifest = json.loads((unpacked / MANIFEST).read_text())
        if manifest.get('schema') != SCHEMA or not manifest.get('cases'):
            raise ValueError('unsupported or empty frozen data bundle')
        if _release_id(manifest) != manifest.get('data_release_id'):
            raise ValueError('data release identity mismatch')
        if expected_id and expected_id != manifest['data_release_id']:
            raise ValueError('bundle does not match the requested data release')
        actual = {str(p.relative_to(unpacked)) for p in unpacked.rglob('*') if p.is_file()} - {MANIFEST}
        if actual != set(manifest['files']):
            raise ValueError('bundle file manifest mismatch')
        for name, entry in manifest['files'].items():
            path = unpacked / _path(name)
            if path.stat().st_size != entry['size'] or sha256_file(path) != entry['sha256']:
                raise ValueError('bundle file hash mismatch: ' + name)
        cases = manifest['cases']
        if len({c['case'] for c in cases}) != len(cases):
            raise ValueError('duplicate case in data bundle')
        allowed = set()
        for item in cases:
            case, lock = item['case'], item['lock']
            _roots(case, lock)
            allowed.update(p['path'] for p in lock.get('public') or [])
            allowed.add(lock['hidden']['path'])
            if manifest['include_models']:
                for kind in ('models', 'judge_models'):
                    for model in lock.get(kind) or []:
                        parent = _path(model['path'])
                        allowed.update(str(p.relative_to(unpacked)) for p in (unpacked / parent).rglob('*')
                                       if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
        if actual != allowed:
            raise ValueError('bundle contains missing or undeclared frozen resources')
        # Validate the entire bundle before publishing any case.
        for item in cases:
            case, lock = item['case'], item['lock']
            roots = _roots(case, lock)
            if lock.get('synthetic') or data_identity(case, lock) != item['data_identity']:
                raise ValueError('frozen data identity mismatch')
            if _definition(root, case) != item['definition']:
                raise ValueError(f'{case}: bundle requires the matching case code/specification')
            if data_identity(case, lock) is None:
                raise ValueError('bundle data is not frozen')
            previous_path = root / 'cases' / case / 'case/data_lock.yaml'
            if previous_path.is_file():
                previous = yaml.safe_load(previous_path.read_text()) or {}
                previous_id = data_identity(case, previous)
                if not previous.get('synthetic') and previous_id and previous_id != item['data_identity']:
                    raise ValueError(f'{case}: this checkout already holds a different frozen release; import into a separate checkout')
            for parent in roots[:2]:
                (unpacked / parent).mkdir(parents=True, exist_ok=True)
            if not manifest['include_models']:
                for kind in ('models', 'judge_models'):
                    for model in lock.get(kind) or []:
                        if not (root / model['path']).is_dir() or tree_hash(root / model['path']) != model['tree_sha256']:
                            raise ValueError('install the matching frozen model before importing this model-free bundle: ' + model['path'])
            checked = copy.deepcopy(lock)
            if not manifest['include_models']:
                checked['models'] = checked['judge_models'] = []
            _verify(unpacked, checked, key)
        result = []
        for item in cases:
            case, lock = item['case'], item['lock']
            with Publication(root, case) as publication:
                target = root / 'cases' / case / 'case/data_lock.yaml'
                if target.is_file():
                    previous = yaml.safe_load(target.read_text()) or {}
                    identity = data_identity(case, previous)
                    if not previous.get('synthetic') and identity and identity != item['data_identity']:
                        raise ValueError(f'{case}: this checkout already holds a different frozen release; import into a separate checkout')
                new = copy.deepcopy(lock)
                new['data_identity'] = item['data_identity']
                staged_lock = publication.staging / 'data_lock.yaml'
                atomic_text(staged_lock, yaml.safe_dump(new, sort_keys=False), 0o644)
                # Only the lock: the tracked oj.yaml stays the spec's (catalog.effective_oj overlays the lock).
                mappings = [(target, staged_lock)]
                for parent in _roots(case, lock):
                    if parent.parts[1] in ('models', 'judge_models') and not manifest['include_models']:
                        continue
                    if parent.parts[1] != 'hidden':
                        # Bundles stay private in transit; published public/model mounts must be
                        # readable by the sandbox user, including under an operator's umask 077.
                        source = unpacked / parent
                        source.chmod(0o755)
                        for path in source.rglob('*'):
                            path.chmod(0o755 if path.is_dir() else 0o644 | (path.stat().st_mode & 0o111))
                    staged = publication.staging / parent
                    staged.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(unpacked / parent), str(staged))
                    mappings.append((root / parent, staged))
                publication.publish(mappings, last=(target,))
                result.append({'case': case, 'data_identity': item['data_identity']})
        return {'data_release_id': manifest['data_release_id'], 'cases': result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('export', 'verify'):
        p = actions.add_parser(action)
        p.add_argument('--cases', required=True, help='comma-separated case IDs')
        p.add_argument('--hidden-key-file', help='authenticate the encrypted hidden data (key is never bundled)')
        if action == 'export':
            p.add_argument('--out', type=Path, required=True)
            p.add_argument('--without-models', action='store_true', help='recipient must already have exactly matching frozen models')
    p = actions.add_parser('import')
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--hidden-key-file', type=Path, required=True)
    p.add_argument('--expected-id', help='data_release_id supplied by the publisher')
    args = parser.parse_args(argv)
    if args.action == 'import':
        out = import_bundle(ROOT, args.bundle, args.hidden_key_file, expected_id=args.expected_id)
    elif args.action == 'verify':
        out = verify(ROOT, args.cases.split(','), args.hidden_key_file)
    else:
        out = export_bundle(ROOT, args.cases.split(','), args.out, key=args.hidden_key_file, include_models=not args.without_models)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit('abench data: ' + str(exc))

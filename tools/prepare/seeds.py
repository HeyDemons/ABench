"""Recover an operator's frozen generator seed without exposing it in argv or logs."""
import json
import os
from pathlib import Path


def resolve_seed(case, variable, key_file, environ=None):
    """A first freeze requires an explicit seed; subsequent freezes reuse private escrow.

    Reproducing a published release on another host normally uses a frozen data
    bundle, which contains neither seeds nor keys. A new random seed is never an
    implicit side effect of preparing a checkout.
    """
    env = os.environ if environ is None else environ
    explicit = env.get(variable)
    path = Path(key_file).expanduser().resolve().parent / 'seeds' / (case + '.json')
    previous = None
    if path.exists():
        try:
            record = json.loads(path.read_text())
            if not isinstance(record, dict) or record.get('case') != case or record.get('env') != variable:
                raise ValueError
            previous = str(int(record['seed']))
            if int(previous) <= 0:
                raise ValueError
        except (OSError, KeyError, TypeError, ValueError):
            raise ValueError(f'{case}: invalid private seed escrow; restore the matching release escrow or import its frozen data bundle') from None
    try:
        explicit = str(int(explicit)) if explicit else None
    except (ValueError, TypeError):
        raise ValueError(f'{case}: {variable} must be a positive integer') from None
    if explicit and previous and explicit != previous:
        raise ValueError(f'{case}: {variable} conflicts with the frozen seed escrow; use the matching release or a separate checkout for new data')
    seed = str(explicit or previous or '')
    try:
        if int(seed) <= 0:
            raise ValueError
    except ValueError:
        raise ValueError(f'{case}: no frozen generator seed; import the release with `abench data import`, '
                         f'or explicitly set {variable} for the first freeze of a new data release') from None
    return seed

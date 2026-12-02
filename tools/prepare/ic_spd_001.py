"""IC-SPD-001: CIFAR-10 (Krizhevsky 2009) and CIFAR-10.1 v6 (Recht et al. 2018, arXiv:1806.00451; 2,000 images,
class-balanced, MIT, pinned to commit d9982abb).

Public: sandbox/data/IC-SPD-001/train.npz, x uint8 (50000, 32, 32, 3), y int64, dev_idx int64 (5,000 indices).
Hidden: sandbox/hidden/IC-SPD-001/test.npz.enc, x uint8 (12000, 32, 32, 3), y, src (0 = CIFAR-10 test,
1 = CIFAR-10.1). The file names, layouts and contents are those of the release frozen by tools/prepare_ic_spd.py,
which now forwards to tools/prepare/run.py --case IC-SPD-001.

The CIFAR readers and checksums here are shared with the other CIFAR cases (IC-AUG-003, T-OPT-002, V-GEN-001,
V-SMP-002, T-SPEC-003, V-DST-004).
"""
from __future__ import annotations

import hashlib
import pickle
import tarfile
from pathlib import Path

import numpy as np

from prepare.common import Frozen

CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"
DEV_SEED, DEV_PER_CLASS = 20260701, 500
CIFAR101_SHA256 = {  # files at commit d9982abb0bfc4846b8d13a11e66b887d946205d0 of modestyachts/CIFAR-10.1, checked 2026-10-21
    "cifar10.1_v6_data.npy": "2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6",
    "cifar10.1_v6_labels.npy": "ae40beda001693674edc94d925ee8268cfe68905f8f9aff800c8dcdfcd6c9448",
}
SOURCES = [
    {"name": "cifar-10-python.tar.gz", "url": "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
     "md5": CIFAR10_MD5, "mirror": "https://huggingface.co/datasets/uoft-cs/cifar10",
     "license": "no explicit license on the dataset page (to_verify)"},
    *({"name": f, "sha256": CIFAR101_SHA256[f],
       "url": f"https://github.com/modestyachts/CIFAR-10.1/raw/d9982abb0bfc4846b8d13a11e66b887d946205d0/datasets/{f}",
       "license": "code MIT; images follow Tiny Images terms (to_verify)"} for f in CIFAR101_SHA256),
]


class _SafeUnpickler(pickle.Unpickler):
    """The python version of CIFAR-10 is a pickle; only numpy arrays and built-in containers may be reconstructed, and any other object is rejected."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype"), ("builtins", "dict"), ("builtins", "list")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def _batch(tf: tarfile.TarFile, name: str) -> tuple[np.ndarray, np.ndarray]:
    member = tf.getmember(f"cifar-10-batches-py/{name}")
    d = _SafeUnpickler(tf.extractfile(member), encoding="bytes").load()
    x = np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(x), np.asarray(d[b"labels"], dtype=np.int64)


def load_raw(raw: Path):
    """(x_train, y_train, x_test, y_test, x_101, y_101, sources sha256) from the operator's download directory."""
    tar = raw / "cifar-10-python.tar.gz"
    md5 = hashlib.md5(tar.read_bytes()).hexdigest()
    if md5 != CIFAR10_MD5:
        raise SystemExit(f"cifar-10-python.tar.gz md5 {md5} != {CIFAR10_MD5}")
    with tarfile.open(tar, "r:gz") as tf:
        parts = [_batch(tf, f"data_batch_{i}") for i in range(1, 6)]
        xte, yte = _batch(tf, "test_batch")
    xtr, ytr = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    for f, want in CIFAR101_SHA256.items():
        got = hashlib.sha256((raw / f).read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{f} sha256 {got} != {want} (CIFAR-10.1 commit d9982abb)")
    x101 = np.load(raw / "cifar10.1_v6_data.npy", allow_pickle=False).astype(np.uint8)
    y101 = np.load(raw / "cifar10.1_v6_labels.npy", allow_pickle=False).astype(np.int64)
    assert xtr.shape == (50000, 32, 32, 3) and xte.shape == (10000, 32, 32, 3) and x101.shape == (2000, 32, 32, 3)
    sources = {"cifar-10-python.tar.gz": hashlib.sha256(tar.read_bytes()).hexdigest(),
               "cifar10.1_v6_data.npy": hashlib.sha256((raw / "cifar10.1_v6_data.npy").read_bytes()).hexdigest(),
               "cifar10.1_v6_labels.npy": hashlib.sha256((raw / "cifar10.1_v6_labels.npy").read_bytes()).hexdigest()}
    return xtr, ytr, xte, yte, x101, y101, sources


def synthetic_arrays(n: int):
    """Learnable synthetic 32×32 images: one color/stripe pattern per class plus noise, in load_raw's layout. For
    pipeline tests only."""
    rng = np.random.default_rng(0)
    proto = rng.integers(0, 256, size=(10, 32, 32, 3)).astype(np.float32)

    def make(m, shift=0.0):
        y = np.arange(m) % 10
        rng.shuffle(y)
        x = proto[y] * 0.55 + rng.normal(128 + shift, 60, size=(m, 32, 32, 3))
        return np.clip(x, 0, 255).astype(np.uint8), y.astype(np.int64)
    xtr, ytr = make(n)
    xte, yte = make(max(n // 5, 200))
    x101, y101 = make(max(n // 25, 100), shift=12.0)          # slight distribution shift
    return xtr, ytr, xte, yte, x101, y101, {"synthetic": f"seed0-n{n}"}


def dev_split(y: np.ndarray, per_class: int) -> np.ndarray:
    rng = np.random.default_rng(DEV_SEED)
    idx = [rng.choice(np.flatnonzero(y == c), size=min(per_class, int((y == c).sum()) // 5), replace=False)
           for c in range(10)]
    return np.sort(np.concatenate(idx)).astype(np.int64)


def _frozen(parts) -> Frozen:
    xtr, ytr, xte, yte, x101, y101, sources = parts
    return Frozen(public={"train.npz": {"x": xtr, "y": ytr, "dev_idx": dev_split(ytr, DEV_PER_CLASS)}},
                  hidden={"x": np.concatenate([xte, x101]), "y": np.concatenate([yte, y101]),
                          "src": np.concatenate([np.zeros(len(yte), np.int64), np.ones(len(y101), np.int64)])},
                  sources_sha256=sources, hidden_name="test.npz.enc")


def build(raw: Path) -> Frozen:
    return _frozen(load_raw(raw))


def synthetic(n: int) -> Frozen:
    return _frozen(synthetic_arrays(n))

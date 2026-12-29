"""CIFAR-10 as a plain NumPy array.

Deliberately torchvision-free: the dataset is a 160 MB tar of pickled dicts, and
we only need ``images`` (uint8 N×32×32×3) and ``labels`` (int64). Parsing it
ourselves keeps the dependency list at ``torch + numpy`` and makes the training
data path obvious.

The ten class names are the *vocabulary* of the model — they are what the web UI
maps your words onto (see ``text.py``).
"""
from __future__ import annotations

import hashlib
import os
import pickle
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MD5 = "c58f30108f718f92721af3b95e74349a"
ARCHIVE = "cifar-10-python.tar.gz"
EXTRACTED = "cifar-10-batches-py"
CACHE = "cifar10.npz"  # optional prebuilt cache: skip the download entirely

CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(root: str | Path = "data") -> Path:
    """Fetch + extract CIFAR-10 once; return the extracted directory."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    extracted = root / EXTRACTED
    if (extracted / "data_batch_1").exists():
        return extracted

    archive = root / ARCHIVE
    if not archive.exists() or _md5(archive) != MD5:
        print(f"downloading {URL} -> {archive}")
        tmp = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        if _md5(tmp) != MD5:
            raise RuntimeError("CIFAR-10 md5 mismatch; delete the archive and retry")
        tmp.replace(archive)

    print(f"extracting {archive}")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(root)
    return extracted


def load_cifar10(root: str | Path = "data") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(images uint8 [N,32,32,3], labels int64 [N])`` for the train split.

    A ``data/cifar10.npz`` next to the archive short-circuits everything — handy
    on hosts where cs.toronto.edu is slow (build the cache once from a Hugging
    Face parquet, or just from the first successful run).
    """
    root = Path(root)
    cache = root / CACHE
    if cache.exists():
        with np.load(cache) as z:
            return z["x"], z["y"].astype(np.int64)

    base = download(root)
    images, labels = [], []
    for i in range(1, 6):
        with (base / f"data_batch_{i}").open("rb") as f:
            batch = pickle.load(f, encoding="bytes")
        images.append(batch[b"data"])
        labels.append(np.asarray(batch[b"labels"], dtype=np.int64))
    x = np.concatenate(images).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # NCHW -> NHWC
    y = np.concatenate(labels)
    x = np.ascontiguousarray(x)
    np.savez(cache, x=x, y=y)
    return x, y


def cache_from_parquet(parquet: str | Path, root: str | Path = "data") -> Path:
    """Build ``cifar10.npz`` from ``uoft-cs/cifar10``'s HF parquet (needs pyarrow)."""
    import pyarrow.parquet as pq  # optional dep, only for this helper
    from io import BytesIO

    from PIL import Image

    table = pq.read_table(parquet)
    img_col = table.column("img").to_pylist()
    labels = np.asarray(table.column("label").to_pylist(), dtype=np.int64)
    x = np.empty((len(labels), 32, 32, 3), dtype=np.uint8)
    for i, rec in enumerate(img_col):
        x[i] = np.asarray(Image.open(BytesIO(rec["bytes"])).convert("RGB"))
    out = Path(root) / CACHE
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, x=x, y=labels)
    print(f"wrote {out} ({x.shape})")
    return out


class Cifar10(Dataset):
    """CIFAR-10 train split as float tensors in [-1, 1], with flip + shift aug."""

    def __init__(self, root: str | Path = "data", train: bool = True, augment: bool | None = None):
        if not train:
            raise NotImplementedError("only the training split is used; sample with the web UI")
        self.x, self.y = load_cifar10(root)
        self.augment = train if augment is None else augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.x[i]
        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
            pad = np.pad(img, ((4, 4), (4, 4), (0, 0)), mode="reflect")
            ox, oy = np.random.randint(0, 9, size=2)
            img = pad[oy : oy + 32, ox : ox + 32]
        img = np.ascontiguousarray(img)
        x = torch.from_numpy(img).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
        return x, torch.tensor(self.y[i], dtype=torch.long)


def reference_grid(root: str | Path = "data", per_class: int = 8) -> np.ndarray:
    """One row per class of real images — handy as a 'what the model saw' sheet."""
    x, y = load_cifar10(root)
    rows = [x[y == c][:per_class] for c in range(len(CLASSES))]
    return np.concatenate([np.concatenate(list(r), axis=1) for r in rows], axis=0)


if __name__ == "__main__":  # smoke test / parquet -> npz conversion
    import sys

    if len(sys.argv) > 1:
        cache_from_parquet(sys.argv[1])
    else:
        ds = Cifar10(os.environ.get("DATA_ROOT", "data"))
        x, y = ds[0]
        print(len(ds), tuple(x.shape), x.min().item(), x.max().item(), CLASSES[y.item()])

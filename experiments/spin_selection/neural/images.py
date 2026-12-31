"""Fetch the canonical image files, or use a verified local copy."""
import hashlib
from pathlib import Path
import tarfile
import tempfile
from urllib.request import urlopen

import numpy as np


SOURCES = {
    "mnist": ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
              "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"),
    "cifar10": ("https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz",
                "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"),
}


def load(name, root):
    url, digest = SOURCES[name]
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    path = root / ("mnist.npz" if name == "mnist" else "cifar10.tar.gz")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            scratch = Path(tmp) / "download"
            with urlopen(url, timeout=180) as data:
                scratch.write_bytes(data.read())
            if hashlib.sha256(scratch.read_bytes()).hexdigest() != digest:
                raise ValueError("Dataset checksum mismatch")
            scratch.rename(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Invalid dataset file {path}")
    if name == "mnist":
        with np.load(path) as data:
            return tuple(data[k] for k in ("x_train", "y_train", "x_test", "y_test"))
    with tarfile.open(path, "r:gz") as archive:
        def batch(key):
            stream = archive.extractfile("cifar-10-batches-bin/" + key + ".bin")
            return np.frombuffer(stream.read(), np.uint8).reshape(-1, 3073)
        train = np.vstack([batch(f"data_batch_{i}") for i in range(1, 6)])
        test = batch("test_batch")
    return train[:, 1:], train[:, 0], test[:, 1:], test[:, 0]


def subset(name, data, seed, n=1024):
    """Standardize using one scalar per channel fitted on the training subset."""
    rng = np.random.default_rng(seed)
    def sample(x, y):
        idx = rng.choice(len(y), n, replace=False)
        if name == "mnist":
            images = x[idx].reshape(n, 1, 784)
        else:
            images = x[idx].reshape(n, 3, 16, 2, 16, 2).mean(axis=(3, 5)).reshape(n, 3, 256)
        return images.astype(np.float64), y[idx].astype(np.int64)

    x, y = sample(*data[:2])
    test, labels = sample(*data[2:])
    mean, std = x.mean((0, 2)), x.std((0, 2))
    def normalize(v):
        return ((v - mean[:, None]) / std[:, None]).reshape(n, -1)
    return normalize(x), y, normalize(test), labels


if __name__ == "__main__":
    import sys
    root, seeds, first, dest = sys.argv[1:]
    outputs = {}
    for name in SOURCES:
        data = load(name, root)
        for i in range(int(seeds)):
            for j, a in enumerate(subset(name, data, int(first)+i)):
                outputs[f"{name}_{i}_{j}"] = a
    np.savez_compressed(dest, **outputs)

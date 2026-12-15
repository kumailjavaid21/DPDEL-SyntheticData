"""Test 6: loaders check shapes and hashes; binning is deterministic."""
import numpy as np

from dpdel import data


def test_hashes_and_shapes():
    reg = data.registry()
    for name in data.DATASETS:
        df = data.load_frame(name)  # raises on hash/shape mismatch
        assert list(df.shape) == reg[name]["shape"]
        assert data.TARGET[name] in df.columns


def test_binning_deterministic_and_domains():
    for name in data.DATASETS:
        a, b = data.load(name), data.load(name)
        assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["Xtest"], b["Xtest"])
        assert a["levels"] == b["levels"]
        assert a["sizes"].max() <= 16
        assert a["n"] + a["Xtest"].shape[0] == a["shape_raw"][0]
        for j in range(a["d"]):
            assert a["X"][:, j].max() < a["sizes"][j] and a["X"][:, j].min() >= 0

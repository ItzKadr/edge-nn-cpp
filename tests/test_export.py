"""Python-side tests: data generator, BN folding, and the .enn format round trip."""
import numpy as np
import torch

from src.data import CLASSES, LENGTH, make_dataset, make_signal
from src.export import numpy_forward, read_enn, to_layers, write_enn
from src.model import VibNet


def test_dataset_is_balanced_and_shaped():
    X, y = make_dataset(400, seed=1)
    assert X.shape == (400, 1, LENGTH) and X.dtype == np.float32
    assert np.bincount(y).tolist() == [100] * len(CLASSES)


def test_zero_noise_signal_is_deterministic():
    a = make_signal(2, np.random.default_rng(3), noise=0.0)
    b = make_signal(2, np.random.default_rng(3), noise=0.0)
    assert np.array_equal(a, b)


def _trained_like_model() -> VibNet:
    """Random weights plus non-trivial BN statistics, so folding is really exercised."""
    torch.manual_seed(0)
    m = VibNet()
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.2, 0.2)
    return m.eval()


def test_bn_folding_preserves_outputs():
    m = _trained_like_model()
    X, _ = make_dataset(16, seed=5)
    with torch.no_grad():
        ref = m(torch.from_numpy(X)).numpy()
    layers = to_layers(m)
    assert all(t != 0 for t, _ in layers)
    out = np.stack([numpy_forward(layers, x) for x in X])
    assert np.abs(out - ref).max() < 1e-4


def test_enn_round_trip(tmp_path):
    m = _trained_like_model()
    layers = to_layers(m)
    path = tmp_path / "m.enn"
    write_enn(path, layers, in_ch=1, in_len=LENGTH)
    (ci, cl), back = read_enn(path)
    assert (ci, cl) == (1, LENGTH)
    assert [t for t, _ in back] == [t for t, _ in layers]
    for (_, p), (_, q) in zip(layers, back):
        for key in ("w", "b"):
            if key in p:
                assert np.array_equal(p[key], q[key])

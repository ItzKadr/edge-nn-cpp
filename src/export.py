"""Export a trained VibNet to the `.enn` binary format read by the C++ engine.

Format (little-endian), version 1:
    char[4]  magic = b"ENN1"
    u32      version = 1
    u32      input_channels, input_length
    u32      num_layers
    then for each layer: u32 type, followed by its payload
      1 Conv1d        u32 in_ch, out_ch, kernel, pad; f32 weight[out*in*k]; f32 bias[out]
      2 ReLU          (no payload)
      3 MaxPool1d     u32 kernel (stride == kernel)
      4 GlobalAvgPool (no payload)
      5 Linear        u32 in, out; f32 weight[out*in]; f32 bias[out]

BatchNorm layers are folded into the preceding convolution, so the C++ side never
sees BatchNorm. That is the same trick TensorRT and NPU compilers apply.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn

MAGIC = b"ENN1"
CONV1D, RELU, MAXPOOL1D, GAP, LINEAR = 1, 2, 3, 4, 5


def fold_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple[np.ndarray, np.ndarray]:
    """Return (weight, bias) of a single conv equivalent to conv -> bn (eval mode).

    bn(y) = gamma * (y - mean) / sqrt(var + eps) + beta, with y = W*x + b, so
    W' = W * s and b' = (b - mean) * s + beta, where s = gamma / sqrt(var + eps).
    """
    s = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight.detach() * s[:, None, None]
    b = conv.bias.detach() if conv.bias is not None else torch.zeros_like(bn.running_mean)
    b = (b - bn.running_mean) * s + bn.bias.detach()
    return w.cpu().numpy().astype(np.float32), b.cpu().numpy().astype(np.float32)


def to_layers(model: nn.Module) -> list[tuple]:
    """Flatten VibNet into a list of (type, payload) tuples with BN folded."""
    mods = list(model.features) + [model.head]
    layers: list[tuple] = []
    i = 0
    while i < len(mods):
        m = mods[i]
        if isinstance(m, nn.Conv1d):
            nxt = mods[i + 1] if i + 1 < len(mods) else None
            if isinstance(nxt, nn.BatchNorm1d):
                w, b = fold_bn(m, nxt)
                i += 1
            else:
                w = m.weight.detach().cpu().numpy().astype(np.float32)
                b = m.bias.detach().cpu().numpy().astype(np.float32)
            layers.append((CONV1D, dict(in_ch=m.in_channels, out_ch=m.out_channels,
                                        kernel=m.kernel_size[0], pad=m.padding[0], w=w, b=b)))
        elif isinstance(m, nn.ReLU):
            layers.append((RELU, {}))
        elif isinstance(m, nn.MaxPool1d):
            k = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
            layers.append((MAXPOOL1D, dict(kernel=k)))
        elif isinstance(m, nn.AdaptiveAvgPool1d):
            layers.append((GAP, {}))
        elif isinstance(m, nn.Linear):
            layers.append((LINEAR, dict(in_f=m.in_features, out_f=m.out_features,
                                        w=m.weight.detach().cpu().numpy().astype(np.float32),
                                        b=m.bias.detach().cpu().numpy().astype(np.float32))))
        else:
            raise TypeError(f"unsupported module {type(m).__name__}")
        i += 1
    return layers


def write_enn(path: Path, layers: list[tuple], in_ch: int, in_len: int) -> None:
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<4I", 1, in_ch, in_len, len(layers)))
        for typ, p in layers:
            f.write(struct.pack("<I", typ))
            if typ == CONV1D:
                f.write(struct.pack("<4I", p["in_ch"], p["out_ch"], p["kernel"], p["pad"]))
                f.write(p["w"].astype("<f4").tobytes())
                f.write(p["b"].astype("<f4").tobytes())
            elif typ == MAXPOOL1D:
                f.write(struct.pack("<I", p["kernel"]))
            elif typ == LINEAR:
                f.write(struct.pack("<2I", p["in_f"], p["out_f"]))
                f.write(p["w"].astype("<f4").tobytes())
                f.write(p["b"].astype("<f4").tobytes())


def read_enn(path: Path) -> tuple[tuple[int, int], list[tuple]]:
    """Python reader, used by tests to prove the format round-trips."""
    buf = Path(path).read_bytes()
    assert buf[:4] == MAGIC, "bad magic"
    version, in_ch, in_len, n = struct.unpack_from("<4I", buf, 4)
    assert version == 1
    off = 20
    layers = []
    for _ in range(n):
        (typ,) = struct.unpack_from("<I", buf, off); off += 4
        if typ == CONV1D:
            ci, co, k, pad = struct.unpack_from("<4I", buf, off); off += 16
            w = np.frombuffer(buf, "<f4", co * ci * k, off).reshape(co, ci, k); off += 4 * co * ci * k
            b = np.frombuffer(buf, "<f4", co, off); off += 4 * co
            layers.append((typ, dict(in_ch=ci, out_ch=co, kernel=k, pad=pad, w=w, b=b)))
        elif typ == MAXPOOL1D:
            (k,) = struct.unpack_from("<I", buf, off); off += 4
            layers.append((typ, dict(kernel=k)))
        elif typ == LINEAR:
            fi, fo = struct.unpack_from("<2I", buf, off); off += 8
            w = np.frombuffer(buf, "<f4", fo * fi, off).reshape(fo, fi); off += 4 * fo * fi
            b = np.frombuffer(buf, "<f4", fo, off); off += 4 * fo
            layers.append((typ, dict(in_f=fi, out_f=fo, w=w, b=b)))
        else:
            layers.append((typ, {}))
    assert off == len(buf), "trailing bytes"
    return (in_ch, in_len), layers


def numpy_forward(layers: list[tuple], x: np.ndarray) -> np.ndarray:
    """Reference forward pass of the exported layers for one sample x[C, L] (float64)."""
    x = x.astype(np.float64)
    for typ, p in layers:
        if typ == CONV1D:
            xp = np.pad(x, ((0, 0), (p["pad"], p["pad"])))
            L = xp.shape[1] - p["kernel"] + 1
            win = np.stack([xp[:, j:j + p["kernel"]] for j in range(L)], axis=0)  # [L, Cin, K]
            x = np.einsum("lck,ock->ol", win, p["w"]) + p["b"][:, None]
        elif typ == RELU:
            x = np.maximum(x, 0.0)
        elif typ == MAXPOOL1D:
            k = p["kernel"]; L = x.shape[1] // k
            x = x[:, :L * k].reshape(x.shape[0], L, k).max(axis=2)
        elif typ == GAP:
            x = x.mean(axis=1)
        elif typ == LINEAR:
            x = p["w"] @ x + p["b"]
    return x


def write_testset(path: Path, X: np.ndarray, y: np.ndarray) -> None:
    """b"ENTS", u32 n, u32 length, then n x (i32 label, f32[length])."""
    n, _, L = X.shape
    with open(path, "wb") as f:
        f.write(b"ENTS")
        f.write(struct.pack("<2I", n, L))
        for i in range(n):
            f.write(struct.pack("<i", int(y[i])))
            f.write(X[i, 0].astype("<f4").tobytes())


def write_reference(path: Path, logits: np.ndarray) -> None:
    """b"ENRF", u32 n, u32 classes, f32 logits[n*classes] (PyTorch fp32 outputs)."""
    n, c = logits.shape
    with open(path, "wb") as f:
        f.write(b"ENRF")
        f.write(struct.pack("<2I", n, c))
        f.write(logits.astype("<f4").tobytes())

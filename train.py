"""Train VibNet, then export everything the C++ engine needs into artifacts/.

    python train.py            # ~1 minute on CPU
    python train.py --epochs 30

Outputs (artifacts/):
    model.enn      BN-folded fp32 weights for the C++ engine
    model.onnx     the same network for ONNX Runtime / TensorRT (Jetson) / RKNN (NPU)
    testset.bin    held-out windows + labels (C++ `enn_cli eval` reads it)
    reference.bin  PyTorch logits for the first 64 test windows (C++ parity test)
    metrics.json   accuracy, parameter count, parity errors
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data import CLASSES, LENGTH, make_dataset
from src.export import numpy_forward, to_layers, write_enn, write_reference, write_testset
from src.model import VibNet, count_params

ART = Path(__file__).parent / "artifacts"
N_REF = 64


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--train", type=int, default=16000)
    ap.add_argument("--test", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ART.mkdir(exist_ok=True)

    Xtr, ytr = make_dataset(args.train, seed=args.seed + 1)
    Xva, yva = make_dataset(1000, seed=args.seed + 2)
    Xte, yte = make_dataset(args.test, seed=args.seed + 3)

    model = VibNet()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)

    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        total = 0.0
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        val_acc = evaluate(model, Xva, yva)
        print(f"epoch {epoch + 1:2d}  loss {total / len(perm):.4f}  val_acc {val_acc:.4f}")
    train_sec = time.time() - t0

    model.eval()
    test_acc = evaluate(model, Xte, yte)
    with torch.no_grad():
        logits = model(torch.from_numpy(Xte)).numpy()

    # Export BN-folded network and prove the folded numpy forward matches PyTorch.
    layers = to_layers(model)
    write_enn(ART / "model.enn", layers, in_ch=1, in_len=LENGTH)
    np_logits = np.stack([numpy_forward(layers, Xte[i]) for i in range(N_REF)])
    fold_err = float(np.abs(np_logits - logits[:N_REF]).max())
    print(f"BN-folded numpy vs PyTorch max |diff| = {fold_err:.2e}")

    write_testset(ART / "testset.bin", Xte, yte)
    write_reference(ART / "reference.bin", logits[:N_REF])
    onnx_err = export_onnx(model, Xte[:N_REF], logits[:N_REF])

    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(yte, logits.argmax(1)):
        cm[t, p] += 1
    metrics = dict(test_acc=test_acc, params=count_params(model), epochs=args.epochs,
                   train_seconds=round(train_sec, 1), bn_fold_max_abs_err=fold_err,
                   onnx_max_abs_err=onnx_err, classes=CLASSES, confusion=cm.tolist(),
                   enn_bytes=(ART / "model.enn").stat().st_size)
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion"}, indent=2))


def evaluate(model: nn.Module, X: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X)).argmax(1).numpy()
    return float((pred == y).mean())


def export_onnx(model: nn.Module, X: np.ndarray, ref: np.ndarray) -> float | None:
    """Export to ONNX and cross-check with ONNX Runtime. Returns max |diff| or None."""
    try:
        import onnxruntime as ort
        path = ART / "model.onnx"
        torch.onnx.export(model, (torch.from_numpy(X[:1]),), str(path),
                          input_names=["signal"], output_names=["logits"],
                          dynamic_axes={"signal": {0: "batch"}, "logits": {0: "batch"}},
                          dynamo=False)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"signal": X})[0]
        err = float(np.abs(out - ref).max())
        print(f"ONNX Runtime vs PyTorch max |diff| = {err:.2e}")
        return err
    except Exception as exc:  # ONNX is optional for the C++ engine
        print(f"ONNX export skipped: {exc}")
        return None


if __name__ == "__main__":
    main()

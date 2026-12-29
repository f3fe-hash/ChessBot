"""PyTorch implementation of ChessBot CBNNUE05, with integer-exact fake quantization."""
from __future__ import annotations

import os
import struct
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lichess_data import (ACCUM, CENTER, FEATURE_COUNT, HEADER, HEAD_CP, HIDDEN,
                          OUTPUT_SCALE, PAD, Q, WEIGHT_SCALE)

MAGIC = b"CBNNUE05"
HEADER_BYTES = MAGIC + struct.pack("<12I", *HEADER)
# Names, serialized shape, integer scale, signed width (in Rust wire order).
FIELDS = (
    ("ft", (FEATURE_COUNT, ACCUM), Q, "i1"),
    ("ft_bias", (ACCUM,), Q, "i1"),
    ("l1", (HIDDEN, 2 * ACCUM), WEIGHT_SCALE, "i1"),
    ("b1", (HIDDEN,), Q, "i1"),
    ("l2", (HIDDEN, HIDDEN), WEIGHT_SCALE, "i1"),
    ("b2", (HIDDEN,), Q, "i1"),
    ("out", (HIDDEN,), OUTPUT_SCALE, "<i2"),
    ("out_bias", (1,), OUTPUT_SCALE, "<i2"),
    ("res", (HIDDEN,), OUTPUT_SCALE, "<i2"),
)
FILE_BYTES = len(HEADER_BYTES) + sum(int(np.prod(shape)) * np.dtype(dtype).itemsize
                                     for _, shape, _, dtype in FIELDS)


def straight_through(value, exact):
    """Return exact forward values but use the derivative of value."""
    return exact + (value - value.detach())


def quantize(parameter, scale, dtype, ste):
    scaled = parameter * scale
    limits = np.iinfo(dtype)
    with torch.no_grad():
        # Rust f32::round(): ties away from zero, not torch.round's ties-even.
        exact = (scaled.sign() * (scaled.abs() + 0.5).floor()).clamp(limits.min, limits.max)
    return straight_through(scaled, exact) if ste else exact


def quantmoid(pre, ste):
    """Rust integer Quantmoid4; use its smooth derivative with a recovery tail."""
    with torch.no_grad():
        x = pre.clamp(-Q, Q)
        squared = ((Q - x.abs()).square() / 256).floor()
        exact = torch.where(x > 0, 126 - squared, squared)
    if not ste:
        return exact
    x = pre / Q
    clipped = x.clamp(-1, 1)
    smooth = Q * (0.95 * (clipped - 0.5 * clipped * clipped.abs()) + 0.05 * x / (1 + x.abs()))
    return straight_through(smooth, exact)


def dense(input_units, weights, bias, ste):
    # All quantities are integer-valued FP32; worst dot magnitude fits 24 bits.
    raw = F.linear(input_units - CENTER, weights, bias * WEIGHT_SCALE)
    scaled = raw / WEIGHT_SCALE
    # Rust: ((raw + 64) >> 7), arithmetic shift including negative values.
    with torch.no_grad():
        exact = ((raw + WEIGHT_SCALE // 2) / WEIGHT_SCALE).floor().clamp(-32768, 32767)
    return quantmoid(straight_through(scaled, exact) if ste else exact, ste)


class NNUE(nn.Module):
    def __init__(self):
        super().__init__()
        for name, shape, _, _ in FIELDS:
            if name == "ft":
                shape = (FEATURE_COUNT + 1, ACCUM)  # private zero-padding row, not exported
            self.register_parameter(name, nn.Parameter(torch.zeros(shape)))
        with torch.no_grad():
            self.ft.uniform_(-0.101, 0.101)
            self.ft[PAD].zero_()
            self.l1.uniform_(-(3 / (2 * ACCUM))**0.5, (3 / (2 * ACCUM))**0.5)
            self.l2.uniform_(-(3 / HIDDEN)**0.5, (3 / HIDDEN)**0.5)
            self.out.uniform_(-(3 / HIDDEN)**0.5, (3 / HIDDEN)**0.5)
            self.res.uniform_(-0.5 * (3 / HIDDEN)**0.5, 0.5 * (3 / HIDDEN)**0.5)

    def quantized(self, ste=False):
        return {name: quantize(getattr(self, name), scale, dtype, ste)
                for name, _, scale, dtype in FIELDS}

    def forward(self, features, weights=None):
        """B x 2 x MAX_ACTIVE; output unrounded side-to-move CP."""
        ste = weights is None and torch.is_grad_enabled()
        w = self.quantized(ste=ste) if weights is None else weights
        # Fused sum of active rows; does not materialize B x 2 x MAX_ACTIVE x 1024.
        rows = features.reshape(-1, features.shape[-1])
        accum = F.embedding_bag(rows, w["ft"], mode="sum", padding_idx=PAD)
        a0 = quantmoid(accum + w["ft_bias"], ste).reshape(-1, 2 * ACCUM)
        a1 = dense(a0, w["l1"], w["b1"], ste)
        a2 = dense(a1, w["l2"], w["b2"], ste)
        # FP64 for the tiny output layer ensures no precision loss even for
        # imported checkpoints using the full i16 range.
        raw = ((a2.double() - CENTER) @ w["out"].double()
               + (a1.double() - CENTER) @ w["res"].double()
               + Q * w["out_bias"].double())
        return raw * (HEAD_CP / (Q * OUTPUT_SCALE))

    @torch.no_grad()
    def constrain(self):
        for name, _, scale, dtype in FIELDS:
            limits = np.iinfo(dtype)
            getattr(self, name).clamp_(limits.min / scale, limits.max / scale)
        self.ft[PAD].zero_()


def round_cp(pred):
    return pred.sign() * (pred.abs() + 0.5).floor()


def loss_value(pred, target, loss, delta):
    if loss == "huber":
        return F.smooth_l1_loss(pred / HEAD_CP, target / HEAD_CP, beta=delta / HEAD_CP)
    if loss == "mse":
        return F.mse_loss(pred / HEAD_CP, target / HEAD_CP)
    if loss == "bce":
        return F.binary_cross_entropy_with_logits(pred / 400.0, torch.sigmoid(target / 400.0))
    raise ValueError(f"unknown loss {loss}")


def atomic_file(path: Path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        write(Path(tmp))
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


@torch.no_grad()
def export_bin(model: NNUE, path: Path):
    def write(tmp):
        with tmp.open("wb") as file:
            file.write(HEADER_BYTES)
            for name, shape, scale, dtype in FIELDS:
                value = getattr(model, name)
                if name == "ft":
                    value = value[:FEATURE_COUNT]
                if not bool(torch.isfinite(value).all()):
                    raise ValueError(f"non-finite parameters in {name}")
                arr = quantize(value, scale, dtype, ste=False).cpu().numpy().astype(dtype)
                assert arr.shape == shape
                file.write(arr.tobytes(order="C"))
        if tmp.stat().st_size != FILE_BYTES:
            raise ValueError("unexpected checkpoint file size")
    atomic_file(Path(path), write)


def read_bin(path: Path) -> dict[str, np.ndarray]:
    """Strict read; intentionally does not migrate V3/V4 or changed widths."""
    path = Path(path)
    if path.stat().st_size != FILE_BYTES:
        raise ValueError(f"{path}: wrong file size for CBNNUE05 ({FILE_BYTES:,} bytes)")
    with path.open("rb") as f:
        if f.read(len(HEADER_BYTES)) != HEADER_BYTES:
            raise ValueError("not the expected CBNNUE05 checkpoint/dimensions")
        arrays = {}
        for name, shape, _, dtype in FIELDS:
            count = int(np.prod(shape))
            arrays[name] = np.frombuffer(f.read(count * np.dtype(dtype).itemsize),
                                         dtype=dtype).reshape(shape).copy()
        if f.read(1):
            raise ValueError("trailing checkpoint bytes")
    return arrays


@torch.no_grad()
def import_bin(model: NNUE, path: Path):
    values = read_bin(path)
    for name, _, scale, _ in FIELDS:
        param = getattr(model, name)
        dst = param[:FEATURE_COUNT] if name == "ft" else param
        dst.copy_(torch.from_numpy(values[name].astype(np.float32) / scale))
    model.ft[PAD].zero_()


def reference_predict(weights, features):
    """Independent exact NumPy int64 reference for an exported model, STM CP."""
    def act(raw):
        x = np.clip(raw, -127, 127)
        sq = ((127 - np.abs(x))**2) >> 8
        return np.where(x > 0, 126 - sq, sq)

    def layer(x, w, b):
        raw = (x - 63) @ w.astype(np.int64).T + 128 * b.astype(np.int64)
        return act(np.clip((raw + 64) >> 7, -32768, 32767))

    x = np.concatenate([act(weights["ft"][rows[rows != PAD]].sum(axis=0, dtype=np.int64)
                            + weights["ft_bias"]) for rows in features])
    h1 = layer(x, weights["l1"], weights["b1"])
    h2 = layer(h1, weights["l2"], weights["b2"])
    raw = int((h2 - 63) @ weights["out"].astype(np.int64) +
              (h1 - 63) @ weights["res"].astype(np.int64) + 127 * int(weights["out_bias"][0]))
    den = 127 * 256
    return (1 if raw >= 0 else -1) * ((abs(raw) * 512 + den // 2) // den)

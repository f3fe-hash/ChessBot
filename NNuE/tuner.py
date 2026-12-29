#!/usr/bin/env python3
"""Offline GPU trainer for the ChessBot Rust V5 NNUE."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import chess
import numpy as np

from lichess_data import (batches, encode, load_metadata, num_batches, open_split,
                          parse_board, prepare)


def configure_device(args):
    import torch
    if args.cpu_threads:
        torch.set_num_threads(args.cpu_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm unavailable. Install the GPU build of PyTorch or use --device cpu.")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("this trainer supports CPU and CUDA (including PyTorch ROCm)")
    # Exact integer-valued float32 dot products require full precision.
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        print("GPU:", torch.cuda.get_device_name(device), flush=True)
    else:
        print("CPU (GPU training requires a CUDA/ROCm PyTorch build)", flush=True)
    return device


def tensors(records, device):
    import torch
    # Convert outside the model; padding ID and uint16 data remain compact on disk.
    features = torch.from_numpy(records["features"].astype(np.int64))
    targets = torch.from_numpy(records["cp"].astype(np.float64))
    if device.type == "cuda":
        features = features.pin_memory()
        targets = targets.pin_memory()
    return (features.to(device, non_blocking=device.type == "cuda"),
            targets.to(device, non_blocking=device.type == "cuda"))


def evaluate(model, records, batch, device):
    import torch
    from nnue_model import round_cp
    model.eval()
    with torch.no_grad():
        weights = model.quantized()
        # Accumulate metrics on device; synchronize only once at the end.
        totals = torch.zeros(5, dtype=torch.float64, device=device)
        bands = torch.zeros((4, 2), dtype=torch.float64, device=device)
        for data in batches(records, batch):
            x, y = tensors(data, device)
            p = round_cp(model(x, weights))
            err = p - y
            score_error = torch.sigmoid(p / 400) - torch.sigmoid(y / 400)
            totals += torch.stack((err.square().sum(), err.abs().sum(), err.sum(),
                                   score_error.square().sum(),
                                   torch.nn.functional.binary_cross_entropy_with_logits(
                                       p / 400, torch.sigmoid(y / 400), reduction="sum")))
            abs_y = y.abs()
            for i, (lo, hi) in enumerate(((0, 100), (100, 300), (300, 600), (600, math.inf))):
                mask = (abs_y >= lo) & (abs_y < hi)
                bands[i, 0] += (err.square() * mask).sum()
                bands[i, 1] += mask.sum()
        n = len(records)
        mse, mae, bias, score_mse, bce = totals.cpu().numpy() / n
        by_band = {}
        for name, (sse, count) in zip(("0-99", "100-299", "300-599", "600+"), bands.cpu().numpy()):
            by_band[name] = {"count": int(count), "rmse_cp": math.sqrt(sse / count) if count else None}
        return {"positions": n, "rmse_cp": math.sqrt(mse), "mse_cp2": float(mse),
                "mae_cp": float(mae), "bias_stm_cp": float(bias),
                "score_mse": float(score_mse), "bce": float(bce), "by_abs_target_cp": by_band}


def print_metrics(name, metrics):
    print(f"{name} ({metrics['positions']:,}) | RMSE {metrics['rmse_cp']:.2f} cp | "
          f"MAE {metrics['mae_cp']:.2f} cp | bias (STM) {metrics['bias_stm_cp']:+.2f} cp | "
          f"score MSE {metrics['score_mse']:.5f} | BCE {metrics['bce']:.5f}", flush=True)
    for band, m in metrics["by_abs_target_cp"].items():
        if m["count"]:
            print(f"    |target| {band:>7} cp: {m['rmse_cp']:7.2f} cp RMSE ({m['count']:,})")


def rate(step, total, warmup, peak, floor):
    if step < warmup:
        return peak * (step + 1) / max(warmup, 1)
    progress = min(1.0, (step - warmup) / max(total - warmup - 1, 1))
    return floor + (peak - floor) * (1 + math.cos(math.pi * progress)) / 2


def train(args):
    import torch
    from nnue_model import NNUE, atomic_file, export_bin, import_bin, loss_value, round_cp
    device = configure_device(args)
    directory, out = Path(args.data), Path(args.output)
    meta = load_metadata(directory)
    train_data = open_split(directory, "train", meta)
    val_data = open_split(directory, "validation", meta)
    if args.overfit:
        # Diagnostic only: deliberately evaluate on the same training positions.
        # No production filenames, and refuses --resume.
        train_data = train_data[:min(args.overfit, len(train_data))]
        val_data = train_data
        if args.resume:
            raise ValueError("overfit diagnostics cannot resume")
        print("DIAGNOSTIC: training and validation are identical; not a generalization score.")
    torch.manual_seed(args.seed)
    model = NNUE().to(device)
    if args.init_bin:
        import_bin(model, Path(args.init_bin))
        print(f"Warm-started from {args.init_bin}; optimizer starts fresh.")
    groups = [
        {"params": [model.ft, model.ft_bias], "lr_mult": args.feature_lr_mult},
        {"params": [model.l1, model.b1], "lr_mult": args.dense_lr_mult},
        {"params": [model.l2, model.b2, model.out, model.out_bias, model.res], "lr_mult": 1.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay,
                                  fused=(device.type == "cuda"))
    steps_per_epoch = num_batches(len(train_data), args.batch_size, args.shuffle_block)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(int(args.warmup_epochs * steps_per_epoch), max(0, total_steps - 1))
    config = {key: getattr(args, key) for key in (
        "epochs", "batch_size", "shuffle_block", "seed", "lr", "min_lr",
        "warmup_epochs", "feature_lr_mult", "dense_lr_mult", "weight_decay",
        "loss", "huber_delta", "grad_clip", "overfit")}
    config["dataset_id"] = meta["id"]

    prefix = "diagnostic-" if args.overfit else "nnue-"
    best_path = out / (prefix + "best.bin")
    last_path = out / "last.pt"
    start_epoch, step, stale = 0, 0, 0
    if args.resume:
        # Only load your own trainer's checkpoint. weights_only restricts unpickling.
        if not best_path.exists():
            raise ValueError("resume directory must contain nnue-best.bin")
        checkpoint = torch.load(last_path, map_location=device, weights_only=True)
        if checkpoint.get("config") != config:
            raise ValueError("resume requires the same dataset and optimization/schedule options; "
                             "use --init-bin to start a new run with different settings")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch, step = checkpoint["epoch"], checkpoint["step"]
        best, stale = checkpoint["best_rmse"], checkpoint["stale"]
        print(f"Resuming after epoch {start_epoch}, best RMSE {best:.2f} cp")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "run.json").write_text(json.dumps({"config": config, "dataset": meta}, indent=2) + "\n")
        initial = evaluate(model, val_data, args.batch_size, device)
        print_metrics("Initial validation", initial)
        best = initial["rmse_cp"]
        export_bin(model, best_path)

    started = time.monotonic()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, epoch]))
        sse = torch.zeros((), dtype=torch.float64, device=device)
        loss_sum = torch.zeros_like(sse)
        count = 0
        epoch_start = time.monotonic()
        for i, records in enumerate(batches(train_data, args.batch_size, rng, args.shuffle_block), 1):
            x, y = tensors(records, device)
            lr = rate(step, total_steps, warmup_steps, args.lr, args.min_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr * group["lr_mult"]
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = loss_value(pred, y, args.loss, args.huber_delta)
            loss.backward()
            # Global norm clipping protects quantization-aware updates.
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            model.constrain()
            with torch.no_grad():
                sse += (round_cp(pred.detach()) - y).square().sum()
                loss_sum += loss.detach() * len(records)
            count += len(records)
            step += 1
            if args.log_every and i % args.log_every == 0:
                print(f"Epoch {epoch+1}/{args.epochs} batch {i}/{steps_per_epoch} | "
                      f"RMSE {math.sqrt(sse.item()/count):.2f} cp | lr {lr:.6g} | "
                      f"{count/max(time.monotonic()-epoch_start, 1e-6):,.0f} pos/s", flush=True)
        if not count:
            raise ValueError("empty training dataset")
        mse, mean_loss = sse.item() / count, loss_sum.item() / count
        print(f"Epoch {epoch+1}/{args.epochs} | train RMSE {math.sqrt(mse):.2f} cp | "
              f"loss {mean_loss:.6f} | {count/max(time.monotonic()-epoch_start, 1e-6):,.0f} pos/s",
              flush=True)
        metrics = evaluate(model, val_data, args.batch_size, device)
        print_metrics("Validation", metrics)
        rmse = metrics["rmse_cp"]
        if not math.isfinite(rmse):
            raise RuntimeError("non-finite validation RMSE")
        if rmse < best:
            best, stale = rmse, 0
            export_bin(model, best_path)
            print(f"    Saved best: {best_path} ({best:.2f} cp)")
        else:
            stale += 1
        export_bin(model, out / (prefix + "latest.bin"))
        state = {"config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "epoch": epoch + 1, "step": step, "best_rmse": best, "stale": stale}
        atomic_file(last_path, lambda p: torch.save(state, p))
        with (out / "metrics.jsonl").open("a") as log:
            log.write(json.dumps({"epoch": epoch + 1, "train_rmse_cp": math.sqrt(mse),
                                  "train_loss": mean_loss, "validation": metrics,
                                  "best_rmse_cp": best, "lr": lr}) + "\n")
        if args.target_rmse and best < args.target_rmse:
            print(f"Target validation RMSE reached: {best:.2f} cp")
            break
        if args.patience and stale >= args.patience:
            print(f"Early stop: no improvement for {stale} epochs.")
            break
    print(f"Done in {(time.monotonic()-started)/60:.1f} min. Best: {best:.2f} cp -> {best_path}")


def validate(args):
    from nnue_model import NNUE, import_bin
    device = configure_device(args)
    directory = Path(args.data)
    data = open_split(directory, args.split)
    model = NNUE().to(device)
    import_bin(model, Path(args.model))
    print_metrics(args.split, evaluate(model, data, args.batch_size, device))


def predict(args):
    import torch
    from nnue_model import NNUE, import_bin, read_bin, reference_predict, round_cp
    device = configure_device(args)
    board = parse_board(args.fen)
    data = encode(board)
    model = NNUE().to(device)
    import_bin(model, Path(args.model))
    with torch.no_grad():
        x = torch.from_numpy(data.astype(np.int64))[None].to(device)
        score = int(round_cp(model(x)).item())
    reference = reference_predict(read_bin(Path(args.model)), data)
    if score != reference:
        raise RuntimeError(f"PyTorch integer parity failure: {score} != {reference}")
    white = score if board.turn == chess.WHITE else -score
    print(f"side-to-move: {score:+d} cp | White: {white:+d} cp | NumPy integer reference: OK")


def positive_int(value):
    x = int(value)
    if x <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return x


def nonnegative_int(value):
    x = int(value)
    if x < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return x


def positive_float(value):
    x = float(value)
    if not math.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return x


def nonnegative_float(value):
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return x


def seed_value(value):
    x = nonnegative_int(value)
    if x >= 1 << 63:
        raise argparse.ArgumentTypeError("seed must be < 2^63")
    return x


def add_device(parser):
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:0")
    parser.add_argument("--cpu-threads", type=nonnegative_int, default=0, help="0 uses PyTorch default")
    parser.add_argument("--batch-size", type=positive_int, default=128)


def main():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="stream JSONL(.zst) to a fixed V5 feature cache")
    p.add_argument("--input", required=True, help="lichess_db_eval.jsonl.zst (or JSONL)")
    p.add_argument("--output", required=True, help="new cache directory")
    p.add_argument("--positions", type=positive_int, default=1_000_000, help="training quota")
    p.add_argument("--validation-positions", type=positive_int, default=25_000)
    p.add_argument("--test-positions", type=positive_int, default=25_000)
    p.add_argument("--min-depth", type=positive_int, default=16)
    p.add_argument("--max-cp", type=positive_int, default=2000)
    p.add_argument("--extremes", choices=("clip", "drop"), default="clip")
    p.add_argument("--include-check", action="store_true")
    p.add_argument("--score-perspective", choices=("white", "stm"), default="white")
    p.add_argument("--seed", type=seed_value, default=2026)
    p.add_argument("--sample-rate", type=positive_float, default=1.0)
    p.add_argument("--scan-limit", type=nonnegative_int, default=0, help="0 = scan until quotas or EOF")
    p.set_defaults(func=prepare)

    p = commands.add_parser("train", help="train with PyTorch and export Rust .bin checkpoints")
    p.add_argument("--data", required=True)
    p.add_argument("--output", default="models", help="new directory, or existing run with --resume")
    p.add_argument("--epochs", type=positive_int, default=30)
    p.add_argument("--lr", type=positive_float, default=0.001)
    p.add_argument("--min-lr", type=positive_float, default=0.00005)
    p.add_argument("--warmup-epochs", type=nonnegative_float, default=1.0)
    p.add_argument("--feature-lr-mult", type=positive_float, default=0.5)
    p.add_argument("--dense-lr-mult", type=positive_float, default=0.5)
    p.add_argument("--weight-decay", type=nonnegative_float, default=0.00001)
    p.add_argument("--grad-clip", type=positive_float, default=1.0)
    p.add_argument("--loss", choices=("huber", "mse", "bce"), default="huber")
    p.add_argument("--huber-delta", type=positive_float, default=200.0)
    p.add_argument("--patience", type=nonnegative_int, default=8, help="0 disables early stopping")
    p.add_argument("--target-rmse", type=nonnegative_float, default=100, help="0 disables threshold stop")
    p.add_argument("--shuffle-block", type=nonnegative_int, default=65536, help="0 globally shuffles, may increase random disk I/O")
    p.add_argument("--seed", type=seed_value, default=2026)
    p.add_argument("--log-every", type=nonnegative_int, default=100)
    p.add_argument("--overfit", type=nonnegative_int, default=0, metavar="N", help="diagnostic: intentionally reuse first N training records for validation")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--init-bin", help="start fresh optimizer from existing Rust V5 checkpoint")
    group.add_argument("--resume", action="store_true", help="continue from output/last.pt with identical settings")
    add_device(p)
    p.set_defaults(func=train)

    p = commands.add_parser("validate", help="evaluate exported Rust model on untouched cache split")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--split", choices=("train", "validation", "test"), default="test")
    add_device(p)
    p.set_defaults(func=validate)

    p = commands.add_parser("predict", help="compare PyTorch and exact integer predictions on one FEN")
    p.add_argument("--model", required=True)
    p.add_argument("--fen", required=True)
    add_device(p)
    p.set_defaults(func=predict)

    args = root.parse_args()
    if args.command == "prepare" and (args.sample_rate > 1 or args.max_cp > 32767):
        root.error("sample-rate must be <=1 and max-cp <=32767")
    if args.command == "train" and args.min_lr > args.lr:
        root.error("min-lr must not exceed lr")
    try:
        args.func(args)
    except (OSError, ValueError, RuntimeError) as error:
        root.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

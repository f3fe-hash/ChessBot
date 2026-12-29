"""Portable CPU tests. Optional Rust parity: RUST_VERIFY=/path/to/verifier python -m unittest."""
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np
import torch
import zstandard as zstd

from lichess_data import (FEATURE_COUNT, HEADER, PAD, RECORD, SPLITS, best_eval, encode,
                          open_split, features_for_view, parse_board, V5_CASTLE, V5_EP)
from nnue_model import (FILE_BYTES, NNUE, export_bin, import_bin, quantmoid, read_bin,
                        reference_predict, round_cp)

ROOT = Path(__file__).resolve().parent
FENS = [
    chess.STARTING_FEN,
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1",  # pinned EP
    "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1",
    "7k/P7/8/8/8/8/8/4K3 w - - 0 1",
    "8/3k4/5p2/8/3Q4/2K5/8/8 b - - 0 1",
]


def random_boards(n):
    rng = random.Random(99)
    board = chess.Board()
    for i in range(n):
        if i % 80 == 0 or board.is_game_over():
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        yield board.copy(stack=False)


def run_cli(*args):
    return subprocess.run([sys.executable, str(ROOT / "tuner.py"), *map(str, args)],
                          check=True, text=True, capture_output=True).stdout


class TestNNUE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(55)

    def test_features(self):
        self.assertEqual(FEATURE_COUNT, 11616)
        self.assertEqual(HEADER[1], 11616)
        self.assertEqual(RECORD.itemsize, 150)
        for fen in FENS:
            board = parse_board(fen)
            rows = encode(board)
            self.assertEqual(rows.shape, (2, 37))
            self.assertTrue(np.array_equal(rows, encode(board.mirror())))
        start = features_for_view(chess.Board(), chess.WHITE)
        self.assertEqual(len(start), 36)
        self.assertEqual(sum(V5_CASTLE <= r < V5_EP for r in start), 4)
        pinned = features_for_view(parse_board(FENS[4]), chess.WHITE)
        self.assertEqual(sum(r >= V5_EP for r in pinned), 1)
        no_ep = features_for_view(parse_board(FENS[2]), chess.BLACK)
        self.assertFalse(any(r >= V5_EP for r in no_ep))

    def test_quantmoid(self):
        x = torch.arange(-32768, 32768, dtype=torch.float32)
        q = quantmoid(x, False).numpy().astype(np.int64)
        a = np.clip(x.numpy().astype(np.int64), -127, 127)
        square = ((127 - np.abs(a)) ** 2) >> 8
        np.testing.assert_array_equal(q, np.where(a > 0, 126 - square, square))

    def test_best_pv(self):
        obj = {"evals": [{"depth": 20, "knodes": 2, "pvs": [{"cp": -21}, {"cp": 300}]},
                         {"depth": 18, "pvs": [{"cp": 52}]}]}
        self.assertEqual(best_eval(obj, 16), {"cp": -21})
        self.assertIsNone(best_eval(obj, 21))

    def test_export_and_prediction(self):
        model = NNUE()
        fens = FENS + [b.fen(en_passant="fen") for b in random_boards(100)]
        boards = [parse_board(f) for f in fens]
        x = torch.from_numpy(np.stack([encode(b) for b in boards]).astype(np.int64))
        with tempfile.TemporaryDirectory() as tmp:
            name = Path(tmp) / "model.bin"
            copy = Path(tmp) / "copy.bin"
            export_bin(model, name)
            self.assertEqual(name.stat().st_size, FILE_BYTES)
            weights = read_bin(name)
            model2 = NNUE()
            import_bin(model2, name)
            export_bin(model2, copy)
            self.assertEqual(name.read_bytes(), copy.read_bytes())
            with torch.no_grad():
                pred = round_cp(model2(x)).numpy().astype(int)
            expected = np.array([reference_predict(weights, encode(b)) for b in boards])
            np.testing.assert_array_equal(pred, expected)
            rust = os.environ.get("RUST_VERIFY")
            if rust:
                stdout = subprocess.check_output([rust, str(name), *fens], text=True)
                rows = [line.split("\t") for line in stdout.strip().splitlines()]
                self.assertEqual(len(rows), len(boards))
                for (white, stm, _), board, p in zip(rows, boards, pred):
                    self.assertEqual(int(stm), p, board.fen())
                    self.assertEqual(int(white), p if board.turn else -p, board.fen())

    def test_gradient_and_step(self):
        model = NNUE()
        x = torch.from_numpy(np.stack([encode(parse_board(f)) for f in FENS]).astype(np.int64))
        target = torch.linspace(-500, 500, len(x), dtype=torch.float64)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        loss = (model(x) - target).square().mean()
        opt.zero_grad()
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertTrue(bool(model.ft.grad.abs().sum() > 0))
        self.assertEqual(float(model.ft.grad[PAD].abs().sum()), 0)
        opt.step()
        model.constrain()
        self.assertEqual(float(model.ft[PAD].detach().abs().sum()), 0)
        self.assertTrue(bool(torch.isfinite(model(x)).all()))

    def test_prepare_and_smoke_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            dump = tmp / "fixture.jsonl.zst"
            cache, out = tmp / "cache", tmp / "run"
            # Synthetic labels, not real Stockfish results.
            with dump.open("wb") as raw:
                with zstd.ZstdCompressor().stream_writer(raw) as writer:
                    writer.write(b"not JSON\n")
                    for board in random_boards(800):
                        fen = " ".join(board.fen(en_passant="fen").split()[:4])
                        obj = {"fen": fen, "evals": [
                            {"depth": 12, "pvs": [{"cp": 999}]},
                            {"depth": 18, "knodes": 50, "pvs": [{"cp": 100}]}]}
                        line = (json.dumps(obj) + "\n").encode()
                        writer.write(line)
                        writer.write(line)  # duplicates must not appear in cache
            run_cli("prepare", "--input", dump, "--output", cache, "--positions", 96,
                    "--validation-positions", 8, "--test-positions", 8)
            expected = {}
            for board in random_boards(800):
                if not board.is_check() and not board.is_game_over(claim_draw=False):
                    expected.setdefault(encode(board).tobytes(), 100 if board.turn else -100)
            sets = []
            for split in SPLITS:
                data = open_split(cache, split)
                keys = {r["features"].tobytes() for r in data}
                self.assertEqual(len(keys), len(data))
                self.assertTrue(set(data["cp"]) <= {-100, 100})
                for r in data:
                    self.assertEqual(int(r["cp"]), expected[r["features"].tobytes()])
                sets.append(keys)
            self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
            self.assertEqual([len(open_split(cache, name)) for name in SPLITS], [96, 8, 8])
            common = ["--data", cache, "--output", out, "--device", "cpu", "--cpu-threads", 2,
                      "--epochs", 2, "--batch-size", 32, "--patience", 0, "--target-rmse", 0]
            run_cli("train", *common)
            self.assertEqual((out / "nnue-best.bin").stat().st_size, FILE_BYTES)
            state = torch.load(out / "last.pt", weights_only=True, map_location="cpu")
            self.assertEqual(state["epoch"], 2)
            self.assertEqual(state["step"], 6)
            run_cli("train", *common, "--resume")
            self.assertIn("RMSE", run_cli("validate", "--data", cache, "--model",
                                          out / "nnue-best.bin", "--device", "cpu", "--cpu-threads", 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)

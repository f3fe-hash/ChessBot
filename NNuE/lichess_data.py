"""Stream and cache Lichess JSONL evaluations as Rust V5 sparse feature IDs."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import sqlite3
import time
import uuid
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import chess
import numpy as np
import zstandard as zstd

ACCUM = 1024
HIDDEN = 48
Q = 127
CENTER = 63
WEIGHT_SCALE = 128
OUTPUT_SCALE = 256
HEAD_CP = 512
KING_BUCKETS = 16
V5_PIECES = KING_BUCKETS * 64 * 5 * 2
V5_ENEMY_KING = V5_PIECES
V5_OWN_KING = V5_ENEMY_KING + KING_BUCKETS * 64
V5_CASTLE = V5_OWN_KING + 32
V5_EP = V5_CASTLE + KING_BUCKETS * 4
FEATURE_COUNT = V5_EP + KING_BUCKETS * 16
PAD = FEATURE_COUNT
# Standard chess has at most 30 non-king pieces + 7 state rows.
MAX_ACTIVE = 37
FORMAT = "CBNNUE05-features-stm-v1"
RECORD = np.dtype([("features", "<u2", (2, MAX_ACTIVE)), ("cp", "<i2")])
SPLITS = ("train", "validation", "test")
HEADER = (40960, FEATURE_COUNT, ACCUM, HIDDEN, 2 * ACCUM, Q,
          WEIGHT_SCALE, OUTPUT_SCALE, 64, 8, KING_BUCKETS, 1)


def parse_board(fen: str) -> chess.Board:
    fields = fen.split()
    if len(fields) == 4:
        fen = " ".join(fields + ["0", "1"])
    elif len(fields) != 6:
        raise ValueError("expected four- or six-field standard FEN")
    board = chess.Board(fen)
    if not board.is_valid() or board.occupied.bit_count() > 32:
        raise ValueError("invalid or non-standard board")
    return board


def features_for_view(board: chess.Board, color: chess.Color) -> list[int]:
    """Same square orientation, bucket and state rows as Rust View/for_each_feature."""
    p = 0 if color == chess.WHITE else 1
    own = board.king(color)
    enemy = board.king(not color)
    if own is None or enemy is None:
        raise ValueError("missing king")
    relative = own ^ (p * 56)
    flip = 7 if relative % 8 >= 4 else 0
    king = relative ^ flip
    bucket = (king // 16) * 4 + king % 8
    xor = p * 56 ^ flip
    rows = []
    for kind, piece in enumerate((chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)):
        for c, absolute in enumerate((chess.WHITE, chess.BLACK)):
            for square in board.pieces(piece, absolute):
                rows.append(((bucket * 64 + (square ^ xor)) * 5 + kind) * 2 + (c ^ p))
    rows += [V5_OWN_KING + (king // 8) * 4 + king % 8,
             V5_ENEMY_KING + 64 * bucket + (enemy ^ xor)]
    rights = [board.has_kingside_castling_rights(color),
              board.has_queenside_castling_rights(color),
              board.has_kingside_castling_rights(not color),
              board.has_queenside_castling_rights(not color)]
    if flip:
        rights = [rights[1], rights[0], rights[3], rights[2]]
    rows.extend(V5_CASTLE + 4 * bucket + i for i, right in enumerate(rights) if right)
    # The chess crate stores the capturable pawn square, not the FEN target.
    # Both have the same file. Like Rust, retain pseudo-legal EP (even if pinned).
    if board.ep_square is not None and board.has_pseudo_legal_en_passant():
        side = int(board.turn != color)
        rows.append(V5_EP + 16 * bucket + 8 * side + (chess.square_file(board.ep_square) ^ flip))
    if len(rows) > MAX_ACTIVE or len(set(rows)) != len(rows) or any(not 0 <= x < PAD for x in rows):
        raise ValueError("invalid V5 feature rows")
    return rows


def encode(board: chess.Board) -> np.ndarray:
    """STM first, opponent second, sorted for canonical duplicate detection."""
    result = np.full((2, MAX_ACTIVE), PAD, dtype="<u2")
    for i, color in enumerate((board.turn, not board.turn)):
        rows = sorted(features_for_view(board, color))
        result[i, :len(rows)] = rows
    return result


def best_eval(record: dict, min_depth: int):
    """Select deepest complete top PV. Prefer single PV at equal depth/nodes."""
    choices = []
    for evaluation in record.get("evals", []):
        depth = evaluation.get("depth", 0)
        pvs = evaluation.get("pvs", [])
        if isinstance(depth, int) and depth >= min_depth and pvs:
            choices.append((depth, evaluation.get("knodes") or 0, -len(pvs), pvs[0]))
    if not choices:
        return None
    return max(choices, key=lambda choice: choice[:3])[3]


def digest(features: np.ndarray, seed: int) -> bytes:
    return hashlib.blake2b(features.tobytes(), digest_size=16,
                           person=seed.to_bytes(8, "little", signed=False)).digest()


def split_index(key: bytes) -> int:
    # Stable 90/5/5 assignment independent of input order or requested quotas.
    ticket = int.from_bytes(key[:8], "little") % 100
    return 0 if ticket < 90 else 1 if ticket < 95 else 2


def open_lines(path: Path, stack: ExitStack):
    raw = stack.enter_context(path.open("rb"))
    if path.suffix == ".zst":
        reader = stack.enter_context(zstd.ZstdDecompressor().stream_reader(raw, read_across_frames=True))
        return stack.enter_context(io.BufferedReader(reader, buffer_size=1 << 20))
    return raw


def prepare(args) -> None:
    """Bounded one-pass conversion. Commit a new output directory only on success."""
    source, output = Path(args.input), Path(args.output)
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a new cache directory")
    quotas = (args.positions, args.validation_positions, args.test_positions)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = [0, 0, 0]
    stats = Counter()
    start = time.monotonic()
    with TemporaryDirectory(prefix=".nnue-prepare-", dir=output.parent) as temp:
        staging = Path(temp) / "cache"
        staging.mkdir()
        # Disk-backed exact deduplication. Keep SQLite's page cache bounded.
        db = sqlite3.connect(str(Path(temp) / "dedup.sqlite3"))
        db.execute("PRAGMA cache_size = -8192")  # approximately 8 MiB
        db.execute("PRAGMA temp_store = FILE")
        db.execute("CREATE TABLE seen (key BLOB PRIMARY KEY) WITHOUT ROWID")
        with db, db:
            stack = ExitStack()
            outputs = [stack.enter_context((staging / f"{name}.bin").open("wb", buffering=1 << 20))
                       for name in SPLITS]
            lines = open_lines(source, stack)
            for line_no, line in enumerate(lines, 1):
                if args.scan_limit and line_no > args.scan_limit:
                    break
                stats["scanned"] += 1
                try:
                    record = json.loads(line)
                    pv = best_eval(record, args.min_depth)
                    if pv is None:
                        stats["below_depth"] += 1
                        continue
                    if pv.get("mate") is not None:
                        stats["mate"] += 1
                        continue
                    cp = pv.get("cp")
                    if type(cp) is not int:
                        stats["missing_cp"] += 1
                        continue
                    board = parse_board(record["fen"])
                    if not args.include_check and board.is_check():
                        stats["in_check"] += 1
                        continue
                    if board.is_game_over(claim_draw=False):
                        stats["terminal"] += 1
                        continue
                    x = encode(board)
                except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError):
                    stats["invalid"] += 1
                    continue
                key = digest(x, args.seed)
                # Deterministic optional thinning to sample across a longer prefix.
                if int.from_bytes(key[8:], "little") / (1 << 64) >= args.sample_rate:
                    stats["thinned"] += 1
                    continue
                split = split_index(key)
                if counts[split] >= quotas[split]:
                    continue
                if abs(cp) > args.max_cp:
                    if args.extremes == "drop":
                        stats["extreme_dropped"] += 1
                        continue
                    cp = max(-args.max_cp, min(args.max_cp, cp))
                    stats["extreme_clipped"] += 1
                # Exported Rust inference returns White cp, but its head predicts STM cp.
                if args.score_perspective == "white" and board.turn == chess.BLACK:
                    cp = -cp
                # Explicit little-endian fixed record; no Python object serialization.
                if db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (key,)).rowcount == 0:
                    stats["duplicate"] += 1
                    continue
                outputs[split].write(x.tobytes() + int(cp).to_bytes(2, "little", signed=True))
                counts[split] += 1
                if sum(counts) % 50_000 == 0:
                    print(f"Accepted {sum(counts):,} | scanned {line_no:,} | "
                          f"train/val/test {counts} | {sum(counts)/max(time.monotonic()-start, 1e-6):,.0f} pos/s",
                          flush=True)
                if all(n >= cap for n, cap in zip(counts, quotas)):
                    break
        if min(counts) == 0:
            raise ValueError(f"empty split: {dict(zip(SPLITS, counts))}; increase scan limit or use a larger input")
        if counts != list(quotas):
            print(f"WARNING: input/scan limit ended before requested quotas: {counts} of {quotas}")
        metadata = {
            "format": FORMAT, "id": uuid.uuid4().hex, "feature_count": FEATURE_COUNT,
            "max_active": MAX_ACTIVE, "record_bytes": RECORD.itemsize,
            "counts": dict(zip(SPLITS, counts)), "source": source.name, "seed": args.seed,
            "min_depth": args.min_depth, "max_cp": args.max_cp, "extremes": args.extremes,
            "include_check": args.include_check, "score_perspective": args.score_perspective,
            "sample_rate": args.sample_rate, "scan_limit": args.scan_limit, "stats": dict(stats),
        }
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if output.exists():
            raise FileExistsError(output)
        os.rename(staging, output)
    print(f"Cache built: {output}\n{json.dumps(metadata, indent=2)}")


def load_metadata(directory: Path) -> dict:
    meta = json.loads((directory / "metadata.json").read_text())
    if (meta.get("format"), meta.get("feature_count"), meta.get("max_active"), meta.get("record_bytes")) != (
            FORMAT, FEATURE_COUNT, MAX_ACTIVE, RECORD.itemsize):
        raise ValueError("incompatible dataset cache; rebuild using this trainer")
    return meta


def open_split(directory: Path, split: str, meta: dict | None = None) -> np.memmap:
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split}")
    meta = load_metadata(directory) if meta is None else meta
    count = meta["counts"][split]
    path = directory / f"{split}.bin"
    if count <= 0 or path.stat().st_size != count * RECORD.itemsize:
        raise ValueError(f"empty, incomplete, or invalid dataset file: {path}")
    return np.memmap(path, dtype=RECORD, mode="r", shape=(count,))


def batches(records: np.ndarray, batch_size: int, rng=None, block_size: int = 65536):
    """Shuffle blocks and rows within blocks; validation is contiguous and deterministic."""
    n = len(records)
    if rng is None:
        for start in range(0, n, batch_size):
            yield records[start:start + batch_size]
        return
    # Never allocate a permutation proportional to the entire dataset.
    block_size = min(block_size or 65536, 65536)
    blocks = math.ceil(n / block_size)
    for block in rng.permutation(blocks):
        start = int(block) * block_size
        end = min(start + block_size, n)
        order = rng.permutation(end - start) + start
        for i in range(0, len(order), batch_size):
            yield records[order[i:i + batch_size]]


def num_batches(n: int, batch: int, block: int) -> int:
    block = min(block or 65536, 65536)
    full, rem = divmod(n, block)
    return full * math.ceil(block / batch) + math.ceil(rem / batch)
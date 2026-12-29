# ChessBot Rust — GPU NNUE trainer

This replaces the **training routine** in the Rust self-play tuner with offline
supervised PyTorch training, using the Lichess computer evaluation dump.
It does not change the chess engine or its incremental NNUE inference code.

The exported binaries use the exact **CBNNUE05** architecture found in the
supplied `bot/nnue.rs`: shared 11,616-row feature transformer, 1,024 units per
perspective, side-to-move-first concatenation, two 48-unit hidden layers,
Quantmoid4, and a first-hidden-layer residual to the output. All header fields,
integer widths, scales, bias units and ordering match that Rust implementation.
The engine's public prediction is White-relative; the neural head is
side-to-move-relative.

## 1. Installation (Linux)

Extract this archive into your project root (or any working directory). Use
Python 3.10–3.12 with a compatible PyTorch release, preferably PyTorch 2.3+.
Keep these Python modules in the same directory.

```bash
cd gpu_nnue
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the **GPU build of PyTorch** using the command from the official
[PyTorch installation selector](https://pytorch.org/get-started/locally/).
Select Linux + Pip and the CUDA build appropriate for your NVIDIA driver,
or an applicable ROCm build for your supported AMD GPU. A CPU build works
for verification but is much slower. The package is not pinned to a
particular GPU runtime because your GPU and driver version were not supplied.

Check the installation:

```bash
python -c 'import torch; print(torch.__version__); print("GPU:", torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")'
```

On ROCm, PyTorch uses the `cuda` API name as well. If GPU is False,
fix the installation before using the following training commands.

## 2. Prepare the Lichess data

Use the **computer evaluation** export, not the PGN game database:
<https://database.lichess.org/#evals>.

The expected file is `lichess_db_eval.jsonl.zst`, with one JSON object per line
containing a FEN and a list of depth/node/PV evaluations. A plain JSONL file
with the same schema also works. You do not need to unzip the massive dump:
conversion streams the Zstandard archive one line at a time.

Start with a smaller cache to make sure everything works:

```bash
python tuner.py prepare \
  --input /path/to/lichess_db_eval.jsonl.zst \
  --output data-pilot \
  --positions 100000 \
  --validation-positions 5000 \
  --test-positions 5000 \
  --min-depth 16
```

Then create the main cache:

```bash
python tuner.py prepare \
  --input /path/to/lichess_db_eval.jsonl.zst \
  --output data-stockfish \
  --positions 1000000 \
  --validation-positions 25000 \
  --test-positions 25000 \
  --min-depth 16
```

Use a new output directory each time; existing caches are protected against
accidental overwrite. Preparation is CPU-based and can take a while.
The command stops when all three quotas are full. If the archive ends or
`--scan-limit` is hit first, the actual split sizes are reported (all splits
must be nonempty). No full decompressed copy is created.

### Import decisions

- Select the deepest available evaluation at **depth >= 16**, then prefer
  higher node count and fewer PVs on ties. Only its first/best PV score is used,
  not the average of several possible moves. Mate scores are excluded.
- Accept standard, valid, nonterminal boards. By default, in-check positions
  are excluded because the search score can differ dramatically from a static
  evaluation; `--include-check` keeps them for a broader benchmark.
- By default clamp labels to +/- 2,000 cp (like the Rust training limit).
  Use `--max-cp 1000` if intentionally targeting a narrower range, or
  `--extremes drop` to remove rather than clamp out-of-range labels. Those
  options change the benchmark; do not compare different caches' RMSE directly.
- Assume the standard Lichess labels are White-relative, and convert once to
  side-to-move-relative before training. If a different source is already
  side-to-move-relative, use `--score-perspective stm`. When using a new
  source, spot-check a Black-to-move FEN and its score before a long run.
- Encode exact mirrored king buckets, castling rights, own/opponent kings,
  and en-passant file using the same rules as Rust.
- Deduplicate canonical input feature sets, including equivalent
  color/rank-reflected positions. Deterministic hashing assigns them to
  train/validation/test (90/5/5). No identical model input appears across
  splits. Quotas cap the number collected per split; there can still be
  similar positions from the same game because this export has no game IDs.
- By default, take a qualifying prefix of the dataset, rather than claiming
  it is a uniform sample of the entire dump. If desired, choose a
  `--sample-rate 0.1` or similar to thin across a longer prefix. Use the
  **same cache** for all experiments.

The output files are memory-mapped fixed-length records (150 bytes per
position), plus a metadata file. One million train and 25k each validation/test
positions consume about 157.5 MB of disk in total, not counting the original
compressed Lichess download. The converter keeps a bounded set of accepted
hashes in RAM for deduplication; training does not load the whole cache into
RAM or VRAM.

## 3. Train on GPU

```bash
python tuner.py train \
  --data data-stockfish \
  --output models-v5 \
  --device cuda \
  --epochs 30 \
  --batch-size 1024 \
  --lr 0.001 \
  --loss huber \
  --huber-delta 200
```

For the pilot cache change `--data data-pilot --output models-pilot`.
The trainer uses AdamW (fused on CUDA), separate rates for the feature
transformer and dense head, gradient clipping, warmup and cosine decay,
feature-row embedding sums, and shuffled memory-mapped mini-batches. The
forward pass is quantization-aware from the first step; straight-through
gradients update full-precision master weights. It does not materialize the
huge active-feature-by-embedding tensor. For integer parity, the dense tail
uses full FP32 precision (no TF32 or mixed precision); the tiny output dot
uses FP64. This uses standard PyTorch operators, not custom CUDA kernels.
Full transformer fake quantization and AdamW still touch all 11.9M weights,
so exact throughput varies by GPU.

If you run out of GPU memory, try `--batch-size 512` or `256`. Increasing
to 2048/4096 is an optional speed experiment if VRAM allows it. `--device auto`
is the default and may fall back to CPU; `--device cuda` fails explicitly
if no GPU is available. `--shuffle-block 0` globally shuffles records (more
random I/O); the default shuffles 65,536-position blocks and rows within
each block. Do not benchmark using mixed data settings.

Each epoch reports training RMSE, validation RMSE/MAE/bias, expected-score
MSE and BCE, and RMSE across target magnitude bands. The core validation
metric is the rounded, quantized prediction in centipawns, not the floating
master weights. The validation target is derived from this cache's filtering
and clipping policy. Bias is in the side-to-move frame.

Output:

| File | Purpose |
|---|---|
| `nnue-best.bin` | Lowest held-out validation RMSE; **deploy this** |
| `nnue-latest.bin` | End-of-last-completed-epoch inference network |
| `last.pt` | Full PyTorch model + AdamW state to resume (roughly 145 MB) |
| `run.json` | Run configuration and cache identity |
| `metrics.jsonl` | Epoch-by-epoch metrics |

Each .bin is 11,996,762 bytes (~12 MB). Export writes temporary files then
atomically replaces each checkpoint. Early stopping uses validation RMSE
(default patience 8 epochs; stop once RMSE is below 100 cp). The initial
model is a candidate for best, too.

### Resume

If a run is interrupted after an epoch, use the same command/options and
append `--resume`. It resumes from `last.pt` and the saved optimizer and
schedule step. An interrupted partial epoch is not saved; it starts again on resume.
The same dataset and schedule settings are required; only resume files
produced by your own trainer.

### Use your current NNUE as a starting point

```bash
python tuner.py train --data data-stockfish --output models-finetune \
  --device cuda --epochs 30 --batch-size 1024 --lr 0.0005 \
  --init-bin /path/to/nnue-best.bin
```

This **imports an existing V5 Rust network into float master weights**, but
starts a new optimizer. V3/V4/changed-width models are not accepted. Since
your existing model was trained against a different teacher and possibly
a different score scale, compare a scratch run and a warm-start run on the
same validation cache.

### RMSE fine-tuning

After Huber training, you can experiment with an MSE objective:

```bash
python tuner.py train --data data-stockfish --output models-mse \
  --device cuda --epochs 10 --batch-size 1024 --lr 0.0002 \
  --loss mse --init-bin models-v5/nnue-best.bin
```

Huber is robust to tactical outliers; MSE directly optimizes squared CP
error. `--loss bce` uses the previous expected-score objective instead.
Select checkpoints by validation RMSE; separately test playing strength.

For an intentional overfit/gradient sanity check before a large run:

```bash
python tuner.py train --data data-pilot --output overfit-check \
  --device cuda --overfit 1024 --epochs 100 --batch-size 128 \
  --lr 0.001 --loss mse --target-rmse 20 --patience 0
```

This trains and evaluates on the same first 1,024 records. Its accuracy is
**not** comparable to held-out validation. The exported networks are named
`diagnostic-best.bin` and `diagnostic-latest.bin`.

## 4. Validate the final export and deploy

```bash
python tuner.py validate --data data-stockfish \
  --model models-v5/nnue-best.bin --split test --device cuda
```

Use the test split only after selecting the final model. The previous 352.2 cp
result used a different teacher and target distribution. It cannot be
directly compared to the new Stockfish RMSE.

Inspect a single position:

```bash
python tuner.py predict --model models-v5/nnue-best.bin --device cuda \
  --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
```

The command compares PyTorch to an independent NumPy integer reference, and
prints both side-to-move and White-relative scores.

Copy the chosen best model to wherever your Rust engine reads its V5
network (for example, `nnue.bin`). Make a backup of your old network first.
Your existing `NNuE::load` and accumulator inference API require **no changes**.

Optional Rust parity verifier: copy `verify_nnue.rs` to your project's
`src/tuner.rs` (back up the existing self-play tuner first, or name it
another binary and adjust Cargo.toml and the module path). Then run from
your project root:

```bash
cargo run --release --bin tuner -- /path/to/nnue-best.bin \
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
```

The three tab-separated columns are White cp, STM cp, FEN. Compare them
against the Python `predict` result. If your project has a different source
layout, adjust the verifier's `#[path = "bot/nnue.rs"]`.

## 5. Tests and limitations

```bash
python -m unittest -v test_pipeline
# Optional: binary built from the supplied verifier against your nnue.rs
RUST_VERIFY=/absolute/path/to/tuner python -m unittest -v test_pipeline
```

Verification performed during development:
- All six CPU tests passed on Python 3.12 / PyTorch 2.9.1+cpu.
- Exact Rust/PyTorch/NumPy score parity on 109 FENs, including Black to
  move, castling rights, legal and pinned en passant, promotion-ready
  pawns, and random legal boards. Rust used the supplied unmodified
  `nnue.rs` compiled with chess 3.2.0.
- Read/export byte-for-byte checkpoint round trip, full Quantmoid4 domain,
  gradients and padding, compressed JSONL ingestion, duplicate isolation,
  two-epoch training and checkpoint/resume/validation smoke test passed.

The smoke test uses small synthetic labels, not the actual Lichess dataset.
No GPU was accessible here, so CUDA/ROCm execution and throughput have not
been measured. Start with the pilot or overfit run on your machine. A
static evaluator is learning search-dependent scores from multiple versions
of Stockfish; label depth, position selection, architecture and optimizer
all affect attainable RMSE. Sub-100 cp on the full chosen distribution is
a goal, not a guaranteed result, and lower RMSE is not a guarantee of Elo.

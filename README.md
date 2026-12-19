# ChessBot

A Rust chess engine with a smart parameter tuner, built using the [`chess`](https://crates.io/crates/chess) crate.

## Overview

ChessBot is a complete chess engine implementation in Rust that features:

- **Minimax with Alpha-Beta Pruning**: Efficient search algorithm for move selection
- **Legal Move Reduction (LMR)**: Optimizes search by reducing work on low-value moves
- **Transposition Table**: Stores previously evaluated positions to avoid redundant computation
- **Opening Book**: Pre-computed opening lines for fast early-game play
- **Position Evaluation**: Material and positional evaluation with piece-square tables, phase weights, and special bonuses
- **Smart Parameter Tuner**: Uses SPSA (Simultaneous Perturbation Stochastic Approximation) to optimize engine parameters

## Project Structure

```
ChessBot/
├── src/
│   ├── bot.rs           # Core chess engine implementation
│   ├── cli.rs           # Interactive command-line interface
│   └── tuner.rs         # Parameter tuning system
├── tuned_bot_constants.rs    # Generated: Runtime search parameters
├── tuned_eval_constants.rs   # Generated: Evaluation function constants
├── Cargo.toml            # Rust project configuration
└── Cargo.lock             # Dependency lock file
```

## Building

### Prerequisites

- Rust 2024 edition or later
- A modern compiler with support for the latest Rust features

### Build Commands

```bash
# Build release binaries (recommended for performance)
cargo build --release

# Build debug binaries
cargo build

# Run tests
cargo test
```

## Running

### ChessBot CLI

The interactive command-line interface allows you to play against the bot or evaluate positions:

```bash
cargo run --release --bin cli
```

**Available Commands:**

| Command | Description |
|---------|-------------|
| `help` | Display available commands |
| `quit` | Exit the program |
| `timelimit <seconds>` | Set search time limit (e.g., `1`) |
| `eval <depth>` | Evaluate position at specified depth (e.g., `3`) |
| `bot` | Make a move against the bot |
| `move <uci-move>` | Execute a specific UCI move (e.g., `e2e4`) |

**Example Session:**

```bash
> help
Available commands: help, quit, timelimit, eval, bot, move

> timelimit 1
Timelelimit set to 1 seconds.

> eval 3
Evaluation at depth 3: 450cp or 4.5p (positive favors White, negative favors Black).

> bot
> move e2e4
```

### Parameter Tuner

The tuner uses SPSA optimization to automatically adjust engine parameters for improved performance:

```bash
cargo run --release --bin tuner
```

**What it does:**

- Plays paired games against itself with randomized opening seeds
- Tunes material values, evaluation bonuses, and search heuristics
- Optimizes 768 Piece-Square Table (PST) entries for each piece type
- Adjusts phase weights, move ordering, extensions, and LMR parameters
- Generates `tuned_bot_constants.rs` and `tuned_eval_constants.rs` with optimized values

### Engine Tournament

Play `versions/v1` against another UCI-compatible engine binary in `versions/`:

```bash
cargo run --release --bin tournament
```

Set `OPPONENT_VERSION` in `src/tournament.rs` to the opponent's filename. The
tournament plays two games with colors swapped and reports `v1`'s win/draw/loss
counts and percentages. Each move uses the configured `MOVE_TIME_MS` limit.

**Tuning Parameters:**

| Parameter | Description | Default |
|-----------|-------------|---------|
| `MAX_ITERATIONS` | Number of SPSA update steps | 32 |
| `GAMES_PER_TRIAL` | Paired opening seeds per trial | 4 |
| `FINAL_VALIDATION_GAMES` | Games for final validation | 24 |
| `SPSA_A` | Learning rate | 0.30 |
| `SPSA_C` | Exploration constant | 0.10 |
| `SEARCH_TIMELIMIT_MS` | Search time per move | 20ms |

## Technical Details

### Core Components

#### Bot (`src/bot.rs`)

The core chess engine with the following features:

- **Search**: Minimax with alpha-beta pruning and iterative deepening
- **Evaluation**: Material + positional evaluation using PST tables
- **Move Ordering**: Opening book bonus, capture priority, and LMR
- **Transposition Table**: Hash-based storage for previously visited positions (64K entries)

#### Evaluation (`src/bot/eval.rs`)

Positional evaluation function with:

- Piece values: Pawn (95), Knight (280), Bishop (350), Rook (555), Queen (903), King (1492)
- Phase weights for middlegame/endgame balance
- Special bonuses: doubled pawn penalty, isolated pawn penalty, open/semi-open file bonuses
- Piece-square tables for endgame and middlegame positions

#### Tuner (`src/tuner.rs`)

SPSA-based parameter optimizer that:

1. Plays paired games with randomized openings
2. Computes noisy gradients for each parameter
3. Updates parameters using SPSA formula
4. Validates improvements over baseline
5. Generates updated constant files

### Search Algorithm

The engine uses a standard minimax search with the following optimizations:

```
Search Depth: 1-100 plies (half-moves)
Time Limit: Configurable via CLI or tuner
Nodes Searched: Varies by depth and position complexity
```

**Key Heuristics:**

- **LMR**: Legal Move Reduction reduces search on low-value moves
- **Extensions**: Special handling for captures, checks, promotions, and seventh rank
- **TT Move Depth Multiplier**: Boosts quality of stored TT entries
- **Opening Book Bonus**: Prioritizes known opening lines

## Dependencies

- `chess` v3.2 - Rust chess library providing Board, MoveGen, and ChessMove types

## License

See the LICENSE file in the project root or asyncLio-bot directory.

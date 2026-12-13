# AGENTS.md

## Overview

This document provides guidance for AI agents (including LLMs, coding assistants, and automated tools) working with ChessBot. It covers code structure, common patterns, optimization strategies, and best practices for modifying or extending the engine.

---

## Code Structure

### Core Files

| File | Purpose | Key Components |
|------|---------|----------------|
| `src/bot.rs` | Main chess engine | Search algorithm, evaluation, move generation |
| `src/bot/eval.rs` | Evaluation function | Piece-square tables, material values, phase weights |
| `src/bot/opening_book.rs` | Opening book | Pre-computed opening lines |
| `src/tuner.rs` | Parameter tuner | SPSA optimizer, paired games |
| `src/cli.rs` | CLI interface | Interactive command-line bot |

### Key Modules in `bot.rs`

```rust
// Core search implementation
pub struct ChessBot {
    pub board: Board,
    // ... other fields
}

impl ChessBot {
    pub fn search_moves(&mut self, board: Board, time_limit_ms: u32) -> ChessMove;
    pub fn search_best_move_with_info(
        &mut self, 
        board: Board, 
        depth: u16,
        progress_callback: impl FnMut(u16) -> bool
    ) -> ChessMove;
    // ... additional methods
}

// Search parameters (tuned via tuner.rs)
pub struct BotParams {
    pub max_depth_extensions: u8,
    pub opening_book_move_bonus: i16,
    pub transposition_table_size: usize,
    // ... 12+ other parameters
}
```

### Key Modules in `eval.rs`

```rust
// Material values (tuned by SPSA)
const PAWN_VALUE: i32 = 95;
const KNIGHT_VALUE: i32 = 280;
const BISHOP_VALUE: i32 = 350;
const ROOK_VALUE: i32 = 555;
const QUEEN_VALUE: i32 = 903;
const KING_MVVLVA_VALUE: i32 = 1492;

// Piece-square tables (768 entries per piece type)
const PAWN_END_PST: [i32; 64];
const KNIGHT_MIDDLE_PST: [i32; 64];
// ... for each piece and phase combination

// Special bonuses
const BISHOP_PAIR_BONUS: i32 = 0;
const DOUBLED_PAWN_PENALTY: i32 = 18;
const ISOLATED_PAWN_PENALTY: i32 = 8;
```

---

## Common Patterns

### Creating a ChessBot Instance

```rust
use bot::{ChessBot, create_chess_bot};
use chess::Board;

// Create default bot with tuned parameters
let mut bot = create_chess_bot();

// Or create with custom parameters
let params = BotParams { /* ... */ };
let mut bot = ChessBot::new(params);
```

### Making a Move Against the Bot

```rust
use chess::{Board, ChessMove};

// Create initial position
let board: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();

// Make a move against the bot (with time limit)
let best_move = bot.search_moves(board, 100); // 100ms time limit
```

### Evaluating a Position

```rust
use chess::Board;

let board: Board = "rnbqkbnr/pppppppp/8/8/4P3/5Q2/5PP1/RNBQKBNR b KQkq - 0 1".parse().unwrap();

// Evaluate at specific depth
let score_cp = bot.search(board, 3); // returns centipawns
let score_p: f32 = (score_cp as f32) / 100.0;
println!("Evaluation: {}p", score_p);
```

### Using the CLI

```bash
# Interactive mode
cargo run --release --bin cli

# Commands:
#   help      - Show available commands
#   quit      - Exit program
#   timelimit <seconds> - Set search time limit
#   eval <depth> - Evaluate position at depth
#   bot       - Make a move against the bot
#   move <uci-move> - Execute specific UCI move (e.g., e2e4)
```

---

## AI Agent-Specific Tips

### Understanding Search Parameters

When modifying search behavior, understand these key parameters:

| Parameter | Impact | Typical Range |
|-----------|--------|---------------|
| `max_depth_extensions` | How many extra nodes searched at max depth | 0-3 |
| `lmr_divisor` | LMR aggressiveness (smaller = more aggressive) | 16-64 |
| `transposition_table_size` | The amount of entries found in the transposition table | 16K-64K |
| `opening_book_move_bonus` | Opening move priority boost | 0-255 |

**Tip**: LMR (Legal Move Reduction) is the most impactful parameter for performance. Reducing it by ~30% can improve speed with minimal quality loss.

### Understanding Evaluation Parameters

Material and positional values directly affect game outcomes:

| Parameter | Impact | Typical Range |
|-----------|--------|---------------|
| `PAWN_VALUE` | Pawn worth in centipawns | 80-120 |
| `KNIGHT_VALUE` | Knight vs Bishop trade value | 260-320 |
| `BISHOP_VALUE` | Bishop vs Knight trade value | 320-400 |
| `ROOK_VALUE` | Rook worth | 500-600 |
| `QUEEN_VALUE` | Queen worth | 850-950 |

**Tip**: Small changes (±10cp) to piece values can shift engine preference in close positions.

### Piece-Square Table (PST) Tuning

PST entries determine positional evaluation. There are 768 entries per piece type:

- **Pawn PST**: 64 entries for endgame/middlegame
- **Knight/Bishop PST**: Separate tables for endgame and middlegame
- **King PST**: Endgame and middlegame phases

**Tip**: Focus tuning on high-value squares (center, open files) first. Edge cases (corner pawns, back-rank mates) are less impactful.

### SPSA Tuning Process

The tuner uses Simultaneous Perturbation Stochastic Approximation:

```rust
// Pseudocode for understanding the algorithm
for iteration in 1..MAX_ITERATIONS {
    // 1. Sample random directions for each parameter
    let delta = sample_directions();
    
    // 2. Play paired games with perturbed parameters
    let score_plus = evaluate_with_params(params + delta);
    let score_minus = evaluate_with_params(params - delta);
    
    // 3. Compute noisy gradient estimate
    let gradient = (score_plus - score_minus) / 2;
    
    // 4. Clip gradient to prevent outliers
    let gradient = fmin(fmax(gradient, -GRADIENT_CLIP), GRADIENT_CLIP);
    
    // 5. Update parameters using SPSA formula
    params += a * (gradient / v);
}
```

**Key Constants:**

| Constant | Value | Purpose |
|----------|-------|---------|
| `SPSA_A` | 0.30 | Learning rate |
| `SPSA_C` | 0.10 | Exploration constant |
| `GRADIENT_CLIP` | 4.0 | Prevent gradient outliers |
| `NO_IMPROVEMENT_PATIENCE` | 16 | Stop if no improvement for 16 iterations |

### Debugging Common Issues

#### Issue: Engine returns default move

**Symptom**: `search_moves()` returns `ChessMove::default()` (e.g., e1e1)

**Cause**: No legal moves found or search failed

**Debug Steps**:
```rust
// Check if board has legal moves
let legal_moves = MoveGen::new_legal(&board);
assert!(!legal_moves.is_empty());

// Verify bot state
println!("Board: {}", bot.board);
println!("Nodes searched: {}", bot.last_search_stats().nodes_searched);
```

#### Issue: Evaluation scores are inconsistent

**Symptom**: Same position yields different scores across runs

**Cause**: Randomized opening seeds in tuner, or non-deterministic evaluation

**Debug Steps**:
```rust
// Set fixed random seed for reproducibility
use tuner::RANDOM_SEED;
let seed = RANDOM_SEED;

// Verify board hash is consistent
let board_hash = board.get_hash();
println!("Board hash: 0x{:x}", board_hash);
```

#### Issue: Tuner takes too long

**Symptom**: Tuning run exceeds time limit

**Cause**: Too many iterations or games per trial

**Optimization**:
```rust
// Reduce iterations (default: 32)
pub const MAX_ITERATIONS: usize = 16; // Try 8-16 first

// Reduce games per trial (default: 4)
pub const GAMES_PER_TRIAL: usize = 2; // Try 2-4 first

// Increase search timelimit for better quality
pub const SEARCH_TIMELIMIT_MS: u32 = 50; // Try 20-100ms
```

---

## Modifying the Engine

### Adding New Features

#### Example: Add a New Search Optimization

1. **Define the optimization** in `src/bot.rs`:
   ```rust
   pub struct ChessBot {
       // ... existing fields
       pub new_optimization_enabled: bool,
   }
   
   impl ChessBot {
       fn search_core(&mut self, depth: u16, alpha: i32, beta: i32) -> i32 {
           // ... existing code
           
           if self.new_optimization_enabled {
               // New optimization logic here
           }
           
           // ... rest of search
       }
   }
   ```

2. **Add tunable parameter** in `src/bot.rs`:
   ```rust
   const NEW_OPT_ENABLED: u8 = 1;
   
   impl Default for BotParams {
       fn default() -> Self {
           Self {
               // ... existing fields
               new_optimization_enabled: NEW_OPT_ENABLED,
           }
       }
   }
   ```

3. **Tune the parameter** in `src/tuner.rs`:
   ```rust
   ParameterSpec::new(
       "new_optimization_enabled",
       1.0,
       0.0,
       2.0,
       false, // not integer
   )
   ```

#### Example: Add New Evaluation Term

1. **Add constant** in `src/bot/eval.rs`:
   ```rust
   const NEW_FEATURE_VALUE: i32 = 0;
   
   // Piece-square table for new feature
   const NEW_PST: [i32; 64];
   ```

2. **Use the constant** in evaluation function:
   ```rust
   fn evaluate(&self, board: &Board) -> i32 {
       let mut score = material_value(board);
       
       // Add new feature evaluation
       score += new_feature_evaluation(board);
       
       return score;
   }
   
   fn new_feature_evaluation(board: &Board) -> i32 {
       // Implementation of new feature
   }
   ```

3. **Tune the value** in `src/tuner.rs`:
   ```rust
   ParameterSpec::new(
       "new_feature_value",
       0.0,
       -100.0,
       100.0,
       true, // integer
   )
   ```

### Extending the CLI

#### Example: Add New Command

1. **Add command handler** in `src/cli.rs`:
   ```rust
   match command {
       "newcommand" => {
           if !argument.is_empty() {
               println!("Usage: newcommand");
               continue;
           }
           
           // Implement new command logic
           execute_new_command();
       }
       // ... existing commands
   }
   
   fn execute_new_command() {
       // Command implementation
   }
   ```

2. **Add help text** in `print_help()` function:
   ```rust
   println!("Available commands:");
   println!("  help      - Show available commands");
   println!("  quit      - Exit program");
   println!("  timelimit <seconds> - Set search time limit");
   println!("  eval <depth> - Evaluate position at depth");
   println!("  bot       - Make a move against the bot");
   println!("  move <uci-move> - Execute specific UCI move");
   println!("  newcommand - Execute new command"); // Add here
   ```

---

## Testing Guidelines

### Writing Unit Tests

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use chess::Board;
    
    #[test]
    fn test_search_returns_legal_move() {
        let board: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();
        let mut bot = create_chess_bot();
        
        let best_move = bot.search_moves(board, 100);
        
        // Verify move is legal
        assert!(MoveGen::new_legal(&board).any(|m| m == best_move));
    }
    
    #[test]
    fn test_evaluation_positive_for_white() {
        let board: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();
        let mut bot = create_chess_bot();
        
        let score_cp = bot.search(board, 3);
        assert!(score_cp > 0); // White has full material advantage
    }
}
```

### Writing Integration Tests

```rust
#[cfg(test)]
mod integration_tests {
    use super::*;
    
    #[test]
    fn test_full_game_play() {
        let mut board = Board::default();
        let mut bot = create_chess_bot();
        
        // Play a few moves against the bot
        for _ in 0..10 {
            let legal_moves = MoveGen::new_legal(&board);
            assert!(!legal_moves.is_empty());
            
            let best_move = bot.search_moves(board, 100);
            board.push(best_move);
        }
        
        // Verify game progressed
        assert!(board.get_full_fen().contains("w"));
    }
}
```

### Test Coverage Guidelines

- **Search**: At least one test per search method (e.g., `search_moves`, `search_best_move_with_info`)
- **Evaluation**: Tests for material evaluation, special piece handling, phase weights
- **Tuner**: Tests for SPSA convergence, gradient clipping, parameter bounds
- **CLI**: Tests for all commands and error handling

---

## Performance Optimization Tips

### Search Speed

1. **Reduce LMR divisor** (e.g., from 42 to 30) - ~20% speedup, minimal quality loss
2. **Increase TT size** if memory allows (e.g., from 64K to 128K)
3. **Disable depth extensions** for faster search (set to 0)
4. **Reduce opening book bonus** if it slows move ordering

### Evaluation Speed

1. **Simplify PST tables** - Remove unused piece/phase combinations
2. **Cache material value calculation** - Avoid repeated calculations
3. **Use bitboards** instead of square arrays for position representation

### Memory Usage

1. **Reduce TT size** if memory is constrained
2. **Disable opening book** for very low-memory environments
3. **Optimize board representation** (e.g., use bitboards)

---

## Common Pitfalls to Avoid

### ❌ Don't Modify Constants Without Regeneration

When changing parameters in `tuner.rs`, you must regenerate the constant files:

```bash
# Run tuner to generate updated constants
cargo run --release --bin tuner

# Files generated:
# - tuned_bot_constants.rs (search parameters)
# - tuned_eval_constants.rs (evaluation constants)
```

### ❌ Don't Forget to Update `BotParams::default()`

Any new parameter must be added to both:
1. `BotParams` struct in `src/bot.rs`
2. `Default` implementation for `BotParams`
3. `ParameterSpec` in `src/tuner.rs`

### ❌ Don't Ignore Board State Validation

Always verify the board state before making moves or evaluating positions:

```rust
// Good: Validate board state
let legal_moves = MoveGen::new_legal(&board);
assert!(!legal_moves.is_empty(), "No legal moves found");

// Bad: Assume valid state
let best_move = bot.search_moves(board, 100); // May panic or return default
```

### ❌ Don't Hardcode Magic Numbers

Use named constants for all magic numbers:

```rust
// Good
const SEARCH_TIME_MS: u32 = 100;

// Bad
let time_limit = 100; // What is 100?
```

---

## Debugging Tools

### Print Board State

```rust
use chess::Board;

let board: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();
println!("FEN: {}", board.get_full_fen());
```

### Print Search Statistics

```rust
let stats = bot.last_search_stats();
println!("Nodes searched: {}", stats.nodes_searched);
println!("Depth completed: {}", stats.completed_depth);
```

### Profile Search Performance

```rust
use std::time::Instant;

let start = Instant::now();
let best_move = bot.search_moves(board, 100);
let duration = start.elapsed();

println!("Search took {:.2?}", duration);
```

---

## References

- [Chess Engine Design](https://www.chessprogramming.org/Main_Page) - Comprehensive chess engine design patterns
- [SPSA Algorithm](https://en.wikipedia.org/wiki/Simultaneous_perturbation_stochastic_approximation) - Tuner algorithm details
- [Rust Chess Crate](https://docs.rs/chess/) - Library documentation

---

## Contact & Support

For issues or questions about ChessBot:

1. Check this document first
2. Review existing tests for usage patterns
3. Examine `tuner.rs` for tuning parameters
4. Read `src/bot.rs` for search implementation details

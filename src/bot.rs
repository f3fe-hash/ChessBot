pub mod eval;
use chess::{Board, BoardStatus, CacheTable, Color, EMPTY, MoveGen};
use std::i32;
use eval::evaluate;

pub const MIN_EVAL: i32 = i32::MIN;
pub const MAX_EVAL: i32 = i32::MAX;

pub const MATE_EVAL_WHITE: i32 = 100000;
pub const MATE_EVAL_BLACK: i32 = -100000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum TTBound {
    NONE,
    EXACT,
    LOWER,
    UPPER,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TranspositionTableEntry {
    eval: i32,
    depth: u8,
    bound: TTBound,
}

pub struct ChessBot {
    transposition_table: CacheTable<TranspositionTableEntry>,
}

pub fn create_chess_bot() -> ChessBot {
    let tt: CacheTable<TranspositionTableEntry> = CacheTable::new(
        16384,
        TranspositionTableEntry {
            eval: 0,
            depth: 0,
            bound: TTBound::NONE,
        },
    );

    ChessBot {
        transposition_table: tt,
    }
}



impl ChessBot {
    fn search_core(&mut self, board: Board, depth: u8, mut alpha: i32, mut beta: i32) -> i32 {
        let alpha_original = alpha;
        let beta_original = beta;
        let zobrist = board.get_hash();
        let tt_entry: Option<TranspositionTableEntry> = self.transposition_table.get(zobrist);

        if let Some(tt_entry) = tt_entry {
            // Already evaluated this position.
            if tt_entry.depth >= depth {
                match tt_entry.bound {
                    TTBound::EXACT => {
                        return tt_entry.eval;
                    }

                    TTBound::LOWER => {
                        alpha = alpha.max(tt_entry.eval);
                    }

                    TTBound::UPPER => {
                        beta = beta.min(tt_entry.eval);
                    }

                    TTBound::NONE => {}
                }

                if alpha >= beta {
                    return tt_entry.eval;
                }
            }
        }

        let board_color: Color = board.side_to_move();
        let status: BoardStatus = board.status();

        // End of game.
        if status == BoardStatus::Checkmate {
            if board_color == Color::White {
                // White is checkmated, so black has won.
                return MATE_EVAL_BLACK - depth as i32;
            } else {
                // Black is checkmated, so white has won.
                return MATE_EVAL_WHITE + depth as i32;
            }
        } else if status == BoardStatus::Stalemate {
            // Stalemate
            return 0;
        }

        if depth == 0 {
            // Leaf node. Evaluate position.
            return evaluate(board);
        }

        let mut moves: MoveGen = MoveGen::new_legal(&board);

        // Best evaluation from all of the child nodes.
        let mut best_eval: i32 = 0;
        if board_color == Color::White {
            best_eval = MIN_EVAL;
        } else {
            best_eval = MAX_EVAL;
        }

        let mut result_board: Board = Board::default();
        moves.set_iterator_mask(!EMPTY); // Look for all of the moves.

        // Iterate through all child positions.
        for legal_move in &mut moves {
            // Search the child-node
            board.make_move(legal_move, &mut result_board);
            let eval: i32 = Self::search_core(self, result_board, depth - 1, alpha, beta);
            // `result_board` is trashed.

            // Update the best evaluation.
            match board_color {
                Color::Black => {
                    // The lower the eval, the better the position is for black.
                    if eval < best_eval {
                        best_eval = eval;
                    }

                    if eval < beta {
                        beta = eval;
                    }
                }
                Color::White => {
                    // The higher the eval, the better the position is for white.
                    if eval > best_eval {
                        best_eval = eval;
                    }

                    if eval > alpha {
                        alpha = eval;
                    }
                }
            }

            if alpha >= beta {
                break;
            }
        }

        let bound = if best_eval <= alpha_original {
            TTBound::UPPER
        } else if best_eval >= beta_original {
            TTBound::LOWER
        } else {
            TTBound::EXACT
        };

        if tt_entry.map_or(true, |entry| entry.depth <= depth) {
            self.transposition_table.add(
                zobrist,
                TranspositionTableEntry {
                    eval: best_eval,
                    depth,
                    bound,
                },
            );
        }

        return best_eval;
    }

    pub fn search(&mut self, board: Board, depth: u8) -> i32 {
        return Self::search_core(self, board, depth, MIN_EVAL, MAX_EVAL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_forced_mate_in_supplied_position() {
        let board: Board = "8/8/8/8/5R2/6K1/8/6k1 w - - 0 1".parse().unwrap();
        let mut bot = create_chess_bot();

        assert!(bot.search(board, 5) >= MATE_EVAL_WHITE);
    }

    #[test]
    fn stores_exact_entry_for_new_position() {
        let board = Board::default();
        let mut bot = create_chess_bot();

        bot.search_core(board, 1, MIN_EVAL, MAX_EVAL);

        let entry = bot.transposition_table.get(board.get_hash()).unwrap();
        assert_eq!(entry.depth, 1);
        assert_eq!(entry.bound, TTBound::EXACT);
    }

    #[test]
    fn stores_bounds_for_cutoff_and_fail_low() {
        let board = Board::default();
        let mut bot = create_chess_bot();

        bot.search_core(board, 1, MIN_EVAL, -1);
        assert_eq!(
            bot.transposition_table.get(board.get_hash()).unwrap().bound,
            TTBound::LOWER
        );

        bot.search_core(board, 1, 1, MAX_EVAL);
        assert_eq!(
            bot.transposition_table.get(board.get_hash()).unwrap().bound,
            TTBound::UPPER
        );
    }

    #[test]
    fn cached_bounds_tighten_the_window_and_cut_off() {
        let board = Board::default();
        let mut bot = create_chess_bot();
        let entry = TranspositionTableEntry {
            eval: 100,
            depth: 1,
            bound: TTBound::LOWER,
        };
        bot.transposition_table.add(board.get_hash(), entry);

        assert_eq!(bot.search_core(board, 1, -50, 50), 100);
    }
}

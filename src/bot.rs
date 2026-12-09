pub mod eval;
use chess::{Board, BoardStatus, CacheTable, ChessMove, Color, EMPTY, MoveGen};
use eval::{MATE_EVAL_BLACK, MATE_EVAL_WHITE, MATE_SCORE_THRESHOLD, MAX_EVAL, MIN_EVAL};
use std::cmp::Ordering;
use std::time::{Duration, Instant};

fn score_to_tt(score: i32, ply: u16) -> i32 {
    if score >= MATE_SCORE_THRESHOLD {
        score + ply as i32
    } else if score <= -MATE_SCORE_THRESHOLD {
        score - ply as i32
    } else {
        score
    }
}

fn score_from_tt(score: i32, ply: u16) -> i32 {
    if score >= MATE_SCORE_THRESHOLD {
        score - ply as i32
    } else if score <= -MATE_SCORE_THRESHOLD {
        score + ply as i32
    } else {
        score
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum TTBound {
    None,
    Exact,
    Lower,
    Upper,
}

const MAX_DEPTH_EXTENSIONS: u8 = 2;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SearchStats {
    pub completed_depth: u8,
    pub nodes_searched: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchInfo {
    pub depth: u8,
    pub score: i32,
    pub nodes_searched: u64,
    pub best_move: ChessMove,
    pub pv: Vec<ChessMove>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TranspositionTableEntry {
    eval: i32,
    eval_depth: u8,
    bound: TTBound,

    move_depth: u8,
    best_move: ChessMove,
}

pub struct ChessBot {
    transposition_table: CacheTable<TranspositionTableEntry>,
    board: Board,
    game_history: Vec<u64>,
    last_search_stats: SearchStats,
}

pub fn create_chess_bot() -> ChessBot {
    let tt: CacheTable<TranspositionTableEntry> = CacheTable::new(
        32768,
        TranspositionTableEntry {
            eval: 0,
            eval_depth: 0,
            bound: TTBound::None,
            move_depth: 0,
            best_move: ChessMove::default(),
        },
    );

    ChessBot {
        transposition_table: tt,
        board: Board::default(),
        game_history: Vec::new(),
        last_search_stats: SearchStats::default(),
    }
}

impl ChessBot {
    fn eval_move(&self, move1: &ChessMove) -> i16 {
        let captured: Option<chess::Piece> = self.board.piece_on(move1.get_dest());
        let moved: Option<chess::Piece> = self.board.piece_on(move1.get_source());

        // MVV-LVA
        let capture_score: i16 = eval::get_piece_value(captured, true);
        let moved_score: i16 = eval::get_piece_value(moved, true);
        let mvv_lva_score = capture_score * 3 - moved_score;

        // TT
        let mut tt_score: i16 = 0;
        let hash: u64 = self.board.get_hash();
        let entry: Option<TranspositionTableEntry> = self.transposition_table.get(hash);
        if let Some(entry) = entry
            && entry.best_move == *move1
        {
            tt_score = 200 * entry.move_depth as i16;
        }

        mvv_lva_score + tt_score
    }

    fn compare_moves(&self, move1: &ChessMove, move2: &ChessMove) -> Ordering {
        let eval1: i16 = self.eval_move(move1);
        let eval2: i16 = self.eval_move(move2);

        if eval1 == eval2 {
            Ordering::Equal
        } else if eval1 < eval2 {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    }

    fn sort_moves(&self, mut moves: Vec<ChessMove>) -> Vec<ChessMove> {
        moves.sort_unstable_by(|move1: &ChessMove, move2: &ChessMove| {
            self.compare_moves(move2, move1)
        });
        moves
    }

    fn depth_extension(board: Board, move1: ChessMove) -> i8 {
        let mut extension = 0;

        // Promotions are complicated, search deeper.
        if move1.get_promotion().is_some() {
            extension += 2;
        }

        // Extend checks.
        let mut child_board = Board::default();
        board.make_move(move1, &mut child_board);
        if child_board.checkers().popcnt() > 0 {
            extension += 1;
        }

        // Reduce quiet moves; quiescence search handles forcing captures.
        if board.piece_on(move1.get_dest()).is_none()
            && board.en_passant() != Some(move1.get_dest())
        {
            extension -= 1;
        }

        extension
    }

    fn search_core(
        &mut self,
        depth: u8,
        alpha: i32,
        beta: i32,
        ply: u16,
        extensions_left: u8,
    ) -> i32 {
        let mut nodes_searched = 0;
        let mut repetitions_found = 0;
        let mut history = self.search_history();
        Self::search_core_until(
            self,
            depth,
            alpha,
            beta,
            ply,
            extensions_left,
            None,
            &mut nodes_searched,
            &mut history,
            &mut repetitions_found,
        )
        .expect("an unlimited search cannot time out")
    }

    fn search_history(&self) -> Vec<u64> {
        let mut history = self.game_history.clone();
        let current_hash = self.board.get_hash();
        if history.last() != Some(&current_hash) {
            history.clear();
            history.push(current_hash);
        }
        history
    }

    fn search_core_until(
        &mut self,
        depth: u8,
        mut alpha: i32,
        mut beta: i32,
        ply: u16,
        extensions_left: u8,
        deadline: Option<Instant>,
        nodes_searched: &mut u64,
        history: &mut Vec<u64>,
        repetitions_found: &mut u64,
    ) -> Option<i32> {
        *nodes_searched += 1;
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return None;
        }

        let alpha_original = alpha;
        let beta_original = beta;
        let zobrist = self.board.get_hash();
        if history.iter().filter(|&&hash| hash == zobrist).count() >= 3 {
            *repetitions_found += 1;
            return Some(0);
        }

        let tt_entry: Option<TranspositionTableEntry> = self.transposition_table.get(zobrist);

        if let Some(tt_entry) = tt_entry {
            // Already evaluated this position.
            if tt_entry.eval_depth >= depth {
                let eval = score_from_tt(tt_entry.eval, ply);
                match tt_entry.bound {
                    TTBound::Exact => {
                        return Some(eval);
                    }

                    TTBound::Lower => {
                        alpha = alpha.max(eval);
                    }

                    TTBound::Upper => {
                        beta = beta.min(eval);
                    }

                    TTBound::None => {}
                }

                if alpha >= beta {
                    return Some(eval);
                }
            }
        }

        let board_color: Color = self.board.side_to_move();
        let status: BoardStatus = self.board.status();

        // End of game.
        if status == BoardStatus::Checkmate {
            if board_color == Color::White {
                // White is checkmated, so black has won.
                return Some(MATE_EVAL_BLACK + ply as i32);
            } else {
                // Black is checkmated, so white has won.
                return Some(MATE_EVAL_WHITE - ply as i32);
            }
        } else if status == BoardStatus::Stalemate {
            // Stalemate
            return Some(0);
        }

        if depth == 0 {
            // Extend forcing captures and check evasions past the nominal leaf.
            return eval::quiescence_search_until_with_window(
                self.board,
                alpha,
                beta,
                ply,
                deadline,
                nodes_searched,
            );
        }

        let mut moves: MoveGen = MoveGen::new_legal(&self.board);

        // Best evaluation from all of the child nodes.
        let mut best_eval = if board_color == Color::White {
            MIN_EVAL
        } else {
            MAX_EVAL
        };
        let mut best_move = ChessMove::default();

        moves.set_iterator_mask(!EMPTY); // Look for all of the moves.
        let mut moves: Vec<ChessMove> = moves.collect();
        moves = self.sort_moves(moves); // Sort moves for more efficient alpha-beta pruning.

        let repetitions_before_children = *repetitions_found;

        // Iterate through all child positions.
        for legal_move in moves {
            // Search the child-node
            let original: Board = self.board;
            let extension = Self::depth_extension(original, legal_move);
            let extension = extension.min(extensions_left as i8);
            let extensions_used = extension.max(0) as u8;
            let mut child_board = Board::default();
            self.board.make_move(legal_move, &mut child_board);
            self.board = child_board;
            history.push(child_board.get_hash());

            let eval = Self::search_core_until(
                self,
                depth.saturating_sub(1).saturating_add_signed(extension),
                alpha,
                beta,
                ply + 1,
                extensions_left - extensions_used,
                deadline,
                nodes_searched,
                history,
                repetitions_found,
            );

            history.pop();
            self.board = original;
            let eval = eval?;

            // Update the best evaluation.
            match board_color {
                Color::Black => {
                    // The lower the eval, the better the position is for black.
                    if eval < best_eval {
                        best_eval = eval;
                        best_move = legal_move;
                    }

                    if eval < beta {
                        beta = eval;
                    }
                }
                Color::White => {
                    // The higher the eval, the better the position is for white.
                    if eval > best_eval {
                        best_eval = eval;
                        best_move = legal_move;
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
            TTBound::Upper
        } else if best_eval >= beta_original {
            TTBound::Lower
        } else {
            TTBound::Exact
        };

        let should_replace = tt_entry.is_none_or(|entry| {
            depth > entry.eval_depth
                || (depth == entry.eval_depth
                    && (entry.bound != TTBound::Exact || bound == TTBound::Exact))
        });
        if should_replace && *repetitions_found == repetitions_before_children {
            self.transposition_table.add(
                zobrist,
                TranspositionTableEntry {
                    eval: score_to_tt(best_eval, ply),
                    eval_depth: depth,
                    bound,
                    move_depth: depth,
                    best_move,
                },
            );
        }

        Some(best_eval)
    }

    fn principal_variation(&self, mut board: Board, max_plies: u8) -> Vec<ChessMove> {
        let mut pv = Vec::new();
        for _ in 0..max_plies {
            let Some(entry) = self.transposition_table.get(board.get_hash()) else {
                break;
            };
            if !MoveGen::new_legal(&board).any(|legal_move| legal_move == entry.best_move) {
                break;
            }

            pv.push(entry.best_move);
            let mut next_board = Board::default();
            board.make_move(entry.best_move, &mut next_board);
            board = next_board;
        }
        pv
    }

    pub fn search(&mut self, board: Board, depth: u8) -> i32 {
        self.board = board;
        Self::search_core(self, depth, MIN_EVAL, MAX_EVAL, 0, MAX_DEPTH_EXTENSIONS)
    }

    pub fn set_game_history(&mut self, history: &[Board]) {
        self.game_history = history.iter().map(Board::get_hash).collect();
    }

    pub fn search_best_move(&mut self, board: Board, depth: u8) -> ChessMove {
        self.search_best_move_with_info(board, depth, |_| true)
    }

    pub fn search_best_move_with_info<F>(
        &mut self,
        board: Board,
        depth: u8,
        mut on_info: F,
    ) -> ChessMove
    where
        F: FnMut(SearchInfo) -> bool,
    {
        self.last_search_stats = SearchStats::default();
        let Some(fallback_move) = MoveGen::new_legal(&board).next() else {
            return ChessMove::default();
        };

        let mut best_move = fallback_move;
        let mut nodes_searched = 0;
        let mut repetitions_found = 0;
        for current_depth in 1..=depth {
            self.board = board;
            let mut history = self.search_history();
            let score = Self::search_core_until(
                self,
                current_depth,
                MIN_EVAL,
                MAX_EVAL,
                0,
                MAX_DEPTH_EXTENSIONS,
                None,
                &mut nodes_searched,
                &mut history,
                &mut repetitions_found,
            )
            .expect("an unlimited search cannot time out");

            if let Some(entry) = self.transposition_table.get(board.get_hash())
                && MoveGen::new_legal(&board).any(|legal_move| legal_move == entry.best_move)
            {
                best_move = entry.best_move;
            }

            self.last_search_stats.completed_depth = current_depth;
            if !on_info(SearchInfo {
                depth: current_depth,
                score,
                nodes_searched,
                best_move,
                pv: self
                    .principal_variation(board, current_depth.saturating_add(MAX_DEPTH_EXTENSIONS)),
            }) {
                break;
            }
        }

        self.last_search_stats.nodes_searched = nodes_searched;
        best_move
    }

    pub fn search_moves(&mut self, board: Board, timelimit_ms: u32) -> ChessMove {
        self.search_moves_with_info(board, timelimit_ms, |_| true)
    }

    pub fn search_moves_with_info<F>(
        &mut self,
        board: Board,
        timelimit_ms: u32,
        mut on_info: F,
    ) -> ChessMove
    where
        F: FnMut(SearchInfo) -> bool,
    {
        self.last_search_stats = SearchStats::default();
        let legal_moves: Vec<ChessMove> = MoveGen::new_legal(&board).collect();
        let Some(mut best_move) = legal_moves.first().copied() else {
            return ChessMove::default();
        };

        let deadline = Instant::now() + Duration::from_millis(timelimit_ms.into());
        let mut depth = 1u8;
        let mut nodes_searched = 0;
        let mut repetitions_found = 0;

        loop {
            self.board = board;
            let mut history = self.search_history();
            let result = Self::search_core_until(
                self,
                depth,
                MIN_EVAL,
                MAX_EVAL,
                0,
                MAX_DEPTH_EXTENSIONS,
                Some(deadline),
                &mut nodes_searched,
                &mut history,
                &mut repetitions_found,
            );

            let Some(score_cp) = result else { break };

            if let Some(entry) = self.transposition_table.get(board.get_hash())
                && legal_moves.contains(&entry.best_move)
            {
                best_move = entry.best_move;
            }
            self.last_search_stats.completed_depth = depth;

            if !on_info(SearchInfo {
                depth,
                score: score_cp,
                nodes_searched,
                best_move,
                pv: self.principal_variation(board, depth.saturating_add(MAX_DEPTH_EXTENSIONS)),
            }) || depth == u8::MAX
            {
                break;
            }
            depth += 1;
        }

        self.last_search_stats.nodes_searched = nodes_searched;
        best_move
    }

    pub fn last_search_stats(&self) -> SearchStats {
        self.last_search_stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_forced_mate_in_supplied_position() {
        let board: Board = "8/8/8/8/5R2/6K1/8/6k1 w - - 0 1".parse().unwrap();
        let mut bot = create_chess_bot();

        assert!(bot.search(board, 5) >= MATE_SCORE_THRESHOLD);
    }

    #[test]
    fn scores_a_threefold_repetition_as_a_draw() {
        let mut board = Board::default();
        let mut history = vec![board];
        for text in [
            "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8",
        ] {
            let chess_move: ChessMove = text.parse().unwrap();
            let mut next_board = Board::default();
            board.make_move(chess_move, &mut next_board);
            board = next_board;
            history.push(board);
        }

        let mut bot = create_chess_bot();
        bot.set_game_history(&history);

        assert_eq!(bot.search(board, 1), 0);
        assert!(bot.transposition_table.get(board.get_hash()).is_none());
    }

    #[test]
    fn does_not_cache_a_score_that_depends_on_a_repetition() {
        let mut board = Board::default();
        let mut history = vec![board];
        for text in [
            "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8", "g1f3",
        ] {
            let chess_move: ChessMove = text.parse().unwrap();
            let mut next_board = Board::default();
            board.make_move(chess_move, &mut next_board);
            board = next_board;
            history.push(board);
        }

        let mut bot = create_chess_bot();
        bot.set_game_history(&history);
        bot.search(board, 1);

        assert!(bot.transposition_table.get(board.get_hash()).is_none());
    }

    #[test]
    fn stores_exact_entry_for_new_position() {
        let board = Board::default();
        let mut bot = create_chess_bot();

        bot.board = board;
        bot.search_core(1, MIN_EVAL, MAX_EVAL, 0, MAX_DEPTH_EXTENSIONS);

        let entry = bot.transposition_table.get(board.get_hash()).unwrap();
        assert_eq!(entry.eval_depth, 1);
        assert_eq!(entry.bound, TTBound::Exact);
    }

    #[test]
    fn stores_bounds_for_cutoff_and_fail_low() {
        let board = Board::default();
        let mut bot = create_chess_bot();

        bot.board = board;
        bot.search_core(1, MIN_EVAL, -1, 0, MAX_DEPTH_EXTENSIONS);
        assert_eq!(
            bot.transposition_table.get(board.get_hash()).unwrap().bound,
            TTBound::Lower
        );

        let mut fail_low_bot = create_chess_bot();
        fail_low_bot.board = board;
        fail_low_bot.search_core(1, 10_000, MAX_EVAL, 0, MAX_DEPTH_EXTENSIONS);
        assert_eq!(
            fail_low_bot
                .transposition_table
                .get(board.get_hash())
                .unwrap()
                .bound,
            TTBound::Upper
        );
    }

    #[test]
    fn sorts_high_value_captures_before_quiet_moves() {
        let board: Board = "4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1".parse().unwrap();
        let mut bot = create_chess_bot();
        bot.board = board;

        let moves: Vec<ChessMove> = MoveGen::new_legal(&board).collect();
        let sorted_moves = bot.sort_moves(moves);

        assert_eq!(
            sorted_moves[0],
            ChessMove::new(chess::Square::E4, chess::Square::D5, None)
        );
    }

    #[test]
    fn extends_moves_that_give_check() {
        let board: Board = "k7/8/8/8/8/8/q3R3/4K3 w - - 0 1".parse().unwrap();

        let checking_move = ChessMove::new(chess::Square::E2, chess::Square::A2, None);
        let quiet_move = ChessMove::new(chess::Square::E2, chess::Square::E3, None);

        assert_eq!(ChessBot::depth_extension(board, checking_move), 1);
        assert_eq!(ChessBot::depth_extension(board, quiet_move), -1);
    }

    #[test]
    fn cached_bounds_tighten_the_window_and_cut_off() {
        let board = Board::default();
        let mut bot = create_chess_bot();
        let entry = TranspositionTableEntry {
            eval: 100,
            eval_depth: 1,
            bound: TTBound::Lower,
            move_depth: 0,
            best_move: ChessMove::default(),
        };
        bot.transposition_table.add(board.get_hash(), entry);
        bot.board = board;

        assert_eq!(bot.search_core(1, -50, 50, 0, MAX_DEPTH_EXTENSIONS), 100);
    }

    #[test]
    fn cached_mate_scores_are_adjusted_for_current_ply() {
        let board = Board::default();
        let mut bot = create_chess_bot();
        let score_at_ply_one = MATE_EVAL_WHITE - 2;
        let stored_score = score_to_tt(score_at_ply_one, 1);

        bot.transposition_table.add(
            board.get_hash(),
            TranspositionTableEntry {
                eval: stored_score,
                eval_depth: 1,
                bound: TTBound::Exact,
                move_depth: 0,
                best_move: ChessMove::default(),
            },
        );
        bot.board = board;

        assert_eq!(stored_score, MATE_EVAL_WHITE - 1);
        assert_eq!(
            bot.search_core(1, MIN_EVAL, MAX_EVAL, 3, MAX_DEPTH_EXTENSIONS),
            MATE_EVAL_WHITE - 4
        );
    }

    #[test]
    fn timed_search_returns_a_legal_move() {
        let board = Board::default();
        let mut bot = create_chess_bot();
        let mut info = Vec::new();

        let best_move = bot.search_moves_with_info(board, 100, |iteration| {
            info.push(iteration);
            true
        });

        assert!(MoveGen::new_legal(&board).any(|legal_move| legal_move == best_move));
        assert!(bot.last_search_stats().completed_depth > 0);
        assert!(bot.last_search_stats().nodes_searched > 0);
        assert_eq!(
            info.last().unwrap().depth,
            bot.last_search_stats().completed_depth
        );
        assert!(info.last().unwrap().nodes_searched <= bot.last_search_stats().nodes_searched);
    }

    #[test]
    fn fixed_depth_search_reports_each_completed_iteration() {
        let board = Board::default();
        let mut bot = create_chess_bot();
        let mut info = Vec::new();

        let best_move = bot.search_best_move_with_info(board, 2, |iteration| {
            info.push(iteration);
            true
        });

        assert_eq!(
            info.iter()
                .map(|iteration| iteration.depth)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert!(info[1].nodes_searched >= info[0].nodes_searched);
        assert_eq!(info[1].pv.first(), Some(&best_move));
        assert!(MoveGen::new_legal(&board).any(|legal_move| legal_move == best_move));
    }

    #[test]
    fn zero_time_search_reports_no_completed_depth() {
        let board = Board::default();
        let mut bot = create_chess_bot();

        bot.search_moves(board, 0);

        assert_eq!(bot.last_search_stats().completed_depth, 0);
        assert_eq!(bot.last_search_stats().nodes_searched, 1);
    }

    #[test]
    fn timed_search_returns_default_when_no_legal_moves_exist() {
        let board: Board = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
        let mut bot = create_chess_bot();

        assert_eq!(bot.search_moves(board, 100), ChessMove::default());
    }
}

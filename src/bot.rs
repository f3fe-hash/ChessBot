pub mod eval;
mod opening_book;

use chess::{Board, CacheTable, ChessMove, Color, EMPTY, MoveGen, Piece};
use eval::{MATE_EVAL_BLACK, MATE_EVAL_WHITE, MATE_SCORE_THRESHOLD, MAX_EVAL, MIN_EVAL};
use opening_book::opening_book;
use std::cmp::Reverse;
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

const MAX_DEPTH_EXTENSIONS: u8 = 6;
const OPENING_BOOK_MOVE_BONUS: i16 = 500;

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
    fn eval_move(
        &self,
        chess_move: &ChessMove,
        tt_entry: Option<TranspositionTableEntry>,
        book_moves: &[ChessMove],
    ) -> i16 {
        let captured: Option<Piece> = self.board.piece_on(chess_move.get_dest());
        let moved: Option<Piece> = self.board.piece_on(chess_move.get_source());

        // MVV-LVA
        let capture_score: i16 = eval::get_piece_value(captured, true);
        let moved_score: i16 = eval::get_piece_value(moved, true);
        let en_passant_pawn =
            if captured.is_none() && eval::is_en_passant_capture(self.board, *chess_move) {
                eval::get_piece_value(Some(Piece::Pawn), true)
            } else {
                0
            };
        let mut mvv_lva_score = (capture_score + en_passant_pawn) * 3 - moved_score;

        if let Some(promotion) = chess_move.get_promotion() {
            mvv_lva_score += eval::get_piece_value(Some(promotion), true) * 2
                - eval::get_piece_value(moved, true);
        }

        // TT
        let mut tt_score: i16 = 0;
        if let Some(entry) = tt_entry
            && entry.best_move == *chess_move
        {
            tt_score = 200 * entry.move_depth as i16;
        }

        let book_score = if book_moves.contains(chess_move) {
            OPENING_BOOK_MOVE_BONUS
        } else {
            0
        };

        mvv_lva_score + tt_score + book_score
    }

    fn sort_moves(
        &self,
        mut moves: Vec<ChessMove>,
        tt_entry: Option<TranspositionTableEntry>,
    ) -> Vec<ChessMove> {
        let book_moves = opening_book()
            .get(&self.board.get_hash())
            .map(Vec::as_slice)
            .unwrap_or_default();
        moves.sort_by_cached_key(|legal_move| {
            Reverse(self.eval_move(legal_move, tt_entry, book_moves))
        });
        moves
    }

    fn depth_extension(&self, chess_move: ChessMove, child_board: Board) -> u8 {
        let mut extension = 0;

        // Promotions are complicated, search deeper.
        if chess_move.get_promotion().is_some() {
            extension += 2;
        }

        // Extend checks.
        if child_board.checkers().popcnt() > 0 {
            extension += 1;
        }

        let moving_piece: Option<Piece> = self.board.piece_on(chess_move.get_source());
        if moving_piece == Some(Piece::Pawn) && chess_move.get_promotion().is_none() {
            let destination_rank = chess_move.get_dest().get_rank().to_index();
            let advances_to_seventh_rank = match self.board.side_to_move() {
                Color::White => destination_rank == 6,
                Color::Black => destination_rank == 1,
            };
            if advances_to_seventh_rank {
                extension += 1;
            }
        }

        extension
    }

    fn late_move_reduction(
        depth: u8,
        move_index: usize,
        is_quiet: bool,
        in_check: bool,
        gives_check: bool,
    ) -> u8 {
        if depth < 3 || move_index < 3 || !is_quiet || in_check || gives_check {
            return 0;
        }

        if depth >= 6 && move_index >= 8 { 2 } else { 1 }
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

    fn search_iteration(
        &mut self,
        board: Board,
        depth: u8,
        deadline: Option<Instant>,
        nodes_searched: &mut u64,
        repetitions_found: &mut u64,
    ) -> Option<i32> {
        self.board = board;
        let mut history = self.search_history();
        Self::search_core_until(
            self,
            depth,
            MIN_EVAL,
            MAX_EVAL,
            0,
            MAX_DEPTH_EXTENSIONS,
            deadline,
            nodes_searched,
            &mut history,
            repetitions_found,
        )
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

        if depth == 0 {
            return eval::quiescence_search_until_with_window(
                self.board,
                alpha,
                beta,
                ply,
                deadline,
                nodes_searched,
            );
        }

        let board_color: Color = self.board.side_to_move();
        let mut moves: MoveGen = MoveGen::new_legal(&self.board);
        moves.set_iterator_mask(!EMPTY); // Look for all of the moves.
        let mut moves: Vec<ChessMove> = moves.collect();
        if moves.is_empty() {
            return Some(if self.board.checkers().popcnt() > 0 {
                if board_color == Color::White {
                    MATE_EVAL_BLACK + ply as i32
                } else {
                    MATE_EVAL_WHITE - ply as i32
                }
            } else {
                0
            });
        }

        let mut best_eval = if board_color == Color::White {
            MIN_EVAL
        } else {
            MAX_EVAL
        };
        let mut best_move = ChessMove::default();

        moves = self.sort_moves(moves, tt_entry); // Sort moves for more efficient alpha-beta pruning.

        let repetitions_before_children = *repetitions_found;

        let in_check = self.board.checkers().popcnt() > 0;

        // Iterate through all child positions.
        for (move_index, legal_move) in moves.into_iter().enumerate() {
            // Search the child-node
            let original: Board = self.board;
            let mut child_board = Board::default();
            original.make_move(legal_move, &mut child_board);
            let extension = self
                .depth_extension(legal_move, child_board)
                .min(extensions_left);
            let extensions_used = extension;
            let child_depth = depth.saturating_sub(1).saturating_add(extension);
            let captured_piece = original.piece_on(legal_move.get_dest());
            let is_capture =
                captured_piece.is_some() || eval::is_en_passant_capture(original, legal_move);
            let is_quiet = !is_capture && legal_move.get_promotion().is_none();
            let gives_check = child_board.checkers().popcnt() > 0;
            let reduction =
                Self::late_move_reduction(depth, move_index, is_quiet, in_check, gives_check)
                    .min(child_depth);
            self.board = child_board;
            history.push(child_board.get_hash());

            let mut eval = Self::search_core_until(
                self,
                child_depth - reduction,
                alpha,
                beta,
                ply + 1,
                extensions_left - extensions_used,
                deadline,
                nodes_searched,
                history,
                repetitions_found,
            );

            if reduction > 0 {
                let reduced_eval = match eval {
                    Some(eval) => eval,
                    None => {
                        history.pop();
                        self.board = original;
                        return None;
                    }
                };
                let needs_full_search = match board_color {
                    Color::White => reduced_eval > alpha,
                    Color::Black => reduced_eval < beta,
                };
                if needs_full_search {
                    eval = Self::search_core_until(
                        self,
                        child_depth,
                        alpha,
                        beta,
                        ply + 1,
                        extensions_left - extensions_used,
                        deadline,
                        nodes_searched,
                        history,
                        repetitions_found,
                    );
                } else {
                    eval = Some(reduced_eval);
                }
            }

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
            let score = self
                .search_iteration(
                    board,
                    current_depth,
                    None,
                    &mut nodes_searched,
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
            let result = self.search_iteration(
                board,
                depth,
                Some(deadline),
                &mut nodes_searched,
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
        let sorted_moves = bot.sort_moves(moves, None);

        assert_eq!(
            sorted_moves[0],
            ChessMove::new(chess::Square::E4, chess::Square::D5, None)
        );
    }

    #[test]
    fn sorts_promotions_before_quiet_moves() {
        let board: Board = "7k/P7/8/8/8/8/8/7K w - - 0 1".parse().unwrap();
        let mut bot = create_chess_bot();
        bot.board = board;

        let sorted_moves = bot.sort_moves(MoveGen::new_legal(&board).collect(), None);
        assert_eq!(
            sorted_moves[0],
            ChessMove::new(
                chess::Square::A7,
                chess::Square::A8,
                Some(chess::Piece::Queen)
            )
        );
    }

    #[test]
    fn sorts_en_passant_captures_by_the_captured_pawn() {
        let mut board: Board = "7k/3p4/8/4P3/8/8/8/7K b - - 0 1".parse().unwrap();
        let chess_move: ChessMove = "d7d5".parse().unwrap();
        board = board.make_move_new(chess_move);
        assert_eq!(board.en_passant(), Some(chess::Square::D5));
        assert!(MoveGen::new_legal(&board).any(|legal_move| {
            legal_move == ChessMove::new(chess::Square::E5, chess::Square::D6, None)
        }));
        let mut bot = create_chess_bot();
        bot.board = board;

        let sorted_moves = bot.sort_moves(MoveGen::new_legal(&board).collect(), None);
        assert_eq!(
            sorted_moves[0],
            ChessMove::new(chess::Square::E5, chess::Square::D6, None)
        );
    }

    #[test]
    fn extends_checks_and_pawns_near_promotion() {
        let checking_position: Board = "k7/8/8/8/8/8/q3R3/4K3 w - - 0 1".parse().unwrap();
        let checking_move = ChessMove::new(chess::Square::E2, chess::Square::A2, None);
        let checking_board = checking_position.make_move_new(checking_move);
        let mut bot = create_chess_bot();
        bot.board = checking_position;
        assert_eq!(bot.depth_extension(checking_move, checking_board), 1);

        let pawn_position: Board = "7k/8/P7/8/8/8/8/7K w - - 0 1".parse().unwrap();
        let pawn_move = ChessMove::new(chess::Square::A6, chess::Square::A7, None);
        assert!(MoveGen::new_legal(&pawn_position).any(|legal_move| legal_move == pawn_move));
        let pawn_board = pawn_position.make_move_new(pawn_move);
        bot.board = pawn_position;
        assert_eq!(bot.depth_extension(pawn_move, pawn_board), 1);
    }

    #[test]
    fn reduces_only_late_quiet_moves_and_uses_deeper_reductions_later() {
        assert_eq!(ChessBot::late_move_reduction(2, 5, true, false, false), 0);
        assert_eq!(ChessBot::late_move_reduction(5, 2, true, false, false), 0);
        assert_eq!(ChessBot::late_move_reduction(5, 3, true, false, false), 1);
        assert_eq!(ChessBot::late_move_reduction(6, 8, true, false, false), 2);
        assert_eq!(ChessBot::late_move_reduction(6, 8, false, false, false), 0);
        assert_eq!(ChessBot::late_move_reduction(6, 8, true, true, false), 0);
        assert_eq!(ChessBot::late_move_reduction(6, 8, true, false, true), 0);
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
        let board: Board = "7k/8/8/8/8/8/8/KR6 w - - 0 1".parse().unwrap();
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
    fn opening_book_moves_receive_a_search_ordering_bonus() {
        let board = Board::default();
        let mut bot = create_chess_bot();
        bot.board = board;
        let book_moves = opening_book().get(&board.get_hash()).unwrap();
        let book_move = book_moves[0];

        assert_eq!(
            bot.eval_move(&book_move, None, book_moves),
            bot.eval_move(&book_move, None, &[]) + OPENING_BOOK_MOVE_BONUS
        );
        bot.search_moves(board, 100);
        assert!(bot.last_search_stats().nodes_searched > 0);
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

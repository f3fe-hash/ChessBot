#[path = "bot/eval.rs"]
pub mod eval;

#[path = "bot/opening_book.rs"]
mod opening_book;

use chess::{Board, CacheTable, ChessMove, Color, MoveGen, Piece};
use eval::{
    MATE_EVAL_BLACK, MATE_EVAL_WHITE, MATE_SCORE_THRESHOLD, MAX_EVAL, MIN_EVAL, get_endgame_phase,
};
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

const CAPTURE_MULTIPLIER: i16 = 4;
const CHECK_EXTENSION: u8 = 1;
const LMR_BASE_REDUCTION: u8 = 1;
const LMR_DEPTH_OFFSET: u8 = 1;
const LMR_DIVISOR: u32 = 16;
const LMR_MAX_REDUCTION: u8 = 3;
const LMR_MIN_DEPTH: u8 = 3;
const LMR_MIN_MOVE_INDEX: usize = 3;
const LMR_MOVE_INDEX_OFFSET: usize = 2;
const MAX_DEPTH_EXTENSIONS: u8 = 2;
const OPENING_BOOK_MOVE_BONUS: i16 = 256;
const PROMOTION_EXTENSION: u8 = 1;
const PROMOTION_MULTIPLIER: i16 = 3;
const SEVENTH_RANK_EXTENSION: u8 = 1;
const TRANSPOSITION_TABLE_SIZE: usize = 131072;
const TT_MOVE_DEPTH_MULTIPLIER: i16 = 300;
const KILLER_BONUS: u16 = 1000;

/// Runtime search parameters. Existing public search methods retain the
/// original defaults; the tuner scopes candidate values around each search.
#[derive(Clone, Copy)]
pub struct BotParams {
    pub max_depth_extensions: u8,
    pub opening_book_move_bonus: i16,
    pub transposition_table_size: usize,
    pub capture_multiplier: i16,
    pub promotion_multiplier: i16,
    pub tt_move_depth_multiplier: i16,
    pub promotion_extension: u8,
    pub check_extension: u8,
    pub seventh_rank_extension: u8,
    pub lmr_min_depth: u8,
    pub lmr_min_move_index: usize,
    pub lmr_base_reduction: u8,
    pub lmr_depth_offset: u8,
    pub lmr_move_index_offset: usize,
    pub lmr_divisor: u32,
    pub lmr_max_reduction: u8,
}

impl Default for BotParams {
    fn default() -> Self {
        Self {
            max_depth_extensions: MAX_DEPTH_EXTENSIONS,
            opening_book_move_bonus: OPENING_BOOK_MOVE_BONUS,
            transposition_table_size: TRANSPOSITION_TABLE_SIZE,
            capture_multiplier: CAPTURE_MULTIPLIER,
            promotion_multiplier: PROMOTION_MULTIPLIER,
            tt_move_depth_multiplier: TT_MOVE_DEPTH_MULTIPLIER,
            promotion_extension: PROMOTION_EXTENSION,
            check_extension: CHECK_EXTENSION,
            seventh_rank_extension: SEVENTH_RANK_EXTENSION,
            lmr_min_depth: LMR_MIN_DEPTH,
            lmr_min_move_index: LMR_MIN_MOVE_INDEX,
            lmr_base_reduction: LMR_BASE_REDUCTION,
            lmr_depth_offset: LMR_DEPTH_OFFSET,
            lmr_move_index_offset: LMR_MOVE_INDEX_OFFSET,
            lmr_divisor: LMR_DIVISOR,
            lmr_max_reduction: LMR_MAX_REDUCTION,
        }
    }
}

thread_local! {
    static ACTIVE_BOT_PARAMS: std::cell::Cell<Option<BotParams>> = const { std::cell::Cell::new(None) };
    static ACTIVE_EVAL_PARAMS: std::cell::Cell<Option<eval::EvalParams>> = const { std::cell::Cell::new(None) };
}

fn active_bot_params() -> BotParams {
    ACTIVE_BOT_PARAMS.with(|slot| slot.get().unwrap_or_default())
}

/// Both parameter groups are scoped to the current thread and restored even
/// if the search panics. This permits candidate-vs-baseline matches without
/// changing the engine's existing public API.
#[derive(Clone, Copy)]
pub struct EngineParams {
    pub eval: eval::EvalParams,
    pub search: BotParams,
}

impl Default for EngineParams {
    fn default() -> Self {
        Self {
            eval: eval::EvalParams::default(),
            search: BotParams::default(),
        }
    }
}

pub fn with_engine_params<R>(params: &EngineParams, f: impl FnOnce() -> R) -> R {
    struct Restore {
        search: Option<BotParams>,
        eval: Option<eval::EvalParams>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_BOT_PARAMS.with(|slot| slot.set(self.search));
            ACTIVE_EVAL_PARAMS.with(|slot| slot.set(self.eval));
        }
    }
    let previous_search = ACTIVE_BOT_PARAMS.with(|slot| slot.replace(Some(params.search)));
    let previous_eval = ACTIVE_EVAL_PARAMS.with(|slot| slot.replace(Some(params.eval)));
    let _restore = Restore {
        search: previous_search,
        eval: previous_eval,
    };
    eval::with_eval_params(params.eval, f)
}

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
    best_move: ChessMove,
}

pub struct ChessBot {
    transposition_table: CacheTable<TranspositionTableEntry>,
    board: Board,
    game_history: Vec<u64>,
    last_search_stats: SearchStats,
}

pub fn create_chess_bot() -> ChessBot {
    create_chess_bot_with_params(BotParams::default())
}

pub fn create_chess_bot_with_params(params: BotParams) -> ChessBot {
    let tt: CacheTable<TranspositionTableEntry> = CacheTable::new(
        params.transposition_table_size,
        TranspositionTableEntry {
            eval: 0,
            eval_depth: 0,
            bound: TTBound::None,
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

fn is_insufficient_material(board: Board) -> bool {
    // Any pawn, rook, or queen means mating material may exist.
    if board.pieces(Piece::Pawn).popcnt() != 0
        || board.pieces(Piece::Rook).popcnt() != 0
        || board.pieces(Piece::Queen).popcnt() != 0
    {
        return false;
    }

    let knights = board.pieces(Piece::Knight).popcnt();
    let bishops = board.pieces(Piece::Bishop).popcnt();
    let minor_count = knights + bishops;

    if minor_count <= 1 {
        return true;
    }

    // Bishops confined to one square colour cannot ever force mate.
    if knights == 0 {
        let mut bishop_colour: Option<bool> = None;
        for square in *board.pieces(Piece::Bishop) {
            let colour = (square.get_file().to_index() + square.get_rank().to_index()) % 2 == 0;
            if bishop_colour.is_some_and(|previous| previous != colour) {
                return false;
            }
            bishop_colour = Some(colour);
        }
        return true;
    }

    false
}

impl ChessBot {
    fn endgame_bonuses(&self, chess_move: &ChessMove) -> i16 {
        // Simulate the candidate move.
        let board = self.board.make_move_new(*chess_move);

        let phase = get_endgame_phase(self.board);

        if phase <= 16 {
            return 0;
        }

        // Identify the attacking and defending sides.
        let attacker = !board.side_to_move();
        let attacker_pieces = board.color_combined(attacker);
        let defender_pieces = board.color_combined(board.side_to_move());

        let pawns = board.pieces(Piece::Pawn).popcnt();

        // Pawn endgames are handled by other evaluation methods.
        if pawns != 0 {
            return 1;
        }

        // Collect the attacking pieces.
        let queens = (board.pieces(Piece::Queen) & attacker_pieces).popcnt();
        let rooks = (board.pieces(Piece::Rook) & attacker_pieces).popcnt();
        let bishops = (board.pieces(Piece::Bishop) & attacker_pieces).popcnt();
        let knights = (board.pieces(Piece::Knight) & attacker_pieces).popcnt();

        let heavy_pieces = queens + rooks;

        // Find both kings.
        let attacking_king = (board.pieces(Piece::King) & attacker_pieces)
            .into_iter()
            .next()
            .unwrap();

        let defending_king = (board.pieces(Piece::King) & defender_pieces)
            .into_iter()
            .next()
            .unwrap();

        // Calculate king distances.
        let king_dx = (attacking_king.get_file().to_index() as i32
            - defending_king.get_file().to_index() as i32)
            .abs();

        let king_dy = (attacking_king.get_rank().to_index() as i32
            - defending_king.get_rank().to_index() as i32)
            .abs();

        let king_distance = king_dx.max(king_dy);

        // Distance of the defending king from the nearest board edge.
        let enemy_file = defending_king.get_file().to_index() as i32;
        let enemy_rank = defending_king.get_rank().to_index() as i32;

        let edge_distance = enemy_file
            .min(7 - enemy_file)
            .min(enemy_rank)
            .min(7 - enemy_rank);

        // Encourage driving the enemy king toward the edge.
        let edge_bonus = (3 - edge_distance).max(0) * 35;

        // Encourage bringing the attacking king closer.
        let king_approach_bonus = (7 - king_distance).max(0) * 15;

        // Collect all attacking heavy pieces.
        let heavy_positions: Vec<_> = (board.pieces(Piece::Queen) & attacker_pieces)
            .into_iter()
            .chain((board.pieces(Piece::Rook) & attacker_pieces).into_iter())
            .collect();

        // Count heavy pieces controlling the enemy king's rank or file.
        let mut king_restriction = 0;

        for pos in &heavy_positions {
            let dx = (pos.get_file().to_index() as i32 - enemy_file).abs();

            let dy = (pos.get_rank().to_index() as i32 - enemy_rank).abs();

            if dx == 0 || dy == 0 {
                king_restriction += 1;
            }
        }

        let restriction_bonus = king_restriction.min(2) * 35;

        // Check whether the candidate move gives check.
        let check_bonus = if board.checkers().popcnt() > 0 {
            100
        } else {
            0
        };

        let mut bonus: i32 = 0;

        // ---------------------------------------------------------
        // Queen versus king.
        // ---------------------------------------------------------

        if queens == 1 && rooks == 0 && bishops == 0 && knights == 0 {
            bonus += 500;

            // Drive the enemy king toward the edge.
            bonus += edge_bonus * 2;

            // Bring the attacking king closer.
            bonus += king_approach_bonus;

            // Reward queen restriction.
            bonus += restriction_bonus;

            // Reward particularly restrictive queen positions.
            if king_distance <= 2 {
                bonus += 60;
            }

            // Queen near the enemy king can control escape squares.
            let queen_pos = heavy_positions[0];

            let dx = (queen_pos.get_file().to_index() as i32 - enemy_file).abs();

            let dy = (queen_pos.get_rank().to_index() as i32 - enemy_rank).abs();

            if dx.max(dy) <= 2 {
                bonus += 80;
            }

            return (bonus + check_bonus).min(2000) as i16;
        }

        // ---------------------------------------------------------
        // Rook versus king.
        // ---------------------------------------------------------

        if rooks == 1 && queens == 0 && bishops == 0 && knights == 0 {
            bonus += 300;

            bonus += edge_bonus * 2;
            bonus += king_approach_bonus;
            bonus += restriction_bonus;

            let rook_pos = heavy_positions[0];

            let rook_dx = (rook_pos.get_file().to_index() as i32 - enemy_file).abs();

            let rook_dy = (rook_pos.get_rank().to_index() as i32 - enemy_rank).abs();

            // Rook aligned with the enemy king.
            if rook_dx == 0 || rook_dy == 0 {
                bonus += 100;
            }

            // Rook and king working together.
            if king_distance <= 2 {
                bonus += 80;
            }

            return (bonus + check_bonus).min(2000) as i16;
        }

        // ---------------------------------------------------------
        // Two rooks / two queens / queen and rook.
        // ---------------------------------------------------------

        if heavy_pieces >= 2 {
            bonus += 600;

            bonus += edge_bonus * 2;
            bonus += king_approach_bonus;
            bonus += restriction_bonus;

            // Look for coordinated heavy pieces.
            for i in 0..heavy_positions.len() {
                for j in (i + 1)..heavy_positions.len() {
                    let dx = (heavy_positions[i].get_file().to_index() as i32
                        - heavy_positions[j].get_file().to_index() as i32)
                        .abs();

                    let dy = (heavy_positions[i].get_rank().to_index() as i32
                        - heavy_positions[j].get_rank().to_index() as i32)
                        .abs();

                    // Pieces separated diagonally.
                    if dx == 2 && dy == 2 {
                        bonus += 100;
                    }

                    // Pieces controlling the same rank or file.
                    if dx == 0 || dy == 0 {
                        bonus += 50;
                    }

                    // Encourage pieces to remain near one another.
                    if dx.max(dy) <= 3 {
                        bonus += 35;
                    }
                }
            }

            // Reward heavy-piece coordination with the king.
            if king_distance <= 3 {
                bonus += 75;
            }

            return (bonus + check_bonus).min(2500) as i16;
        }

        // ---------------------------------------------------------
        // Two bishops versus king.
        // ---------------------------------------------------------

        if bishops >= 2 && knights == 0 {
            bonus += 450;

            bonus += edge_bonus * 2;
            bonus += king_approach_bonus;

            // Two bishops can control both square colors.
            if edge_distance <= 1 {
                bonus += 150;
            }

            if king_distance <= 2 {
                bonus += 100;
            }

            return (bonus + check_bonus).min(2000) as i16;
        }

        // ---------------------------------------------------------
        // Bishop and knight versus king.
        // ---------------------------------------------------------

        if bishops >= 1 && knights >= 1 {
            bonus += 400;

            bonus += king_approach_bonus;

            let bishop_pos = (board.pieces(Piece::Bishop) & attacker_pieces)
                .into_iter()
                .next()
                .unwrap();

            // Determine the bishop's square color.
            let bishop_file = bishop_pos.get_file().to_index() as i32;
            let bishop_rank = bishop_pos.get_rank().to_index() as i32;

            let bishop_color = (bishop_file + bishop_rank) % 2;

            // The bishop and knight mate most naturally in corners
            // matching the bishop's square color.
            let corners = [(0, 0), (0, 7), (7, 0), (7, 7)];

            let mut correct_corner_distance = 14;

            for (file, rank) in corners {
                if (file + rank) % 2 == bishop_color {
                    let dx = (enemy_file - file).abs();
                    let dy = (enemy_rank - rank).abs();

                    correct_corner_distance = correct_corner_distance.min(dx.max(dy));
                }
            }

            // Encourage driving the king toward a mating corner.
            bonus += (7 - correct_corner_distance).max(0) * 45;

            if correct_corner_distance <= 1 {
                bonus += 200;
            }

            if king_distance <= 2 {
                bonus += 100;
            }

            return (bonus + check_bonus).min(2000) as i16;
        }

        // ---------------------------------------------------------
        // General king opposition and mating coordination.
        // ---------------------------------------------------------

        if heavy_pieces > 0 || bishops > 0 || knights > 0 {
            bonus += edge_bonus;
            bonus += king_approach_bonus;
            bonus += restriction_bonus;
        }

        (bonus + check_bonus).clamp(1, 1500) as i16
    }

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
        let params = active_bot_params();
        let mut mvv_lva_score = (capture_score + en_passant_pawn)
            .saturating_mul(params.capture_multiplier)
            .saturating_sub(moved_score);

        if let Some(promotion) = chess_move.get_promotion() {
            mvv_lva_score = mvv_lva_score.saturating_add(
                eval::get_piece_value(Some(promotion), true)
                    .saturating_mul(params.promotion_multiplier)
                    .saturating_sub(eval::get_piece_value(moved, true)),
            );
        }

        // TT
        let mut tt_score: u16 = 0;
        if let Some(entry) = tt_entry
            && entry.best_move == *chess_move
        {
            tt_score = params
                .tt_move_depth_multiplier
                .saturating_mul(entry.eval_depth as i16) as u16;

            // Killer moves
            if self.board.piece_on(chess_move.get_dest()) == None {
                tt_score += KILLER_BONUS;
            }
        }

        // Book moves
        let book_score = if book_moves.contains(chess_move) {
            params.opening_book_move_bonus
        } else {
            0
        };

        mvv_lva_score
            .saturating_add(tt_score as i16)
            .saturating_add(book_score)
            .saturating_add(self.endgame_bonuses(chess_move))
    }

    // Retained for unit tests and callers inside this module that need an
    // explicitly sorted move list. The main search path uses its fixed-size
    // stack buffer instead, avoiding a heap allocation at every search node.
    fn sort_moves(
        &self,
        moves: Vec<ChessMove>,
        tt_entry: Option<TranspositionTableEntry>,
    ) -> Vec<ChessMove> {
        let zobrist = self.board.get_hash();
        let book_moves = opening_book()
            .get(&zobrist)
            .map(Vec::as_slice)
            .unwrap_or_default();

        let mut scored_moves: Vec<(i16, usize, ChessMove)> = moves
            .into_iter()
            .enumerate()
            .map(|(index, chess_move)| {
                (
                    self.eval_move(&chess_move, tt_entry, book_moves),
                    index,
                    chess_move,
                )
            })
            .collect();

        // `sort_by_key` is stable, preserving generator order for equal scores.
        scored_moves.sort_by_key(|(score, _, _)| Reverse(*score));
        scored_moves
            .into_iter()
            .map(|(_, _, chess_move)| chess_move)
            .collect()
    }

    fn depth_extension(&self, chess_move: ChessMove, child_board: Board, params: BotParams) -> u8 {
        let mut extension = 0;

        // Promotions are complicated, search deeper.
        if chess_move.get_promotion().is_some() {
            extension += params.promotion_extension;
        }

        // Extend checks.
        if child_board.checkers().popcnt() > 0 {
            extension += params.check_extension;
        }

        let moving_piece: Option<Piece> = self.board.piece_on(chess_move.get_source());
        if moving_piece == Some(Piece::Pawn) && chess_move.get_promotion().is_none() {
            let destination_rank = chess_move.get_dest().get_rank().to_index();
            let advances_to_seventh_rank = match self.board.side_to_move() {
                Color::White => destination_rank == 6,
                Color::Black => destination_rank == 1,
            };
            if advances_to_seventh_rank {
                extension += params.seventh_rank_extension;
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
        p: BotParams,
    ) -> u8 {
        if depth < p.lmr_min_depth
            || move_index < p.lmr_min_move_index
            || !is_quiet
            || in_check
            || gives_check
            || p.lmr_divisor == 0
        {
            return 0;
        }
        let depth_factor = depth.saturating_sub(p.lmr_depth_offset) as u32;
        let move_factor = move_index.saturating_sub(p.lmr_move_index_offset) as u32;
        let reduction = p.lmr_base_reduction as u32
            + (depth_factor.saturating_mul(move_factor) / p.lmr_divisor);
        reduction.min(p.lmr_max_reduction as u32) as u8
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
            active_bot_params(),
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
        let params = active_bot_params();
        let mut history = self.search_history();
        Self::search_core_until(
            self,
            depth,
            MIN_EVAL,
            MAX_EVAL,
            0,
            params.max_depth_extensions,
            params,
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
        params: BotParams,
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
        if is_insufficient_material(self.board) {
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
            return Some(eval::quiescence_search_until_with_window(
                self.board,
                alpha,
                beta,
                ply,
                nodes_searched,
            ));
        }

        let board_color = self.board.side_to_move();
        let in_check = self.board.checkers().popcnt() > 0;

        // A chess position has at most 218 legal moves. Keeping the ordered
        // moves in a fixed-size stack buffer avoids a heap allocation per node.
        let mut ordered_moves = [(i16::MIN, 0usize, ChessMove::default()); 256];
        let mut move_count = 0usize;
        let book_moves = opening_book()
            .get(&zobrist)
            .map(Vec::as_slice)
            .unwrap_or_default();

        for legal_move in MoveGen::new_legal(&self.board) {
            debug_assert!(move_count < ordered_moves.len());
            let score = self.eval_move(&legal_move, tt_entry, book_moves);
            ordered_moves[move_count] = (score, move_count, legal_move);
            move_count += 1;
        }

        if move_count == 0 {
            return Some(if in_check {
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

        // Score each move once, then use the allocation-free unstable sort.
        ordered_moves[..move_count]
            .sort_unstable_by_key(|(score, original_index, _)| (Reverse(*score), *original_index));

        let repetitions_before_children = *repetitions_found;
        // Pre-calculate depth and extension values to avoid recomputing in the loop
        let base_child_depth = depth.saturating_sub(1);

        // Iterate through all child positions.
        for (move_index, (_, _, legal_move)) in
            ordered_moves[..move_count].iter().copied().enumerate()
        {
            // Search the child-node
            let original: Board = self.board;
            let mut child_board = Board::default();
            original.make_move(legal_move, &mut child_board);

            // Calculate extension and depth once per move
            let extension = self
                .depth_extension(legal_move, child_board, params)
                .min(extensions_left);
            let extensions_used = extension;
            let child_depth = base_child_depth.saturating_add(extension);

            // Capture detection - do this before making the board change
            let captured_piece = original.piece_on(legal_move.get_dest());
            let is_capture =
                captured_piece.is_some() || eval::is_en_passant_capture(original, legal_move);
            let is_quiet = !is_capture && legal_move.get_promotion().is_none();
            let gives_check = child_board.checkers().popcnt() > 0;

            // Calculate LMR reduction once
            let reduction = Self::late_move_reduction(
                depth,
                move_index,
                is_quiet,
                in_check,
                gives_check,
                params,
            )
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
                params,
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

                // Determine if we need full search based on color - use direct comparison
                let needs_full_search = if board_color == Color::White {
                    reduced_eval > alpha
                } else {
                    reduced_eval < beta
                };

                if needs_full_search {
                    eval = Self::search_core_until(
                        self,
                        child_depth,
                        alpha,
                        beta,
                        ply + 1,
                        extensions_left - extensions_used,
                        params,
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
        self.last_search_stats = SearchStats::default();
        let mut nodes_searched = 0;
        let mut repetitions_found = 0;
        let score = self
            .search_iteration(
                board,
                depth,
                None,
                &mut nodes_searched,
                &mut repetitions_found,
            )
            .expect("an unlimited search cannot time out");
        self.last_search_stats = SearchStats {
            completed_depth: depth,
            nodes_searched,
        };
        score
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
                pv: self.principal_variation(
                    board,
                    current_depth.saturating_add(active_bot_params().max_depth_extensions),
                ),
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
                pv: self.principal_variation(
                    board,
                    depth.saturating_add(active_bot_params().max_depth_extensions),
                ),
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
    fn recognizes_insufficient_material_draws() {
        let kings_only: Board = "4k3/8/8/8/8/8/8/4K3 w - - 0 1".parse().unwrap();
        let king_and_bishop: Board = "4k3/8/8/8/8/8/8/2B1K3 w - - 0 1".parse().unwrap();
        let same_colour_bishops: Board = "4k3/8/8/8/8/8/8/2B1K1b1 w - - 0 1".parse().unwrap();
        assert!(is_insufficient_material(kings_only));
        assert!(is_insufficient_material(king_and_bishop));
        assert!(is_insufficient_material(same_colour_bishops));
    }

    #[test]
    fn does_not_call_opposite_colour_bishops_insufficient_material() {
        let board: Board = "4k3/8/8/8/8/8/8/2B1K2b w - - 0 1".parse().unwrap();
        assert!(!is_insufficient_material(board));
    }

    #[test]
    fn en_passant_detection_requires_a_pawn_moving_to_the_target_square() {
        let board: Board = "4k3/8/8/1N1pP3/8/8/8/4K3 w - d6 0 1".parse().unwrap();
        let knight_move: ChessMove = "b5d6".parse().unwrap();
        let pawn_move: ChessMove = "e5d6".parse().unwrap();
        assert!(!eval::is_en_passant_capture(board, knight_move));
        assert!(eval::is_en_passant_capture(board, pawn_move));
    }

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
        bot.search_core(
            1,
            MIN_EVAL,
            MAX_EVAL,
            0,
            active_bot_params().max_depth_extensions,
        );

        let entry = bot.transposition_table.get(board.get_hash()).unwrap();
        assert_eq!(entry.eval_depth, 1);
        assert_eq!(entry.bound, TTBound::Exact);
    }

    #[test]
    fn stores_bounds_for_cutoff_and_fail_low() {
        let board = Board::default();
        let mut bot = create_chess_bot();

        bot.board = board;
        bot.search_core(1, MIN_EVAL, -1, 0, active_bot_params().max_depth_extensions);
        assert_eq!(
            bot.transposition_table.get(board.get_hash()).unwrap().bound,
            TTBound::Lower
        );

        let mut fail_low_bot = create_chess_bot();
        fail_low_bot.board = board;
        fail_low_bot.search_core(
            1,
            10_000,
            MAX_EVAL,
            0,
            active_bot_params().max_depth_extensions,
        );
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
        assert_eq!(
            bot.depth_extension(
                checking_move,
                checking_board,
                BotParams {
                    check_extension: 1,
                    ..BotParams::default()
                }
            ),
            1
        );

        let pawn_position: Board = "7k/8/P7/8/8/8/8/7K w - - 0 1".parse().unwrap();
        let pawn_move = ChessMove::new(chess::Square::A6, chess::Square::A7, None);
        assert!(MoveGen::new_legal(&pawn_position).any(|legal_move| legal_move == pawn_move));
        let pawn_board = pawn_position.make_move_new(pawn_move);
        bot.board = pawn_position;
        let params = BotParams {
            seventh_rank_extension: 1,
            ..BotParams::default()
        };
        assert_eq!(bot.depth_extension(pawn_move, pawn_board, params), 1);
    }

    #[test]
    fn reduces_only_late_quiet_moves_and_uses_deeper_reductions_later() {
        let params = BotParams {
            lmr_min_depth: 3,
            lmr_min_move_index: 3,
            lmr_base_reduction: 1,
            lmr_depth_offset: 3,
            lmr_move_index_offset: 2,
            lmr_divisor: 15,
            lmr_max_reduction: 4,
            ..BotParams::default()
        };
        assert_eq!(
            ChessBot::late_move_reduction(2, 5, true, false, false, params),
            0
        );
        assert_eq!(
            ChessBot::late_move_reduction(5, 2, true, false, false, params),
            0
        );
        assert_eq!(
            ChessBot::late_move_reduction(5, 3, true, false, false, params),
            1
        );
        assert_eq!(
            ChessBot::late_move_reduction(6, 8, true, false, false, params),
            2
        );
        assert_eq!(
            ChessBot::late_move_reduction(6, 8, false, false, false, params),
            0
        );
        assert_eq!(
            ChessBot::late_move_reduction(6, 8, true, true, false, params),
            0
        );
        assert_eq!(
            ChessBot::late_move_reduction(6, 8, true, false, true, params),
            0
        );
    }

    #[test]
    fn cached_bounds_tighten_the_window_and_cut_off() {
        let board = Board::default();
        let mut bot = create_chess_bot();
        let entry = TranspositionTableEntry {
            eval: 100,
            eval_depth: 1,
            bound: TTBound::Lower,
            best_move: ChessMove::default(),
        };
        bot.transposition_table.add(board.get_hash(), entry);
        bot.board = board;

        assert_eq!(
            bot.search_core(1, -50, 50, 0, active_bot_params().max_depth_extensions),
            100
        );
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
                best_move: ChessMove::default(),
            },
        );
        bot.board = board;

        assert_eq!(stored_score, MATE_EVAL_WHITE - 1);
        assert_eq!(
            bot.search_core(
                1,
                MIN_EVAL,
                MAX_EVAL,
                3,
                active_bot_params().max_depth_extensions
            ),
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

    #[test]
    fn mate_score_conversion_is_symmetric_for_black() {
        let stored = score_to_tt(MATE_EVAL_BLACK + 3, 4);

        assert_eq!(stored, MATE_EVAL_BLACK - 1);
        assert_eq!(score_from_tt(stored, 4), MATE_EVAL_BLACK + 3);
    }

    #[test]
    fn fixed_depth_callback_can_cancel_remaining_iterations() {
        let board = Board::default();
        let mut bot = create_chess_bot();
        let mut reported_depths = Vec::new();

        let best_move = bot.search_best_move_with_info(board, 5, |info| {
            reported_depths.push(info.depth);
            false
        });

        assert!(MoveGen::new_legal(&board).any(|legal_move| legal_move == best_move));
        assert_eq!(reported_depths, vec![1]);
        assert_eq!(bot.last_search_stats().completed_depth, 1);
    }
}

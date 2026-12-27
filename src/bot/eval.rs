//! NNUE position evaluation and quiescence search.

#[path = "utilities.rs"]
pub mod utilities;

#[path = "nnue.rs"]
pub mod nnue;

use utilities::{sq_file, sq_rank};

use chess::{Board, Color, Piece, Square};
use std::cell::{OnceCell, RefCell};
use std::sync::OnceLock;

/// Legacy evaluation parameters, retained for API compatibility and search heuristics.
/// They are not used to calculate the NNUE position score.
const BISHOP_PAIR_BONUS: i8 = 0;
const BISHOP_VALUE: i16 = 350;
const DOUBLED_PAWN_PENALTY: i8 = 18;
const ISOLATED_PAWN_PENALTY: i8 = 8;
const KING_MVVLVA_VALUE: i16 = 1492;
const KNIGHT_VALUE: i16 = 280;
const MAX_PHASE: i8 = 32;
const MOP_UP_BONUS_PER_STEP: i8 = 6;
const PASSED_PAWN_BONUS_0: i8 = 33;
const PASSED_PAWN_BONUS_1: i8 = 69;
const PASSED_PAWN_BONUS_2: i8 = 116;
const PASSED_PAWN_BONUS_3: i8 = 105;
const PASSED_PAWN_BONUS_4: i8 = 99;
const PASSED_PAWN_BONUS_5: i8 = 71;
const PASSED_PAWN_BONUS_6: i8 = 87;
const PASSED_PAWN_BONUS_7: i8 = 4;
const PAWN_VALUE: i16 = 95;
const PHASE_BISHOP_WEIGHT: i8 = 0;
const PHASE_KNIGHT_WEIGHT: i8 = 0;
const PHASE_QUEEN_WEIGHT: i8 = 5;
const PHASE_ROOK_WEIGHT: i8 = 6;
const PIECE_VALUE_MULTIPLIER: i16 = 1;
const PST_MULTIPLIER: i16 = 1;
const QUEEN_VALUE: i16 = 903;
const ROOK_OPEN_FILE_BONUS: i16 = 22;
const ROOK_SEMI_OPEN_FILE_BONUS: i16 = 30;
const ROOK_VALUE: i16 = 555;

/// Pawn middlegame PST.
const PAWN_MIDDLE_PST: [i16; 64] = [
    -34, -134, 26, -36, 21, -46, -51, 20, 131, 150, 6, 78, 38, 180, 66, 3, -65, 6, 101, 35, 92,
    -37, 7, -20, -52, 38, -18, 27, 10, -142, -10, 40, -101, -62, -47, -62, 95, -96, 29, -55, 12,
    -54, 39, 93, -41, 50, -4, 37, -32, 59, -98, -16, -119, -50, 26, -61, 11, -14, -21, -72, -34,
    10, 78, 24,
];

/// Pawn endgame PST.
const PAWN_END_PST: [i16; 64] = [
    33, 44, 16, 58, -21, 45, 54, -15, 224, 172, 117, 122, 161, 67, 104, 185, 96, 155, 176, 46, 28,
    27, 161, 1, 48, 97, 5, 2, 61, 13, -45, -61, 43, -18, 41, -12, 57, -2, 23, 53, 0, -15, -49, -6,
    84, -48, -41, 80, 94, -8, 2, 18, 68, 23, 38, 31, -6, 26, -15, -62, -34, 76, -36, -40,
];

/// Knight middlegame PST.
const KNIGHT_MIDDLE_PST: [i16; 64] = [
    -210, -52, -99, 0, 55, -43, 15, -34, -55, 76, 136, 92, 67, 14, 60, -37, -44, 98, -27, 40, 20,
    198, 52, 25, 30, 60, 6, 104, -14, 29, 136, 16, -128, 49, -23, -10, 78, 13, -20, 62, -33, -11,
    67, 93, 138, -48, 15, -47, 40, -93, 20, 113, -50, -25, 32, 17, -151, -54, -83, -26, 10, -88,
    37, 17,
];

/// Knight endgame PST.
const KNIGHT_END_PST: [i16; 64] = [
    -1, -9, -95, -23, -54, -104, -20, -116, -36, -108, -22, -52, -47, -66, 40, -94, -16, 59, 89,
    -58, -26, 20, -30, -57, 85, 104, -32, 2, 31, 29, -120, -61, -91, 23, 45, -13, 47, 3, 20, -7,
    39, 31, 61, 62, 34, 45, 3, -70, -139, 0, -59, 71, 0, 35, 67, -146, -13, 25, 35, -63, -49, 8,
    -43, -123,
];

/// Bishop middlegame PST.
const BISHOP_MIDDLE_PST: [i16; 64] = [
    30, -12, -68, -120, -17, -11, 132, -98, -7, 43, 51, -85, -84, 82, 33, -23, 65, 83, 17, 44, -17,
    13, 48, -5, 67, -36, -57, 109, 90, 31, -75, -23, -33, 39, 123, -6, -4, -48, 87, 54, 8, 28, -30,
    41, -27, 37, 16, -27, -29, 92, 71, 12, -25, 3, 12, 136, -49, -88, -27, -3, 19, -141, -10, 1,
];

/// Bishop endgame PST.
const BISHOP_END_PST: [i16; 64] = [
    -47, -36, 8, 47, -85, 8, 50, 18, 47, -3, 76, -34, -3, -22, 103, 45, -90, 52, 37, -43, -15, 46,
    32, 67, -63, 113, 91, -19, 15, 0, -5, 38, -41, -85, 34, 49, -90, -80, -71, -8, -12, 42, -30,
    -74, -70, -43, -94, -29, -73, -37, -32, -15, -8, -112, -36, 15, 19, 11, 89, -12, -71, 57, 26,
    1,
];

/// Rook middlegame PST.
const ROOK_MIDDLE_PST: [i16; 64] = [
    -80, 115, -29, -33, 25, 75, 11, 12, 19, 134, 103, 49, 15, 70, 31, 97, 46, 26, -1, 34, 25, 17,
    -20, -51, -9, -1, 35, 87, 46, 105, 63, -62, 32, 24, -17, -39, -8, -54, 12, 31, -67, 32, -99,
    -31, -11, -22, -55, -23, -14, -41, -65, 56, 1, 6, -5, -102, 2, 21, 75, 84, 7, 26, -58, 18,
];

/// Rook endgame PST.
const ROOK_END_PST: [i16; 64] = [
    -47, 14, 124, 55, -14, -2, 11, -68, -17, 27, 64, 95, -83, -15, 87, -12, 67, -32, -90, -58, 14,
    -64, -44, -70, 62, -86, 50, 59, -100, 43, 68, -24, 6, -32, -76, 28, 118, 51, -43, -19, 33, -12,
    -20, 31, -27, 33, 31, 118, 3, 22, 81, -39, 73, 45, 77, -37, -63, 47, 2, -21, -63, -87, -59,
    -11,
];

/// Queen middlegame PST.
const QUEEN_MIDDLE_PST: [i16; 64] = [
    41, 7, 39, 11, -4, 30, 22, 146, -26, 12, 25, 85, 4, 28, 73, 93, -54, 41, 42, -44, 148, 30, -20,
    100, 49, -22, -91, 23, 39, -40, -24, -63, -47, -3, -74, 43, 58, -73, -28, -5, 17, -46, -27, 71,
    76, -29, -21, -68, -42, -13, -51, 24, 22, -14, -46, 2, -65, -47, -13, 87, 1, 2, -73, 35,
];

/// Queen endgame PST.
const QUEEN_END_PST: [i16; 64] = [
    -61, -6, -63, 26, -103, -31, 97, -8, -94, 39, -2, 38, 131, -33, 9, -57, -4, 42, -17, -57, 27,
    92, 19, 7, -47, 28, 30, -2, 65, 55, 133, 73, -127, 3, 24, 160, 52, 65, 89, 6, -47, -125, 59,
    58, 146, 42, 1, -83, -30, -34, -33, -88, 70, -7, -103, 34, -20, -112, -61, -37, 25, -115, 30,
    -168,
];

/// King middlegame PST.
const KING_MIDDLE_PST: [i16; 64] = [
    -56, 46, 83, -47, -3, -30, -50, -61, 77, -86, -71, 56, -107, -20, -21, 38, 38, 68, 21, 27, 8,
    0, 42, -47, -78, -29, -5, -51, 50, -1, -36, 5, -15, 21, -10, -18, -2, -25, -45, -127, -12, -91,
    52, 2, -112, 12, 43, -19, -9, 68, 70, -95, 37, -7, 31, 47, 54, 34, 28, -58, 43, -84, 128, -50,
];

/// King endgame PST.
const KING_END_PST: [i16; 64] = [
    -75, 35, 53, 46, 14, -77, -11, -71, 1, 7, -4, 59, 73, 38, 3, 5, -37, -48, 75, -11, 79, 59, 82,
    1, -5, 40, 131, 82, -18, 44, 83, 114, -29, 75, -20, 9, 18, 104, 17, 14, -78, -16, 29, -34, -6,
    -14, 37, -25, -67, -24, 85, -17, 10, 67, -85, -15, -3, -89, -19, -74, 40, -120, -44, -115,
];

/// Minimum possible evaluation.
pub const MIN_EVAL: i32 = i32::MIN;

/// Maximum possible evaluation.
pub const MAX_EVAL: i32 = i32::MAX;

/// Checkmate evaluation (For white).
pub const MATE_EVAL_WHITE: i32 = 100000;

/// Checkmate evaluation (For black).
pub const MATE_EVAL_BLACK: i32 = -100000;

/// Checkmate evaluation (Used to decide if a position has a checkmate score).
pub const MATE_SCORE_THRESHOLD: i32 = MATE_EVAL_WHITE - u8::MAX as i32;

/// Runtime search/evaluation parameters retained for compatibility.
/// The NNUE model is shared separately and provides all static position scores.
#[derive(Clone, Copy)]
pub struct EvalParams {
    pub piece_values: [i16; 5],
    pub piece_value_multiplier: i16,
    pub pst_multiplier: i16,
    pub max_phase: i8,
    pub mop_up_bonus_per_step: i8,
    /// Piece order: pawn, knight, bishop, rook, queen, king;
    /// table order: middle game, endgame.
    pub pst: [[[i16; 64]; 2]; 6],
    pub bishop_pair_bonus: i8,
    pub doubled_pawn_penalty: i8,
    pub isolated_pawn_penalty: i8,
    pub passed_pawn_bonuses: [i8; 8],
    pub rook_open_file_bonus: i16,
    pub rook_semi_open_file_bonus: i16,
    pub king_mvvlva_value: i16,
    pub phase_weights: [i8; 4],
}

/// Default evaluation parameters. Used by engine.
impl Default for EvalParams {
    fn default() -> Self {
        Self {
            piece_values: [
                PAWN_VALUE,
                KNIGHT_VALUE,
                BISHOP_VALUE,
                ROOK_VALUE,
                QUEEN_VALUE,
            ],
            piece_value_multiplier: PIECE_VALUE_MULTIPLIER,
            pst_multiplier: PST_MULTIPLIER,
            max_phase: MAX_PHASE,
            mop_up_bonus_per_step: MOP_UP_BONUS_PER_STEP,
            pst: [
                [PAWN_MIDDLE_PST, PAWN_END_PST],
                [KNIGHT_MIDDLE_PST, KNIGHT_END_PST],
                [BISHOP_MIDDLE_PST, BISHOP_END_PST],
                [ROOK_MIDDLE_PST, ROOK_END_PST],
                [QUEEN_MIDDLE_PST, QUEEN_END_PST],
                [KING_MIDDLE_PST, KING_END_PST],
            ],
            bishop_pair_bonus: BISHOP_PAIR_BONUS,
            doubled_pawn_penalty: DOUBLED_PAWN_PENALTY,
            isolated_pawn_penalty: ISOLATED_PAWN_PENALTY,
            passed_pawn_bonuses: [
                PASSED_PAWN_BONUS_0,
                PASSED_PAWN_BONUS_1,
                PASSED_PAWN_BONUS_2,
                PASSED_PAWN_BONUS_3,
                PASSED_PAWN_BONUS_4,
                PASSED_PAWN_BONUS_5,
                PASSED_PAWN_BONUS_6,
                PASSED_PAWN_BONUS_7,
            ],
            rook_open_file_bonus: ROOK_OPEN_FILE_BONUS,
            rook_semi_open_file_bonus: ROOK_SEMI_OPEN_FILE_BONUS,
            king_mvvlva_value: KING_MVVLVA_VALUE,
            phase_weights: [
                PHASE_KNIGHT_WEIGHT,
                PHASE_BISHOP_WEIGHT,
                PHASE_ROOK_WEIGHT,
                PHASE_QUEEN_WEIGHT,
            ],
        }
    }
}

/// Default quantized network emitted by the self-play trainer. The path is
/// relative to the engine's current working directory.
pub const NNUE_PATH: &str = "nnue-best.bin";

/// Immutable weights are loaded only once across all engine threads.
static DEFAULT_NNUE_MODEL: OnceLock<nnue::NNuE> = OnceLock::new();

fn default_nnue_model() -> &'static nnue::NNuE {
    DEFAULT_NNUE_MODEL.get_or_init(|| {
        nnue::NNuE::load(NNUE_PATH).unwrap_or_else(|error| {
            panic!("Cannot load NNUE network '{NNUE_PATH}': {error}. Run the tuner or supply a trained network.")
        })
    })
}

thread_local! {
    static ACTIVE_EVAL_PARAMS: RefCell<EvalParams> =
        RefCell::new(EvalParams::default());

    // Optional override for this engine thread. None uses DEFAULT_NNUE_MODEL.
    static ACTIVE_NNUE_MODEL: RefCell<Option<std::rc::Rc<RefCell<nnue::NNuE>>>> =
        const { RefCell::new(None) };
}

/// Installs a network on the current thread and returns the previous one.
/// Passing None removes the override and restores the default network.
/// Construct or load the model before calling this function.
pub fn set_nnue_model(
    model: Option<std::rc::Rc<RefCell<nnue::NNuE>>>,
) -> Option<std::rc::Rc<RefCell<nnue::NNuE>>> {
    ACTIVE_NNUE_MODEL.with(|slot| slot.replace(model))
}

/// Returns the current thread's optional override without copying weights.
/// None means evaluate() uses the shared default network.
pub fn nnue_model() -> Option<std::rc::Rc<RefCell<nnue::NNuE>>> {
    ACTIVE_NNUE_MODEL.with(|slot| slot.borrow().clone())
}

/// Temporarily installs a network for a callback, restoring the old network
/// even if the callback unwinds. Nested scopes are supported.
pub fn with_nnue_model<R>(
    model: Option<std::rc::Rc<RefCell<nnue::NNuE>>>,
    f: impl FnOnce() -> R,
) -> R {
    struct Restore(Option<std::rc::Rc<RefCell<nnue::NNuE>>>);

    impl Drop for Restore {
        fn drop(&mut self) {
            // Take the previous value rather than moving it out of &mut self.
            let previous = self.0.take();
            ACTIVE_NNUE_MODEL.with(|slot| {
                // Drop the displaced network outside the RefCell borrow.
                let displaced = slot.replace(previous);
                drop(displaced);
            });
        }
    }

    let previous = set_nnue_model(model);
    let _restore = Restore(previous);
    f()
}

/// Call a function with specific evaluation parameters.
pub fn with_eval_params<R>(params: EvalParams, f: impl FnOnce() -> R) -> R {
    struct Restore(EvalParams);

    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_EVAL_PARAMS.with(|slot| {
                *slot.borrow_mut() = self.0;
            });
        }
    }

    let previous =
        ACTIVE_EVAL_PARAMS.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), params));

    let _restore = Restore(previous);

    f()
}

/// Call a function with the currently active evaluation parameters.
#[inline(always)]
pub(super) fn with_active_eval_params<R>(f: impl FnOnce(&EvalParams) -> R) -> R {
    ACTIVE_EVAL_PARAMS.with(|slot| f(&slot.borrow()))
}

/// Gets the value of a piece using the active evaluation parameters.
#[inline(always)]
pub fn get_piece_value(piece: Option<Piece>, mvvlva: bool) -> i16 {
    with_active_eval_params(|params| match piece {
        Some(Piece::Pawn) => params.piece_values[0] as i16,
        Some(Piece::Knight) => params.piece_values[1] as i16,
        Some(Piece::Bishop) => params.piece_values[2] as i16,
        Some(Piece::Rook) => params.piece_values[3] as i16,
        Some(Piece::Queen) => params.piece_values[4] as i16,
        Some(Piece::King) if mvvlva => params.king_mvvlva_value as i16,
        _ => 0,
    })
}

/// Ckecks to see if a move is an en-passant capture.
pub(crate) fn is_en_passant_capture(board: Board, chess_move: chess::ChessMove) -> bool {
    // In chess 3.2.0, Board::en_passant() returns the square occupied by the
    // pawn that just advanced two squares (not the empty FEN target square).
    // Convert that pawn square into the square onto which the capture lands.
    let Some(captured_pawn_square) = board.en_passant() else {
        return false;
    };

    if board.piece_on(captured_pawn_square) != Some(Piece::Pawn)
        || board.color_on(captured_pawn_square) == Some(board.side_to_move())
        || board.piece_on(chess_move.get_dest()).is_some()
        || board.piece_on(chess_move.get_source()) != Some(Piece::Pawn)
    {
        return false;
    }

    let direction: i8 = if board.side_to_move() == Color::White {
        1
    } else {
        -1
    };

    let captured_rank = sq_rank(captured_pawn_square);
    let target_rank: i8 = (captured_rank as i8) + direction;
    if !(0..8).contains(&target_rank) {
        return false;
    }

    let target = Square::make_square(
        chess::Rank::from_index(target_rank as usize),
        captured_pawn_square.get_file(),
    );

    let source = chess_move.get_source();
    let destination = chess_move.get_dest();

    destination == target
        && sq_file(source).abs_diff(sq_file(destination)) == 1
        && sq_rank(destination) as i8 - sq_rank(source) as i8 == direction
}

/// Calculates the endgame phase with specified parameters.
#[inline(always)]
pub fn get_endgame_phase_with_params(board: Board, params: &EvalParams) -> i8 {
    let max_phase = params.max_phase.max(1);
    let material_phase = (params.phase_weights[0] * board.pieces(Piece::Knight).popcnt() as i8
        + params.phase_weights[1] * board.pieces(Piece::Bishop).popcnt() as i8
        + params.phase_weights[2] * board.pieces(Piece::Rook).popcnt() as i8
        + params.phase_weights[3] * board.pieces(Piece::Queen).popcnt() as i8)
        .clamp(0, max_phase);
    max_phase - material_phase
}

/// Calculates the endgame phase.
#[inline(always)]
pub fn get_endgame_phase(board: Board) -> i8 {
    with_active_eval_params(|params| get_endgame_phase_with_params(board, params))
}

/// Borrow the active model for one inference operation. No network weights
/// are copied, and terminal/TT-only searches do not load the default model.
fn with_active_nnue<R>(f: impl FnOnce(&nnue::NNuE) -> R) -> R {
    ACTIVE_NNUE_MODEL.with(|slot| {
        let override_model = slot.borrow();
        match override_model.as_ref() {
            Some(model) => f(&model.borrow()),
            None => f(default_nnue_model()),
        }
    })
}

#[inline]
fn clamp_nnue(score: i32) -> i32 {
    // Reserve the mate-score range for actual checkmates detected by search.
    let limit = MATE_SCORE_THRESHOLD - 1;
    score.clamp(-limit, limit)
}

/// Evaluate an isolated position using the installed NNUE or the shared default
/// NNUE. Scores are White-relative centipawns, regardless of the side to move.
/// Missing or invalid default weights are an error, not a classical fallback.
pub fn evaluate(board: Board) -> i32 {
    let mut nnue_score: i32 = with_active_nnue(|model| model.evaluate(&board));

    clamp_nnue(nnue_score)
}

/// A lazy, stack-local accumulator frame in the search tree.
/// Frames are scoped to one search iteration (one active network). The root is
/// refreshed at most once, and child frames are computed only when a descendant
/// needs static evaluation. Re-searches reuse the same frame, while returning
/// from recursion automatically leaves the parent accumulator untouched.
pub(crate) struct EvaluationFrame<'a> {
    board: Board,
    parent: Option<&'a EvaluationFrame<'a>>,
    accumulator: OnceCell<nnue::Accumulator>,
}

impl<'a> EvaluationFrame<'a> {
    pub(crate) fn root(board: Board) -> Self {
        Self {
            board,
            parent: None,
            accumulator: OnceCell::new(),
        }
    }

    pub(crate) fn child(&self, board: Board) -> EvaluationFrame<'_> {
        EvaluationFrame {
            board,
            parent: Some(self),
            accumulator: OnceCell::new(),
        }
    }

    fn accumulator(&self, model: &nnue::NNuE) -> &nnue::Accumulator {
        self.accumulator.get_or_init(|| {
            if let Some(parent) = self.parent {
                let mut accumulator = parent.accumulator(model).clone();
                model.update_accumulator(&mut accumulator, &self.board);
                accumulator
            } else {
                model.refresh_accumulator(&self.board)
            }
        })
    }

    fn evaluate(&self) -> i32 {
        clamp_nnue(with_active_nnue(|model| {
            model.forward(self.accumulator(model))
        }))
    }
}

fn quiescence_search_core(board: Board, alpha: i32, beta: i32, ply: u16) -> i32 {
    let mut nodes_searched = 0;
    quiescence_search_with_frame(
        &EvaluationFrame::root(board),
        alpha,
        beta,
        ply,
        &mut nodes_searched,
    )
}

pub(crate) fn quiescence_search_with_frame(
    frame: &EvaluationFrame<'_>,
    mut alpha: i32,
    mut beta: i32,
    ply: u16,
    nodes_searched: &mut u64,
) -> i32 {
    let board = frame.board;
    *nodes_searched += 1;

    let board_color = board.side_to_move();
    let in_check = board.checkers().popcnt() != 0;

    // Generate legal moves once.
    let mut legal_moves = chess::MoveGen::new_legal(&board);
    let first_move = legal_moves.next();

    // Detect checkmate and stalemate.
    if first_move.is_none() {
        if in_check {
            return if board_color == Color::White {
                MATE_EVAL_BLACK + ply as i32
            } else {
                MATE_EVAL_WHITE - ply as i32
            };
        }

        return 0;
    }

    // Initialize stand-pat evaluation.
    let mut best_eval;
    if in_check {
        best_eval = if board_color == Color::White {
            MIN_EVAL
        } else {
            MAX_EVAL
        };
    } else {
        best_eval = frame.evaluate();

        match board_color {
            Color::White => {
                if best_eval >= beta {
                    return best_eval;
                }

                alpha = alpha.max(best_eval);
            }

            Color::Black => {
                if best_eval <= alpha {
                    return best_eval;
                }

                beta = beta.min(best_eval);
            }
        }
    }

    // Fixed-size stack allocation instead of Vec.
    // This only stores captures. The most captures / checks possible in any chess position is 32 (theortically).
    let mut moves: [Option<(i32, chess::ChessMove)>; 32] = std::array::from_fn(|_| None);
    let mut move_count = 0usize;

    // Collect captures and promotions, or all legal moves when in check.
    for chess_move in first_move.into_iter().chain(legal_moves) {
        let destination = chess_move.get_dest();

        let victim = board.piece_on(destination).or_else(|| {
            if is_en_passant_capture(board, chess_move) {
                Some(Piece::Pawn)
            } else {
                None
            }
        });

        let promotion = chess_move.get_promotion();

        if !in_check && victim.is_none() && promotion.is_none() {
            continue;
        }

        // MVV-LVA scoring.
        let victim_value = get_piece_value(victim, true);
        let attacker_value = get_piece_value(board.piece_on(chess_move.get_source()), true);

        let mut ordering_score = victim_value * 16 - attacker_value;

        // Promotion priority.
        if let Some(promoted_piece) = promotion {
            ordering_score += with_active_eval_params(|params| match promoted_piece {
                Piece::Knight => params.piece_values[1],
                Piece::Bishop => params.piece_values[2],
                Piece::Rook => params.piece_values[3],
                Piece::Queen => params.piece_values[4],
                _ => 0,
            }) as i16;
        }

        debug_assert!(move_count < moves.len());

        moves[move_count] = Some((ordering_score.into(), chess_move));
        move_count += 1;
    }

    // No tactical moves available.
    if move_count == 0 {
        return best_eval;
    }

    // Sort in descending MVV-LVA order.
    moves[..move_count].sort_unstable_by(|a, b| b.as_ref().unwrap().0.cmp(&a.as_ref().unwrap().0));

    // Search ordered moves.
    for entry in &moves[..move_count] {
        let (_, chess_move) = entry.as_ref().unwrap();

        let mut child_board = Board::default();
        board.make_move(*chess_move, &mut child_board);

        let child_frame = frame.child(child_board);
        let child_eval = quiescence_search_with_frame(
            &child_frame,
            alpha,
            beta,
            ply.saturating_add(1),
            nodes_searched,
        );

        match board_color {
            Color::White => {
                best_eval = best_eval.max(child_eval);
                alpha = alpha.max(child_eval);
            }

            Color::Black => {
                best_eval = best_eval.min(child_eval);
                beta = beta.min(child_eval);
            }
        }

        if alpha >= beta {
            break;
        }
    }

    best_eval
}

pub fn quiescence_search(board: Board) -> i32 {
    quiescence_search_core(board, MIN_EVAL, MAX_EVAL, 0)
}

pub(crate) fn quiescence_search_until_with_window(
    board: Board,
    alpha: i32,
    beta: i32,
    ply: u16,
    nodes_searched: &mut u64,
) -> i32 {
    quiescence_search_with_frame(
        &EvaluationFrame::root(board),
        alpha,
        beta,
        ply,
        nodes_searched,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[test]
    fn endgame_phase_increases_as_material_is_removed() {
        let king_and_queen: Board = "4k3/8/8/8/8/8/8/4K2Q w - - 0 1".parse().unwrap();
        with_eval_params(EvalParams::default(), || {
            assert_eq!(get_endgame_phase(Board::default()), 0);
            assert!(get_endgame_phase(king_and_queen) > 16);
        });
    }

    #[test]
    fn evaluate_and_quiescence_use_installed_nnue() {
        // Test integration with a deterministic network, not its playing strength.
        // No trained checkpoint is required to run this test.
        let model = Rc::new(RefCell::new(nnue::TrainableNNuE::new(7).quantize()));
        let board = Board::default();
        let limit = MATE_SCORE_THRESHOLD - 1;
        let expected = model.borrow().evaluate(&board).clamp(-limit, limit);

        with_nnue_model(Some(Rc::clone(&model)), || {
            assert_eq!(evaluate(board), expected);
            // The starting position has no captures or promotions.
            assert_eq!(quiescence_search(board), expected);
            with_nnue_model(None, || assert!(nnue_model().is_none()));
            assert!(Rc::ptr_eq(&nnue_model().unwrap(), &model));
        });
    }

    #[test]
    fn lazy_search_frames_reuse_parent_and_isolate_siblings() {
        let model = Rc::new(RefCell::new(nnue::TrainableNNuE::new(19).quantize()));
        let board = Board::default();
        let root = EvaluationFrame::root(board);
        let a = root.child(board.make_move_new("e2e4".parse().unwrap()));
        let b = root.child(board.make_move_new("d2d4".parse().unwrap()));
        let grandchild = a.child(a.board.make_move_new("e7e5".parse().unwrap()));
        assert!(root.accumulator.get().is_none());
        assert!(a.accumulator.get().is_none());
        with_nnue_model(Some(Rc::clone(&model)), || {
            assert_eq!(grandchild.evaluate(), evaluate(grandchild.board));
            assert!(root.accumulator.get().is_some());
            assert!(a.accumulator.get().is_some());
            assert!(b.accumulator.get().is_none());
            let cached = grandchild.accumulator.get().unwrap() as *const _;
            assert_eq!(b.evaluate(), evaluate(b.board));
            assert_eq!(a.evaluate(), evaluate(a.board));
            assert_eq!(root.evaluate(), evaluate(board));
            assert_eq!(grandchild.evaluate(), evaluate(grandchild.board));
            assert_eq!(cached, grandchild.accumulator.get().unwrap() as *const _);
        });
    }

    #[test]
    fn quiescence_handles_terminal_positions_without_nnue() {
        let mate: Board = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
        let stalemate: Board = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
        assert_eq!(quiescence_search(mate), MATE_EVAL_WHITE);
        assert_eq!(quiescence_search(stalemate), 0);
    }
}
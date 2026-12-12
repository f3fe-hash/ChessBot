use chess::{Board, Color, Piece, Square};
use std::time::Instant;

const PAWN_VALUE: i32 = 100;
const KNIGHT_VALUE: i32 = 300;
const BISHOP_VALUE: i32 = 320;
const ROOK_VALUE: i32 = 500;
const QUEEN_VALUE: i32 = 900;

const PIECE_VALUE_MULTIPLIER: i32 = 1;
const PST_MULTIPLIER: i32 = 1;
const MAX_PHASE: i32 = 24;
const MOP_UP_BONUS_PER_STEP: i32 = 10;

pub const MIN_EVAL: i32 = i32::MIN;
pub const MAX_EVAL: i32 = i32::MAX;

pub const MATE_EVAL_WHITE: i32 = 100000;
pub const MATE_EVAL_BLACK: i32 = -100000;
pub const MATE_SCORE_THRESHOLD: i32 = MATE_EVAL_WHITE - u8::MAX as i32;

const PAWN_MIDDLE_PST: [i32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0, 98, 134, 61, 95, 68, 126, 34, -11, -6, 7, 26, 31, 65, 56, 25, -20, -14,
    13, 6, 21, 23, 12, 17, -23, -27, -2, -5, 12, 17, 6, 10, -25, -26, -4, -4, -10, 3, 3, 33, -12,
    -35, -1, -20, -23, -15, 24, 38, -22, 0, 0, 0, 0, 0, 0, 0, 0,
];

const PAWN_END_PST: [i32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0, 178, 173, 158, 134, 147, 132, 165, 187, 94, 100, 85, 67, 56, 53, 82,
    84, 32, 24, 13, 5, -2, 4, 17, 17, 13, 9, -3, -7, -7, -8, 3, -1, 4, 7, -6, 1, 0, -5, -1, -8, 13,
    8, 8, 10, 13, 0, 2, -7, 0, 0, 0, 0, 0, 0, 0, 0,
];

const KNIGHT_MIDDLE_PST: [i32; 64] = [
    -167, -89, -34, -49, 61, -97, -15, -107, -73, -41, 72, 36, 23, 62, 7, -17, -47, 60, 37, 65, 84,
    129, 73, 44, -9, 17, 19, 53, 37, 69, 18, 22, -13, 4, 16, 13, 28, 19, 21, -8, -23, -9, 12, 10,
    19, 17, 25, -16, -29, -53, -12, -3, -1, 18, -14, -19, -105, -21, -58, -33, -17, -28, -19, -23,
];

const KNIGHT_END_PST: [i32; 64] = [
    -58, -38, -13, -28, -31, -27, -63, -99, -25, -8, -25, -2, -9, -25, -24, -52, -24, -20, 10, 9,
    -1, -9, -19, -41, -17, 3, 22, 22, 22, 11, 8, -18, -18, -6, 16, 25, 16, 17, 4, -18, -23, -3, -1,
    15, 10, -3, -20, -22, -42, -20, -10, -5, -2, -20, -23, -44, -29, -51, -23, -15, -22, -18, -50,
    -64,
];

const BISHOP_MIDDLE_PST: [i32; 64] = [
    -29, 4, -82, -37, -25, -42, 7, -8, -26, 16, -18, -13, 30, 59, 18, -47, -16, 37, 43, 40, 35, 50,
    37, -2, -4, 5, 19, 50, 37, 37, 7, -2, -6, 13, 13, 26, 34, 12, 10, 4, 0, 15, 15, 15, 14, 27, 18,
    10, 4, 15, 16, 0, 7, 21, 33, 1, -33, -3, -14, -21, -13, -12, -39, -21,
];

const BISHOP_END_PST: [i32; 64] = [
    -14, -21, -11, -8, -7, -9, -17, -24, -8, -4, 7, -12, -3, -13, -4, -14, 2, -8, 0, -1, -2, 6, 0,
    4, -3, 9, 12, 9, 14, 10, 3, 2, -6, 3, 13, 19, 7, 10, -3, -9, -12, -3, 8, 10, 13, 3, -7, -15,
    -14, -18, -7, -1, 4, -9, -15, -27, -23, -9, -23, -5, -9, -16, -5, -17,
];

const ROOK_MIDDLE_PST: [i32; 64] = [
    32, 42, 32, 51, 63, 9, 31, 43, 27, 32, 58, 62, 80, 67, 26, 44, -5, 19, 26, 36, 17, 45, 61, 16,
    -24, -11, 7, 26, 24, 35, -8, -20, -36, -26, -12, -1, 9, -7, 6, -23, -45, -25, -16, -17, 3, 0,
    -5, -33, -44, -16, -20, -9, -1, 11, -6, -71, -19, -13, 1, 17, 16, 7, -37, -26,
];

const ROOK_END_PST: [i32; 64] = [
    13, 10, 18, 15, 12, 12, 8, 5, 11, 13, 13, 11, -3, 3, 8, 3, 7, 7, 7, 5, 4, -3, -5, -3, 4, 3, 13,
    1, 2, 1, -1, 2, 3, 5, 8, 4, -5, -6, -8, -11, -4, 0, -5, -1, -7, -12, -8, -16, -6, -6, 0, 2, -9,
    -9, -11, -3, -9, 2, 3, -1, -5, -13, 4, -20,
];

const QUEEN_MIDDLE_PST: [i32; 64] = [
    -28, 0, 29, 12, 59, 44, 43, 45, -24, -39, -5, 1, -16, 57, 28, 54, -13, -17, 7, 8, 29, 56, 47,
    57, -27, -27, -16, -16, -1, 17, -2, 1, -9, -26, -9, -10, -2, -4, 3, -3, -14, 2, -11, -2, -5, 2,
    14, 5, -35, -8, 11, 2, 8, 15, -3, 1, -1, -18, -9, 10, -15, -25, -31, -50,
];

const QUEEN_END_PST: [i32; 64] = [
    -9, 22, 22, 27, 27, 19, 10, 20, -17, 20, 32, 41, 58, 25, 30, 0, -20, 6, 9, 49, 47, 35, 19, 9,
    3, 22, 24, 45, 57, 40, 57, 36, -18, 28, 19, 47, 31, 34, 39, 23, -16, -27, 15, 6, 9, 17, 10, 5,
    -22, -23, -30, -16, -16, -23, -36, -32, -33, -28, -22, -43, -5, -32, -20, -41,
];

const KING_MIDDLE_PST: [i32; 64] = [
    -65, 23, 16, -15, -56, -34, 2, 13, 29, -1, -20, -7, -8, -4, -38, -29, -9, 24, 2, -16, -20, 6,
    22, -22, -17, -20, -12, -27, -30, -25, -14, -36, -49, -1, -27, -39, -46, -44, -33, -51, -14,
    -14, -22, -46, -44, -30, -15, -27, 1, 7, -8, -64, -43, -16, 9, 8, -15, 36, 12, -54, 8, -28, 24,
    14,
];

const KING_END_PST: [i32; 64] = [
    -74, -35, -18, -18, -11, 15, 4, -17, -12, 17, 14, 17, 17, 38, 23, 11, 10, 17, 23, 15, 20, 45,
    44, 13, -8, 22, 24, 27, 26, 33, 26, 3, -18, -4, 21, 24, 27, 23, 9, -11, -19, -3, 11, 21, 23,
    16, 7, -9, -27, -11, 4, 13, 14, 4, -5, -17, -53, -34, -21, -11, -28, -14, -24, -43,
];

fn get_pst_index(i: u8, color: Color) -> usize {
    if color == Color::White {
        i as usize
    } else {
        (i ^ 56) as usize // Flips the bits for the ranks.
    }
}

fn square_distance(a: Square, b: Square) -> i32 {
    let file_distance = a.get_file().to_index().abs_diff(b.get_file().to_index());
    let rank_distance = a.get_rank().to_index().abs_diff(b.get_rank().to_index());
    file_distance.max(rank_distance) as i32
}

fn has_mating_material(board: Board, color: Color) -> bool {
    let bishops = (board.pieces(Piece::Bishop) & board.color_combined(color)).popcnt();
    let knights = (board.pieces(Piece::Knight) & board.color_combined(color)).popcnt();
    let has_major_piece = (board.pieces(Piece::Queen) & board.color_combined(color)).popcnt() > 0
        || (board.pieces(Piece::Rook) & board.color_combined(color)).popcnt() > 0;

    has_major_piece || bishops >= 2 || (bishops > 0 && knights > 0)
}

fn mop_up_eval(board: Board, material: [i32; 2]) -> i32 {
    if board.pieces(Piece::Pawn).popcnt() > 0 {
        return 0;
    }

    let material_diff = material[0] - material[1];
    if material_diff == 0 {
        return 0;
    }

    let winning_color = if material_diff > 0 {
        Color::White
    } else {
        Color::Black
    };
    if !has_mating_material(board, winning_color) {
        return 0;
    }

    let losing_color = if winning_color == Color::White {
        Color::Black
    } else {
        Color::White
    };
    let winning_king = board.king_square(winning_color);
    let losing_king = board.king_square(losing_color);
    let file = losing_king.get_file().to_index();
    let rank = losing_king.get_rank().to_index();
    let edge_distance = file.min(7 - file).min(rank).min(7 - rank) as i32;
    let bonus = MOP_UP_BONUS_PER_STEP
        * (7 - square_distance(winning_king, losing_king) + 3 - edge_distance);

    if winning_color == Color::White {
        bonus
    } else {
        -bonus
    }
}

pub fn get_piece_value(piece: Option<Piece>, mvvlva: bool) -> i16 {
    match piece {
        Some(Piece::Pawn) => PAWN_VALUE as i16,
        Some(Piece::Knight) => KNIGHT_VALUE as i16,
        Some(Piece::Bishop) => BISHOP_VALUE as i16,
        Some(Piece::Rook) => ROOK_VALUE as i16,
        Some(Piece::Queen) => QUEEN_VALUE as i16,

        Some(Piece::King) => {
            if mvvlva {
                2000
            } else {
                0
            }
        }

        None => 0,
    }
}

pub(crate) fn is_en_passant_capture(board: Board, chess_move: chess::ChessMove) -> bool {
    let Some(pawn_square) = board.en_passant() else {
        return false;
    };
    if board.piece_on(chess_move.get_dest()).is_some() {
        return false;
    }

    pawn_square.get_file() == chess_move.get_dest().get_file()
        && pawn_square
            .get_rank()
            .to_index()
            .abs_diff(chess_move.get_dest().get_rank().to_index())
            == 1
}

pub fn evaluate(board: Board) -> i32 {
    // Scores are always from White's point of view.
    let phase = (board.pieces(Piece::Knight).popcnt() as i32
        + board.pieces(Piece::Bishop).popcnt() as i32
        + 2 * board.pieces(Piece::Rook).popcnt() as i32
        + 4 * board.pieces(Piece::Queen).popcnt() as i32)
        .min(MAX_PHASE);
    let endgame_phase = MAX_PHASE - phase;
    let mut eval = 0i32;
    let mut pawn_files = [[0u8; 8]; 2];
    let mut pawn_ranks = [[0u8; 8]; 2];
    let mut bishop_count = [0u8; 2];
    let mut rook_files = [[0u8; 8]; 2];
    let mut material_by_side = [0i32; 2];

    // Iterate occupied squares only, avoiding lookups for empty squares.
    for sq in *board.combined() {
        let i = sq.to_index();
        let piece = board.piece_on(sq).expect("occupied square has a piece");
        let color = board.color_on(sq).expect("occupied square has a color");
        let side = if color == Color::White { 0 } else { 1 };
        let sign = if side == 0 { 1 } else { -1 };
        let pst_idx = get_pst_index(i as u8, color);

        let (material, midgame_pst, endgame_pst) = match piece {
            Piece::Pawn => {
                let file = (i % 8) as usize;
                let rank = (i / 8) as usize;
                pawn_files[side][file] += 1;
                pawn_ranks[side][file] |= 1 << rank;
                (PAWN_VALUE, PAWN_MIDDLE_PST[pst_idx], PAWN_END_PST[pst_idx])
            }
            Piece::Knight => (
                KNIGHT_VALUE,
                KNIGHT_MIDDLE_PST[pst_idx],
                KNIGHT_END_PST[pst_idx],
            ),
            Piece::Bishop => {
                bishop_count[side] += 1;
                (
                    BISHOP_VALUE,
                    BISHOP_MIDDLE_PST[pst_idx],
                    BISHOP_END_PST[pst_idx],
                )
            }
            Piece::Rook => {
                rook_files[side][(i % 8) as usize] += 1;
                (ROOK_VALUE, ROOK_MIDDLE_PST[pst_idx], ROOK_END_PST[pst_idx])
            }
            Piece::Queen => (
                QUEEN_VALUE,
                QUEEN_MIDDLE_PST[pst_idx],
                QUEEN_END_PST[pst_idx],
            ),
            Piece::King => (0, KING_MIDDLE_PST[pst_idx], KING_END_PST[pst_idx]),
        };

        let pst = (midgame_pst * phase + endgame_pst * endgame_phase) / MAX_PHASE;
        material_by_side[side] += material;
        eval += sign * (material * PIECE_VALUE_MULTIPLIER + pst * PST_MULTIPLIER);
    }

    // Bishop pair.
    for side in 0..2 {
        if bishop_count[side] >= 2 {
            eval += if side == 0 { 30 } else { -30 };
        }
    }

    // Pawn structure and passed-pawn bonuses.
    for side in 0..2 {
        let sign = if side == 0 { 1 } else { -1 };
        let enemy = 1 - side;

        for file in 0..8 {
            let count = pawn_files[side][file];

            // Penalize every pawn beyond the first on a file.
            if count > 1 {
                eval -= sign * 12 * (count as i32 - 1);
            }

            if count == 0 {
                continue;
            }

            // Isolated pawns have no friendly pawn on either adjacent file.
            let has_left = file > 0 && pawn_files[side][file - 1] != 0;
            let has_right = file < 7 && pawn_files[side][file + 1] != 0;
            if !has_left && !has_right {
                eval -= sign * 10 * count as i32;
            }

            // Passed pawn: no opposing pawn on its file or adjacent files
            // can stop or capture it.
            let mut adjacent_enemy_pawns = 0u8;
            let start = file.saturating_sub(1);
            let end = (file + 1).min(7);
            for enemy_file in start..=end {
                adjacent_enemy_pawns |= pawn_ranks[enemy][enemy_file];
            }

            let mut ranks = pawn_ranks[side][file];
            while ranks != 0 {
                let rank = ranks.trailing_zeros() as usize;
                ranks &= ranks - 1;

                let is_passed = if side == 0 {
                    // A White pawn is blocked by enemy pawns on higher ranks.
                    rank == 7 || adjacent_enemy_pawns >> (rank + 1) == 0
                } else {
                    // A Black pawn is blocked by enemy pawns on lower ranks.
                    rank == 0 || (adjacent_enemy_pawns & ((1u16 << rank) as u8 - 1)) == 0
                };

                if is_passed {
                    let advance = if side == 0 { rank } else { 7 - rank };
                    let bonus = [0, 5, 10, 20, 35, 60, 100, 0][advance];
                    eval += sign * bonus;
                }
            }
        }
    }

    // Rooks are more effective on open and semi-open files.
    for side in 0..2 {
        let sign = if side == 0 { 1 } else { -1 };
        for file in 0..8 {
            if rook_files[side][file] == 0 {
                continue;
            }
            let bonus = if pawn_files[0][file] == 0 && pawn_files[1][file] == 0 {
                15
            } else if pawn_files[side][file] == 0 {
                8
            } else {
                0
            };
            eval += sign * bonus * rook_files[side][file] as i32;
        }
    }

    eval + mop_up_eval(board, material_by_side)
}

fn quiescence_search_core(board: Board, alpha: i32, beta: i32, ply: u16) -> i32 {
    let mut nodes_searched = 0;
    quiescence_search_until(board, alpha, beta, ply, None, &mut nodes_searched)
        .expect("an unlimited quiescence search cannot time out")
}

fn quiescence_search_until(
    board: Board,
    mut alpha: i32,
    mut beta: i32,
    ply: u16,
    deadline: Option<Instant>,
    nodes_searched: &mut u64,
) -> Option<i32> {
    *nodes_searched += 1;
    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
        return None;
    }

    let board_color = board.side_to_move();
    let in_check = board.checkers().popcnt() > 0;

    // Generate legal moves once. Board::status() also generates moves, so
    // calling it here and then constructing MoveGen again did duplicate work.
    let mut legal_moves = chess::MoveGen::new_legal(&board);
    let first_move = legal_moves.next();

    if first_move.is_none() {
        if in_check {
            return Some(if board_color == Color::White {
                MATE_EVAL_BLACK + ply as i32
            } else {
                MATE_EVAL_WHITE - ply as i32
            });
        }
        return Some(0); // Stalemate.
    }

    let mut best_eval;
    if in_check {
        best_eval = if board_color == Color::White {
            MIN_EVAL
        } else {
            MAX_EVAL
        };
    } else {
        best_eval = evaluate(board);

        match board_color {
            Color::White => {
                if best_eval >= beta {
                    return Some(best_eval);
                }
                alpha = alpha.max(best_eval);
            }
            Color::Black => {
                if best_eval <= alpha {
                    return Some(best_eval);
                }
                beta = beta.min(best_eval);
            }
        }
    }

    for legal_move in first_move.into_iter().chain(legal_moves) {
        let is_capture = board.piece_on(legal_move.get_dest()).is_some()
            || is_en_passant_capture(board, legal_move);
        let is_promotion = legal_move.get_promotion().is_some();

        if !in_check && !is_capture && !is_promotion {
            continue;
        }

        let mut child_board = Board::default();
        board.make_move(legal_move, &mut child_board);
        let eval = quiescence_search_until(
            child_board,
            alpha,
            beta,
            ply.saturating_add(1),
            deadline,
            nodes_searched,
        )?;

        match board_color {
            Color::White => {
                if eval > best_eval {
                    best_eval = eval;
                }
                alpha = alpha.max(eval);
            }
            Color::Black => {
                if eval < best_eval {
                    best_eval = eval;
                }
                beta = beta.min(eval);
            }
        }

        if alpha >= beta {
            break;
        }
    }

    Some(best_eval)
}

pub fn quiescence_search(board: Board) -> i32 {
    quiescence_search_core(board, MIN_EVAL, MAX_EVAL, 0)
}

pub(crate) fn quiescence_search_until_with_window(
    board: Board,
    alpha: i32,
    beta: i32,
    ply: u16,
    deadline: Option<Instant>,
    nodes_searched: &mut u64,
) -> Option<i32> {
    quiescence_search_until(board, alpha, beta, ply, deadline, nodes_searched)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starting_position_evaluation_is_balanced() {
        assert_eq!(evaluate(Board::default()), 0);
    }

    #[test]
    fn endgame_king_prefers_centralization() {
        let centralized: Board = "7k/8/8/8/4K3/8/8/8 w - - 0 1".parse().unwrap();
        let uncentralized: Board = "7k/8/8/8/8/8/8/K7 w - - 0 1".parse().unwrap();

        assert!(evaluate(centralized) > evaluate(uncentralized));
    }

    #[test]
    fn a_bad_piece_square_does_not_erase_a_knights_material_value() {
        let board: Board = "4k3/8/8/8/8/8/8/N3K3 w - - 0 1".parse().unwrap();

        assert!(evaluate(board) >= 200);
    }

    #[test]
    fn mop_up_evaluation_rewards_king_approach() {
        let close: Board = "4k3/8/8/4K3/8/8/8/7Q w - - 0 1".parse().unwrap();
        let far: Board = "4k3/8/8/8/8/8/8/K6Q w - - 0 1".parse().unwrap();

        assert!(evaluate(close) > evaluate(far));
    }

    #[test]
    fn mop_up_evaluation_rewards_driving_the_losing_king_to_the_edge() {
        let edge: Board = "4k3/8/8/4K3/8/8/8/7Q w - - 0 1".parse().unwrap();
        let center: Board = "8/8/8/1k2K3/8/8/8/7Q w - - 0 1".parse().unwrap();

        assert!(mop_up_eval(edge, [900, 0]) > mop_up_eval(center, [900, 0]));
    }

    #[test]
    fn mop_up_evaluation_does_not_apply_to_pawn_or_insufficient_mating_material() {
        let pawn_endgame: Board = "7k/8/8/8/8/8/P7/K7 w - - 0 1".parse().unwrap();
        let lone_knight: Board = "7k/8/8/8/8/8/8/KN6 w - - 0 1".parse().unwrap();

        assert_eq!(mop_up_eval(pawn_endgame, [100, 0]), 0);
        assert_eq!(mop_up_eval(lone_knight, [300, 0]), 0);
    }

    #[test]
    fn searches_captures_past_the_nominal_leaf() {
        let board: Board = "3rk3/8/8/8/3Q4/8/8/4K3 b - - 0 1".parse().unwrap();

        assert!(quiescence_search(board) < evaluate(board) - 500);
    }

    #[test]
    fn searches_all_legal_moves_when_in_check() {
        let board: Board = "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1".parse().unwrap();

        assert_ne!(quiescence_search(board), evaluate(board));
    }
}

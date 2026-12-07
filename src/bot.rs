use std::i32;
use chess::{Board, BoardStatus, Color, EMPTY, MoveGen, Piece, Square};

pub const MIN_EVAL: i32 = i32::MIN;
pub const MAX_EVAL: i32 = i32::MAX;

fn evaluate(board: Board) -> i32 {
    let mut eval: i32 = 0;
    for i in 0..64 {
        let sq: Square;
        unsafe {
            sq = Square::new(i);
        } // For some reason, this (Square::new) is unsafe, idk why.

        let mut piece_value: i32 = 0;
        match board.piece_on(sq) {
            Some(Piece::Pawn) => {
                piece_value += 100;
            }
            Some(Piece::Knight) => {
                piece_value += 300;
            }
            Some(Piece::Bishop) => {
                piece_value += 320;
            }
            Some(Piece::Rook) => {
                piece_value += 500;
            }
            Some(Piece::Queen) => {
                piece_value += 900;
            }

            // Unused
            Some(Piece::King) => {
                continue;
            }
            None => {
                continue;
            }
        }

        match board.color_on(sq) {
            Some(Color::White) => {
                eval += piece_value;
            }

            Some(Color::Black) => {
                eval -= piece_value;
            }

            None => {}
        }
    }

    eval
}

fn search_core(board: Board, depth: u8, mut alpha: i32, mut beta: i32) -> i32 {
    let board_color: Color = board.side_to_move();
    if depth == 0 {
        // Leaf node. Evaluate position.
        let status: BoardStatus = board.status();
        if status == BoardStatus::Ongoing {
            return evaluate(board);
        } else if status == BoardStatus::Checkmate {
            if board_color == Color::White {
                return MIN_EVAL;
            } else {
                return MAX_EVAL;
            }
        } else {
            // Stalemate
            return 0;
        }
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
        let eval: i32 = search_core(result_board, depth - 1, alpha, beta);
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

    return best_eval;
}

pub fn search(board: Board, depth: u8) -> i32 {
    return search_core(board, depth, MIN_EVAL, MAX_EVAL);
}
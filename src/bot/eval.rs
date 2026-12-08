use chess::{Board, Color, Piece, Square};

pub fn evaluate(board: Board) -> i32 {
    let mut eval: i32 = 0;
    for i in 0..64 {
        let sq: Square;
        unsafe {
            sq = Square::new(i);
        } // For some reason, this (Square::new) is unsafe.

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
            Some(Piece::King) => {}
            None => {}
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
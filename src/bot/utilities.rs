use chess::{Board, Color, Piece, Square};

/// Returns the file of a square.
#[inline(always)]
pub fn sq_file(sq: Square) -> u8 {
    sq.get_file().to_index() as u8
}

/// Returns the file of a square.
#[inline(always)]
pub fn sq_rank(sq: Square) -> u8 {
    sq.get_rank().to_index() as u8
}

/// Calculates how many of a certain type of piece of a specific color there are on the board.
#[inline(always)]
pub fn num_color_pieces(board: Board, piece: Piece, color: Color) -> u8 {
    let pieces = board.pieces(piece) & board.color_combined(color);
    pieces.popcnt() as u8
}

/// Calculates how many of a certain type of piece there are on the board.
#[inline(always)]
pub fn num_pieces(board: Board, piece: Piece) -> u8 {
    let pieces = board.pieces(piece);
    pieces.popcnt() as u8
}
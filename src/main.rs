pub mod bot;
use bot::search;
use chess::{Board, ChessMove};
use std::str::FromStr;

fn main() {
    let board = Board::from_str("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").expect("How the hell did loading a fen go wrong?");
    let mut chess_board = Board::default();
    let move_ = ChessMove::from_san(&board, "e4").expect("e4 is valid in the initial position");

    // Make move
    board.make_move(move_, &mut chess_board);

    println!("Hello, world!");
    println!("Eval depth 1: {}", search(chess_board, 1));
    println!("Eval depth 2: {}", search(chess_board, 2));
    println!("Eval depth 3: {}", search(chess_board, 3));
    println!("Eval depth 4: {}", search(chess_board, 4));
}

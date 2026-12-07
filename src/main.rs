pub mod bot;
use bot::{ChessBot, create_chess_bot};
use chess::{Board, ChessMove};
use std::str::FromStr;

//use crate::bot::create_chess_bot;

fn main() {
    let board = Board::from_str("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").expect("How the hell did loading a fen go wrong?");
    let mut chess_board = Board::default();
    let move_ = ChessMove::from_san(&board, "e4").expect("e4 is valid in the initial position");

    // Make move
    board.make_move(move_, &mut chess_board);

    let mut bot: ChessBot = create_chess_bot();

    println!("Hello, world!");
    println!("Eval depth 5: {}", bot.search(chess_board, 5));
    println!("Eval depth 6: {}", bot.search(chess_board, 6));
}

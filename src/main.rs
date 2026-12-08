pub mod bot;
use bot::{ChessBot, create_chess_bot};
use chess::Board;
use std::str::FromStr;

//use crate::bot::create_chess_bot;

fn main() {
    let board = Board::from_str("8/8/4P2P/6K1/8/4p3/2k5/8 w - - 0 1").expect("fen parsing failed");

    let mut bot: ChessBot = create_chess_bot();

    println!("Hello, world!");
    println!("Eval depth 7: {}", bot.search(board, 7));
    println!("Eval depth 8: {}", bot.search(board, 8));
    println!("Eval depth 9: {}", bot.search(board, 9));
    println!("Eval depth 10: {}", bot.search(board, 10));
}

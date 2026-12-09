pub mod bot;
use bot::{ChessBot, create_chess_bot};
use chess::Board;
use std::str::FromStr;

//use crate::bot::create_chess_bot;

fn main() {
    // Opening: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1
    // Scholar's mate: rnbqkbnr/pppp1ppp/8/4p3/6P1/4NP2/PPPPP2P/RNBQKB1R b KQkq - 0 1
    // Midgame-opening: r1bqk2r/ppppbppp/2n2n2/4p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 b kq - 0 1
    // Pawn endgame: 8/8/6P1/1k6/4K3/8/8/8 w - - 0 1
    // Queen-pawn endgame: 8/8/8/8/4K1Q1/8/5k2/8 b - - 0 1
    let board: Board = Board::from_str("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1").expect("fen parsing failed");

    let mut bot: ChessBot = create_chess_bot();

    println!("Hello, world!");

    for i in 1..16 {
        println!("Eval depth {}: {}", i, bot.search(board, i));
    }
}

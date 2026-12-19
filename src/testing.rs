#[path = "bot/eval.rs"]
pub mod eval;

use chess::Board;
use eval::evaluate;
use std::time::Instant;

fn main() {
    let board = Board::default();

    // Run evaluation multiple times to get an accurate average
    const ITERATIONS: usize = 1000;
    let mut total_duration: u128 = 0;

    for _ in 0..ITERATIONS {
        let time1 = Instant::now();
        let _eval = evaluate(board);
        let time2 = Instant::now();
        total_duration += time2.duration_since(time1).as_nanos();
    }

    let avg_duration_ns = (total_duration / ITERATIONS as u128) as u64;

    println!("Average evaluation duration: {}ns", avg_duration_ns);
}

#[path = "bot/eval.rs"]
pub mod eval;

use chess::Board;
use eval::{evaluate, quiescence_search};
use std::hint::black_box;
use std::time::Instant;

const SAMPLES: usize = 7;
const WARMUP: usize = 256;

fn benchmark(
    name: &str,
    iterations: usize,
    mut operation: impl FnMut() -> i32,
) {
    // Warm up CPU caches and branch predictors.
    for _ in 0..WARMUP {
        black_box(operation());
    }

    let mut timings = Vec::with_capacity(SAMPLES);

    for _ in 0..SAMPLES {
        let start = Instant::now();

        for _ in 0..iterations {
            black_box(operation());
        }

        let elapsed = start.elapsed();

        let ns_per_operation =
            elapsed.as_nanos() as f64 / iterations as f64;

        timings.push(ns_per_operation);
    }

    timings.sort_by(f64::total_cmp);

    let median = timings[SAMPLES / 2];
    let minimum = timings[0];
    let maximum = timings[SAMPLES - 1];

    println!(
        "{:<30} Median: {:>10.2} ns | Min: {:>10.2} ns | Max: {:>10.2} ns",
        name, median, minimum, maximum
    );
}

fn main() {
    let positions = [
        (
            "Starting position",
            Board::default(),
        ),
        (
            "Middlegame",
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1"
                .parse()
                .unwrap(),
        ),
        (
            "Tactical position",
            "3rk3/8/8/8/3Q4/8/8/4K3 b - - 0 1"
                .parse()
                .unwrap(),
        ),
        (
            "King in check",
            "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1"
                .parse()
                .unwrap(),
        ),
    ];

    println!("=== Standard Evaluation ===");

    for (name, board) in positions {
        benchmark(
            name,
            100_000,
            || evaluate(black_box(board)),
        );
    }

    println!("\n=== Quiescence Search ===");

    for (name, board) in positions {
        // Collect node count separately from the timed benchmark.
        let mut nodes = 0;

        eval::quiescence_search_until_with_window(
            board,
            eval::MIN_EVAL,
            eval::MAX_EVAL,
            0,
            &mut nodes,
        );

        println!("\n{} ({} qnodes):", name, nodes);

        benchmark(
            "Quiescence search",
            1_000,
            || quiescence_search(black_box(board)),
        );
    }
}
//! NNUE reinforcement-style self-play trainer.
//! Run: cargo run --release --bin tuner
//! Uses bot/nnue.rs; no external training dataset or additional crates.

#[path = "bot/nnue.rs"]
mod nnue;

use chess::{Board, BoardStatus, ChessMove, Color, MoveGen, Piece};
use nnue::{MAX_TARGET_CP, NNuE, SplitMix64, TrainableNNuE, TrainingSample};
use std::{collections::VecDeque, io, time::Instant};

// Self-play and optimization settings.
const ROUNDS: usize = 2048;
const GAMES_PER_ROUND: usize = 16;
const SEARCH_DEPTH: u8 = 2;
const RANDOM_OPENING_PLIES: usize = 6;
const MAX_PLIES: usize = 240;
const EXPLORATION_PROBABILITY: f32 = 0.05;
const EXPLORATION_PLIES: usize = 40;
const TD_LAMBDA: f32 = 0.70;
const RESULT_WEIGHT: f32 = 0.75;
const REPLAY_CAPACITY: usize = 10_000_000;
const UPDATES_PER_ROUND: usize = 32;
const BATCH_SIZE: usize = 512;
const LEARNING_RATE: f32 = 0.03;
const SEED: u64 = 0x4D59_5DF4_D0F3_3176;
const OUTPUT: &str = "nnue.bin";

// Early self-play needs a useful gradient before the random network can
// distinguish moves. This material prior decays to zero over these rounds.
const MATERIAL_WARMUP_ROUNDS: usize = 128;
const MATE: i32 = 30_000;
const INF: i32 = 32_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    WhiteWin,
    Draw,
    BlackWin,
    Truncated,
}

impl Outcome {
    fn white_value(self) -> Option<f32> {
        match self {
            Self::WhiteWin => Some(MAX_TARGET_CP),
            Self::BlackWin => Some(-MAX_TARGET_CP),
            Self::Draw => Some(0.0),
            Self::Truncated => None,
        }
    }
}

fn terminal(board: &Board, history: &[u64], halfmoves: usize) -> Option<Outcome> {
    match board.status() {
        BoardStatus::Checkmate => {
            return Some(if board.side_to_move() == Color::White {
                Outcome::BlackWin
            } else {
                Outcome::WhiteWin
            });
        }
        BoardStatus::Stalemate => return Some(Outcome::Draw),
        BoardStatus::Ongoing => {}
    }
    let hash = board.get_hash();
    if halfmoves >= 100 || history.iter().filter(|&&h| h == hash).count() >= 3 {
        return Some(Outcome::Draw);
    }
    // Safe subset of insufficient-material draws.
    if [Piece::Pawn, Piece::Rook, Piece::Queen]
        .iter()
        .all(|&p| board.pieces(p).popcnt() == 0)
        && board.pieces(Piece::Bishop).popcnt() + board.pieces(Piece::Knight).popcnt() <= 1
    {
        return Some(Outcome::Draw);
    }
    None
}

fn material(board: &Board) -> f32 {
    let mut score = 0.0;
    for (piece, value) in [
        (Piece::Pawn, 100.0),
        (Piece::Knight, 320.0),
        (Piece::Bishop, 330.0),
        (Piece::Rook, 500.0),
        (Piece::Queen, 900.0),
    ] {
        score += ((*board.pieces(piece) & *board.color_combined(Color::White)).popcnt() as f32
            - (*board.pieces(piece) & *board.color_combined(Color::Black)).popcnt() as f32)
            * value;
    }
    score.clamp(-MAX_TARGET_CP, MAX_TARGET_CP)
}

fn side_score(board: &Board, white_score: i32) -> i32 {
    if board.side_to_move() == Color::White {
        white_score
    } else {
        -white_score
    }
}

fn next_halfmoves(board: &Board, mv: ChessMove, halfmoves: usize) -> usize {
    if board.piece_on(mv.get_source()) == Some(Piece::Pawn)
        || board.piece_on(mv.get_dest()).is_some()
    {
        0
    } else {
        halfmoves + 1
    }
}

fn ordered_moves(board: &Board) -> Vec<ChessMove> {
    let mut moves: Vec<_> = MoveGen::new_legal(board).collect();
    moves.sort_unstable_by_key(|&mv| {
        let victim = board.piece_on(mv.get_dest()).or_else(|| {
            (board.piece_on(mv.get_source()) == Some(Piece::Pawn)
                && mv.get_source().get_file() != mv.get_dest().get_file())
            .then_some(Piece::Pawn)
        });
        let value = |p: Piece| match p {
            Piece::Pawn => 100,
            Piece::Knight => 320,
            Piece::Bishop => 330,
            Piece::Rook => 500,
            Piece::Queen => 900,
            Piece::King => 10_000,
        };
        -(victim.map(value).unwrap_or(0) * 16
            - board.piece_on(mv.get_source()).map(value).unwrap_or(0)
            + mv.get_promotion().map(value).unwrap_or(0))
    });
    moves
}

fn negamax(
    net: &NNuE,
    board: &Board,
    accum: &nnue::Accumulator,
    depth: u8,
    mut alpha: i32,
    beta: i32,
    ply: i32,
    prior: f32,
    history: &mut Vec<u64>,
    halfmoves: usize,
    nodes: &mut u64,
) -> i32 {
    *nodes += 1;
    if let Some(outcome) = terminal(board, history, halfmoves) {
        return match outcome {
            Outcome::Draw => 0,
            Outcome::WhiteWin => side_score(board, MATE - ply),
            Outcome::BlackWin => side_score(board, -MATE + ply),
            Outcome::Truncated => unreachable!(),
        };
    }
    if depth == 0 {
        let white = net.forward(accum) as f32 + prior * material(board);
        return side_score(board, white.round() as i32);
    }
    let mut best = -INF;
    for mv in ordered_moves(board) {
        let child = board.make_move_new(mv);
        let mut next = accum.clone();
        net.update_accumulator(&mut next, &child);
        history.push(child.get_hash());
        let score = -negamax(
            net,
            &child,
            &next,
            depth - 1,
            -beta,
            -alpha,
            ply + 1,
            prior,
            history,
            next_halfmoves(board, mv, halfmoves),
            nodes,
        );
        history.pop();
        best = best.max(score);
        alpha = alpha.max(score);
        if alpha >= beta {
            break;
        }
    }
    best
}

// Return the root score as well as the move. Mate scores are excluded from
// bootstrap labels; exact terminal results supply the learning signal instead.
fn search(
    net: &NNuE,
    board: &Board,
    history: &[u64],
    halfmoves: usize,
    prior: f32,
    nodes: &mut u64,
) -> (ChessMove, i32) {
    let root = net.refresh_accumulator(board);
    let mut best = -INF;
    let mut best_move = MoveGen::new_legal(board).next().expect("ongoing position");
    let mut alpha = -INF;
    let mut path = history.to_vec();
    for mv in ordered_moves(board) {
        let child = board.make_move_new(mv);
        let mut next = root.clone();
        net.update_accumulator(&mut next, &child);
        path.push(child.get_hash());
        let score = -negamax(
            net,
            &child,
            &next,
            SEARCH_DEPTH.saturating_sub(1),
            -INF,
            -alpha,
            1,
            prior,
            &mut path,
            next_halfmoves(board, mv, halfmoves),
            nodes,
        );
        path.pop();
        if score > best {
            best = score;
            best_move = mv;
        }
        alpha = alpha.max(score);
    }
    (best_move, side_score(board, best))
}

struct Game {
    samples: Vec<TrainingSample>,
    outcome: Outcome,
    plies: usize,
    nodes: u64,
}

fn play_game(net: &NNuE, rng: &mut SplitMix64, prior: f32) -> Game {
    let mut board = Board::default();
    let mut history = vec![board.get_hash()];
    let mut halfmoves = 0;
    for _ in 0..RANDOM_OPENING_PLIES {
        let moves: Vec<_> = MoveGen::new_legal(&board).collect();
        if moves.is_empty() {
            break;
        }
        let mv = moves[rng.next_u64() as usize % moves.len()];
        halfmoves = next_halfmoves(&board, mv, halfmoves);
        board = board.make_move_new(mv);
        history.push(board.get_hash());
        if terminal(&board, &history, halfmoves).is_some() {
            break;
        }
    }
    let mut trajectory = Vec::<(Board, f32)>::new();
    let mut nodes = 0;
    let outcome = loop {
        if let Some(result) = terminal(&board, &history, halfmoves) {
            break result;
        }
        if trajectory.len() >= MAX_PLIES {
            break Outcome::Truncated;
        }
        let (best, white_score) = search(net, &board, &history, halfmoves, prior, &mut nodes);
        trajectory.push((
            board,
            (white_score as f32).clamp(-MAX_TARGET_CP, MAX_TARGET_CP),
        ));
        let explore = trajectory.len() <= EXPLORATION_PLIES
            && (rng.next_u64() >> 40) as f32 / ((1u32 << 24) as f32) < EXPLORATION_PROBABILITY;
        let mv = if explore {
            let moves: Vec<_> = MoveGen::new_legal(&board).collect();
            moves[rng.next_u64() as usize % moves.len()]
        } else {
            best
        };
        halfmoves = next_halfmoves(&board, mv, halfmoves);
        board = board.make_move_new(mv);
        history.push(board.get_hash());
    };
    let plies = trajectory.len();
    let samples = make_samples(&trajectory, outcome);
    Game {
        samples,
        outcome,
        plies,
        nodes,
    }
}

fn make_samples(trajectory: &[(Board, f32)], outcome: Outcome) -> Vec<TrainingSample> {
    let mut samples = Vec::with_capacity(trajectory.len());
    if let Some(result) = outcome.white_value() {
        let mut target = result;
        for &(board, value) in trajectory.iter().rev() {
            target = (1.0 - TD_LAMBDA) * value + TD_LAMBDA * target;
            let label = (1.0 - RESULT_WEIGHT) * target + RESULT_WEIGHT * result;
            samples.push(TrainingSample {
                board,
                target_cp: label,
            });
        }
        samples.reverse();
    } else {
        // A move limit is not a draw. Use adjacent searched values only.
        for pair in trajectory.windows(2) {
            samples.push(TrainingSample {
                board: pair[0].0,
                target_cp: pair[1].1,
            });
        }
    }
    samples
}

fn main() -> io::Result<()> {
    assert!(SEARCH_DEPTH > 0 && BATCH_SIZE > 0 && REPLAY_CAPACITY >= BATCH_SIZE);
    assert!((0.0..=1.0).contains(&TD_LAMBDA));
    assert!((0.0..=1.0).contains(&RESULT_WEIGHT));
    assert!((0.0..=1.0).contains(&EXPLORATION_PROBABILITY));
    let mut rng = SplitMix64::new(SEED);
    let mut model = TrainableNNuE::new(SEED);
    let mut replay = VecDeque::<TrainingSample>::with_capacity(REPLAY_CAPACITY);
    let start = Instant::now();
    for round in 0..ROUNDS {
        // All games in this round use one frozen quantized policy/value net.
        let policy = model.quantize();
        let prior = if MATERIAL_WARMUP_ROUNDS == 0 {
            0.0
        } else {
            1.0 - round as f32 / MATERIAL_WARMUP_ROUNDS as f32
        }
        .max(0.0);
        let mut outcomes = [0usize; 4];
        let mut positions = 0;
        let mut plies = 0;
        let mut nodes = 0;
        for _ in 0..GAMES_PER_ROUND {
            let game = play_game(&policy, &mut rng, prior);
            outcomes[match game.outcome {
                Outcome::WhiteWin => 0,
                Outcome::Draw => 1,
                Outcome::BlackWin => 2,
                Outcome::Truncated => 3,
            }] += 1;
            positions += game.samples.len();
            plies += game.plies;
            nodes += game.nodes;
            for sample in game.samples {
                if replay.len() == REPLAY_CAPACITY {
                    replay.pop_front();
                }
                replay.push_back(sample);
            }
        }
        drop(policy);
        let mut mse = 0.0;
        let mut updates = 0;
        if replay.len() >= BATCH_SIZE {
            let mut batch = Vec::with_capacity(BATCH_SIZE);
            for _ in 0..UPDATES_PER_ROUND {
                batch.clear();
                for _ in 0..BATCH_SIZE {
                    batch.push(replay[rng.next_u64() as usize % replay.len()]);
                }
                mse += model.train_batch(&batch, LEARNING_RATE);
                updates += 1;
            }
        }
        // Latest model, not "best" on a moving self-play distribution.
        model.quantize().save(OUTPUT)?;
        println!(
            "Round {}/{} | W/D/B/capped {}/{}/{}/{} | plies {} | nodes {} | new {} | replay {} | RMSE {:.1} cp | material {:.2} | {:.1}s",
            round + 1,
            ROUNDS,
            outcomes[0],
            outcomes[1],
            outcomes[2],
            outcomes[3],
            plies,
            nodes,
            positions,
            replay.len(),
            if updates == 0 {
                0.0
            } else {
                (mse / updates as f64).sqrt()
            },
            prior,
            start.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repetition_and_clock_are_draws() {
        let b = Board::default();
        let h = b.get_hash();
        assert_eq!(terminal(&b, &[h, h, h], 0), Some(Outcome::Draw));
        assert_eq!(terminal(&b, &[h], 100), Some(Outcome::Draw));
        assert_eq!(terminal(&b, &[h], 0), None);
    }
    #[test]
    fn material_and_perspective() {
        let b = Board::default();
        assert_eq!(material(&b), 0.0);
        assert_eq!(side_score(&b, 123), 123);
        let c = b.make_move_new("e2e4".parse().unwrap());
        assert_eq!(side_score(&c, 123), -123);
    }
    #[test]
    fn targets_follow_game_outcome() {
        let b = Board::default();
        let trajectory = [(b, 100.0), (b, 200.0)];
        let win = make_samples(&trajectory, Outcome::WhiteWin);
        let loss = make_samples(&trajectory, Outcome::BlackWin);
        assert_eq!(win.len(), 2);
        assert!(win.iter().all(|s| s.target_cp > 0.0));
        assert!(loss.iter().all(|s| s.target_cp < 0.0));
        let capped = make_samples(&trajectory, Outcome::Truncated);
        assert_eq!(capped.len(), 1);
        assert_eq!(capped[0].target_cp, 200.0);
    }
    #[test]
    fn truncated_is_not_a_draw_label() {
        assert_eq!(Outcome::Truncated.white_value(), None);
        assert_eq!(Outcome::Draw.white_value(), Some(0.0));
    }
}

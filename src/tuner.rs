//! NNUE self-play tuner with bounded expected-score targets.
//! Run: cargo run --release --bin tuner
//! Requires the accompanying WDL-enabled bot/nnue.rs (same inference format
//! and original API, plus train_batch_wdl and probability conversions).
//! No external dataset or new dependencies.
//
//! The policy uses inexpensive depth-2 search; a small, independently
//! bounded quiescence teacher labels a randomized subset of positions.
//! Labels mix teacher and game result in expected-score space. A truncated
//! game has no result label, and no position borrows the next ply's score.
//! All stored labels and displayed evaluations are White-relative cp.

#[path = "bot/nnue.rs"]
mod nnue;

use chess::{Board, BoardStatus, ChessMove, Color, MoveGen, Piece};
use nnue::{
    Accumulator, EXPECTED_SCORE_CP_SCALE, MAX_TARGET_CP, NNuE, SplitMix64, TrainableNNuE,
    TrainingSample, cp_to_expected_score, expected_score_to_cp,
};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs, io,
    time::Instant,
};

// Keep the policy shallow and bound the extra teacher work.
const ROUNDS: usize = 512;
const GAMES_PER_ROUND: usize = 16;
const POLICY_DEPTH: u8 = 2;
const TEACHER_DEPTH: u8 = 4;
const MIN_TEACHER_DEPTH: u8 = 2;
const TEACHER_Q_DEPTH: u8 = 4;
const TEACHER_NODE_BUDGET: u64 = 8192;
const RANDOM_OPENING_MIN: usize = 4;
const RANDOM_OPENING_MAX: usize = 10;
const MAX_PLIES: usize = 240;
const EXPLORATION_PROBABILITY: f32 = 0.04;
const EXPLORATION_PLIES: usize = 40;

// Randomized position sampling, not every ply. Each block has a random
// offset, so an even interval does not systematically exclude one color.
const MIN_SAMPLE_PLY: usize = 8;
const SAMPLE_INTERVAL: usize = 6;
const MAX_SAMPLES_PER_GAME: usize = 40;
const RESULT_WEIGHT: f32 = 0.20;
const EXPLORED_RESULT_WEIGHT: f32 = 0.05;

// See phase(): opening, middlegame, endgame. Total capacity 250,000.
// Limit exact duplicates without discarding all independent outcomes.
const REPLAY_CAPACITY: [usize; 3] = [50_000, 125_000, 75_000];
const PHASE_WEIGHTS: [usize; 3] = [20, 50, 30];
const MAX_BOARD_COPIES: u8 = 3;
const FRESH_BATCH_EVERY: usize = 4; // 25% fresh when available.

const UPDATES_PER_ROUND: usize = 48;
const BATCH_SIZE: usize = 128;
const INITIAL_LEARNING_RATE: f32 = 0.0030; // Start rough to get a general evaluation
const FINAL_LEARNING_RATE: f32 = 0.0002; // End with fine-tuning to get a better final accuracy.
const MATERIAL_WARMUP_ROUNDS: usize = 0; // Pre-trained
const TEACHER_MATERIAL_FLOOR: f32 = 0.15;

const VALIDATION_GAMES: usize = 128;
const VALIDATION_POSITIONS: usize = 1_024;
const VALIDATE_EVERY: usize = 8;
const CHECKPOINT_EVERY: usize = 8;
const SEED: u64 = 0x4D59_5DF4_D0F3_3178;
const VALIDATION_SEED: u64 = 0xA931_E8B5_6D2F_7401;
const INPUT: &str = "nnue-best.bin";
const OUTPUT: &str = "nnue.bin";
const BEST_OUTPUT: &str = "nnue-best.bin";

const MATE: i32 = 30_000;
const MATE_THRESHOLD: i32 = 29_000;
const INF: i32 = 32_000;
const MAX_STATIC_CP: f32 = 12_000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    WhiteWin,
    Draw,
    BlackWin,
    Truncated,
}

impl Outcome {
    fn expected_score(self) -> Option<f32> {
        match self {
            Self::WhiteWin => Some(1.0),
            Self::Draw => Some(0.5),
            Self::BlackWin => Some(0.0),
            Self::Truncated => None,
        }
    }

    fn index(self) -> usize {
        match self {
            Self::WhiteWin => 0,
            Self::Draw => 1,
            Self::BlackWin => 2,
            Self::Truncated => 3,
        }
    }
}

// History includes the current board. Only reversible moves can repeat
// an earlier position; scan same-side positions in that suffix.
fn draw_by_rule(board: &Board, history: &[u64], halfmoves: usize) -> bool {
    if halfmoves >= 100 {
        return true;
    }
    let hash = board.get_hash();
    let repeats = history
        .iter()
        .rev()
        .take(halfmoves.saturating_add(1))
        .step_by(2)
        .filter(|&&h| h == hash)
        .take(3)
        .count();
    if repeats == 3 {
        return true;
    }

    // Safe dead-position subset: bare kings, one minor, or bishops all
    // confined to one square color with no other non-king material.
    if [Piece::Pawn, Piece::Rook, Piece::Queen]
        .iter()
        .any(|&p| board.pieces(p).popcnt() != 0)
    {
        return false;
    }
    let knights = board.pieces(Piece::Knight).popcnt();
    let bishops = board.pieces(Piece::Bishop).popcnt();
    if knights + bishops <= 1 {
        return true;
    }
    if knights != 0 {
        return false;
    }
    let mut colors = [false; 2];
    for square in *board.pieces(Piece::Bishop) {
        let sq = square.to_index();
        colors[(sq / 8 + sq % 8) % 2] = true;
    }
    !(colors[0] && colors[1])
}

fn terminal(board: &Board, history: &[u64], halfmoves: usize) -> Option<Outcome> {
    // Mate takes precedence over the clock/draw checks.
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
    draw_by_rule(board, history, halfmoves).then_some(Outcome::Draw)
}

#[inline]
fn piece_value(piece: Piece) -> i32 {
    match piece {
        Piece::Pawn => 100,
        Piece::Knight => 320,
        Piece::Bishop => 330,
        Piece::Rook => 500,
        Piece::Queen => 900,
        Piece::King => 10_000,
    }
}

fn material(board: &Board) -> f32 {
    let mut value = 0i32;
    for piece in [
        Piece::Pawn,
        Piece::Knight,
        Piece::Bishop,
        Piece::Rook,
        Piece::Queen,
    ] {
        let white = (*board.pieces(piece) & *board.color_combined(Color::White)).popcnt() as i32;
        let black = (*board.pieces(piece) & *board.color_combined(Color::Black)).popcnt() as i32;
        value += (white - black) * piece_value(piece);
    }
    value as f32
}

/// A small, symmetric handcrafted bootstrap anchor. Material remains the
/// dominant term; these inexpensive piece-square terms break bad opening
/// ties and encourage development/king activity before the NNUE learns.
/// It is used only in self-play/teacher blending, never deployed inference.
#[inline]
fn phase_points(board: &Board) -> u32 {
    (board.pieces(Piece::Knight).popcnt()
        + board.pieces(Piece::Bishop).popcnt()
        + 2 * board.pieces(Piece::Rook).popcnt()
        + 4 * board.pieces(Piece::Queen).popcnt()) as u32
}

fn bootstrap_cp(board: &Board) -> f32 {
    let mut score = material(board) as i32;
    let phase = phase_points(board).min(24) as i32;
    for (color, sign) in [(Color::White, 1i32), (Color::Black, -1i32)] {
        let occupied = *board.color_combined(color);
        let mut positional = 0;
        if (*board.pieces(Piece::Bishop) & occupied).popcnt() >= 2 {
            positional += 25;
        }
        for piece in [
            Piece::Pawn,
            Piece::Knight,
            Piece::Bishop,
            Piece::Rook,
            Piece::Queen,
            Piece::King,
        ] {
            for square in *board.pieces(piece) & occupied {
                let sq = square.to_index();
                let rank = (if color == Color::White {
                    sq / 8
                } else {
                    7 - sq / 8
                }) as i32;
                let file = (sq % 8) as i32;
                let center_file = 7 - (2 * file - 7).abs();
                let center_rank = 7 - (2 * rank - 7).abs();
                let center = center_file + center_rank - 6;
                positional += match piece {
                    Piece::Pawn => 4 * (rank - 1).max(0) + 2 * center_file,
                    Piece::Knight => 5 * center,
                    Piece::Bishop => 3 * center,
                    Piece::Rook => {
                        if rank == 6 {
                            12
                        } else {
                            0
                        }
                    }
                    Piece::Queen => center,
                    Piece::King => {
                        let shelter = if rank == 0 && (file <= 2 || file >= 6) {
                            16
                        } else {
                            0
                        };
                        let opening = shelter - 6 * rank;
                        let endgame = 4 * center;
                        (phase * opening + (24 - phase) * endgame) / 24
                    }
                };
            }
        }
        score += sign * positional;
    }
    score as f32
}

#[inline]
fn side_score(board: &Board, white_score: i32) -> i32 {
    if board.side_to_move() == Color::White {
        white_score
    } else {
        -white_score
    }
}

#[inline]
fn in_check(board: &Board) -> bool {
    board.checkers().popcnt() != 0
}

#[inline]
fn no_legal_moves_value(board: &Board, ply: i32) -> i32 {
    if in_check(board) { -MATE + ply } else { 0 }
}

#[inline]
fn capture_victim(board: &Board, mv: ChessMove) -> Option<Piece> {
    board.piece_on(mv.get_dest()).or_else(|| {
        // A legal diagonal pawn move to an empty square is en passant.
        (board.piece_on(mv.get_source()) == Some(Piece::Pawn)
            && mv.get_source().get_file() != mv.get_dest().get_file())
        .then_some(Piece::Pawn)
    })
}

#[inline]
fn tactical(board: &Board, mv: ChessMove) -> bool {
    mv.get_promotion().is_some() || capture_victim(board, mv).is_some()
}

#[inline]
fn next_halfmoves(board: &Board, mv: ChessMove, halfmoves: usize) -> usize {
    if board.piece_on(mv.get_source()) == Some(Piece::Pawn)
        || board.piece_on(mv.get_dest()).is_some()
    {
        0
    } else {
        halfmoves + 1
    }
}

fn order_moves(board: &Board, moves: &mut [ChessMove], preferred: Option<ChessMove>) {
    moves.sort_unstable_by_key(|&mv| {
        if Some(mv) == preferred {
            return i32::MIN; // Prior iteration's PV move goes first.
        }
        let victim = capture_victim(board, mv).map(piece_value).unwrap_or(0);
        let attacker = board
            .piece_on(mv.get_source())
            .map(piece_value)
            .unwrap_or(0);
        let promotion = mv.get_promotion().map(piece_value).unwrap_or(0);
        // Captures/promotions before quiet moves (including king captures).
        let tactical_bonus = if victim != 0 || promotion != 0 {
            20_000
        } else {
            0
        };
        -(tactical_bonus + 16 * victim - attacker + promotion)
    });
}

/// The NNUE is trained to predict a full evaluation, not a residual.
/// Blending rather than adding the prior prevents double-counting material.
#[inline]
fn blend_cp(network_cp: f32, anchor_cp: f32, prior: f32) -> f32 {
    (1.0 - prior) * network_cp + prior * anchor_cp
}

#[inline]
fn static_value(net: &NNuE, board: &Board, acc: &Accumulator, prior: f32) -> i32 {
    let white = if prior >= 1.0 {
        bootstrap_cp(board)
    } else if prior <= 0.0 {
        net.forward(acc) as f32
    } else {
        blend_cp(net.forward(acc) as f32, bootstrap_cp(board), prior)
    };
    // Reserve the mate-score interval for actual terminal search results.
    side_score(
        board,
        white.clamp(-MAX_STATIC_CP, MAX_STATIC_CP).round() as i32,
    )
}

#[derive(Clone, Copy, Debug)]
struct RootResult {
    best_move: ChessMove,
    white_cp: i32,
    depth: u8,
}

/// A search context maintains the per-game history in-place, with a
/// balanced push/pop even on a budget abort. No TT is used: repetition
/// and clock-dependent scores would require additional safeguards.
struct Search<'net, 'hist> {
    net: &'net NNuE,
    history: &'hist mut Vec<u64>,
    prior: f32,
    q_depth: u8,
    limit: u64,
    nodes: u64,
}

impl<'net, 'hist> Search<'net, 'hist> {
    fn new(
        net: &'net NNuE,
        history: &'hist mut Vec<u64>,
        prior: f32,
        q_depth: u8,
        limit: u64,
    ) -> Self {
        Self {
            net,
            history,
            prior,
            q_depth,
            limit,
            nodes: 0,
        }
    }

    #[inline]
    fn tick(&mut self) -> Option<()> {
        if self.nodes >= self.limit {
            return None;
        }
        self.nodes += 1;
        Some(())
    }

    fn negamax(
        &mut self,
        board: &Board,
        acc: &Accumulator,
        depth: u8,
        mut alpha: i32,
        beta: i32,
        ply: i32,
        halfmoves: usize,
    ) -> Option<i32> {
        if depth == 0 && self.q_depth > 0 {
            let q_depth = self.q_depth;
            return self.quiescence(board, acc, q_depth, alpha, beta, ply, halfmoves);
        }

        self.tick()?;
        // Probe legal moves once. No separate Board::status() followed
        // by a second generator at every internal search node.
        let mut legal = MoveGen::new_legal(board);
        let first = match legal.next() {
            Some(mv) => mv,
            None => return Some(no_legal_moves_value(board, ply)),
        };
        if draw_by_rule(board, self.history, halfmoves) {
            return Some(0);
        }
        if depth == 0 {
            return Some(static_value(self.net, board, acc, self.prior));
        }

        let mut moves: Vec<_> = std::iter::once(first).chain(legal).collect();
        order_moves(board, &mut moves, None);
        let mut best = -INF;
        for mv in moves {
            let child = board.make_move_new(mv);
            let next = if self.prior < 1.0 {
                let mut next = acc.clone();
                self.net.update_accumulator(&mut next, &child);
                Some(next)
            } else {
                None
            };
            let next = next.as_ref().unwrap_or(acc);
            self.history.push(child.get_hash());
            let result = self.negamax(
                &child,
                next,
                depth - 1,
                -beta,
                -alpha,
                ply + 1,
                next_halfmoves(board, mv, halfmoves),
            );
            self.history.pop();
            let score = -result?;
            best = best.max(score);
            alpha = alpha.max(score);
            if alpha >= beta {
                break;
            }
        }
        Some(best)
    }

    /// Bounded capture/promotion quiescence. In check, search all legal
    /// evasions and do not stand pat. At the hard q-depth horizon a
    /// nonterminal static evaluation is the deliberate fallback.
    fn quiescence(
        &mut self,
        board: &Board,
        acc: &Accumulator,
        depth: u8,
        mut alpha: i32,
        beta: i32,
        ply: i32,
        halfmoves: usize,
    ) -> Option<i32> {
        self.tick()?;
        let mut legal = MoveGen::new_legal(board);
        let first = match legal.next() {
            Some(mv) => mv,
            None => return Some(no_legal_moves_value(board, ply)),
        };
        if draw_by_rule(board, self.history, halfmoves) {
            return Some(0);
        }
        if depth == 0 {
            return Some(static_value(self.net, board, acc, self.prior));
        }

        let checked = in_check(board);
        let mut best = if checked {
            -INF
        } else {
            let stand_pat = static_value(self.net, board, acc, self.prior);
            if stand_pat >= beta {
                return Some(stand_pat);
            }
            alpha = alpha.max(stand_pat);
            stand_pat
        };
        let mut moves: Vec<_> = std::iter::once(first)
            .chain(legal)
            .filter(|&mv| checked || tactical(board, mv))
            .collect();
        order_moves(board, &mut moves, None);
        for mv in moves {
            let child = board.make_move_new(mv);
            let next = if self.prior < 1.0 {
                let mut next = acc.clone();
                self.net.update_accumulator(&mut next, &child);
                Some(next)
            } else {
                None
            };
            let next = next.as_ref().unwrap_or(acc);
            self.history.push(child.get_hash());
            let result = self.quiescence(
                &child,
                next,
                depth - 1,
                -beta,
                -alpha,
                ply + 1,
                next_halfmoves(board, mv, halfmoves),
            );
            self.history.pop();
            let score = -result?;
            best = best.max(score);
            alpha = alpha.max(score);
            if alpha >= beta {
                break;
            }
        }
        Some(best)
    }

    fn root(
        &mut self,
        board: &Board,
        acc: &Accumulator,
        halfmoves: usize,
        depth: u8,
        preferred: Option<ChessMove>,
    ) -> Option<RootResult> {
        debug_assert!(depth > 0);
        self.tick()?;
        let mut moves: Vec<_> = MoveGen::new_legal(board).collect();
        if moves.is_empty() {
            return None;
        }
        order_moves(board, &mut moves, preferred);
        let mut best_move = moves[0];
        let mut best = -INF;
        for mv in moves {
            let child = board.make_move_new(mv);
            let next = if self.prior < 1.0 {
                let mut next = acc.clone();
                self.net.update_accumulator(&mut next, &child);
                Some(next)
            } else {
                None
            };
            let next = next.as_ref().unwrap_or(acc);
            self.history.push(child.get_hash());
            // Root beta is INF, alpha is the best completed move.
            let result = self.negamax(
                &child,
                next,
                depth - 1,
                -INF,
                -best,
                1,
                next_halfmoves(board, mv, halfmoves),
            );
            self.history.pop();
            let score = -result?;
            if score > best {
                best = score;
                best_move = mv;
            }
        }
        Some(RootResult {
            best_move,
            white_cp: side_score(board, best),
            depth,
        })
    }
}

fn policy_search(
    net: &NNuE,
    board: &Board,
    acc: &Accumulator,
    history: &mut Vec<u64>,
    halfmoves: usize,
    prior: f32,
) -> (RootResult, u64) {
    let mut search = Search::new(net, history, prior, 0, u64::MAX);
    let result = search
        .root(board, acc, halfmoves, POLICY_DEPTH, None)
        .expect("policy search must receive an ongoing position");
    (result, search.nodes)
}

/// Iterative deepening makes the teacher budget strict. An interrupted
/// depth contributes no score; only the deepest fully completed iteration
/// is eligible for a label. Reuse the policy move for root ordering.
fn teacher_search(
    net: &NNuE,
    board: &Board,
    acc: &Accumulator,
    history: &mut Vec<u64>,
    halfmoves: usize,
    prior: f32,
    policy_move: ChessMove,
) -> (Option<RootResult>, u64) {
    let mut search = Search::new(
        net,
        history,
        prior.max(TEACHER_MATERIAL_FLOOR),
        TEACHER_Q_DEPTH,
        TEACHER_NODE_BUDGET,
    );
    let mut completed = None;
    let mut preferred = Some(policy_move);
    for depth in MIN_TEACHER_DEPTH..=TEACHER_DEPTH {
        let result = match search.root(board, acc, halfmoves, depth, preferred) {
            Some(result) => result,
            None => break,
        };
        preferred = Some(result.best_move);
        completed = Some(result);
        if result.white_cp.abs() >= MATE_THRESHOLD && depth >= MIN_TEACHER_DEPTH {
            break;
        }
    }
    (
        completed.filter(|r| r.depth >= MIN_TEACHER_DEPTH),
        search.nodes,
    )
}

#[derive(Clone, Copy)]
struct PendingSample {
    board: Board,
    teacher_cp: i32,
    explored: bool,
}

/// Teacher cp and the eventual game result are mixed in expected-score
/// space. In particular, a win in a balanced position is NOT a 1500 cp
/// target. Capped games are teacher-only; forced-mate labels are teacher-only.
fn target_cp(teacher_cp: i32, outcome: Outcome, explored: bool) -> f32 {
    let mate = teacher_cp.abs() >= MATE_THRESHOLD;
    let teacher_probability = if mate {
        if teacher_cp > 0 { 1.0 } else { 0.0 }
    } else {
        cp_to_expected_score((teacher_cp as f32).clamp(-MAX_TARGET_CP, MAX_TARGET_CP))
    };
    let weight = if explored {
        EXPLORED_RESULT_WEIGHT
    } else {
        RESULT_WEIGHT
    };
    let p = if mate {
        teacher_probability
    } else if let Some(result) = outcome.expected_score() {
        (1.0 - weight) * teacher_probability + weight * result
    } else {
        teacher_probability
    };
    expected_score_to_cp(p)
}

struct Game {
    samples: Vec<TrainingSample>,
    outcome: Outcome,
    plies: usize,
    policy_nodes: u64,
    teacher_nodes: u64,
    teacher_attempts: usize,
    teacher_completed: usize,
    completed_depth_sum: usize,
}

#[inline]
fn random_index(rng: &mut SplitMix64, len: usize) -> usize {
    (rng.next_u64() % len as u64) as usize
}

#[inline]
fn random_unit(rng: &mut SplitMix64) -> f32 {
    (rng.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)
}

fn random_move(board: &Board, rng: &mut SplitMix64) -> ChessMove {
    let moves: Vec<_> = MoveGen::new_legal(board).collect();
    moves[random_index(rng, moves.len())]
}

fn play_game(net: &NNuE, rng: &mut SplitMix64, prior: f32) -> Game {
    let mut board = Board::default();
    let mut history = vec![board.get_hash()];
    let mut halfmoves = 0;
    let mut opening_plies = 0usize;
    let opening_len =
        RANDOM_OPENING_MIN + random_index(rng, RANDOM_OPENING_MAX - RANDOM_OPENING_MIN + 1);
    for _ in 0..opening_len {
        if terminal(&board, &history, halfmoves).is_some() {
            break;
        }
        let mv = random_move(&board, rng);
        halfmoves = next_halfmoves(&board, mv, halfmoves);
        board = board.make_move_new(mv);
        history.push(board.get_hash());
        opening_plies += 1;
    }

    // Maintain the root accumulator throughout the actual played game.
    let mut acc = net.refresh_accumulator(&board);
    let mut pending = Vec::with_capacity(MAX_SAMPLES_PER_GAME);
    let mut sampled = HashSet::with_capacity(MAX_SAMPLES_PER_GAME);
    let mut sample_block = MIN_SAMPLE_PLY.saturating_sub(opening_plies);
    let mut sample_at = sample_block + random_index(rng, SAMPLE_INTERVAL);
    let mut plies = 0usize;
    let mut policy_nodes = 0;
    let mut teacher_nodes = 0;
    let mut teacher_attempts = 0;
    let mut teacher_completed = 0;
    let mut completed_depth_sum = 0;
    let outcome = loop {
        if let Some(result) = terminal(&board, &history, halfmoves) {
            break result;
        }
        if plies >= MAX_PLIES {
            break Outcome::Truncated;
        }

        let explore = plies < EXPLORATION_PLIES && random_unit(rng) < EXPLORATION_PROBABILITY;
        let due = plies == sample_at;
        if due {
            sample_block += SAMPLE_INTERVAL;
            sample_at = sample_block + random_index(rng, SAMPLE_INTERVAL);
        }

        // On an unlabelled exploration ply no search is required.
        let candidate = due
            && !in_check(&board)
            && pending.len() < MAX_SAMPLES_PER_GAME
            && !sampled.contains(&board.get_hash());
        let mv = if explore && !candidate {
            random_move(&board, rng)
        } else {
            let (policy, nodes) = policy_search(net, &board, &acc, &mut history, halfmoves, prior);
            policy_nodes += nodes;
            let mut best_move = policy.best_move;
            if candidate {
                teacher_attempts += 1;
                let (teacher, nodes) =
                    teacher_search(net, &board, &acc, &mut history, halfmoves, prior, best_move);
                teacher_nodes += nodes;
                if let Some(teacher) = teacher {
                    teacher_completed += 1;
                    completed_depth_sum += usize::from(teacher.depth);
                    sampled.insert(board.get_hash());
                    pending.push(PendingSample {
                        board,
                        teacher_cp: teacher.white_cp,
                        explored: explore,
                    });
                    // We already paid for the stronger move. Use it unless
                    // this ply was deliberately selected for exploration.
                    best_move = teacher.best_move;
                }
            }
            if explore {
                random_move(&board, rng)
            } else {
                best_move
            }
        };

        halfmoves = next_halfmoves(&board, mv, halfmoves);
        board = board.make_move_new(mv);
        history.push(board.get_hash());
        net.update_accumulator(&mut acc, &board);
        plies += 1;
    };

    let samples = pending
        .into_iter()
        .map(|p| TrainingSample {
            board: p.board,
            target_cp: target_cp(p.teacher_cp, outcome, p.explored),
        })
        .collect();
    Game {
        samples,
        outcome,
        plies,
        policy_nodes,
        teacher_nodes,
        teacher_attempts,
        teacher_completed,
        completed_depth_sum,
    }
}

// ---------------------------------------------------------------------------
// Phase-balanced replay and independent, fixed validation labels.
// ---------------------------------------------------------------------------

fn phase(board: &Board) -> usize {
    // Tapered-eval phase points: 24 at the normal starting position.
    let phase = phase_points(board);
    if phase >= 18 {
        0
    } else if phase >= 8 {
        1
    } else {
        2
    }
}

struct Replay {
    buckets: [VecDeque<TrainingSample>; 3],
    copies: HashMap<u64, u8>,
}

impl Replay {
    fn new() -> Self {
        Self {
            buckets: std::array::from_fn(|p| VecDeque::with_capacity(REPLAY_CAPACITY[p])),
            copies: HashMap::new(),
        }
    }

    fn counts(&self) -> [usize; 3] {
        std::array::from_fn(|p| self.buckets[p].len())
    }

    fn len(&self) -> usize {
        self.buckets.iter().map(VecDeque::len).sum()
    }

    fn insert(&mut self, sample: TrainingSample) -> bool {
        let hash = sample.board.get_hash();
        if self.copies.get(&hash).copied().unwrap_or(0) >= MAX_BOARD_COPIES {
            return false;
        }
        let p = phase(&sample.board);
        if self.buckets[p].len() == REPLAY_CAPACITY[p] {
            let evicted = self.buckets[p].pop_front().expect("nonempty full bucket");
            let key = evicted.board.get_hash();
            let remove = {
                let n = self.copies.get_mut(&key).expect("replay count");
                *n -= 1;
                *n == 0
            };
            if remove {
                self.copies.remove(&key);
            }
        }
        self.buckets[p].push_back(sample);
        *self.copies.entry(hash).or_insert(0) += 1;
        true
    }

    fn draw(&self, rng: &mut SplitMix64) -> TrainingSample {
        // Normalize over the available phases, particularly early on.
        let total_weight: usize = (0..3)
            .filter(|&p| !self.buckets[p].is_empty())
            .map(|p| PHASE_WEIGHTS[p])
            .sum();
        let mut ticket = random_index(rng, total_weight);
        for p in 0..3 {
            let bucket = &self.buckets[p];
            if bucket.is_empty() {
                continue;
            }
            if ticket < PHASE_WEIGHTS[p] {
                return bucket[random_index(rng, bucket.len())];
            }
            ticket -= PHASE_WEIGHTS[p];
        }
        unreachable!("nonempty weighted replay");
    }
}

fn make_validation(net: &NNuE) -> Vec<TrainingSample> {
    // Freeze labels from separate, never-trained-on games, with an
    // independent random seed and a handcrafted-only search policy/teacher.
    // It is a stable internal benchmark, not a claim of engine strength.
    let mut rng = SplitMix64::new(VALIDATION_SEED);
    let mut all = Vec::new();
    let mut seen = HashSet::new();
    for _ in 0..VALIDATION_GAMES {
        let game = play_game(net, &mut rng, 1.0);
        for sample in game.samples {
            if seen.insert(sample.board.get_hash()) {
                all.push(sample);
            }
        }
    }
    rng.shuffle(&mut all);
    all.truncate(VALIDATION_POSITIONS);
    all
}

#[derive(Clone, Copy, Debug)]
struct Metrics {
    rmse: f64,
    mae: f64,
    bias: f64,
    brier: f64,
    bce: f64,
}

fn validate(net: &NNuE, samples: &[TrainingSample]) -> Metrics {
    assert!(!samples.is_empty(), "empty validation set");
    let mut mse = 0.0;
    let mut mae = 0.0;
    let mut bias = 0.0;
    let mut brier = 0.0;
    let mut bce = 0.0;
    for sample in samples {
        // Evaluate the exact deployed, quantized model (no material blend).
        let prediction_cp = f64::from(net.evaluate(&sample.board));
        let target_cp = f64::from(sample.target());
        let error = prediction_cp - target_cp;
        mse += error * error;
        mae += error.abs();
        bias += error;
        let p = f64::from(cp_to_expected_score(prediction_cp as f32));
        let y = f64::from(cp_to_expected_score(target_cp as f32));
        brier += (p - y) * (p - y);
        // Stable soft-label BCE directly from the logit, including when
        // the probability rounds to exactly 0 or 1.
        let z = prediction_cp / f64::from(EXPECTED_SCORE_CP_SCALE);
        bce += z.max(0.0) - y * z + (-z.abs()).exp().ln_1p();
    }
    let n = samples.len() as f64;
    Metrics {
        rmse: (mse / n).sqrt(),
        mae: mae / n,
        bias: bias / n,
        brier: brier / n,
        bce: bce / n,
    }
}

fn print_validation(round: usize, n: usize, metrics: Metrics) {
    println!(
        "  Validation @{} ({} positions) | RMSE {:.1} cp | MAE {:.1} cp | bias {:+.1} cp | score MSE {:.5} | BCE {:.5}",
        round, n, metrics.rmse, metrics.mae, metrics.bias, metrics.brier, metrics.bce,
    );
}

fn learning_rate(round: usize) -> f32 {
    let progress = round as f32 / (ROUNDS.saturating_sub(1).max(1)) as f32;
    let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
    FINAL_LEARNING_RATE + (INITIAL_LEARNING_RATE - FINAL_LEARNING_RATE) * cosine
}

fn anchor_prior(round: usize) -> f32 {
    if MATERIAL_WARMUP_ROUNDS == 0 {
        0.0
    } else {
        (1.0 - round as f32 / MATERIAL_WARMUP_ROUNDS as f32).max(0.0)
    }
}

fn save_atomic(net: &NNuE, path: &str) -> io::Result<()> {
    // Write the entire checkpoint before replacing the previous one.
    // On the usual local Linux filesystem, rename is atomic. Ctrl-C
    // during serialization leaves the previous checkpoint intact.
    let temporary = format!("{path}.tmp");
    net.save(&temporary)?;
    fs::rename(&temporary, path)
}

fn main() -> io::Result<()> {
    assert!(POLICY_DEPTH > 0 && MIN_TEACHER_DEPTH > 0 && TEACHER_DEPTH >= MIN_TEACHER_DEPTH);
    assert!(TEACHER_NODE_BUDGET > 0 && SAMPLE_INTERVAL > 0 && MAX_SAMPLES_PER_GAME > 0);
    assert!(BATCH_SIZE > 0 && FRESH_BATCH_EVERY > 0 && VALIDATE_EVERY > 0 && CHECKPOINT_EVERY > 0);
    assert!(REPLAY_CAPACITY.iter().all(|&cap| cap > 0) && PHASE_WEIGHTS.iter().all(|&w| w > 0));
    assert!((0.0..=1.0).contains(&RESULT_WEIGHT));
    assert!((0.0..=1.0).contains(&EXPLORED_RESULT_WEIGHT));
    assert!((0.0..=1.0).contains(&EXPLORATION_PROBABILITY));
    assert!((0.0..=1.0).contains(&TEACHER_MATERIAL_FLOOR));
    assert!(RANDOM_OPENING_MAX >= RANDOM_OPENING_MIN);

    let start = Instant::now();
    let mut rng = SplitMix64::new(SEED);

    println!("Loading pretrained NNUE from {INPUT}...");

    let mut model = TrainableNNuE::load(INPUT)?;
    let mut policy = model.quantize();
    let mut replay = Replay::new();

    println!("Successfully initialized fine-tuning from {INPUT}");

    println!("Generating fixed validation games...");
    let validation = make_validation(&policy);
    if validation.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "no validation samples: increase teacher budget or validation games",
        ));
    }
    let validation_hashes: HashSet<_> = validation
        .iter()
        .map(|sample| sample.board.get_hash())
        .collect();

    let initial_metrics = validate(&policy, &validation);
    let mut best_bce = initial_metrics.bce;

    print_validation(0, validation.len(), initial_metrics);

    // Save the starting model as the initial fine-tuning best.
    save_atomic(&policy, BEST_OUTPUT)?;

    let mut batch = Vec::with_capacity(BATCH_SIZE);
    for round in 0..ROUNDS {
        let prior = anchor_prior(round);
        let rate = learning_rate(round);
        let mut outcomes = [0usize; 4];
        let mut fresh = Vec::with_capacity(GAMES_PER_ROUND * MAX_SAMPLES_PER_GAME);
        let mut plies = 0;
        let mut policy_nodes = 0;
        let mut teacher_nodes = 0;
        let mut teacher_attempts = 0;
        let mut teacher_completed = 0;
        let mut completed_depth_sum = 0;

        // One immutable, quantized policy/value network for the whole round.
        for _ in 0..GAMES_PER_ROUND {
            let game = play_game(&policy, &mut rng, prior);
            outcomes[game.outcome.index()] += 1;
            plies += game.plies;
            policy_nodes += game.policy_nodes;
            teacher_nodes += game.teacher_nodes;
            teacher_attempts += game.teacher_attempts;
            teacher_completed += game.teacher_completed;
            completed_depth_sum += game.completed_depth_sum;
            for sample in game.samples {
                // Entire validation games are held out, and exact positions
                // that recur in training games are excluded from replay too.
                if !validation_hashes.contains(&sample.board.get_hash()) && replay.insert(sample) {
                    fresh.push(sample);
                }
            }
        }

        let mut mse = 0.0;
        let mut updates = 0;
        if replay.len() >= BATCH_SIZE {
            // Avoid pounding a tiny early replay for dozens of epochs.
            // At most roughly two passes early, then the fixed budget.
            let limit = UPDATES_PER_ROUND.min((2 * replay.len() + BATCH_SIZE - 1) / BATCH_SIZE);
            for _ in 0..limit {
                batch.clear();
                for i in 0..BATCH_SIZE {
                    let sample = if i % FRESH_BATCH_EVERY == 0 && !fresh.is_empty() {
                        fresh[random_index(&mut rng, fresh.len())]
                    } else {
                        replay.draw(&mut rng)
                    };
                    batch.push(sample);
                }
                // Real expected-score BCE gradient; the diagnostic return
                // remains pre-update mean squared centipawn error.
                mse += model.train_batch_wdl(&batch, rate);
                updates += 1;
            }
        }

        // Quantize only once after training. This snapshot is reused for
        // validation, checkpointing, and next round's self-play.
        if updates != 0 {
            policy = model.quantize();
        }
        let completed_round = round + 1;
        let rmse = if updates != 0 {
            (mse / updates as f64).sqrt()
        } else {
            f64::NAN
        };
        let average_depth = if teacher_completed != 0 {
            completed_depth_sum as f64 / teacher_completed as f64
        } else {
            0.0
        };
        let phase_counts = replay.counts();
        println!(
            "Round {}/{} | W/D/B/capped {}/{}/{}/{} | plies {} | nodes {}+{}(T) | teacher {}/{} d{:.2} | new {} | replay {} ({}/{}/{}) | updates {} | train RMSE {:.1} cp | anchor {:.2}/{:.2}(T) | lr {:.6} | {:.1}s",
            completed_round,
            ROUNDS,
            outcomes[0],
            outcomes[1],
            outcomes[2],
            outcomes[3],
            plies,
            policy_nodes,
            teacher_nodes,
            teacher_completed,
            teacher_attempts,
            average_depth,
            fresh.len(),
            replay.len(),
            phase_counts[0],
            phase_counts[1],
            phase_counts[2],
            updates,
            rmse,
            prior,
            prior.max(TEACHER_MATERIAL_FLOOR),
            rate,
            start.elapsed().as_secs_f64(),
        );

        if completed_round == 1
            || completed_round % VALIDATE_EVERY == 0
            || completed_round == ROUNDS
        {
            let metrics = validate(&policy, &validation);
            print_validation(completed_round, validation.len(), metrics);
            if metrics.bce < best_bce {
                best_bce = metrics.bce;
                save_atomic(&policy, BEST_OUTPUT)?;
                println!("  Saved best fixed-validation BCE: {:.5}", best_bce);
            }
        }
        if completed_round == 1
            || completed_round % CHECKPOINT_EVERY == 0
            || completed_round == ROUNDS
        {
            save_atomic(&policy, OUTPUT)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_clock_and_mate_precedence() {
        let b = Board::default();
        let h = b.get_hash();
        let other = h ^ 1;
        assert_eq!(
            terminal(&b, &[h, other, h, other, h], 4),
            Some(Outcome::Draw)
        );
        assert_eq!(terminal(&b, &[h], 100), Some(Outcome::Draw));
        assert_eq!(terminal(&b, &[h], 0), None);
        let mate: Board = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
        assert_eq!(
            terminal(&mate, &[mate.get_hash()], 100),
            Some(Outcome::WhiteWin)
        );
    }

    #[test]
    fn perspective_and_material_blend() {
        let b = Board::default();
        assert_eq!(material(&b), 0.0);
        assert_eq!(bootstrap_cp(&b), 0.0);
        assert_eq!(side_score(&b, 123), 123);
        let c = b.make_move_new("e2e4".parse().unwrap());
        assert_eq!(side_score(&c, 123), -123);
        // A fully learned material evaluation is not counted a second time.
        for prior in [0.0, 0.25, 0.5, 1.0] {
            assert_eq!(blend_cp(900.0, 900.0, prior), 900.0);
        }
        assert_eq!(blend_cp(0.0, 900.0, 1.0), 900.0);
        assert_eq!(blend_cp(0.0, 900.0, 0.0), 0.0);
    }

    #[test]
    fn soft_targets_and_capped_games() {
        let win = target_cp(0, Outcome::WhiteWin, false);
        let loss = target_cp(0, Outcome::BlackWin, false);
        assert!((cp_to_expected_score(win) - 0.6).abs() < 1e-6);
        assert!((win + loss).abs() < 1e-3);
        assert!(win > 0.0 && win < 200.0);
        assert_eq!(target_cp(0, Outcome::Draw, false), 0.0);
        for cp in [-1500, -100, 0, 100, 1500] {
            assert!((target_cp(cp, Outcome::Truncated, false) - cp as f32).abs() < 0.01);
        }
        assert!(target_cp(0, Outcome::WhiteWin, true) < win);
        assert!((target_cp(MATE - 3, Outcome::BlackWin, false) - MAX_TARGET_CP).abs() < 0.01);
        assert!((target_cp(-MATE + 3, Outcome::WhiteWin, false) + MAX_TARGET_CP).abs() < 0.01);
    }

    #[test]
    fn phase_and_duplicate_replay_limit() {
        let b = Board::default();
        let end: Board = "4k3/8/8/8/8/8/8/4K3 w - - 0 1".parse().unwrap();
        assert_eq!(phase(&b), 0);
        assert_eq!(phase(&end), 2);
        let mut replay = Replay::new();
        let sample = TrainingSample {
            board: b,
            target_cp: 100.0,
        };
        for _ in 0..MAX_BOARD_COPIES {
            assert!(replay.insert(sample));
        }
        assert!(!replay.insert(sample));
        assert_eq!(replay.len(), usize::from(MAX_BOARD_COPIES));
        assert_eq!(replay.draw(&mut SplitMix64::new(1)).board, b);
    }

    #[test]
    fn bounded_search_keeps_history_and_finds_mate() {
        let net = TrainableNNuE::new(1).quantize();
        let b: Board = "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1".parse().unwrap();
        let acc = net.refresh_accumulator(&b);
        let mut history = vec![b.get_hash()];
        let before = history.clone();
        {
            let mut search = Search::new(&net, &mut history, 1.0, 2, 1);
            assert!(search.root(&b, &acc, 0, 2, None).is_none());
            assert_eq!(search.nodes, 1);
        }
        assert_eq!(history, before);
        let (policy, _) = policy_search(&net, &b, &acc, &mut history, 0, 1.0);
        assert!(policy.white_cp >= MATE_THRESHOLD);
        let (teacher, nodes) =
            teacher_search(&net, &b, &acc, &mut history, 0, 1.0, policy.best_move);
        assert!(nodes <= TEACHER_NODE_BUDGET);
        assert!(teacher.unwrap().white_cp >= MATE_THRESHOLD);
        assert_eq!(history, before);
    }
}

//! Smart, derivative-free parameter tuner for ChessBot.
//!
//! Complete SPSA tuner for ChessBot. It tunes material values, evaluation
//! bonuses, all 768 PST entries, phase weights, move ordering, extensions, LMR,
//! and transposition-table size by playing paired games against the baseline.
//!
//! Run with `cargo run --release --bin tuner`. Session controls are constants
//! below; no command-line arguments are required. On completion, the program
//! writes `tuned_eval_constants.rs` and `tuned_bot_constants.rs` in the current
//! working directory. The companion `bot.rs` and `eval.rs` changes provide
//! scoped runtime parameters while preserving the engine's existing APIs.
//!
//! No third-party crates beyond the engine's existing `chess` dependency are
//! required.

#[path = "bot.rs"]
mod bot;

use chess::{Board, BoardStatus, Color, MoveGen};

use std::thread;
use std::{collections::BTreeMap, fs, io, path::Path};

// -----------------------------------------------------------------------------
// Session configuration. These are optimizer settings, not chess-engine values.
// Change them here rather than passing command-line options.
// -----------------------------------------------------------------------------

/// Number of SPSA update steps in one tuning run.
pub const MAX_ITERATIONS: usize = 32;

/// Number of paired opening seeds used for each +/- trial. The chess objective
/// plays each seed twice (candidate as White and Black), so each trial evaluates
/// 2 * GAMES_PER_TRIAL actual games.
pub const GAMES_PER_TRIAL: usize = 4;

/// Number of games used to re-score the final incumbent.
pub const FINAL_VALIDATION_GAMES: usize = 24;

/// SPSA gain parameters.
pub const SPSA_A: f64 = 0.30;
pub const SPSA_C: f64 = 0.10;
pub const SPSA_ALPHA: f64 = 0.200;
pub const SPSA_GAMMA: f64 = 0.101;
pub const SPSA_STABILITY: f64 = 20.0;

/// Limit a noisy SPSA gradient estimate before applying an update.
pub const GRADIENT_CLIP: f64 = 4.0;

/// Stop after this many iterations without a new incumbent.
pub const NO_IMPROVEMENT_PATIENCE: usize = 16;

/// Stop when the scheduled normalized update becomes smaller than this.
pub const MIN_UPDATE_SIZE: f64 = 0.000_01;

/// Deterministic default seed.
pub const RANDOM_SEED: u64 = 0x4D59_5DF4_D0F3_3175;

/// Search time limit per move.
pub const SEARCH_TIMELIMIT_MS: u32 = 20;

/// Maximum plies per game.
pub const MAX_GAME_PLIES: usize = 100;

/// Random legal opening plies used to diversify paired test games.
pub const RANDOM_OPENING_PLIES: usize = 4;

// -----------------------------------------------------------------------------
// Parameter-space description
// -----------------------------------------------------------------------------

/// One tunable numeric value. Values are stored as f64 during optimization and
/// rounded before evaluation when `integer` is true.
#[derive(Clone, Debug)]
pub struct ParameterSpec {
    pub name: String,
    pub initial: f64,
    pub min: f64,
    pub max: f64,
    pub integer: bool,
}

impl ParameterSpec {
    pub fn new(name: impl Into<String>, initial: f64, min: f64, max: f64, integer: bool) -> Self {
        Self {
            name: name.into(),
            initial,
            min,
            max,
            integer,
        }
    }

    pub fn continuous(name: impl Into<String>, initial: f64, min: f64, max: f64) -> Self {
        Self::new(name, initial, min, max, false)
    }

    pub fn integer(name: impl Into<String>, initial: f64, min: f64, max: f64) -> Self {
        Self::new(name, initial, min, max, true)
    }

    fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() {
            return Err("parameter names cannot be empty".to_owned());
        }
        if !self.initial.is_finite() || !self.min.is_finite() || !self.max.is_finite() {
            return Err(format!("{} has a non-finite value or bound", self.name));
        }
        if self.min >= self.max {
            return Err(format!("{} must have min < max", self.name));
        }
        if self.initial < self.min || self.initial > self.max {
            return Err(format!("{} initial value is outside its bounds", self.name));
        }
        Ok(())
    }
}

/// Describes every engine value that may be tuned.
///
/// Use a distinct entry for each PST square, e.g. `pawn_mid_a2`, `pawn_mid_b2`,
/// ...; the optimizer has no fixed dimension limit. LMR coefficients, material
/// values, PST multipliers, pawn bonuses, move-ordering bonuses, extensions, and
/// any other numeric engine constant can all live in the same space.
#[derive(Clone, Debug)]
pub struct TuningSpace {
    specs: Vec<ParameterSpec>,
}

impl TuningSpace {
    pub fn new(specs: Vec<ParameterSpec>) -> Result<Self, String> {
        if specs.is_empty() {
            return Err("the tuning space must contain at least one parameter".to_owned());
        }

        for spec in &specs {
            spec.validate()?;
        }

        for i in 0..specs.len() {
            if specs[..i].iter().any(|prior| prior.name == specs[i].name) {
                return Err(format!("duplicate parameter name: {}", specs[i].name));
            }
        }

        Ok(Self { specs })
    }

    pub fn specs(&self) -> &[ParameterSpec] {
        &self.specs
    }

    pub fn initial_values(&self) -> Vec<f64> {
        self.specs.iter().map(|p| p.initial).collect()
    }

    pub fn len(&self) -> usize {
        self.specs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    fn decode(&self, normalized: &[f64]) -> Vec<f64> {
        self.specs
            .iter()
            .zip(normalized)
            .map(|(spec, &unit)| {
                let mut value = spec.min + unit.clamp(0.0, 1.0) * (spec.max - spec.min);

                // CacheTable requires a power-of-two capacity.
                if spec.name == "bot::TRANSPOSITION_TABLE_SIZE" {
                    let exponent = value.log2().round().clamp(12.0, 16.0) as u32;
                    value = (1u32 << exponent) as f64;
                }

                if spec.integer {
                    value.round().clamp(spec.min, spec.max)
                } else {
                    value
                }
            })
            .collect()
    }

    fn encode_initial(&self) -> Vec<f64> {
        self.specs
            .iter()
            .map(|spec| (spec.initial - spec.min) / (spec.max - spec.min))
            .collect()
    }
}

/// The objective must return a strength score where larger is better.
///
/// A convenient chess objective is match score in [-1, 1]: win = +1, draw = 0,
/// loss = -1. The callback should build/use the engine with `values`, play the
/// requested deterministic game/position identified by `seed`, and return that
/// game's score. Keep openings, colors, time/depth limits, and opponents fixed
/// between the +/- candidates; use the seed to choose paired opening positions.
pub type TuningObjective = dyn Fn(&[f64], u64) -> f64 + Sync;

/// Best parameters and diagnostics returned by a tuning run.
#[derive(Clone, Debug)]
pub struct TuningResult {
    pub values: Vec<f64>,
    pub names: Vec<String>,
    /// Mean score from final validation games, where larger is better.
    pub score: f64,
    pub iterations: usize,
    pub objective_evaluations: u64,
    pub converged: bool,
}

impl TuningResult {
    pub fn get(&self, name: &str) -> Option<f64> {
        self.names
            .iter()
            .position(|candidate| candidate == name)
            .map(|index| self.values[index])
    }

    /// Write drop-in constant snippets for `eval.rs` and `bot.rs`.
    ///
    /// Parameter names must use one of these forms:
    /// - `eval::PAWN_VALUE`
    /// - `eval::PAWN_MIDDLE_PST[0]` through `eval::PAWN_MIDDLE_PST[63]`
    /// - `bot::MAX_DEPTH_EXTENSIONS`
    ///
    /// Each PST must contain exactly 64 entries. The output files contain
    /// declarations only; they do not contain modules, imports, or functions.
    pub fn write_rust_files(
        &self,
        eval_path: impl AsRef<Path>,
        bot_path: impl AsRef<Path>,
    ) -> io::Result<()> {
        let (eval_source, bot_source) = render_rust_constant_files(self)
            .map_err(|message| io::Error::new(io::ErrorKind::InvalidInput, message))?;

        fs::write(eval_path, eval_source)?;
        fs::write(bot_path, bot_source)?;
        Ok(())
    }

    /// Write the conventional output filenames in the current directory.
    pub fn write_default_rust_files(&self) -> io::Result<()> {
        self.write_rust_files("tuned_eval_constants.rs", "tuned_bot_constants.rs")
    }

    pub fn print(&self) {
        println!(
            "Tuning complete: score={:.4}, iterations={}, evaluations={}, converged={}",
            self.score, self.iterations, self.objective_evaluations, self.converged
        );
        for (name, value) in self.names.iter().zip(&self.values) {
            println!("{name:32} {value:>12.4}");
        }
    }
}

/// Convert a completed tuning result into two Rust source snippets.
fn render_rust_constant_files(result: &TuningResult) -> Result<(String, String), String> {
    let mut eval_scalars = BTreeMap::<String, i64>::new();
    let mut bot_scalars = BTreeMap::<String, i64>::new();
    let mut eval_arrays = BTreeMap::<String, BTreeMap<usize, i64>>::new();

    for (name, value) in result.names.iter().zip(&result.values) {
        if !value.is_finite() {
            return Err(format!("parameter {name} is not finite"));
        }

        let rounded = value.round();
        if (value - rounded).abs() > 1e-7 {
            return Err(format!(
                "parameter {name} is fractional, but the current engine constants are integers"
            ));
        }
        let integer = rounded as i64;

        let Some((namespace, local_name)) = name.split_once("::") else {
            return Err(format!(
                "parameter {name} must be prefixed with eval:: or bot::"
            ));
        };

        match namespace {
            "eval" => {
                if let Some(open) = local_name.find('[') {
                    let close = local_name
                        .strip_suffix(']')
                        .ok_or_else(|| format!("malformed array parameter: {name}"))?;
                    let array_name = &local_name[..open];
                    let index_text = &close[open + 1..];
                    let index = index_text
                        .parse::<usize>()
                        .map_err(|_| format!("invalid array index in {name}"))?;
                    if index >= 64 {
                        return Err(format!("PST index out of range in {name}"));
                    }
                    eval_arrays
                        .entry(array_name.to_owned())
                        .or_default()
                        .insert(index, integer);
                } else {
                    eval_scalars.insert(local_name.to_owned(), integer);
                }
            }
            "bot" => {
                if local_name.contains('[') {
                    return Err(format!("bot array parameters are not supported: {name}"));
                }
                bot_scalars.insert(local_name.to_owned(), integer);
            }
            _ => return Err(format!("unknown parameter namespace in {name}")),
        }
    }

    let mut eval_source = String::from(
        "// Generated by tuner.rs. Replace the corresponding constants in eval.rs.\n\n",
    );
    for (name, value) in eval_scalars {
        let rust_type =
            eval_scalar_type(&name).ok_or_else(|| format!("unknown eval constant name: {name}"))?;
        eval_source.push_str(&format!("const {name}: {rust_type} = {value};\n"));
    }

    for (name, entries) in eval_arrays {
        if entries.len() != 64 || (0..64).any(|index| !entries.contains_key(&index)) {
            return Err(format!("{name} must have all 64 indexed entries"));
        }
        eval_source.push_str(&format!("\nconst {name}: [i32; 64] = [\n"));
        for row in 0..8 {
            eval_source.push_str("    ");
            for column in 0..8 {
                let value = entries[&(row * 8 + column)];
                eval_source.push_str(&format!("{value:>5},"));
            }
            eval_source.push('\n');
        }
        eval_source.push_str("];\n");
    }

    let mut bot_source = String::from(
        "// Generated by tuner.rs. Replace the corresponding constants in bot.rs.\n\n",
    );
    for (name, value) in bot_scalars {
        let rust_type =
            bot_scalar_type(&name).ok_or_else(|| format!("unknown bot constant name: {name}"))?;
        bot_source.push_str(&format!("const {name}: {rust_type} = {value};\n"));
    }

    if eval_source.lines().count() <= 2 {
        return Err("no eval:: parameters were supplied".to_owned());
    }
    if bot_source.lines().count() <= 2 {
        return Err("no bot:: parameters were supplied".to_owned());
    }

    Ok((eval_source, bot_source))
}

fn eval_scalar_type(name: &str) -> Option<&'static str> {
    match name {
        "PAWN_VALUE"
        | "KNIGHT_VALUE"
        | "BISHOP_VALUE"
        | "ROOK_VALUE"
        | "QUEEN_VALUE"
        | "PIECE_VALUE_MULTIPLIER"
        | "PST_MULTIPLIER"
        | "MAX_PHASE"
        | "MOP_UP_BONUS_PER_STEP"
        | "BISHOP_PAIR_BONUS"
        | "DOUBLED_PAWN_PENALTY"
        | "ISOLATED_PAWN_PENALTY"
        | "PASSED_PAWN_BONUS_0"
        | "PASSED_PAWN_BONUS_1"
        | "PASSED_PAWN_BONUS_2"
        | "PASSED_PAWN_BONUS_3"
        | "PASSED_PAWN_BONUS_4"
        | "PASSED_PAWN_BONUS_5"
        | "PASSED_PAWN_BONUS_6"
        | "PASSED_PAWN_BONUS_7"
        | "ROOK_OPEN_FILE_BONUS"
        | "ROOK_SEMI_OPEN_FILE_BONUS"
        | "KING_MVVLVA_VALUE"
        | "PHASE_KNIGHT_WEIGHT"
        | "PHASE_BISHOP_WEIGHT"
        | "PHASE_ROOK_WEIGHT"
        | "PHASE_QUEEN_WEIGHT" => Some("i32"),
        _ => None,
    }
}

fn bot_scalar_type(name: &str) -> Option<&'static str> {
    match name {
        "MAX_DEPTH_EXTENSIONS"
        | "PROMOTION_EXTENSION"
        | "CHECK_EXTENSION"
        | "SEVENTH_RANK_EXTENSION"
        | "LMR_MIN_DEPTH"
        | "LMR_BASE_REDUCTION"
        | "LMR_DEPTH_OFFSET"
        | "LMR_MAX_REDUCTION" => Some("u8"),
        "OPENING_BOOK_MOVE_BONUS"
        | "CAPTURE_MULTIPLIER"
        | "PROMOTION_MULTIPLIER"
        | "TT_MOVE_DEPTH_MULTIPLIER" => Some("i16"),
        "TRANSPOSITION_TABLE_SIZE" | "LMR_MIN_MOVE_INDEX" | "LMR_MOVE_INDEX_OFFSET" => {
            Some("usize")
        }
        "LMR_DIVISOR" => Some("u32"),
        _ => None,
    }
}

/// Smart simultaneous-perturbation tuner (SPSA).
///
/// Each iteration evaluates only two candidate parameter sets regardless of
/// parameter count. That makes it practical to tune hundreds of PST entries and
/// search coefficients together, unlike one-dimensional-at-a-time hill climbing.
pub struct SmartTuner {
    space: TuningSpace,
    seed: u64,
}

impl SmartTuner {
    pub fn new(space: TuningSpace) -> Self {
        Self {
            space,
            seed: RANDOM_SEED,
        }
    }

    /// Set a deterministic seed for a reproducible tuning run.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn space(&self) -> &TuningSpace {
        &self.space
    }

    /// Run SPSA. The callback is evaluated concurrently for the +/- candidates.
    ///
    /// `objective` should be deterministic for a given `(values, seed)` pair.
    /// Panics in the callback are propagated to the caller.
    /// Run the optimizer and write both generated Rust constant files.
    pub fn run_and_write<F>(&self, objective: F) -> io::Result<TuningResult>
    where
        F: Fn(&[f64], u64) -> f64 + Sync,
    {
        let result = self.run(objective);
        result.write_default_rust_files()?;
        Ok(result)
    }

    pub fn run<F>(&self, objective: F) -> TuningResult
    where
        F: Fn(&[f64], u64) -> f64 + Sync,
    {
        use std::time::Instant;

        let start_time = Instant::now();

        let mut rng = SplitMix64::new(self.seed);
        let mut current = self.space.encode_initial();
        let mut best = current.clone();

        // Use one fixed, paired training set for every candidate. Comparing
        // candidates evaluated on different openings makes the incumbent drift
        // toward lucky samples rather than genuinely stronger parameters.
        let training_seed = self.seed ^ 0xA076_1D64_78BD_642F;

        println!("Starting initial evaluation...");

        let mut best_score = self.evaluate(
            &objective,
            &self.space.decode(&best),
            training_seed,
            GAMES_PER_TRIAL,
        );

        let mut evaluations = GAMES_PER_TRIAL as u64;
        let mut last_improvement = 0usize;
        let mut completed = 0usize;
        let mut converged = false;

        println!("Initial score: {:.4}", best_score);
        println!("Beginning SPSA optimization...\n");

        for iteration in 1..=MAX_ITERATIONS {
            let iteration_start = Instant::now();

            let k = iteration as f64;
            let a_k = SPSA_A / (k + SPSA_STABILITY).powf(SPSA_ALPHA);
            let c_k = SPSA_C / k.powf(SPSA_GAMMA);

            let perturbation: Vec<f64> = (0..self.space.len())
                .map(|_| if rng.next_bool() { 1.0 } else { -1.0 })
                .collect();

            let plus_unit: Vec<f64> = current
                .iter()
                .zip(&perturbation)
                .map(|(&x, &delta)| (x + c_k * delta).clamp(0.0, 1.0))
                .collect();

            let minus_unit: Vec<f64> = current
                .iter()
                .zip(&perturbation)
                .map(|(&x, &delta)| (x - c_k * delta).clamp(0.0, 1.0))
                .collect();

            let plus_values = self.space.decode(&plus_unit);
            let minus_values = self.space.decode(&minus_unit);

            // Mirrored trials use exactly the same openings and colors. Keep
            // this seed bank fixed across iterations so incumbent comparisons
            // are paired and meaningful; final validation uses a separate bank.
            let (plus_score, minus_score) = thread::scope(|scope| {
                let plus = scope.spawn(|| {
                    self.evaluate(&objective, &plus_values, training_seed, GAMES_PER_TRIAL)
                });

                let minus = scope.spawn(|| {
                    self.evaluate(&objective, &minus_values, training_seed, GAMES_PER_TRIAL)
                });

                (
                    plus.join().expect("positive tuning trial panicked"),
                    minus.join().expect("negative tuning trial panicked"),
                )
            });

            evaluations += (GAMES_PER_TRIAL * 2) as u64;

            let previous_best = best_score;

            if plus_score > best_score {
                best_score = plus_score;
                best.clone_from(&plus_unit);
                last_improvement = iteration;
            }

            if minus_score > best_score {
                best_score = minus_score;
                best.clone_from(&minus_unit);
                last_improvement = iteration;
            }

            // SPSA gradient estimate in normalized coordinates. Use the
            // *decoded* displacement, not blindly `2*c_k`: integer parameters
            // are rounded, bounded parameters can hit an edge, and the TT size
            // is quantized to powers of two. The old denominator biased these
            // gradients and could divide by a step that never changed a value.
            for index in 0..current.len() {
                let range = self.space.specs[index].max - self.space.specs[index].min;
                let effective_delta = (plus_values[index] - minus_values[index]) / range;

                // Quantization can make both trials identical. Such a coordinate
                // contains no gradient information this iteration.
                if effective_delta.abs() <= f64::EPSILON {
                    continue;
                }

                let gradient = ((plus_score - minus_score) / effective_delta)
                    .clamp(-GRADIENT_CLIP, GRADIENT_CLIP);

                current[index] = (current[index] + a_k * gradient).clamp(0.0, 1.0);
            }

            completed = iteration;

            let improved = best_score > previous_best;
            let iteration_elapsed = iteration_start.elapsed();
            let elapsed = start_time.elapsed();

            let progress = iteration as f64 / MAX_ITERATIONS as f64 * 100.0;

            let average_iteration_time = elapsed.as_secs_f64() / iteration as f64;
            let remaining_iterations = MAX_ITERATIONS.saturating_sub(iteration);
            let estimated_remaining = average_iteration_time * remaining_iterations as f64;

            let remaining = std::time::Duration::from_secs_f64(estimated_remaining.max(0.0));

            println!(
                "[{:6.2}%] Iteration {}/{} | \
                Plus: {:+.4} | Minus: {:+.4} | \
                Best: {:+.4} {} | \
                Iteration: {:.2}s | Elapsed: {:.1}s | ETA: {:.1}s | \
                Evaluations: {}",
                progress,
                iteration,
                MAX_ITERATIONS,
                plus_score,
                minus_score,
                best_score,
                if improved { "[IMPROVED]" } else { "" },
                iteration_elapsed.as_secs_f64(),
                elapsed.as_secs_f64(),
                remaining.as_secs_f64(),
                evaluations,
            );

            if iteration.saturating_sub(last_improvement) >= NO_IMPROVEMENT_PATIENCE {
                converged = true;
                println!(
                    "\nConverged: no improvement for {} iterations.",
                    NO_IMPROVEMENT_PATIENCE
                );
                break;
            }

            if a_k * GRADIENT_CLIP < MIN_UPDATE_SIZE {
                converged = true;
                println!("\nConverged: SPSA updates have become too small.");
                break;
            }
        }

        println!("\nOptimization finished.");
        println!("Completed iterations: {}/{}", completed, MAX_ITERATIONS);
        println!("Best training score: {:.4}", best_score);
        println!("Running final validation...");

        let final_values = self.space.decode(&best);

        let final_score = self.evaluate(
            &objective,
            &final_values,
            self.seed ^ 0xD1B5_4A32_D192_ED03,
            FINAL_VALIDATION_GAMES,
        );

        evaluations += FINAL_VALIDATION_GAMES as u64;

        println!("\n========== TUNING SUMMARY ==========");
        println!("Final validation score: {:.4}", final_score);
        println!("Best training score:    {:.4}", best_score);
        println!("Iterations:              {}", completed);
        println!("Objective evaluations:   {}", evaluations);
        println!(
            "Total elapsed time:      {:.2}s",
            start_time.elapsed().as_secs_f64()
        );
        println!("Converged:                {}", converged);
        println!("====================================\n");

        TuningResult {
            values: final_values,
            names: self.space.specs.iter().map(|p| p.name.clone()).collect(),
            score: final_score,
            iterations: completed,
            objective_evaluations: evaluations,
            converged,
        }
    }

    fn evaluate<F>(&self, objective: &F, values: &[f64], seed: u64, games: usize) -> f64
    where
        F: Fn(&[f64], u64) -> f64 + Sync,
    {
        let mut total = 0.0;
        for game in 0..games {
            let game_seed = seed.wrapping_add((game as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let score = objective(values, game_seed);
            // Reject invalid objective results instead of poisoning every update.
            assert!(
                score.is_finite(),
                "tuning objective returned a non-finite score"
            );
            total += score;
        }
        total / games.max(1) as f64
    }
}

// Small, fast, reproducible PRNG; avoids a dependency and keeps runs repeatable.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_bool(&mut self) -> bool {
        self.next_u64() & 1 != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_parameter_spaces() {
        assert!(TuningSpace::new(vec![]).is_err());
        assert!(
            TuningSpace::new(vec![
                ParameterSpec::integer("x", 2.0, 0.0, 4.0),
                ParameterSpec::continuous("x", 0.5, 0.0, 1.0),
            ])
            .is_err()
        );
    }

    #[test]
    fn optimizer_moves_toward_known_optimum() {
        // A cheap deterministic objective with a known maximum.
        let space = TuningSpace::new(vec![
            ParameterSpec::continuous("piece_value", 0.2, 0.0, 1.0),
            ParameterSpec::continuous("lmr_base", 0.8, 0.0, 1.0),
        ])
        .unwrap();

        let result = SmartTuner::new(space).with_seed(7).run(|values, _seed| {
            let a = values[0] - 0.72;
            let b = values[1] - 0.31;
            -(a * a + b * b)
        });

        assert!((result.values[0] - 0.72).abs() < 0.20);
        assert!((result.values[1] - 0.31).abs() < 0.20);
    }

    #[test]
    fn integer_parameters_are_rounded_and_bounded() {
        let space =
            TuningSpace::new(vec![ParameterSpec::integer("lmr_divisor", 12.0, 2.0, 32.0)]).unwrap();
        let tuner = SmartTuner::new(space);
        let result = tuner.run(|values, _| -(values[0] - 9.0).abs());
        assert!(result.values[0].fract() == 0.0);
        assert!((2.0..=32.0).contains(&result.values[0]));
    }
}

// -----------------------------------------------------------------------------
// Chess match objective and executable entry point
// -----------------------------------------------------------------------------

fn push_integer(specs: &mut Vec<ParameterSpec>, name: &str, initial: i32, min: i32, max: i32) {
    specs.push(ParameterSpec::integer(
        name,
        initial as f64,
        min as f64,
        max as f64,
    ));
}

fn build_tuning_space() -> TuningSpace {
    let defaults = bot::EngineParams::default();
    let e = defaults.eval;
    let b = defaults.search;
    let mut specs = Vec::with_capacity(820);

    push_integer(&mut specs, "eval::PAWN_VALUE", e.piece_values[0], 70, 140);
    push_integer(
        &mut specs,
        "eval::KNIGHT_VALUE",
        e.piece_values[1],
        240,
        380,
    );
    push_integer(
        &mut specs,
        "eval::BISHOP_VALUE",
        e.piece_values[2],
        250,
        390,
    );
    push_integer(&mut specs, "eval::ROOK_VALUE", e.piece_values[3], 400, 620);
    push_integer(
        &mut specs,
        "eval::QUEEN_VALUE",
        e.piece_values[4],
        750,
        1100,
    );
    push_integer(
        &mut specs,
        "eval::PIECE_VALUE_MULTIPLIER",
        e.piece_value_multiplier,
        0,
        3,
    );
    push_integer(&mut specs, "eval::PST_MULTIPLIER", e.pst_multiplier, 0, 3);
    push_integer(&mut specs, "eval::MAX_PHASE", e.max_phase, 16, 32);
    push_integer(
        &mut specs,
        "eval::MOP_UP_BONUS_PER_STEP",
        e.mop_up_bonus_per_step,
        0,
        25,
    );
    push_integer(
        &mut specs,
        "eval::BISHOP_PAIR_BONUS",
        e.bishop_pair_bonus,
        0,
        60,
    );
    push_integer(
        &mut specs,
        "eval::DOUBLED_PAWN_PENALTY",
        e.doubled_pawn_penalty,
        0,
        40,
    );
    push_integer(
        &mut specs,
        "eval::ISOLATED_PAWN_PENALTY",
        e.isolated_pawn_penalty,
        0,
        40,
    );
    for i in 0..8 {
        push_integer(
            &mut specs,
            &format!("eval::PASSED_PAWN_BONUS_{i}"),
            e.passed_pawn_bonuses[i],
            0,
            120,
        );
    }
    push_integer(
        &mut specs,
        "eval::ROOK_OPEN_FILE_BONUS",
        e.rook_open_file_bonus,
        0,
        40,
    );
    push_integer(
        &mut specs,
        "eval::ROOK_SEMI_OPEN_FILE_BONUS",
        e.rook_semi_open_file_bonus,
        0,
        30,
    );
    push_integer(
        &mut specs,
        "eval::KING_MVVLVA_VALUE",
        e.king_mvvlva_value,
        1000,
        3500,
    );
    for (name, initial) in [
        ("PHASE_KNIGHT_WEIGHT", e.phase_weights[0]),
        ("PHASE_BISHOP_WEIGHT", e.phase_weights[1]),
        ("PHASE_ROOK_WEIGHT", e.phase_weights[2]),
        ("PHASE_QUEEN_WEIGHT", e.phase_weights[3]),
    ] {
        push_integer(&mut specs, &format!("eval::{name}"), initial, 0, 6);
    }

    let pst_names = [
        ("PAWN_MIDDLE_PST", 0, 0),
        ("PAWN_END_PST", 0, 1),
        ("KNIGHT_MIDDLE_PST", 1, 0),
        ("KNIGHT_END_PST", 1, 1),
        ("BISHOP_MIDDLE_PST", 2, 0),
        ("BISHOP_END_PST", 2, 1),
        ("ROOK_MIDDLE_PST", 3, 0),
        ("ROOK_END_PST", 3, 1),
        ("QUEEN_MIDDLE_PST", 4, 0),
        ("QUEEN_END_PST", 4, 1),
        ("KING_MIDDLE_PST", 5, 0),
        ("KING_END_PST", 5, 1),
    ];
    for (table_name, piece, phase) in pst_names {
        for square in 0..64 {
            let initial = e.pst[piece][phase][square];
            let min = (initial - 45).max(-240);
            let max = (initial + 45).min(240);
            specs.push(ParameterSpec::integer(
                format!("eval::{table_name}[{square}]"),
                initial as f64,
                min as f64,
                max as f64,
            ));
        }
    }

    let bot_specs = [
        ("MAX_DEPTH_EXTENSIONS", b.max_depth_extensions as i32, 0, 10),
        (
            "OPENING_BOOK_MOVE_BONUS",
            b.opening_book_move_bonus as i32,
            0,
            1200,
        ),
        (
            "TRANSPOSITION_TABLE_SIZE",
            b.transposition_table_size as i32,
            4096,
            65536,
        ),
        ("CAPTURE_MULTIPLIER", b.capture_multiplier as i32, 1, 6),
        ("PROMOTION_MULTIPLIER", b.promotion_multiplier as i32, 1, 5),
        (
            "TT_MOVE_DEPTH_MULTIPLIER",
            b.tt_move_depth_multiplier as i32,
            50,
            400,
        ),
        ("PROMOTION_EXTENSION", b.promotion_extension as i32, 0, 4),
        ("CHECK_EXTENSION", b.check_extension as i32, 0, 3),
        (
            "SEVENTH_RANK_EXTENSION",
            b.seventh_rank_extension as i32,
            0,
            3,
        ),
        ("LMR_MIN_DEPTH", b.lmr_min_depth as i32, 2, 7),
        ("LMR_MIN_MOVE_INDEX", b.lmr_min_move_index as i32, 1, 10),
        ("LMR_BASE_REDUCTION", b.lmr_base_reduction as i32, 0, 3),
        ("LMR_DEPTH_OFFSET", b.lmr_depth_offset as i32, 1, 6),
        (
            "LMR_MOVE_INDEX_OFFSET",
            b.lmr_move_index_offset as i32,
            1,
            6,
        ),
        ("LMR_DIVISOR", b.lmr_divisor as i32, 4, 48),
        ("LMR_MAX_REDUCTION", b.lmr_max_reduction as i32, 1, 7),
    ];
    for (name, initial, min, max) in bot_specs {
        push_integer(&mut specs, &format!("bot::{name}"), initial, min, max);
    }
    TuningSpace::new(specs).expect("built-in tuning space must be valid")
}

fn apply_candidate(specs: &[ParameterSpec], values: &[f64]) -> bot::EngineParams {
    let mut params = bot::EngineParams::default();
    for (spec, &raw) in specs.iter().zip(values) {
        let value = raw.round() as i32;
        let name = spec.name.as_str();
        if let Some(local) = name.strip_prefix("eval::") {
            match local {
                "PAWN_VALUE" => params.eval.piece_values[0] = value,
                "KNIGHT_VALUE" => params.eval.piece_values[1] = value,
                "BISHOP_VALUE" => params.eval.piece_values[2] = value,
                "ROOK_VALUE" => params.eval.piece_values[3] = value,
                "QUEEN_VALUE" => params.eval.piece_values[4] = value,
                "PIECE_VALUE_MULTIPLIER" => params.eval.piece_value_multiplier = value,
                "PST_MULTIPLIER" => params.eval.pst_multiplier = value,
                "MAX_PHASE" => params.eval.max_phase = value.max(1),
                "MOP_UP_BONUS_PER_STEP" => params.eval.mop_up_bonus_per_step = value,
                "BISHOP_PAIR_BONUS" => params.eval.bishop_pair_bonus = value,
                "DOUBLED_PAWN_PENALTY" => params.eval.doubled_pawn_penalty = value,
                "ISOLATED_PAWN_PENALTY" => params.eval.isolated_pawn_penalty = value,
                "ROOK_OPEN_FILE_BONUS" => params.eval.rook_open_file_bonus = value,
                "ROOK_SEMI_OPEN_FILE_BONUS" => params.eval.rook_semi_open_file_bonus = value,
                "KING_MVVLVA_VALUE" => params.eval.king_mvvlva_value = value,
                "PHASE_KNIGHT_WEIGHT" => params.eval.phase_weights[0] = value,
                "PHASE_BISHOP_WEIGHT" => params.eval.phase_weights[1] = value,
                "PHASE_ROOK_WEIGHT" => params.eval.phase_weights[2] = value,
                "PHASE_QUEEN_WEIGHT" => params.eval.phase_weights[3] = value,
                _ if local.starts_with("PASSED_PAWN_BONUS_") => {
                    let index: usize = local["PASSED_PAWN_BONUS_".len()..].parse().unwrap();
                    params.eval.passed_pawn_bonuses[index] = value;
                }
                _ => {
                    if let Some((array, index)) = parse_pst_name(local) {
                        let (piece, phase) = array;
                        params.eval.pst[piece][phase][index] = value;
                    }
                }
            }
        } else if let Some(local) = name.strip_prefix("bot::") {
            let v = value.max(0) as usize;
            match local {
                "MAX_DEPTH_EXTENSIONS" => params.search.max_depth_extensions = v as u8,
                "OPENING_BOOK_MOVE_BONUS" => params.search.opening_book_move_bonus = value as i16,
                "TRANSPOSITION_TABLE_SIZE" => {
                    params.search.transposition_table_size =
                        v.clamp(4096, 65536).next_power_of_two();
                }
                "CAPTURE_MULTIPLIER" => params.search.capture_multiplier = value as i16,
                "PROMOTION_MULTIPLIER" => params.search.promotion_multiplier = value as i16,
                "TT_MOVE_DEPTH_MULTIPLIER" => params.search.tt_move_depth_multiplier = value as i16,
                "PROMOTION_EXTENSION" => params.search.promotion_extension = v as u8,
                "CHECK_EXTENSION" => params.search.check_extension = v as u8,
                "SEVENTH_RANK_EXTENSION" => params.search.seventh_rank_extension = v as u8,
                "LMR_MIN_DEPTH" => params.search.lmr_min_depth = v as u8,
                "LMR_MIN_MOVE_INDEX" => params.search.lmr_min_move_index = v,
                "LMR_BASE_REDUCTION" => params.search.lmr_base_reduction = v as u8,
                "LMR_DEPTH_OFFSET" => params.search.lmr_depth_offset = v as u8,
                "LMR_MOVE_INDEX_OFFSET" => params.search.lmr_move_index_offset = v,
                "LMR_DIVISOR" => params.search.lmr_divisor = v.max(1) as u32,
                "LMR_MAX_REDUCTION" => params.search.lmr_max_reduction = v as u8,
                _ => unreachable!("unknown bot parameter: {local}"),
            }
        }
    }
    params
}

fn parse_pst_name(local: &str) -> Option<((usize, usize), usize)> {
    let (table, index) = local.split_once('[')?;
    let index = index.strip_suffix(']')?.parse::<usize>().ok()?;
    let (piece, phase) = match table {
        "PAWN_MIDDLE_PST" => (0, 0),
        "PAWN_END_PST" => (0, 1),
        "KNIGHT_MIDDLE_PST" => (1, 0),
        "KNIGHT_END_PST" => (1, 1),
        "BISHOP_MIDDLE_PST" => (2, 0),
        "BISHOP_END_PST" => (2, 1),
        "ROOK_MIDDLE_PST" => (3, 0),
        "ROOK_END_PST" => (3, 1),
        "QUEEN_MIDDLE_PST" => (4, 0),
        "QUEEN_END_PST" => (4, 1),
        "KING_MIDDLE_PST" => (5, 0),
        "KING_END_PST" => (5, 1),
        _ => return None,
    };
    (index < 64).then_some(((piece, phase), index))
}

fn score_candidate(specs: &[ParameterSpec], values: &[f64], seed: u64) -> f64 {
    let candidate = apply_candidate(specs, values);
    let baseline = bot::EngineParams::default();
    let first = play_game(candidate, baseline, Color::White, seed);
    let second = play_game(candidate, baseline, Color::Black, seed);
    (first + second) * 0.5
}

fn play_game(
    candidate: bot::EngineParams,
    baseline: bot::EngineParams,
    candidate_color: Color,
    seed: u64,
) -> f64 {
    let mut board = Board::default();
    let mut rng = SplitMix64::new(seed);
    for _ in 0..RANDOM_OPENING_PLIES {
        let moves: Vec<_> = MoveGen::new_legal(&board).collect();
        if moves.is_empty() {
            break;
        }
        let mv = moves[(rng.next_u64() as usize) % moves.len()];
        let mut next = Board::default();
        board.make_move(mv, &mut next);
        board = next;
    }

    let mut candidate_bot = bot::create_chess_bot_with_params(candidate.search);
    let mut baseline_bot = bot::create_chess_bot_with_params(baseline.search);
    let mut history = vec![board];
    for _ in 0..MAX_GAME_PLIES {
        match board.status() {
            BoardStatus::Checkmate => {
                let winner = if board.side_to_move() == Color::White {
                    Color::Black
                } else {
                    Color::White
                };
                return if winner == candidate_color { 1.0 } else { -1.0 };
            }
            BoardStatus::Stalemate => return 0.0,
            BoardStatus::Ongoing => {}
        }
        let is_candidate_turn = board.side_to_move() == candidate_color;
        let (engine, engine_params) = if is_candidate_turn {
            (&mut candidate_bot, &candidate)
        } else {
            (&mut baseline_bot, &baseline)
        };
        engine.set_game_history(&history);
        let mv = bot::with_engine_params(engine_params, || {
            engine.search_moves(board, SEARCH_TIMELIMIT_MS)
        });
        // `search_moves` selects from its own legal-move list. Re-generating
        // every legal move here doubled move-generation work at every ply; keep
        // the invariant check in debug builds without taxing release matches.
        debug_assert!(MoveGen::new_legal(&board).any(|legal| legal == mv));
        let mut next = Board::default();
        board.make_move(mv, &mut next);
        board = next;
        history.push(board);
    }
    0.0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("ChessBot SPSA tuner");
    println!(
        "Iterations: {MAX_ITERATIONS}; paired game seeds/trial: {GAMES_PER_TRIAL}; search time limit: {SEARCH_TIMELIMIT_MS}"
    );
    let space = build_tuning_space();
    println!(
        "Tuning {} parameters (including all 768 PST entries)...",
        space.len()
    );
    let specs = space.specs().to_vec();
    let tuner = SmartTuner::new(space);
    let result = tuner.run_and_write(move |values, seed| score_candidate(&specs, values, seed))?;
    result.print();
    println!("Wrote tuned_eval_constants.rs and tuned_bot_constants.rs");
    Ok(())
}

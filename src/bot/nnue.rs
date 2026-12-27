//! Trainable, king-conditioned NNUE for ChessBot.
//!
//! V4 shares a color-relative feature transformer, includes both kings,
//! castling and en-passant state, and concatenates the side-to-move and
//! opponent activations. The dense head operates on centered Quantmoid4
//! activations, with a higher-resolution, higher-gain linear output.
//! Scores exposed by this module are always White-relative centipawns.
//!
//! Training uses the same quantized forward path, sparse shared feature
//! gradients, damped AdaGrad, and optional soft expected-score cross entropy.
//! Exported V4 networks use i8 feature/hidden
//! weights, i16 accumulators and i16 output parameters. AVX2 uses exact
//! unsigned-byte x signed-byte pair products. V3 files remain readable and
//! writable with precisely their old inference semantics; new training
//! always produces V4.

use chess::{Board, Color, Piece};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

/// Number of original king-conditioned non-king piece features.
/// Kept at its original value for source compatibility. V4 appends private
/// king and board-state feature rows; see FEATURE_COUNT below.
pub const NUM_FEATURES: usize = 64 * 64 * 5 * 2;
/// Change widths and retrain if they differ from the checkpoint.
pub const ACCUM_SIZE: usize = 512;
pub const HIDDEN_SIZE: usize = 48;
pub const CP_SCALE: f32 = 10.0;
pub const HUBER_DELTA_CP: f32 = 300.0;
pub const MAX_TARGET_CP: f32 = 2_000.0;
/// Experimental logistic scale for the expected game score (White perspective).
/// This is distinct from CP_SCALE, which belongs to the inference format.
pub const EXPECTED_SCORE_CP_SCALE: f32 = 400.0;

/// Convert a centipawn evaluation to an expected game score in [0, 1].
/// This scalar is not a calibrated three-class win/draw/loss distribution.
#[inline]
pub fn cp_to_expected_score(cp: f32) -> f32 {
    let x = cp / EXPECTED_SCORE_CP_SCALE;
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Encode a soft expected-score label as centipawns for TrainingSample.
/// Clip extremes to the representable training-target interval.
#[inline]
pub fn expected_score_to_cp(probability: f32) -> f32 {
    assert!(probability.is_finite(), "non-finite expected score");
    if probability == 0.5 {
        return 0.0;
    }
    let lo = cp_to_expected_score(-MAX_TARGET_CP);
    let hi = cp_to_expected_score(MAX_TARGET_CP);
    let p = probability.clamp(lo, hi);
    (EXPECTED_SCORE_CP_SCALE * (p.ln() - (-p).ln_1p())).clamp(-MAX_TARGET_CP, MAX_TARGET_CP)
}

const HEAD_INPUT: usize = 2 * ACCUM_SIZE;
const _: () = assert!(ACCUM_SIZE > 0 && ACCUM_SIZE <= u32::MAX as usize / 2);
const _: () = assert!(HIDDEN_SIZE > 0 && HIDDEN_SIZE <= u32::MAX as usize);

const Q: i16 = 127;
const QUANTMOID_MAX: i16 = 126;
const CENTER: i16 = QUANTMOID_MAX / 2;
const WEIGHT_SCALE: i16 = 128;
const OLD_OUTPUT_SCALE: i16 = 8;
const OUTPUT_SCALE: i16 = 256;
const HEAD_GAIN: i64 = 8;
const HEAD_CP: f32 = CP_SCALE * HEAD_GAIN as f32;

// At most 32768 products of 126 * 128 (< 2^31). Merge blocks in i64
// so configurable widths do not introduce overflow or early rounding.
const DOT_BLOCK: usize = 32_768;
const SIMD_LANES: usize = 16;
const FEATURE_PIECES: [Piece; 5] = [
    Piece::Pawn,
    Piece::Knight,
    Piece::Bishop,
    Piece::Rook,
    Piece::Queen,
];
const PERSPECTIVES: [Color; 2] = [Color::White, Color::Black];

const ENEMY_KING_BASE: usize = NUM_FEATURES;
const OWN_KING_BASE: usize = ENEMY_KING_BASE + 64 * 64;
const CASTLE_BASE: usize = OWN_KING_BASE + 64;
const EP_BASE: usize = CASTLE_BASE + 64 * 4;
const FEATURE_COUNT: usize = EP_BASE + 64 * 16;

const MAGIC_V3: &[u8; 8] = b"CBNNUE03";
const MAGIC_V4: &[u8; 8] = b"CBNNUE04";
const HEADER_V3: [u32; 7] = [
    NUM_FEATURES as u32,
    ACCUM_SIZE as u32,
    HIDDEN_SIZE as u32,
    Q as u32,
    WEIGHT_SCALE as u32,
    OLD_OUTPUT_SCALE as u32,
    CP_SCALE as u32,
];
const HEADER_V4: [u32; 10] = [
    NUM_FEATURES as u32,
    FEATURE_COUNT as u32,
    ACCUM_SIZE as u32,
    HIDDEN_SIZE as u32,
    HEAD_INPUT as u32,
    Q as u32,
    WEIGHT_SCALE as u32,
    OUTPUT_SCALE as u32,
    CP_SCALE as u32,
    HEAD_GAIN as u32,
];

#[inline]
fn feature_index(king: usize, square: usize, piece_type: usize, color: usize) -> usize {
    (((king * 64 + square) * 5 + piece_type) * 2) + color
}

#[inline]
fn perspective(color: Color) -> usize {
    if color == Color::White { 0 } else { 1 }
}

#[inline]
fn oriented_square(square: usize, perspective: usize) -> usize {
    // Reflect ranks (not files) for Black. Pawn motion and castling's
    // kingside/queenside convention are then consistent for both colors.
    square ^ (perspective * 56)
}

#[inline]
fn king_index(board: &Board, p: usize, shared: bool) -> usize {
    let k = board.king_square(PERSPECTIVES[p]).to_index();
    if shared { oriented_square(k, p) } else { k }
}

#[inline]
fn piece_feature(
    king: usize,
    square: usize,
    kind: usize,
    color: usize,
    p: usize,
    shared: bool,
) -> usize {
    if shared {
        feature_index(king, oriented_square(square, p), kind, color ^ p)
    } else {
        feature_index(king, square, kind, color)
    }
}

// All auxiliary rows are conditioned on the perspective's king. One
// constant row for the own king also encodes its absolute relative square
// when no ordinary pieces remain. There is at most one EP row per view.
fn state_features(board: &Board, p: usize, king: usize) -> [Option<usize>; 7] {
    let other_king = oriented_square(board.king_square(PERSPECTIVES[p ^ 1]).to_index(), p);
    let own = board.castle_rights(PERSPECTIVES[p]);
    let other = board.castle_rights(PERSPECTIVES[p ^ 1]);
    let castle = CASTLE_BASE + 4 * king;
    let ep = board.en_passant().map(|square| {
        let side = perspective(board.side_to_move()) ^ p;
        EP_BASE + 16 * king + 8 * side + square.to_index() % 8
    });
    [
        Some(OWN_KING_BASE + king),
        Some(ENEMY_KING_BASE + 64 * king + other_king),
        own.has_kingside().then_some(castle),
        own.has_queenside().then_some(castle + 1),
        other.has_kingside().then_some(castle + 2),
        other.has_queenside().then_some(castle + 3),
        ep,
    ]
}

#[inline]
fn for_each_feature(board: &Board, p: usize, shared: bool, mut f: impl FnMut(usize)) {
    let king = king_index(board, p, shared);
    for (kind, piece) in FEATURE_PIECES.iter().copied().enumerate() {
        for (c, color) in PERSPECTIVES.iter().copied().enumerate() {
            for square in *board.pieces(piece) & *board.color_combined(color) {
                f(piece_feature(king, square.to_index(), kind, c, p, shared));
            }
        }
    }
    if shared {
        for row in state_features(board, p, king).iter().copied().flatten() {
            f(row);
        }
    }
}

struct Features {
    rows: [Vec<usize>; 2],
    stm: usize,
}

impl Features {
    fn from_board(board: &Board) -> Self {
        let mut rows = [Vec::with_capacity(38), Vec::with_capacity(38)];
        for (p, active) in rows.iter_mut().enumerate() {
            for_each_feature(board, p, true, |row| active.push(row));
            active.sort_unstable();
            debug_assert!(active.iter().all(|&row| row < FEATURE_COUNT));
        }
        Self {
            rows,
            stm: perspective(board.side_to_move()),
        }
    }
}

// Output-major weights: each neuron's complete input row is contiguous.
// The trainer uses the same layout, and V3 serialization transposes at I/O.
struct Dense<T, const I: usize, const O: usize> {
    weights: Vec<[T; I]>,
    biases: [T; O],
}

impl<T: Copy + Default, const I: usize, const O: usize> Dense<T, I, O> {
    fn zeroed() -> Self {
        Self {
            weights: vec![[T::default(); I]; O],
            biases: [T::default(); O],
        }
    }
}

struct Dense8<const I: usize, const O: usize> {
    layer: Dense<i8, I, O>,
    // Raw dot-product offset. For V4, subtract CENTER*sum(weights) to
    // implement a centered input without signed activations or extra
    // arithmetic in the hot loop. Bias is in units of 1/Q.
    offsets: [i64; O],
}

impl<const I: usize, const O: usize> Dense8<I, O> {
    fn new(layer: Dense<i8, I, O>, centered: bool) -> Self {
        let offsets = std::array::from_fn(|j| {
            let bias = i64::from(layer.biases[j]) * i64::from(WEIGHT_SCALE);
            if centered {
                bias - i64::from(CENTER)
                    * layer.weights[j].iter().map(|&w| i64::from(w)).sum::<i64>()
            } else {
                bias
            }
        });
        Self { layer, offsets }
    }

    #[inline]
    fn preactivation(&self, input: &[i8; I], simd: bool) -> [i16; O] {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if simd {
            // SAFETY: simd is set only after runtime AVX2 detection.
            return unsafe { avx2::dense(self, input) };
        }
        let _ = simd;
        std::array::from_fn(|j| {
            finish_preactivation(scalar_dot(input, &self.layer.weights[j]) + self.offsets[j])
        })
    }

    #[inline]
    fn activate(&self, input: &[i8; I], simd: bool) -> [i8; O] {
        self.preactivation(input, simd).map(quantmoid4)
    }
}

struct Transformer<T> {
    weights: Vec<[T; ACCUM_SIZE]>,
    biases: [T; ACCUM_SIZE],
}

impl<T: Copy + Default> Transformer<T> {
    fn zeroed(count: usize) -> Self {
        Self {
            weights: vec![[T::default(); ACCUM_SIZE]; count],
            biases: [T::default(); ACCUM_SIZE],
        }
    }
}

struct QuantizedTail {
    l1: Dense8<HEAD_INPUT, HIDDEN_SIZE>,
    l2: Dense8<HIDDEN_SIZE, HIDDEN_SIZE>,
    output_weights: [i16; HIDDEN_SIZE],
    output_bias: i16,
}

struct ModernNetwork {
    ft: Transformer<i8>,
    tail: QuantizedTail,
}

struct LegacyNetwork {
    ft: [Transformer<i8>; 2],
    l1: Dense8<ACCUM_SIZE, HIDDEN_SIZE>,
    l2: Dense8<HIDDEN_SIZE, HIDDEN_SIZE>,
    output_weights: [i8; HIDDEN_SIZE],
    output_bias: i8,
}

enum Network {
    Legacy(LegacyNetwork),
    Modern(ModernNetwork),
}

/// Accumulator for one position. Keep it with the NNuE that created it.
/// Clone before exploring a child if the parent state must be retained.
#[derive(Clone)]
pub struct Accumulator {
    board: Board,
    sums: [[i16; ACCUM_SIZE]; 2],
}

pub struct NNuE {
    network: Network,
    simd: bool,
}

#[inline]
fn has_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

impl NNuE {
    fn from_network(network: Network) -> Self {
        Self {
            network,
            simd: has_avx2(),
        }
    }

    #[inline]
    fn shared(&self) -> bool {
        matches!(&self.network, Network::Modern(_))
    }

    #[inline]
    fn transformer(&self, p: usize) -> &Transformer<i8> {
        match &self.network {
            Network::Modern(net) => &net.ft,
            Network::Legacy(net) => &net.ft[p],
        }
    }

    fn refresh_perspective(&self, board: &Board, p: usize) -> [i16; ACCUM_SIZE] {
        let ft = self.transformer(p);
        let mut sums = ft.biases.map(i16::from);
        for_each_feature(board, p, self.shared(), |row| {
            apply_feature(&mut sums, &ft.weights[row], false, self.simd);
        });
        sums
    }

    pub fn refresh_accumulator(&self, board: &Board) -> Accumulator {
        Accumulator {
            board: *board,
            sums: std::array::from_fn(|p| self.refresh_perspective(board, p)),
        }
    }

    /// Update from any old position to a new one, including arbitrary jumps,
    /// null moves, promotions, captures, en passant and castling.
    /// A king move rebuilds its own view only.
    pub fn update_accumulator(&self, accumulator: &mut Accumulator, board: &Board) {
        let old = accumulator.board;
        let shared = self.shared();
        let kings: [usize; 2] = std::array::from_fn(|p| king_index(board, p, shared));
        let refresh: [bool; 2] = std::array::from_fn(|p| king_index(&old, p, shared) != kings[p]);
        let ft = [self.transformer(0), self.transformer(1)];
        for p in 0..2 {
            if refresh[p] {
                accumulator.sums[p] = self.refresh_perspective(board, p);
            }
        }

        // Both unchanged views consume the same piece/color board diff.
        if !refresh[0] || !refresh[1] {
            for (kind, piece) in FEATURE_PIECES.iter().copied().enumerate() {
                for (c, color) in PERSPECTIVES.iter().copied().enumerate() {
                    let before = *old.pieces(piece) & *old.color_combined(color);
                    let after = *board.pieces(piece) & *board.color_combined(color);
                    for (changed, subtract) in [(before & !after, true), (after & !before, false)] {
                        for square in changed {
                            for p in 0..2 {
                                if !refresh[p] {
                                    let row = piece_feature(
                                        kings[p],
                                        square.to_index(),
                                        kind,
                                        c,
                                        p,
                                        shared,
                                    );
                                    apply_feature(
                                        &mut accumulator.sums[p],
                                        &ft[p].weights[row],
                                        subtract,
                                        self.simd,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            if shared {
                for p in 0..2 {
                    if refresh[p] {
                        continue;
                    }
                    let before = state_features(&old, p, kings[p]);
                    let after = state_features(board, p, kings[p]);
                    for (a, b) in before.iter().copied().zip(after.iter().copied()) {
                        if a == b {
                            continue;
                        }
                        if let Some(row) = a {
                            apply_feature(
                                &mut accumulator.sums[p],
                                &ft[p].weights[row],
                                true,
                                self.simd,
                            );
                        }
                        if let Some(row) = b {
                            apply_feature(
                                &mut accumulator.sums[p],
                                &ft[p].weights[row],
                                false,
                                self.simd,
                            );
                        }
                    }
                }
            }
        }
        accumulator.board = *board;
    }

    /// Forward from a maintained accumulator. White-relative centipawns,
    /// including when the network internally evaluates Black's turn.
    pub fn forward(&self, accumulator: &Accumulator) -> i32 {
        match &self.network {
            Network::Modern(net) => {
                let stm = perspective(accumulator.board.side_to_move());
                let input = concatenate(&accumulator.sums, stm, self.simd);
                let h1 = net.tail.l1.activate(&input, self.simd);
                let h2 = net.tail.l2.activate(&h1, self.simd);
                let raw = modern_output(&h2, &net.tail);
                let signed_raw = if stm == 0 { raw } else { -raw };
                score(signed_raw, OUTPUT_SCALE, HEAD_GAIN)
            }
            Network::Legacy(net) => {
                let input = legacy_pool(&accumulator.sums, self.simd);
                let h1 = net.l1.activate(&input, self.simd);
                let h2 = net.l2.activate(&h1, self.simd);
                let raw = scalar_dot(&h2, &net.output_weights)
                    + i64::from(Q) * i64::from(net.output_bias);
                score(raw, OLD_OUTPUT_SCALE, 1)
            }
        }
    }

    pub fn evaluate(&self, board: &Board) -> i32 {
        self.forward(&self.refresh_accumulator(board))
    }

    /// Save a versioned little-endian ChessBot network. Loaded V3 networks
    /// are written in their original layout; freshly trained networks use V4.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut writer = BufWriter::new(File::create(path)?);
        self.write_to(&mut writer)?;
        writer.flush()
    }

    /// Accept both the original CBNNUE03 and the new CBNNUE04 formats.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::read_from(&mut BufReader::new(File::open(path)?))
    }

    fn write_to(&self, writer: &mut impl Write) -> io::Result<()> {
        match &self.network {
            Network::Legacy(net) => {
                write_header(writer, MAGIC_V3, &HEADER_V3)?;
                for ft in &net.ft {
                    write_transformer(writer, ft)?;
                }
                write_legacy_dense(writer, &net.l1.layer)?;
                write_legacy_dense(writer, &net.l2.layer)?;
                write_i8_row(writer, &net.output_weights)?;
                write_i8_row(writer, &[net.output_bias])
            }
            Network::Modern(net) => {
                write_header(writer, MAGIC_V4, &HEADER_V4)?;
                write_transformer(writer, &net.ft)?;
                write_dense(writer, &net.tail.l1.layer)?;
                write_dense(writer, &net.tail.l2.layer)?;
                for weight in net.tail.output_weights {
                    writer.write_all(&weight.to_le_bytes())?;
                }
                writer.write_all(&net.tail.output_bias.to_le_bytes())
            }
        }
    }

    fn read_from(reader: &mut impl Read) -> io::Result<Self> {
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        let network = if &magic == MAGIC_V3 {
            read_header(reader, &HEADER_V3)?;
            let ft = [
                read_transformer(reader, NUM_FEATURES)?,
                read_transformer(reader, NUM_FEATURES)?,
            ];
            let l1 = Dense8::new(read_legacy_dense(reader)?, false);
            let l2 = Dense8::new(read_legacy_dense(reader)?, false);
            let output_weights = read_i8_row(reader)?;
            let output_bias = read_i8_row::<1>(reader)?[0];
            Network::Legacy(LegacyNetwork {
                ft,
                l1,
                l2,
                output_weights,
                output_bias,
            })
        } else if &magic == MAGIC_V4 {
            read_header(reader, &HEADER_V4)?;
            let ft = read_transformer(reader, FEATURE_COUNT)?;
            let l1 = Dense8::new(read_dense(reader)?, true);
            let l2 = Dense8::new(read_dense(reader)?, true);
            let mut output_weights = [0i16; HIDDEN_SIZE];
            for weight in &mut output_weights {
                *weight = read_i16(reader)?;
            }
            let output_bias = read_i16(reader)?;
            Network::Modern(ModernNetwork {
                ft,
                tail: QuantizedTail {
                    l1,
                    l2,
                    output_weights,
                    output_bias,
                },
            })
        } else {
            return Err(incompatible("incompatible NNUE version"));
        };
        let mut extra = [0u8; 1];
        if reader.read(&mut extra)? != 0 {
            return Err(incompatible("trailing data in NNUE file"));
        }
        Ok(Self::from_network(network))
    }
}

/// Original integer Quantmoid4, deliberately unchanged for API and V3
/// compatibility. Input is in units of 1/127; output is in [0, 126].
#[inline(always)]
pub fn quantmoid4(x: i16) -> i8 {
    let x = x.clamp(-Q, Q);
    let v = Q - x.abs();
    let squared = (v * v) >> 8;
    (if x > 0 {
        QUANTMOID_MAX - squared
    } else {
        squared
    }) as i8
}

#[inline(always)]
fn average_activations(a: i8, b: i8) -> i8 {
    ((i16::from(a) + i16::from(b) + 1) >> 1) as i8
}

#[inline]
fn concatenate(sums: &[[i16; ACCUM_SIZE]; 2], stm: usize, simd: bool) -> [i8; HEAD_INPUT] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd {
        return unsafe { avx2::concatenate(sums, stm) };
    }
    let _ = simd;
    std::array::from_fn(|i| quantmoid4(sums[stm ^ (i / ACCUM_SIZE)][i % ACCUM_SIZE]))
}

#[inline]
fn legacy_pool(sums: &[[i16; ACCUM_SIZE]; 2], simd: bool) -> [i8; ACCUM_SIZE] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd {
        return unsafe { avx2::pool(sums) };
    }
    let _ = simd;
    std::array::from_fn(|i| average_activations(quantmoid4(sums[0][i]), quantmoid4(sums[1][i])))
}

// Every i32 partial block is bounded even at signed i8 extremes. For
// normal widths there is a single block. All rounding happens after merging.
#[inline]
fn scalar_dot(input: &[i8], weights: &[i8]) -> i64 {
    debug_assert_eq!(input.len(), weights.len());
    input
        .chunks(DOT_BLOCK)
        .zip(weights.chunks(DOT_BLOCK))
        .map(|(a, w)| {
            i64::from(
                a.iter()
                    .zip(w)
                    .map(|(&a, &w)| i32::from(a) * i32::from(w))
                    .sum::<i32>(),
            )
        })
        .sum()
}

#[inline(always)]
fn finish_preactivation(raw: i64) -> i16 {
    ((raw + i64::from(WEIGHT_SCALE / 2)) >> 7).clamp(i64::from(i16::MIN), i64::from(i16::MAX))
        as i16
}

#[inline]
fn modern_output(input: &[i8; HIDDEN_SIZE], tail: &QuantizedTail) -> i64 {
    let dot: i64 = input
        .iter()
        .zip(&tail.output_weights)
        .map(|(&a, &w)| (i64::from(a) - i64::from(CENTER)) * i64::from(w))
        .sum();
    dot + i64::from(Q) * i64::from(tail.output_bias)
}

#[inline]
fn rounded_div(n: i64, d: i64) -> i64 {
    if n >= 0 {
        (n + d / 2) / d
    } else {
        (n - d / 2) / d
    }
}

#[inline]
fn score(raw: i64, scale: i16, gain: i64) -> i32 {
    rounded_div(
        raw * CP_SCALE as i64 * gain,
        i64::from(Q) * i64::from(scale),
    )
    .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// At most 62 ordinary pieces plus seven auxiliary features and a bias
/// are active. Even temporary old/new unions fit comfortably in i16.
#[inline]
fn apply_feature<const N: usize>(
    sums: &mut [i16; N],
    weights: &[i8; N],
    subtract: bool,
    simd: bool,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd {
        unsafe { avx2::apply_feature(sums, weights, subtract) };
        return;
    }
    let _ = simd;
    if subtract {
        for (sum, &w) in sums.iter_mut().zip(weights) {
            *sum -= i16::from(w);
        }
    } else {
        for (sum, &w) in sums.iter_mut().zip(weights) {
            *sum += i16::from(w);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2 {
    use super::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn apply_feature<const N: usize>(
        sums: &mut [i16; N],
        weights: &[i8; N],
        subtract: bool,
    ) {
        let full = N / SIMD_LANES * SIMD_LANES;
        // SAFETY: each load/store is within a complete prefix vector.
        unsafe {
            for i in (0..full).step_by(SIMD_LANES) {
                let w = _mm256_cvtepi8_epi16(_mm_loadu_si128(weights.as_ptr().add(i).cast()));
                let a = _mm256_loadu_si256(sums.as_ptr().add(i).cast());
                let next = if subtract {
                    _mm256_sub_epi16(a, w)
                } else {
                    _mm256_add_epi16(a, w)
                };
                _mm256_storeu_si256(sums.as_mut_ptr().add(i).cast(), next);
            }
        }
        for i in full..N {
            if subtract {
                sums[i] -= i16::from(weights[i]);
            } else {
                sums[i] += i16::from(weights[i]);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn quantmoid_lanes(x: __m256i) -> __m256i {
        let limit = _mm256_set1_epi16(Q);
        let x = _mm256_min_epi16(_mm256_max_epi16(x, _mm256_set1_epi16(-Q)), limit);
        let v = _mm256_sub_epi16(limit, _mm256_abs_epi16(x));
        let sq = _mm256_srli_epi16::<8>(_mm256_mullo_epi16(v, v));
        let upper = _mm256_sub_epi16(_mm256_set1_epi16(QUANTMOID_MAX), sq);
        let positive = _mm256_cmpgt_epi16(x, _mm256_setzero_si256());
        _mm256_blendv_epi8(sq, upper, positive)
    }

    #[target_feature(enable = "avx2")]
    unsafe fn pack(x: __m256i) -> __m128i {
        _mm_packs_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x))
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn concatenate(
        sums: &[[i16; ACCUM_SIZE]; 2],
        stm: usize,
    ) -> [i8; HEAD_INPUT] {
        let full = ACCUM_SIZE / SIMD_LANES * SIMD_LANES;
        let mut output = [0i8; HEAD_INPUT];
        unsafe {
            for view in 0..2 {
                let src = &sums[stm ^ view];
                let dest = &mut output[view * ACCUM_SIZE..(view + 1) * ACCUM_SIZE];
                for i in (0..full).step_by(SIMD_LANES) {
                    let x = _mm256_loadu_si256(src.as_ptr().add(i).cast());
                    _mm_storeu_si128(dest.as_mut_ptr().add(i).cast(), pack(quantmoid_lanes(x)));
                }
                for i in full..ACCUM_SIZE {
                    dest[i] = quantmoid4(src[i]);
                }
            }
        }
        output
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn pool(sums: &[[i16; ACCUM_SIZE]; 2]) -> [i8; ACCUM_SIZE] {
        let full = ACCUM_SIZE / SIMD_LANES * SIMD_LANES;
        let mut output = [0i8; ACCUM_SIZE];
        unsafe {
            let one = _mm256_set1_epi16(1);
            for i in (0..full).step_by(SIMD_LANES) {
                let a = quantmoid_lanes(_mm256_loadu_si256(sums[0].as_ptr().add(i).cast()));
                let b = quantmoid_lanes(_mm256_loadu_si256(sums[1].as_ptr().add(i).cast()));
                let mean = _mm256_srli_epi16::<1>(_mm256_add_epi16(_mm256_add_epi16(a, b), one));
                _mm_storeu_si128(output.as_mut_ptr().add(i).cast(), pack(mean));
            }
        }
        for i in full..ACCUM_SIZE {
            output[i] = average_activations(quantmoid4(sums[0][i]), quantmoid4(sums[1][i]));
        }
        output
    }

    // Exact 32-byte unsigned-activation x signed-weight dot products.
    // maddubs saturates to i16, but its worst possible pair here is
    // -2 * 126 * 128 = -32256, comfortably above -32768. The next madd
    // combines adjacent pairs in i32. DOT_BLOCK bounds all i32 additions.
    // The scalar remainder handles arbitrary non-multiple-of-32 widths.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dot(input: &[i8], weights: &[i8]) -> i64 {
        debug_assert_eq!(input.len(), weights.len());
        let ones = _mm256_set1_epi16(1);
        let mut total = 0i64;
        unsafe {
            for (input, weights) in input.chunks(DOT_BLOCK).zip(weights.chunks(DOT_BLOCK)) {
                let n = input.len();
                let full = n / 32 * 32;
                let mut a = _mm256_setzero_si256();
                let mut b = _mm256_setzero_si256();
                // Two independent accumulators improve instruction throughput.
                let unrolled = full / 64 * 64;
                for i in (0..unrolled).step_by(64) {
                    let x = _mm256_loadu_si256(input.as_ptr().add(i).cast());
                    let w = _mm256_loadu_si256(weights.as_ptr().add(i).cast());
                    let pairs = _mm256_maddubs_epi16(x, w);
                    a = _mm256_add_epi32(a, _mm256_madd_epi16(pairs, ones));
                    let x = _mm256_loadu_si256(input.as_ptr().add(i + 32).cast());
                    let w = _mm256_loadu_si256(weights.as_ptr().add(i + 32).cast());
                    let pairs = _mm256_maddubs_epi16(x, w);
                    b = _mm256_add_epi32(b, _mm256_madd_epi16(pairs, ones));
                }
                if full != unrolled {
                    let x = _mm256_loadu_si256(input.as_ptr().add(unrolled).cast());
                    let w = _mm256_loadu_si256(weights.as_ptr().add(unrolled).cast());
                    a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), ones));
                }
                // The whole block is bounded in i32, so horizontal reduction
                // cannot overflow either.
                let v = _mm256_add_epi32(a, b);
                let halves =
                    _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
                let pairs = _mm_hadd_epi32(halves, halves);
                let sum = _mm_hadd_epi32(pairs, pairs);
                let mut partial = _mm_cvtsi128_si32(sum);
                for i in full..n {
                    partial += i32::from(input[i]) * i32::from(weights[i]);
                }
                total += i64::from(partial);
            }
        }
        total
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dense<const I: usize, const O: usize>(
        layer: &Dense8<I, O>,
        input: &[i8; I],
    ) -> [i16; O] {
        let mut output = [0i16; O];
        for (j, value) in output.iter_mut().enumerate() {
            let raw = unsafe { dot(input, &layer.layer.weights[j]) } + layer.offsets[j];
            *value = finish_preactivation(raw);
        }
        output
    }
}

// ---------------------------------------------------------------------------
// Serialization. V3 input-major dense rows are transposed only at I/O.
// ---------------------------------------------------------------------------

fn incompatible(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn write_header(writer: &mut impl Write, magic: &[u8; 8], header: &[u32]) -> io::Result<()> {
    writer.write_all(magic)?;
    for &value in header {
        writer.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn read_header(reader: &mut impl Read, expected: &[u32]) -> io::Result<()> {
    for &value in expected {
        let mut bytes = [0u8; 4];
        reader.read_exact(&mut bytes)?;
        if u32::from_le_bytes(bytes) != value {
            return Err(incompatible("incompatible NNUE dimensions or scale"));
        }
    }
    Ok(())
}

fn write_i8_row<const N: usize>(writer: &mut impl Write, row: &[i8; N]) -> io::Result<()> {
    writer.write_all(&(*row).map(|x| x as u8))
}

fn read_i8_row<const N: usize>(reader: &mut impl Read) -> io::Result<[i8; N]> {
    let mut bytes = [0u8; N];
    reader.read_exact(&mut bytes)?;
    Ok(bytes.map(|x| x as i8))
}

fn read_i16(reader: &mut impl Read) -> io::Result<i16> {
    let mut bytes = [0u8; 2];
    reader.read_exact(&mut bytes)?;
    Ok(i16::from_le_bytes(bytes))
}

fn write_transformer(writer: &mut impl Write, ft: &Transformer<i8>) -> io::Result<()> {
    for row in &ft.weights {
        write_i8_row(writer, row)?;
    }
    write_i8_row(writer, &ft.biases)
}

fn read_transformer(reader: &mut impl Read, count: usize) -> io::Result<Transformer<i8>> {
    let mut ft = Transformer::zeroed(count);
    for row in &mut ft.weights {
        *row = read_i8_row(reader)?;
    }
    ft.biases = read_i8_row(reader)?;
    Ok(ft)
}

fn write_dense<const I: usize, const O: usize>(
    writer: &mut impl Write,
    layer: &Dense<i8, I, O>,
) -> io::Result<()> {
    for row in &layer.weights {
        write_i8_row(writer, row)?;
    }
    write_i8_row(writer, &layer.biases)
}

fn read_dense<const I: usize, const O: usize>(
    reader: &mut impl Read,
) -> io::Result<Dense<i8, I, O>> {
    let mut layer = Dense::zeroed();
    for row in &mut layer.weights {
        *row = read_i8_row(reader)?;
    }
    layer.biases = read_i8_row(reader)?;
    Ok(layer)
}

fn write_legacy_dense<const I: usize, const O: usize>(
    writer: &mut impl Write,
    layer: &Dense<i8, I, O>,
) -> io::Result<()> {
    for i in 0..I {
        let row: [i8; O] = std::array::from_fn(|j| layer.weights[j][i]);
        write_i8_row(writer, &row)?;
    }
    write_i8_row(writer, &layer.biases)
}

fn read_legacy_dense<const I: usize, const O: usize>(
    reader: &mut impl Read,
) -> io::Result<Dense<i8, I, O>> {
    let mut layer = Dense::zeroed();
    for i in 0..I {
        let row: [i8; O] = read_i8_row(reader)?;
        for (j, &weight) in row.iter().enumerate() {
            layer.weights[j][i] = weight;
        }
    }
    layer.biases = read_i8_row(reader)?;
    Ok(layer)
}

// ---------------------------------------------------------------------------
// Quantization-aware training: shared sparse features, centered gradients,
// robust loss in head units, and damped AdaGrad.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct TrainingSample {
    pub board: Board,
    /// White-relative centipawns. The trainer clips values to MAX_TARGET_CP.
    pub target_cp: f32,
}

impl TrainingSample {
    pub fn target(&self) -> f32 {
        self.target_cp.clamp(-MAX_TARGET_CP, MAX_TARGET_CP)
    }
}

struct FloatParameters {
    ft: Transformer<f32>,
    l1: Dense<f32, HEAD_INPUT, HIDDEN_SIZE>,
    l2: Dense<f32, HIDDEN_SIZE, HIDDEN_SIZE>,
    output_weights: [f32; HIDDEN_SIZE],
    output_bias: f32,
}

impl FloatParameters {
    fn zeroed() -> Self {
        Self {
            ft: Transformer::zeroed(FEATURE_COUNT),
            l1: Dense::zeroed(),
            l2: Dense::zeroed(),
            output_weights: [0.0; HIDDEN_SIZE],
            output_bias: 0.0,
        }
    }
}

#[derive(Clone, Copy)]
enum TrainingLoss {
    Huber,
    ExpectedScore,
}

struct ForwardPass {
    pre_accum: [[i16; ACCUM_SIZE]; 2],
    combined: [i8; HEAD_INPUT],
    pre_h1: [i16; HIDDEN_SIZE],
    h1: [i8; HIDDEN_SIZE],
    pre_h2: [i16; HIDDEN_SIZE],
    h2: [i8; HIDDEN_SIZE],
    // Side-to-move-relative units of HEAD_CP, before final CP rounding.
    prediction: f32,
}

#[inline(always)]
fn centered(value: i8) -> f32 {
    (f32::from(value) - f32::from(CENTER)) / f32::from(Q)
}

/// Approximate the derivative of the continuous quadratic underlying
/// Quantmoid4. A small algebraic tail allows saturated units to recover
/// without an expensive exp() or a discontinuous zero derivative.
#[inline(always)]
fn quantmoid_derivative(pre: i16) -> f32 {
    let x = f32::from(pre).abs() / f32::from(Q);
    let slope = (1.0 - x).max(0.0);
    let tail = 1.0 + x;
    0.95 * slope + 0.05 / (tail * tail)
}

#[inline(always)]
fn quantize_scaled(value: f32, scale: i16) -> i8 {
    (value * f32::from(scale)).round().clamp(-128.0, 127.0) as i8
}

#[inline(always)]
fn quantize_feature(value: f32) -> i8 {
    quantize_scaled(value.clamp(-1.0, 1.0), Q)
}

#[inline(always)]
fn quantize_weight(value: f32) -> i8 {
    quantize_scaled(
        value.clamp(-1.0, f32::from(i8::MAX) / f32::from(WEIGHT_SCALE)),
        WEIGHT_SCALE,
    )
}

#[inline(always)]
fn quantize_output(value: f32) -> i16 {
    (value * f32::from(OUTPUT_SCALE))
        .round()
        .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
}

fn quantize_dense<const I: usize, const O: usize>(layer: &Dense<f32, I, O>) -> Dense8<I, O> {
    Dense8::new(
        Dense {
            weights: layer
                .weights
                .iter()
                .map(|row| (*row).map(quantize_weight))
                .collect(),
            biases: layer.biases.map(quantize_feature),
        },
        true,
    )
}

struct Gradients {
    ft_weights: HashMap<usize, [f32; ACCUM_SIZE]>,
    ft_biases: [f32; ACCUM_SIZE],
    l1: Dense<f32, HEAD_INPUT, HIDDEN_SIZE>,
    l2: Dense<f32, HIDDEN_SIZE, HIDDEN_SIZE>,
    output_weights: [f32; HIDDEN_SIZE],
    output_bias: f32,
}

impl Gradients {
    fn new() -> Self {
        Self {
            ft_weights: HashMap::new(),
            ft_biases: [0.0; ACCUM_SIZE],
            l1: Dense::zeroed(),
            l2: Dense::zeroed(),
            output_weights: [0.0; HIDDEN_SIZE],
            output_bias: 0.0,
        }
    }
}

type FeatureCache = HashMap<usize, [i8; ACCUM_SIZE]>;

pub struct TrainableNNuE {
    params: FloatParameters,
    grad_sq: FloatParameters,
    simd: bool,
}

impl TrainableNNuE {
    pub fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let mut params = FloatParameters::zeroed();
        // Typical 30-38 active features: stddev near 0.35 at the
        // accumulator, about 8-13 quantization steps per feature at init.
        // Much less activation saturation than a strongly positive bias.
        let feature_scale = 0.35 * (3.0f32 / 36.0).sqrt();
        for row in &mut params.ft.weights {
            for weight in row {
                *weight = rng.symmetric(feature_scale);
            }
        }
        init_dense(&mut params.l1, &mut rng);
        init_dense(&mut params.l2, &mut rng);
        let output_init = (3.0 / HIDDEN_SIZE as f32).sqrt().min(1.0);
        for weight in &mut params.output_weights {
            *weight = rng.symmetric(output_init);
        }

        Self {
            params,
            grad_sq: FloatParameters::zeroed(),
            simd: has_avx2(),
        }
    }

        /// Create a trainable model from an exported V4 NNUE.
    ///
    /// Every quantized parameter is restored using the exact inverse
    /// of its corresponding export scale.
    ///
    /// The resulting model quantizes back to exactly the same network.
    ///
    /// AdaGrad statistics start fresh because inference checkpoints do not
    /// contain optimizer state.
    pub fn from_quantized(model: &NNuE) -> io::Result<Self> {
        let net = match &model.network {
            Network::Modern(net) => net,
            Network::Legacy(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Cannot resume training from a legacy V3 NNUE. \
                     A V4 checkpoint is required.",
                ));
            }
        };

        let mut params = FloatParameters::zeroed();

        // ---------------------------------------------------------------
        // Shared feature transformer.
        //
        // quantize_feature(x) = round(x * Q)
        // ---------------------------------------------------------------

        let inv_feature = 1.0 / f32::from(Q);

        for (dst, src) in params
            .ft
            .weights
            .iter_mut()
            .zip(&net.ft.weights)
        {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = f32::from(s) * inv_feature;
            }
        }

        for (d, &s) in params
            .ft
            .biases
            .iter_mut()
            .zip(&net.ft.biases)
        {
            *d = f32::from(s) * inv_feature;
        }

        // ---------------------------------------------------------------
        // First and second hidden layers.
        //
        // Weights use WEIGHT_SCALE (128).
        // Biases use Q (127).
        //
        // Dense8 offsets are derived automatically during quantization,
        // so only the original weights and biases must be restored.
        // ---------------------------------------------------------------

        Self::restore_dense(&mut params.l1, &net.tail.l1.layer);
        Self::restore_dense(&mut params.l2, &net.tail.l2.layer);

        // ---------------------------------------------------------------
        // High-resolution output layer.
        //
        // Output weights and bias use OUTPUT_SCALE (256).
        // HEAD_GAIN is part of inference, not parameter quantization.
        // ---------------------------------------------------------------

        let inv_output = 1.0 / f32::from(OUTPUT_SCALE);

        for (d, &s) in params
            .output_weights
            .iter_mut()
            .zip(&net.tail.output_weights)
        {
            *d = f32::from(s) * inv_output;
        }

        params.output_bias =
            f32::from(net.tail.output_bias) * inv_output;

        Ok(Self {
            params,
            grad_sq: FloatParameters::zeroed(),
            simd: has_avx2(),
        })
    }

    /// Load an exported V4 checkpoint directly for continued training.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let checkpoint = NNuE::load(path)?;
        Self::from_quantized(&checkpoint)
    }

    /// Restore a quantized hidden layer into its floating-point
    /// master parameters.
    fn restore_dense<const I: usize, const O: usize>(
        dst: &mut Dense<f32, I, O>,
        src: &Dense<i8, I, O>,
    ) {
        let inv_weight = 1.0 / f32::from(WEIGHT_SCALE);
        let inv_bias = 1.0 / f32::from(Q);

        for (dst_row, src_row) in dst
            .weights
            .iter_mut()
            .zip(&src.weights)
        {
            for (d, &s) in dst_row.iter_mut().zip(src_row) {
                *d = f32::from(s) * inv_weight;
            }
        }

        for (d, &s) in dst.biases.iter_mut().zip(&src.biases) {
            *d = f32::from(s) * inv_bias;
        }
    }

    fn quantized_tail(&self) -> QuantizedTail {
        QuantizedTail {
            l1: quantize_dense(&self.params.l1),
            l2: quantize_dense(&self.params.l2),
            output_weights: self.params.output_weights.map(quantize_output),
            output_bias: quantize_output(self.params.output_bias),
        }
    }

    fn forward(
        &self,
        features: &Features,
        tail: &QuantizedTail,
        cache: &mut FeatureCache,
    ) -> ForwardPass {
        let bias = self
            .params
            .ft
            .biases
            .map(|b| i16::from(quantize_feature(b)));
        let mut pre_accum = [bias; 2];
        // A minibatch sees immutable parameters. Quantize a feature row
        // once on first use and share it across samples and perspectives.
        for (p, active) in features.rows.iter().enumerate() {
            for &feature in active {
                let row = cache
                    .entry(feature)
                    .or_insert_with(|| self.params.ft.weights[feature].map(quantize_feature));
                apply_feature(&mut pre_accum[p], row, false, self.simd);
            }
        }

        let combined = concatenate(&pre_accum, features.stm, self.simd);
        let pre_h1 = tail.l1.preactivation(&combined, self.simd);
        let h1 = pre_h1.map(quantmoid4);
        let pre_h2 = tail.l2.preactivation(&h1, self.simd);
        let h2 = pre_h2.map(quantmoid4);
        let prediction = modern_output(&h2, tail) as f32 / (f32::from(Q) * f32::from(OUTPUT_SCALE));
        ForwardPass {
            pre_accum,
            combined,
            pre_h1,
            h1,
            pre_h2,
            h2,
            prediction,
        }
    }

    pub fn evaluate(&self, board: &Board) -> f32 {
        let features = Features::from_board(board);
        let pass = self.forward(&features, &self.quantized_tail(), &mut FeatureCache::new());
        let cp = pass.prediction * HEAD_CP;
        if features.stm == 0 { cp } else { -cp }
    }

    /// Straight-through quantization gradients. Huber transition and target
    /// clipping are in centipawns, then converted to the network's head units.
    #[cfg(test)]
    fn backprop(
        &self,
        features: &Features,
        pass: &ForwardPass,
        tail: &QuantizedTail,
        target: f32,
        grad: &mut Gradients,
    ) -> f64 {
        self.backprop_with_loss(features, pass, tail, target, grad, TrainingLoss::Huber)
    }

    fn backprop_with_loss(
        &self,
        features: &Features,
        pass: &ForwardPass,
        tail: &QuantizedTail,
        target: f32,
        grad: &mut Gradients,
        loss: TrainingLoss,
    ) -> f64 {
        let error = pass.prediction - target;
        let dloss = match loss {
            TrainingLoss::Huber => {
                let delta = HUBER_DELTA_CP / HEAD_CP;
                (error / delta).clamp(-1.0, 1.0)
            }
            TrainingLoss::ExpectedScore => {
                // Soft-label binary cross entropy on sigmoid(cp / scale).
                // Both prediction and target are side-to-move-relative
                // here. Differentiate through cp = HEAD_CP * prediction.
                let predicted_probability = cp_to_expected_score(pass.prediction * HEAD_CP);
                let target_probability = cp_to_expected_score(target * HEAD_CP);
                (predicted_probability - target_probability) * (HEAD_CP / EXPECTED_SCORE_CP_SCALE)
            }
        };

        let mut d2 = [0.0; HIDDEN_SIZE];
        grad.output_bias += dloss;
        for j in 0..HIDDEN_SIZE {
            grad.output_weights[j] += dloss * centered(pass.h2[j]);
            d2[j] = dloss
                * (f32::from(tail.output_weights[j]) / f32::from(OUTPUT_SCALE))
                * quantmoid_derivative(pass.pre_h2[j]);
            grad.l2.biases[j] += d2[j];
        }

        // Output-major traversal gives contiguous weight and gradient rows.
        // Pre-dequantize the activations once rather than once per edge.
        let a1 = pass.h1.map(centered);
        let a0 = pass.combined.map(centered);
        let inv_weight = 1.0 / f32::from(WEIGHT_SCALE);
        let mut d1 = [0.0; HIDDEN_SIZE];
        for j in 0..HIDDEN_SIZE {
            let d = d2[j];
            let scaled = d * inv_weight;
            for i in 0..HIDDEN_SIZE {
                grad.l2.weights[j][i] += a1[i] * d;
                d1[i] += f32::from(tail.l2.layer.weights[j][i]) * scaled;
            }
        }
        for i in 0..HIDDEN_SIZE {
            d1[i] *= quantmoid_derivative(pass.pre_h1[i]);
            grad.l1.biases[i] += d1[i];
        }

        let mut upstream = [0.0; HEAD_INPUT];
        for j in 0..HIDDEN_SIZE {
            let d = d1[j];
            let scaled = d * inv_weight;
            for i in 0..HEAD_INPUT {
                grad.l1.weights[j][i] += a0[i] * d;
                upstream[i] += f32::from(tail.l1.layer.weights[j][i]) * scaled;
            }
        }

        // Concatenation preserves the gradients of both perspectives;
        // reorder the upstream slices into absolute board-color order.
        // If the shared row occurs in both views, BOTH deltas are added.
        for p in 0..2 {
            let start = (features.stm ^ p) * ACCUM_SIZE;
            let d: [f32; ACCUM_SIZE] = std::array::from_fn(|i| {
                upstream[start + i] * quantmoid_derivative(pass.pre_accum[p][i])
            });
            for (g, &v) in grad.ft_biases.iter_mut().zip(&d) {
                *g += v;
            }
            for &feature in &features.rows[p] {
                let row = grad.ft_weights.entry(feature).or_insert([0.0; ACCUM_SIZE]);
                for (g, &v) in row.iter_mut().zip(&d) {
                    *g += v;
                }
            }
        }
        let error_cp = f64::from(error) * f64::from(HEAD_CP);
        error_cp * error_cp
    }

    /// One mini-batch update. Returns the pre-update mean squared error
    /// in cp², against clipped White-relative training targets.
    pub fn train_batch(&mut self, samples: &[TrainingSample], learning_rate: f32) -> f64 {
        self.train_batch_impl(samples, learning_rate, TrainingLoss::Huber)
    }

    /// Train using binary cross entropy on soft expected game scores.
    /// TrainingSample::target_cp still contains White-relative centipawns
    /// (for a probability label, use expected_score_to_cp).
    ///
    /// Preserves the same diagnostic return convention as train_batch:
    /// pre-update mean squared centipawn error, NOT cross entropy.
    pub fn train_batch_wdl(&mut self, samples: &[TrainingSample], learning_rate: f32) -> f64 {
        self.train_batch_impl(samples, learning_rate, TrainingLoss::ExpectedScore)
    }

    fn train_batch_impl(
        &mut self,
        samples: &[TrainingSample],
        learning_rate: f32,
        loss: TrainingLoss,
    ) -> f64 {
        assert!(!samples.is_empty(), "empty training batch");
        assert!(learning_rate.is_finite() && learning_rate > 0.0);
        assert!(
            samples.iter().all(|s| s.target_cp.is_finite()),
            "non-finite training target"
        );

        let mut grad = Gradients::new();
        let tail = self.quantized_tail();
        let mut cache = FeatureCache::new();
        let mut squared_error = 0.0f64;
        for sample in samples {
            let features = Features::from_board(&sample.board);
            let pass = self.forward(&features, &tail, &mut cache);
            let mut target = sample.target() / HEAD_CP;
            if features.stm == 1 {
                target = -target;
            }
            squared_error +=
                self.backprop_with_loss(&features, &pass, &tail, target, &mut grad, loss);
        }
        // The entries are invalid after this update, and no longer needed.
        drop(cache);
        let inverse_batch = 1.0 / samples.len() as f32;

        // AdaGrad otherwise gives nearly identical first steps to almost
        // every nonzero gradient, even extremely small ones. Damping and
        // fan-in-aware rates limit coordinated changes in wide layers.
        let feature_rate = learning_rate * 0.25;
        for (&feature, row) in &grad.ft_weights {
            update_row(
                &mut self.params.ft.weights[feature],
                &mut self.grad_sq.ft.weights[feature],
                row,
                inverse_batch,
                feature_rate,
                -1.0,
                1.0,
            );
        }
        update_row(
            &mut self.params.ft.biases,
            &mut self.grad_sq.ft.biases,
            &grad.ft_biases,
            inverse_batch,
            feature_rate,
            -1.0,
            1.0,
        );

        update_dense(
            &mut self.params.l1,
            &mut self.grad_sq.l1,
            &grad.l1,
            inverse_batch,
            learning_rate * fan_in_rate(HEAD_INPUT),
        );
        update_dense(
            &mut self.params.l2,
            &mut self.grad_sq.l2,
            &grad.l2,
            inverse_batch,
            learning_rate * fan_in_rate(HIDDEN_SIZE),
        );

        // Leave plenty of output range for decisive positions, while
        // constraining the master parameters to a safe exportable interval.
        update_row(
            &mut self.params.output_weights,
            &mut self.grad_sq.output_weights,
            &grad.output_weights,
            inverse_batch,
            learning_rate,
            -16.0,
            16.0,
        );
        update_scalar(
            &mut self.params.output_bias,
            &mut self.grad_sq.output_bias,
            grad.output_bias * inverse_batch,
            learning_rate,
            -32.0,
            32.0,
        );
        squared_error / samples.len() as f64
    }

    /// Export a V4 snapshot without disturbing master parameters or AdaGrad.
    pub fn quantize(&self) -> NNuE {
        let ft = Transformer {
            weights: self
                .params
                .ft
                .weights
                .iter()
                .map(|row| (*row).map(quantize_feature))
                .collect(),
            biases: self.params.ft.biases.map(quantize_feature),
        };
        let tail = self.quantized_tail();
        NNuE::from_network(Network::Modern(ModernNetwork { ft, tail }))
    }
}

fn init_dense<const I: usize, const O: usize>(layer: &mut Dense<f32, I, O>, rng: &mut SplitMix64) {
    let scale = (3.0 / I as f32).sqrt().min(1.0);
    for row in &mut layer.weights {
        for w in row {
            *w = rng.symmetric(scale);
        }
    }
}

#[inline]
fn fan_in_rate(width: usize) -> f32 {
    (64.0 / width as f32).sqrt().min(1.0)
}

#[inline(always)]
fn update_scalar(
    parameter: &mut f32,
    sum_sq: &mut f32,
    gradient: f32,
    rate: f32,
    min: f32,
    max: f32,
) {
    let g = gradient.clamp(-1.0, 1.0);
    *sum_sq += g * g;
    // A nonzero floor prevents tiny initial gradients from forcing a full
    // learning-rate step; the cumulative statistic remains true AdaGrad.
    let step = g / (*sum_sq + 1.0e-6).sqrt();
    *parameter = (*parameter - rate * step).clamp(min, max);
}

fn update_row<const N: usize>(
    weights: &mut [f32; N],
    sum_sq: &mut [f32; N],
    gradients: &[f32; N],
    inverse_batch: f32,
    rate: f32,
    min: f32,
    max: f32,
) {
    for i in 0..N {
        update_scalar(
            &mut weights[i],
            &mut sum_sq[i],
            gradients[i] * inverse_batch,
            rate,
            min,
            max,
        );
    }
}

fn update_dense<const I: usize, const O: usize>(
    weights: &mut Dense<f32, I, O>,
    sum_sq: &mut Dense<f32, I, O>,
    gradients: &Dense<f32, I, O>,
    inverse_batch: f32,
    rate: f32,
) {
    let max_weight = f32::from(i8::MAX) / f32::from(WEIGHT_SCALE);
    for j in 0..O {
        update_row(
            &mut weights.weights[j],
            &mut sum_sq.weights[j],
            &gradients.weights[j],
            inverse_batch,
            rate,
            -1.0,
            max_weight,
        );
    }
    update_row(
        &mut weights.biases,
        &mut sum_sq.biases,
        &gradients.biases,
        inverse_batch,
        rate,
        -1.0,
        1.0,
    );
}

/// Original deterministic PRNG and crate-visible shuffling API.
pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn symmetric(&mut self, scale: f32) -> f32 {
        let uniform = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
        (2.0 * uniform - 1.0) * scale
    }

    pub(crate) fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            items.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess::{ChessMove, MoveGen};
    use std::convert::TryFrom;
    use std::io::Cursor;

    #[test]
    fn expected_score_conversion_is_symmetric_and_bounded() {
        assert_eq!(cp_to_expected_score(0.0), 0.5);
        assert_eq!(expected_score_to_cp(0.5), 0.0);
        for cp in [
            -1800.0, -800.0, -400.0, -100.0, 0.0, 100.0, 400.0, 800.0, 1800.0,
        ] {
            let p = cp_to_expected_score(cp);
            assert!((p + cp_to_expected_score(-cp) - 1.0).abs() < 1e-6);
            assert!((expected_score_to_cp(p) - cp).abs() < 0.01);
        }
        assert!((expected_score_to_cp(1.0) - MAX_TARGET_CP).abs() < 0.01);
        assert!((expected_score_to_cp(0.0) + MAX_TARGET_CP).abs() < 0.01);
    }

    #[test]
    fn expected_score_gradient_matches_bce_finite_difference() {
        let scale = f64::from(EXPECTED_SCORE_CP_SCALE);
        let gain = f64::from(HEAD_CP);
        let target = 0.73f64;
        let loss = |head: f64| {
            let z = gain * head / scale;
            z.max(0.0) - target * z + (-z.abs()).exp().ln_1p()
        };
        for x in [-100.0f64, -4.0, 0.0, 4.0, 100.0] {
            let analytic =
                (f64::from(cp_to_expected_score((x * gain) as f32)) - target) * gain / scale;
            let numerical = (loss(x + 1e-5) - loss(x - 1e-5)) / 2e-5;
            assert!((numerical - analytic).abs() < 1e-6);
        }
    }

    #[test]
    fn quantmoid_matches_original_full_domain() {
        let mut previous = 0;
        for x in i16::MIN..=i16::MAX {
            let v = (127 - i32::from(x).abs()).max(0);
            let sq = v * v / 256;
            let reference = if x > 0 { 126 - sq } else { sq } as i8;
            let actual = quantmoid4(x);
            assert_eq!(actual, reference);
            assert!(actual >= previous);
            previous = actual;
        }
        assert_eq!(quantmoid4(0), 63);
        assert!(quantmoid_derivative(i16::MAX) > 0.0);
        assert!(quantmoid_derivative(i16::MIN) > 0.0);
    }

    fn reference_dense<const I: usize, const O: usize>(
        layer: &Dense<i8, I, O>,
        input: &[i8; I],
        center: i16,
    ) -> [i16; O] {
        std::array::from_fn(|j| {
            let raw: i64 = input
                .iter()
                .zip(&layer.weights[j])
                .map(|(&a, &w)| (i64::from(a) - i64::from(center)) * i64::from(w))
                .sum();
            ((raw + 64).div_euclid(128) + i64::from(layer.biases[j]))
                .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16
        })
    }

    fn check_dense<const I: usize, const O: usize>() {
        let mut rng = SplitMix64::new(23);
        for center in [false, true] {
            for case in 0..8 {
                let mut layer = Dense::<i8, I, O>::zeroed();
                let input: [i8; I] = std::array::from_fn(|_| {
                    if case < 4 {
                        126
                    } else {
                        (rng.next_u64() % 127) as i8
                    }
                });
                for (j, row) in layer.weights.iter_mut().enumerate() {
                    *row = std::array::from_fn(|i| match case {
                        0 => -128,
                        1 => 127,
                        2 => {
                            if i < I / 2 {
                                127
                            } else {
                                -127
                            }
                        }
                        3 => {
                            if (i + j) % 3 == 0 {
                                -1
                            } else {
                                1
                            }
                        }
                        _ => rng.next_u64() as i8,
                    });
                }
                layer.biases = std::array::from_fn(|_| rng.next_u64() as i8);
                let expected = reference_dense(&layer, &input, if center { CENTER } else { 0 });
                let quantized = Dense8::new(layer, center);
                assert_eq!(quantized.preactivation(&input, false), expected);
                assert_eq!(quantized.preactivation(&input, has_avx2()), expected);
            }
        }
    }

    #[test]
    fn scalar_and_avx2_exact_for_odd_wide_and_extreme_inputs() {
        check_dense::<1, 7>();
        check_dense::<15, 31>();
        check_dense::<31, 16>();
        check_dense::<32, 33>();
        check_dense::<33, 7>();
        check_dense::<64, 33>();
        check_dense::<127, 17>();
        check_dense::<128, 17>();
        check_dense::<129, 17>();
        check_dense::<513, 7>();
        check_dense::<HEAD_INPUT, HIDDEN_SIZE>();
        check_dense::<32769, 3>();
    }

    const COLOR_FLIP_A: &str = "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1";
    const COLOR_FLIP_B: &str = "r3k2r/8/8/8/3Pp3/8/8/R3K2R b KQkq d3 0 1";

    #[test]
    fn state_features_and_color_normalization() {
        let a: Board = COLOR_FLIP_A.parse().unwrap();
        let b: Board = COLOR_FLIP_B.parse().unwrap();
        let a = Features::from_board(&a);
        let b = Features::from_board(&b);
        assert_eq!(a.stm, 0);
        assert_eq!(b.stm, 1);
        assert_eq!(a.rows[0], b.rows[1]);
        assert_eq!(a.rows[1], b.rows[0]);
        for view in &a.rows {
            assert!(view.windows(2).all(|w| w[0] < w[1]));
            assert!(view.iter().all(|&row| row < FEATURE_COUNT));
            assert_eq!(view.iter().filter(|&&row| row >= NUM_FEATURES).count(), 7);
        }

        let bare1: Board = "4k3/8/8/8/8/8/8/4K3 w - - 0 1".parse().unwrap();
        let bare2: Board = "3k4/8/8/8/8/8/8/4K3 w - - 0 1".parse().unwrap();
        let a = Features::from_board(&bare1);
        let b = Features::from_board(&bare2);
        assert_ne!(a.rows[0], b.rows[0]); // opponent king is now visible
        assert_ne!(a.rows[1], b.rows[1]);
    }

    fn random_transformer(count: usize, rng: &mut SplitMix64) -> Transformer<i8> {
        let mut ft = Transformer::zeroed(count);
        for row in &mut ft.weights {
            for block in row.chunks_mut(8) {
                for (w, byte) in block.iter_mut().zip(rng.next_u64().to_le_bytes()) {
                    *w = byte as i8;
                }
            }
        }
        ft.biases = std::array::from_fn(|_| rng.next_u64() as i8);
        ft
    }

    fn random_dense<const I: usize, const O: usize>(
        rng: &mut SplitMix64,
        center: bool,
    ) -> Dense8<I, O> {
        let mut layer = Dense::zeroed();
        for row in &mut layer.weights {
            *row = std::array::from_fn(|_| rng.next_u64() as i8);
        }
        layer.biases = std::array::from_fn(|_| rng.next_u64() as i8);
        Dense8::new(layer, center)
    }

    fn modern_test_model() -> NNuE {
        let mut rng = SplitMix64::new(13);
        NNuE::from_network(Network::Modern(ModernNetwork {
            ft: random_transformer(FEATURE_COUNT, &mut rng),
            tail: QuantizedTail {
                l1: random_dense(&mut rng, true),
                l2: random_dense(&mut rng, true),
                output_weights: std::array::from_fn(|_| rng.next_u64() as i16),
                output_bias: i16::MIN,
            },
        }))
    }

    fn reference_sums(model: &NNuE, board: &Board, p: usize) -> [i16; ACCUM_SIZE] {
        let ft = model.transformer(p);
        let mut sums = ft.biases.map(i32::from);
        // Independent wide accumulation and scalar feature-row summation.
        for_each_feature(board, p, model.shared(), |row| {
            for (s, &w) in sums.iter_mut().zip(&ft.weights[row]) {
                *s += i32::from(w);
            }
        });
        sums.map(|s| i16::try_from(s).unwrap())
    }

    fn check_accumulator(model: &NNuE, acc: &Accumulator, board: &Board) {
        for p in 0..2 {
            assert_eq!(acc.sums[p], reference_sums(model, board, p));
        }
        assert_eq!(acc.sums, model.refresh_accumulator(board).sums);
        assert_eq!(model.forward(acc), model.evaluate(board));
        for p in 0..2 {
            assert_eq!(
                concatenate(&acc.sums, p, has_avx2()),
                concatenate(&acc.sums, p, false)
            );
        }
        assert_eq!(
            legacy_pool(&acc.sums, has_avx2()),
            legacy_pool(&acc.sums, false)
        );
    }

    fn exercise_incremental(model: &NNuE) -> Vec<i32> {
        let cases = [
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8"),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
            ("4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1", "e4d3"),
            ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q"),
            ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n"),
            ("4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1", "a2b1r"),
            ("4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1", "a2a1b"),
            ("4k3/8/8/8/8/8/3p4/4K3 w - - 0 1", "e1d2"),
            ("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1", "e4d5"),
            // Rook move removes only castling rights as well as piece row.
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "h1h2"),
        ];
        let mut board = Board::default();
        let mut acc = model.refresh_accumulator(&board);
        let null = board.null_move().unwrap();
        model.update_accumulator(&mut acc, &null);
        check_accumulator(model, &acc, &null);
        model.update_accumulator(&mut acc, &board);
        let mut scores = Vec::new();
        for (fen, mv) in cases {
            let b: Board = fen.parse().unwrap();
            let mv: ChessMove = mv.parse().unwrap();
            assert!(MoveGen::new_legal(&b).any(|legal| legal == mv));
            model.update_accumulator(&mut acc, &b);
            check_accumulator(model, &acc, &b);
            let next = b.make_move_new(mv);
            model.update_accumulator(&mut acc, &next);
            check_accumulator(model, &acc, &next);
            scores.push(model.forward(&acc));
            model.update_accumulator(&mut acc, &b);
            check_accumulator(model, &acc, &b);
        }
        model.update_accumulator(&mut acc, &board);
        let mut rng = SplitMix64::new(7);
        for _ in 0..128 {
            check_accumulator(model, &acc, &board);
            scores.push(model.forward(&acc));
            let moves: Vec<_> = MoveGen::new_legal(&board).collect();
            let next = if moves.is_empty() {
                Board::default()
            } else {
                board.make_move_new(moves[rng.next_u64() as usize % moves.len()])
            };
            let mut child = acc.clone();
            model.update_accumulator(&mut child, &next);
            check_accumulator(model, &child, &next);
            check_accumulator(model, &acc, &board);
            let mut restored = child.clone();
            model.update_accumulator(&mut restored, &board);
            assert_eq!(restored.sums, acc.sums);
            acc = child;
            board = next;
        }
        scores
    }

    #[test]
    fn color_flip_and_incremental_update_match_in_both_paths() {
        let mut model = modern_test_model();
        let a: Board = COLOR_FLIP_A.parse().unwrap();
        let b: Board = COLOR_FLIP_B.parse().unwrap();
        assert_eq!(model.evaluate(&a), -model.evaluate(&b));
        let native_scores = exercise_incremental(&model);
        model.simd = false;
        assert_eq!(native_scores, exercise_incremental(&model));
    }

    #[test]
    fn modern_serialization_is_exact() {
        let model = modern_test_model();
        let mut bytes = Vec::new();
        model.write_to(&mut bytes).unwrap();
        assert_eq!(&bytes[..8], MAGIC_V4);
        assert_eq!(
            bytes.len(),
            8 + HEADER_V4.len() * 4
                + FEATURE_COUNT * ACCUM_SIZE
                + ACCUM_SIZE
                + HEAD_INPUT * HIDDEN_SIZE
                + HIDDEN_SIZE
                + HIDDEN_SIZE * HIDDEN_SIZE
                + HIDDEN_SIZE
                + 2 * (HIDDEN_SIZE + 1)
        );
        let restored = NNuE::read_from(&mut Cursor::new(&bytes)).unwrap();
        for fen in [COLOR_FLIP_A, COLOR_FLIP_B] {
            let board: Board = fen.parse().unwrap();
            assert_eq!(model.evaluate(&board), restored.evaluate(&board));
        }
        let mut second = Vec::new();
        restored.write_to(&mut second).unwrap();
        assert_eq!(bytes, second);
        assert!(NNuE::read_from(&mut Cursor::new(&bytes[..30])).is_err());
    }

    #[test]
    fn legacy_file_layout_and_scores_are_preserved() {
        // Construct a V3 payload using the OLD input-major order, rather
        // than relying on the new writer to test its own reader.
        let mut bytes = Vec::new();
        write_header(&mut bytes, MAGIC_V3, &HEADER_V3).unwrap();
        bytes.resize(
            bytes.len() + 2 * (NUM_FEATURES * ACCUM_SIZE + ACCUM_SIZE),
            0,
        );
        let first_index = ACCUM_SIZE - 1;
        let j = HIDDEN_SIZE - 1;
        let mut l1 = vec![0u8; ACCUM_SIZE * HIDDEN_SIZE];
        l1[first_index * HIDDEN_SIZE + j] = 99;
        bytes.extend_from_slice(&l1);
        bytes.resize(bytes.len() + HIDDEN_SIZE, 0);
        let mut l2 = vec![0u8; HIDDEN_SIZE * HIDDEN_SIZE];
        l2[j * HIDDEN_SIZE] = (-96i8) as u8;
        bytes.extend_from_slice(&l2);
        bytes.resize(bytes.len() + HIDDEN_SIZE, 0);
        let mut output = [0u8; HIDDEN_SIZE];
        output[0] = 8;
        bytes.extend_from_slice(&output);
        bytes.push((-8i8) as u8);
        let mut model = NNuE::read_from(&mut Cursor::new(&bytes)).unwrap();
        let expected_l1 = quantmoid4(((63 * 99 + 64) / 128) as i16);
        let expected_h2 = quantmoid4(((i32::from(expected_l1) * -96 + 64) >> 7) as i16);
        let raw = i64::from(expected_h2) * 8 - 127 * 8;
        let expected = score(raw, OLD_OUTPUT_SCALE, 1);
        let board = Board::default();
        assert_eq!(model.evaluate(&board), expected);
        let native = exercise_incremental(&model);
        model.simd = false;
        assert_eq!(native, exercise_incremental(&model));
        let mut roundtrip = Vec::new();
        model.write_to(&mut roundtrip).unwrap();
        assert_eq!(bytes, roundtrip);
        bytes.push(0);
        assert!(NNuE::read_from(&mut Cursor::new(&bytes)).is_err());
    }

    #[test]
    fn training_gradients_and_export_agree_and_single_sample_learns() {
        let mut model = TrainableNNuE::new(7);
        let board = Board::default();
        let sample = TrainingSample {
            board,
            target_cp: 350.0,
        };
        let features = Features::from_board(&board);
        // At the start position, shared, rank-normalized perspectives have
        // identical active rows. The row gradient must sum both view deltas.
        assert_eq!(features.rows[0], features.rows[1]);
        let tail = model.quantized_tail();
        let pass = model.forward(&features, &tail, &mut FeatureCache::new());
        let mut grad = Gradients::new();
        let target = sample.target() / HEAD_CP;
        let gradient = ((pass.prediction - target) / (HUBER_DELTA_CP / HEAD_CP)).clamp(-1.0, 1.0);
        model.backprop(&features, &pass, &tail, target, &mut grad);
        assert_eq!(grad.output_bias, gradient);
        for j in 0..HIDDEN_SIZE {
            assert_eq!(grad.output_weights[j], gradient * centered(pass.h2[j]));
        }
        assert_eq!(grad.ft_weights.len(), features.rows[0].len());
        for row in grad.ft_weights.values() {
            assert_eq!(*row, grad.ft_biases);
        }
        assert!(grad.ft_biases.iter().all(|g| g.is_finite()));
        assert!(grad.ft_biases.iter().any(|&g| g != 0.0));

        let inactive = (0..FEATURE_COUNT)
            .find(|row| !features.rows[0].contains(row))
            .unwrap();
        let old_row = model.params.ft.weights[inactive];
        let before = (model.evaluate(&board) - sample.target()).abs();
        for _ in 0..30 {
            let mse = model.train_batch(&[sample], 0.01);
            assert!(mse.is_finite());
        }
        let after = (model.evaluate(&board) - sample.target()).abs();
        assert!(after < before, "{before} -> {after}");
        assert_eq!(model.params.ft.weights[inactive], old_row);
        // Verify the actual BCE routing on color-flipped positions.
        let a: Board = COLOR_FLIP_A.parse().unwrap();
        let b: Board = COLOR_FLIP_B.parse().unwrap();
        let fa = Features::from_board(&a);
        let fb = Features::from_board(&b);
        let tail = model.quantized_tail();
        let pa = model.forward(&fa, &tail, &mut FeatureCache::new());
        let pb = model.forward(&fb, &tail, &mut FeatureCache::new());
        assert_eq!(pa.prediction, pb.prediction);
        let target = expected_score_to_cp(0.72) / HEAD_CP;
        let expected = (cp_to_expected_score(pa.prediction * HEAD_CP)
            - cp_to_expected_score(target * HEAD_CP))
            * (HEAD_CP / EXPECTED_SCORE_CP_SCALE);
        let mut ga = Gradients::new();
        let mut gb = Gradients::new();
        model.backprop_with_loss(
            &fa,
            &pa,
            &tail,
            target,
            &mut ga,
            TrainingLoss::ExpectedScore,
        );
        model.backprop_with_loss(
            &fb,
            &pb,
            &tail,
            target,
            &mut gb,
            TrainingLoss::ExpectedScore,
        );
        assert_eq!(ga.output_bias, expected);
        assert_eq!(gb.output_bias, expected);
        assert_eq!(ga.output_weights, gb.output_weights);

        let probability_sample = TrainingSample {
            board,
            target_cp: expected_score_to_cp(0.8),
        };
        for _ in 0..3 {
            assert!(
                model
                    .train_batch_wdl(&[probability_sample], 0.001)
                    .is_finite()
            );
        }
        assert_eq!(model.params.ft.weights[inactive], old_row);
        let quantized = model.quantize();
        for fen in [COLOR_FLIP_A, COLOR_FLIP_B] {
            let pos: Board = fen.parse().unwrap();
            let pass = model.forward(
                &Features::from_board(&pos),
                &model.quantized_tail(),
                &mut FeatureCache::new(),
            );
            assert_eq!(pass.pre_accum, quantized.refresh_accumulator(&pos).sums);
            assert!((model.evaluate(&pos) - quantized.evaluate(&pos) as f32).abs() <= 0.501);
        }
        assert!((model.evaluate(&board) - quantized.evaluate(&board) as f32).abs() <= 0.501);
    }
}

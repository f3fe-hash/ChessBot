//! Trainable king-conditioned NNUE for ChessBot.
//!
//! Features are (perspective king square, piece square, piece type, piece
//! color), with kings excluded as input pieces. Both perspectives have their
//! own 40,960 x 128 feature transformer. Their Quantmoid4 activations are
//! averaged before the shared 128 -> 32 -> 32 -> 1 network.
//!
//! Inference uses signed i8 weights, biases and [0, 126] activations, with
//! i16 accumulators and exact split i16 dot products. Only the final linear
//! score is widened to convert it to White-relative centipawns.
//! Quantization-aware training uses the same integer forward pass with f32
//! master parameters and AdaGrad gradients.

use chess::{Board, Color, Piece};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const NUM_FEATURES: usize = 64 * 64 * 5 * 2;
pub const ACCUM_SIZE: usize = 512;
pub const HIDDEN_SIZE: usize = 64;

/// Quantmoid4 input/activation units; feature weights and hidden biases
/// also use this scale. Quantmoid4's integer output is [0, 126], not [0, 127].
const Q: i16 = 127;
const QUANTMOID_MAX: i16 = 126;
/// Hidden weights use signed Q7 (1/128). The power-of-two divisor permits
/// exact, overflow-safe split i16 dot products without per-product rounding.
const WEIGHT_SCALE: i16 = 128;
/// The linear output needs more dynamic range. Signed Q3 represents
/// [-16, 15.875] in one byte; the final score itself remains i32 centipawns.
const OUTPUT_WEIGHT_SCALE: i16 = 8;
const DOT_SHIFT: i16 = 7;
const DOT_MASK: i16 = WEIGHT_SCALE - 1;
const DOT_HALF: i16 = WEIGHT_SCALE / 2;
const FEATURE_PIECES: [Piece; 5] = [
    Piece::Pawn,
    Piece::Knight,
    Piece::Bishop,
    Piece::Rook,
    Piece::Queen,
];
const PERSPECTIVES: [Color; 2] = [Color::White, Color::Black];

#[inline]
fn feature_index(king: usize, square: usize, piece_type: usize, color: usize) -> usize {
    (((king * 64 + square) * 5 + piece_type) * 2) + color
}
/// Centipawns represented by one unit of the floating-point output.
pub const CP_SCALE: f32 = 400.0;
/// Limit training targets so mate scores and outliers cannot dominate training.
pub const MAX_TARGET_CP: f32 = 2_000.0;
const MAGIC: &[u8; 8] = b"CBNNUE02";
const HEADER: [u32; 7] = [
    NUM_FEATURES as u32,
    ACCUM_SIZE as u32,
    HIDDEN_SIZE as u32,
    Q as u32,
    WEIGHT_SCALE as u32,
    OUTPUT_WEIGHT_SCALE as u32,
    CP_SCALE as u32,
];

#[derive(Debug, Clone, PartialEq, Eq)]
struct Features {
    // Index 0 is White's king perspective; index 1 is Black's.
    rows: [Vec<usize>; 2],
}

impl Features {
    fn from_board(board: &Board) -> Self {
        let mut rows = [Vec::with_capacity(30), Vec::with_capacity(30)];
        for (perspective, color) in PERSPECTIVES.iter().copied().enumerate() {
            let king = board.king_square(color).to_index();
            for (piece_type, piece) in FEATURE_PIECES.iter().copied().enumerate() {
                for (piece_color, color) in PERSPECTIVES.iter().copied().enumerate() {
                    for square in *board.pieces(piece) & *board.color_combined(color) {
                        let index = feature_index(king, square.to_index(), piece_type, piece_color);
                        debug_assert!(index < NUM_FEATURES);
                        rows[perspective].push(index);
                    }
                }
            }
            // Stable feature order for the floating-point trainer.
            rows[perspective].sort_unstable();
        }
        Self { rows }
    }
}

struct Dense<T, const INPUT: usize, const OUTPUT: usize> {
    weights: [[T; OUTPUT]; INPUT],
    biases: [T; OUTPUT],
}

impl<T: Copy + Default, const INPUT: usize, const OUTPUT: usize> Dense<T, INPUT, OUTPUT> {
    fn zeroed() -> Self {
        Self {
            weights: [[T::default(); OUTPUT]; INPUT],
            biases: [T::default(); OUTPUT],
        }
    }
}

/// The large feature tables live on the heap, never on the thread stack.
struct Parameters<T> {
    accum_weights: [Vec<[T; ACCUM_SIZE]>; 2],
    accum_biases: [[T; ACCUM_SIZE]; 2],
    l1: Dense<T, ACCUM_SIZE, HIDDEN_SIZE>,
    l2: Dense<T, HIDDEN_SIZE, HIDDEN_SIZE>,
    output_weights: [T; HIDDEN_SIZE],
    output_bias: T,
}

impl<T: Copy + Default> Parameters<T> {
    fn zeroed() -> Self {
        Self {
            accum_weights: std::array::from_fn(|_| vec![[T::default(); ACCUM_SIZE]; NUM_FEATURES]),
            accum_biases: [[T::default(); ACCUM_SIZE]; 2],
            l1: Dense::zeroed(),
            l2: Dense::zeroed(),
            output_weights: [T::default(); HIDDEN_SIZE],
            output_bias: T::default(),
        }
    }
}

// -----------------------------------------------------------------------------
// Quantized inference and network serialization
// -----------------------------------------------------------------------------

/// Accumulator for one position. Keep it with the NNuE that created it.
/// Clone it before exploring a child if the parent state must be retained.
/// No heap allocation or feature-list sorting is needed during inference.
#[derive(Clone)]
pub struct Accumulator {
    board: Board,
    // Even 62 non-king squares plus a bias cannot overflow i16 with i8 weights.
    // Subtracting old features before/while adding new ones also fits i16.
    sums: [[i16; ACCUM_SIZE]; 2],
}

pub struct NNuE {
    params: Parameters<i8>,
    simd: bool,
}

impl NNuE {
    fn from_params(params: Parameters<i8>) -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let simd = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let simd = false;
        Self { params, simd }
    }

    #[inline]
    fn has_avx2(&self) -> bool {
        self.simd
    }

    fn refresh_perspective(&self, board: &Board, perspective: usize) -> [i16; ACCUM_SIZE] {
        let king = board.king_square(PERSPECTIVES[perspective]).to_index();
        let mut sums = self.params.accum_biases[perspective].map(i16::from);
        let weights = &self.params.accum_weights[perspective];
        let simd = self.has_avx2();
        for (piece_type, piece) in FEATURE_PIECES.iter().copied().enumerate() {
            for (piece_color, color) in PERSPECTIVES.iter().copied().enumerate() {
                for square in *board.pieces(piece) & *board.color_combined(color) {
                    let feature = feature_index(king, square.to_index(), piece_type, piece_color);
                    apply_feature(&mut sums, &weights[feature], false, simd);
                }
            }
        }
        sums
    }

    pub fn refresh_accumulator(&self, board: &Board) -> Accumulator {
        Accumulator {
            board: *board,
            sums: std::array::from_fn(|perspective| self.refresh_perspective(board, perspective)),
        }
    }

    /// Update the accumulator from any old position to a new position.
    /// Changed piece/color bitboards identify the exact removed/added rows,
    /// including promotions, captures, en passant, and castling rook moves.
    /// A changed king square invalidates only its own perspective.
    pub fn update_accumulator(&self, accumulator: &mut Accumulator, board: &Board) {
        let old = accumulator.board;
        let kings = PERSPECTIVES.map(|color| board.king_square(color).to_index());
        let refresh: [bool; 2] =
            std::array::from_fn(|p| old.king_square(PERSPECTIVES[p]).to_index() != kings[p]);
        for perspective in 0..2 {
            if refresh[perspective] {
                accumulator.sums[perspective] = self.refresh_perspective(board, perspective);
            }
        }

        let simd = self.has_avx2();
        // Compute piece changes once and apply them to each unchanged perspective.
        if !refresh[0] || !refresh[1] {
            for (piece_type, piece) in FEATURE_PIECES.iter().copied().enumerate() {
                for (piece_color, color) in PERSPECTIVES.iter().copied().enumerate() {
                    let before = *old.pieces(piece) & *old.color_combined(color);
                    let after = *board.pieces(piece) & *board.color_combined(color);
                    for (changed, subtract) in [(before & !after, true), (after & !before, false)] {
                        for square in changed {
                            for perspective in 0..2 {
                                if refresh[perspective] {
                                    continue;
                                }
                                let row = feature_index(
                                    kings[perspective],
                                    square.to_index(),
                                    piece_type,
                                    piece_color,
                                );
                                apply_feature(
                                    &mut accumulator.sums[perspective],
                                    &self.params.accum_weights[perspective][row],
                                    subtract,
                                    simd,
                                );
                            }
                        }
                    }
                }
            }
        }
        accumulator.board = *board;
    }

    fn scalar_hidden(&self, accumulator: &Accumulator) -> [i8; HIDDEN_SIZE] {
        let combined = pool_accumulators(&accumulator.sums);
        let h1 = quantized_layer(&self.params.l1, &combined);
        quantized_layer(&self.params.l2, &h1)
    }

    /// Forward pass from an already refreshed/updated accumulator.
    pub fn forward(&self, accumulator: &Accumulator) -> i32 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let h2 = if self.has_avx2() {
            // SAFETY: AVX2 was checked when the network was constructed.
            unsafe { avx2::hidden(&self.params, accumulator) }
        } else {
            self.scalar_hidden(accumulator)
        };
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let h2 = self.scalar_hidden(accumulator);

        // All neuron arithmetic is i16. Widen only here to convert the exact
        // final linear dot product to a signed centipawn score.
        let raw = output_dot(&h2, &self.params.output_weights, self.params.output_bias);
        let numerator = raw.as_i32() * CP_SCALE as i32;
        rounded_div(numerator, i32::from(Q) * i32::from(OUTPUT_WEIGHT_SCALE))
    }

    /// White-relative evaluation for an isolated position.
    /// Search should instead maintain an accumulator and call forward().
    pub fn evaluate(&self, board: &Board) -> i32 {
        self.forward(&self.refresh_accumulator(board))
    }

    /// Save a versioned, little-endian quantized ChessBot network.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut writer = BufWriter::new(File::create(path)?);
        self.write_to(&mut writer)?;
        writer.flush()
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::read_from(&mut BufReader::new(File::open(path)?))
    }

    fn write_to(&self, writer: &mut impl Write) -> io::Result<()> {
        writer.write_all(MAGIC)?;
        for value in HEADER {
            writer.write_all(&value.to_le_bytes())?;
        }
        for perspective in 0..2 {
            for row in &self.params.accum_weights[perspective] {
                write_i8_row(writer, row)?;
            }
            write_i8_row(writer, &self.params.accum_biases[perspective])?;
        }
        write_dense(writer, &self.params.l1)?;
        write_dense(writer, &self.params.l2)?;
        write_i8_row(writer, &self.params.output_weights)?;
        write_i8_row(writer, &[self.params.output_bias])
    }

    fn read_from(reader: &mut impl Read) -> io::Result<Self> {
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "incompatible NNUE version: Quantmoid4 requires CBNNUE02; retrain the network",
            ));
        }
        for expected in HEADER {
            let mut bytes = [0u8; 4];
            reader.read_exact(&mut bytes)?;
            if u32::from_le_bytes(bytes) != expected {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "incompatible NNUE dimensions or scale",
                ));
            }
        }
        let mut params = Parameters::<i8>::zeroed();
        for perspective in 0..2 {
            for row in &mut params.accum_weights[perspective] {
                *row = read_i8_row(reader)?;
            }
            params.accum_biases[perspective] = read_i8_row(reader)?;
        }
        read_dense(reader, &mut params.l1)?;
        read_dense(reader, &mut params.l2)?;
        params.output_weights = read_i8_row(reader)?;
        params.output_bias = read_i8_row::<1>(reader)?[0];
        let mut extra = [0u8; 1];
        if reader.read(&mut extra)? != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "trailing data in NNUE file",
            ));
        }
        Ok(Self::from_params(params))
    }
}

/// Integer Quantmoid4 as described in the Stockfish NNUE documentation.
/// Input is in units of 1/127; output is an i8 in [0, 126].
/// Clamp before abs to handle i16::MIN without overflow.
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

/// Mean of the two perspectives in activation units (ties round upward).
#[inline(always)]
fn average_activations(a: i8, b: i8) -> i8 {
    ((i16::from(a) + i16::from(b) + 1) >> 1) as i8
}

fn pool_accumulators(sums: &[[i16; ACCUM_SIZE]; 2]) -> [i8; ACCUM_SIZE] {
    std::array::from_fn(|i| average_activations(quantmoid4(sums[0][i]), quantmoid4(sums[1][i])))
}

/// An exact dot product represented by two i16 sums. Each signed i8
/// product p is decomposed as 128*(p>>7) + (p&127).
/// No rounding/saturation occurs until the entire dot product is complete.
/// For at most 128 inputs, each component fits comfortably within i16.
#[derive(Clone, Copy, Default)]
struct Dot16 {
    high: i16,
    low: i16,
}

impl Dot16 {
    #[inline(always)]
    fn add(&mut self, activation: i8, weight: i8) {
        let product = i16::from(activation) * i16::from(weight);
        self.high += product >> DOT_SHIFT;
        self.low += product & DOT_MASK;
    }

    #[inline(always)]
    fn rescaled(self) -> i16 {
        // Exact rounding of the complete dot product / 128, ties upward.
        self.high + ((self.low + DOT_HALF) >> DOT_SHIFT)
    }

    #[inline(always)]
    fn as_i32(self) -> i32 {
        // Used only for the final CP conversion or to form the training loss.
        i32::from(self.high) * i32::from(WEIGHT_SCALE) + i32::from(self.low)
    }
}

fn dense_preactivation<const I: usize, const O: usize>(
    layer: &Dense<i8, I, O>,
    input: &[i8; I],
) -> [i16; O] {
    // With 128 inputs and [0,126] activations even adversarial i8 weights
    // cannot overflow either component, the rounded dot, or its bias.
    assert!(I <= 128);
    let mut dots = [Dot16::default(); O];
    for (row, &value) in layer.weights.iter().zip(input) {
        for (dot, &weight) in dots.iter_mut().zip(row) {
            dot.add(value, weight);
        }
    }
    std::array::from_fn(|j| dots[j].rescaled() + i16::from(layer.biases[j]))
}

#[inline]
fn quantized_layer<const I: usize, const O: usize>(
    layer: &Dense<i8, I, O>,
    input: &[i8; I],
) -> [i8; O] {
    dense_preactivation(layer, input).map(quantmoid4)
}

fn output_dot(input: &[i8; HIDDEN_SIZE], weights: &[i8; HIDDEN_SIZE], bias: i8) -> Dot16 {
    let mut dot = Dot16::default();
    for (&value, &weight) in input.iter().zip(weights) {
        dot.add(value, weight);
    }
    // The bias is in output-weight units; multiply by activation scale.
    dot.add(Q as i8, bias);
    dot
}

/// Add or remove a feature row, sign-extending its i8 weights to i16.
#[inline]
fn apply_feature(
    sums: &mut [i16; ACCUM_SIZE],
    weights: &[i8; ACCUM_SIZE],
    subtract: bool,
    _simd: bool,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if _simd {
        // SAFETY: _simd is true only if runtime AVX2 detection succeeded.
        unsafe { avx2::apply_feature(sums, weights, subtract) };
        return;
    }
    if subtract {
        for (sum, &weight) in sums.iter_mut().zip(weights) {
            *sum -= i16::from(weight);
        }
    } else {
        for (sum, &weight) in sums.iter_mut().zip(weights) {
            *sum += i16::from(weight);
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
    pub(super) unsafe fn apply_feature(
        sums: &mut [i16; ACCUM_SIZE],
        weights: &[i8; ACCUM_SIZE],
        subtract: bool,
    ) {
        // SAFETY: every vector load/store is within these fixed arrays.
        unsafe {
            for i in (0..ACCUM_SIZE).step_by(16) {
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
    }

    /// Quantmoid4 on 16 i16 lanes; values remain i16 until packed to i8.
    #[target_feature(enable = "avx2")]
    unsafe fn quantmoid4_lanes(x: __m256i) -> __m256i {
        let limit = _mm256_set1_epi16(Q);
        let x = _mm256_min_epi16(_mm256_max_epi16(x, _mm256_set1_epi16(-Q)), limit);
        let v = _mm256_sub_epi16(limit, _mm256_abs_epi16(x));
        let sq = _mm256_srli_epi16::<8>(_mm256_mullo_epi16(v, v));
        let upper = _mm256_sub_epi16(_mm256_set1_epi16(QUANTMOID_MAX), sq);
        let positive = _mm256_cmpgt_epi16(x, _mm256_setzero_si256());
        _mm256_blendv_epi8(sq, upper, positive)
    }

    /// Packs exactly 16 nonnegative lanes to 16 signed bytes, in order.
    #[target_feature(enable = "avx2")]
    unsafe fn pack_lanes(x: __m256i) -> __m128i {
        _mm_packs_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x))
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dense_preactivation<const I: usize>(
        layer: &Dense<i8, I, HIDDEN_SIZE>,
        input: &[i8; I],
    ) -> [i16; HIDDEN_SIZE] {
        assert!(I <= 128 && HIDDEN_SIZE % 16 == 0);
        let mut output = [0i16; HIDDEN_SIZE];
        // SAFETY: each output group contains exactly 16 neurons. Both
        // accumulators stay within i16, including negative weight extremes.
        unsafe {
            let mask = _mm256_set1_epi16(DOT_MASK);
            let half = _mm256_set1_epi16(DOT_HALF);
            for j in (0..HIDDEN_SIZE).step_by(16) {
                let mut high = _mm256_setzero_si256();
                let mut low = _mm256_setzero_si256();
                for (row, &activation) in layer.weights.iter().zip(input) {
                    let a = _mm256_set1_epi16(i16::from(activation));
                    let w = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.as_ptr().add(j).cast()));
                    let product = _mm256_mullo_epi16(a, w);
                    high = _mm256_add_epi16(high, _mm256_srai_epi16::<7>(product));
                    low = _mm256_add_epi16(low, _mm256_and_si256(product, mask));
                }
                let carry = _mm256_srli_epi16::<7>(_mm256_add_epi16(low, half));
                let bias =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(layer.biases.as_ptr().add(j).cast()));
                let value = _mm256_add_epi16(_mm256_add_epi16(high, carry), bias);
                _mm256_storeu_si256(output.as_mut_ptr().add(j).cast(), value);
            }
        }
        output
    }

    #[target_feature(enable = "avx2")]
    unsafe fn dense<const I: usize>(
        layer: &Dense<i8, I, HIDDEN_SIZE>,
        input: &[i8; I],
    ) -> [i8; HIDDEN_SIZE] {
        let mut output = [0i8; HIDDEN_SIZE];
        unsafe {
            let pre = dense_preactivation(layer, input);
            for j in (0..HIDDEN_SIZE).step_by(16) {
                let value = _mm256_loadu_si256(pre.as_ptr().add(j).cast());
                _mm_storeu_si128(
                    output.as_mut_ptr().add(j).cast(),
                    pack_lanes(quantmoid4_lanes(value)),
                );
            }
        }
        output
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn hidden(
        params: &Parameters<i8>,
        accumulator: &Accumulator,
    ) -> [i8; HIDDEN_SIZE] {
        let mut combined = [0i8; ACCUM_SIZE];
        // SAFETY: accumulator and combined arrays contain complete groups
        // of 16. Averaging uses the same rounded arithmetic as the scalar path.
        unsafe {
            let one = _mm256_set1_epi16(1);
            for i in (0..ACCUM_SIZE).step_by(16) {
                let a = quantmoid4_lanes(_mm256_loadu_si256(
                    accumulator.sums[0].as_ptr().add(i).cast(),
                ));
                let b = quantmoid4_lanes(_mm256_loadu_si256(
                    accumulator.sums[1].as_ptr().add(i).cast(),
                ));
                let mean = _mm256_srli_epi16::<1>(_mm256_add_epi16(_mm256_add_epi16(a, b), one));
                _mm_storeu_si128(combined.as_mut_ptr().add(i).cast(), pack_lanes(mean));
            }
            let h1 = dense(&params.l1, &combined);
            dense(&params.l2, &h1)
        }
    }
}

fn rounded_div(n: i32, d: i32) -> i32 {
    if n >= 0 {
        (n + d / 2) / d
    } else {
        (n - d / 2) / d
    }
}

fn write_i8_row<const N: usize>(writer: &mut impl Write, row: &[i8; N]) -> io::Result<()> {
    writer.write_all(&(*row).map(|value| value as u8))
}

fn read_i8_row<const N: usize>(reader: &mut impl Read) -> io::Result<[i8; N]> {
    let mut bytes = [0u8; N];
    reader.read_exact(&mut bytes)?;
    Ok(bytes.map(|byte| byte as i8))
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
    layer: &mut Dense<i8, I, O>,
) -> io::Result<()> {
    for row in &mut layer.weights {
        *row = read_i8_row(reader)?;
    }
    layer.biases = read_i8_row(reader)?;
    Ok(())
}

// -----------------------------------------------------------------------------
// Quantization-aware forward pass, sparse surrogate backpropagation and AdaGrad
// -----------------------------------------------------------------------------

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

struct ForwardPass {
    pre_accum: [[i16; ACCUM_SIZE]; 2],
    combined: [i8; ACCUM_SIZE],
    pre_h1: [i16; HIDDEN_SIZE],
    h1: [i8; HIDDEN_SIZE],
    pre_h2: [i16; HIDDEN_SIZE],
    h2: [i8; HIDDEN_SIZE],
    prediction: f32,
}

/// Smooth sigmoid(4x) surrogate derivative for Quantmoid4.
/// Use the original (not activated) preactivation; gradients can therefore
/// still be nonzero when Quantmoid4 has rounded to either endpoint.
#[inline(always)]
fn quantmoid4_derivative(pre_activation: i16) -> f32 {
    let x = f32::from(pre_activation) / f32::from(Q);
    let e = (-4.0 * x.abs()).exp();
    4.0 * e / ((1.0 + e) * (1.0 + e))
}

#[inline(always)]
fn dequantize_activation(value: i8) -> f32 {
    f32::from(value) / f32::from(Q)
}

/// Quantized small layers shared by all positions within a training batch.
struct QuantizedTail {
    l1: Dense<i8, ACCUM_SIZE, HIDDEN_SIZE>,
    l2: Dense<i8, HIDDEN_SIZE, HIDDEN_SIZE>,
    output_weights: [i8; HIDDEN_SIZE],
    output_bias: i8,
}

// The feature gradient is sparse: only rows used by this batch are allocated
// or updated. The accumulator biases, dense layers and output are all dense.
struct Gradients {
    accum_weights: [HashMap<usize, [f32; ACCUM_SIZE]>; 2],
    accum_biases: [[f32; ACCUM_SIZE]; 2],
    l1: Dense<f32, ACCUM_SIZE, HIDDEN_SIZE>,
    l2: Dense<f32, HIDDEN_SIZE, HIDDEN_SIZE>,
    output_weights: [f32; HIDDEN_SIZE],
    output_bias: f32,
}

impl Gradients {
    fn new() -> Self {
        Self {
            accum_weights: std::array::from_fn(|_| HashMap::new()),
            accum_biases: [[0.0; ACCUM_SIZE]; 2],
            l1: Dense::zeroed(),
            l2: Dense::zeroed(),
            output_weights: [0.0; HIDDEN_SIZE],
            output_bias: 0.0,
        }
    }
}

pub struct TrainableNNuE {
    params: Parameters<f32>,
    // Per-parameter sum of squared gradients for AdaGrad.
    grad_sq: Parameters<f32>,
}

impl TrainableNNuE {
    pub fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let mut params = Parameters::<f32>::zeroed();
        for perspective in 0..2 {
            params.accum_biases[perspective].fill(0.35);
            for row in &mut params.accum_weights[perspective] {
                for weight in row {
                    *weight = rng.symmetric(0.03);
                }
            }
        }
        params.l1.biases.fill(0.25);
        for row in &mut params.l1.weights {
            for weight in row {
                *weight = rng.symmetric(0.10);
            }
        }
        params.l2.biases.fill(0.25);
        for row in &mut params.l2.weights {
            for weight in row {
                *weight = rng.symmetric(0.20);
            }
        }
        for weight in &mut params.output_weights {
            *weight = rng.symmetric(0.20);
        }
        Self {
            params,
            grad_sq: Parameters::zeroed(),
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

    fn forward(&self, features: &Features, tail: &QuantizedTail) -> ForwardPass {
        let mut pre_accum = self
            .params
            .accum_biases
            .map(|row| row.map(|b| i16::from(quantize_feature(b))));
        for (perspective, active) in features.rows.iter().enumerate() {
            for &feature in active {
                for (sum, &weight) in pre_accum[perspective]
                    .iter_mut()
                    .zip(&self.params.accum_weights[perspective][feature])
                {
                    *sum += i16::from(quantize_feature(weight));
                }
            }
        }
        let combined = pool_accumulators(&pre_accum);
        let pre_h1 = dense_preactivation(&tail.l1, &combined);
        let h1 = pre_h1.map(quantmoid4);
        let pre_h2 = dense_preactivation(&tail.l2, &h1);
        let h2 = pre_h2.map(quantmoid4);
        let raw = output_dot(&h2, &tail.output_weights, tail.output_bias);
        // Train on the same integer forward path; convert only the final
        // score to normalized float for the loss, before CP rounding.
        let prediction = raw.as_i32() as f32 / (f32::from(Q) * f32::from(OUTPUT_WEIGHT_SCALE));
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
        self.forward(&Features::from_board(board), &self.quantized_tail())
            .prediction
            * CP_SCALE
    }

    /// Accumulate straight-through surrogate gradients for L = 0.5 * (prediction - target)^2,
    /// where prediction and target are normalized by CP_SCALE.
    fn backprop(
        &self,
        features: &Features,
        pass: &ForwardPass,
        tail: &QuantizedTail,
        target: f32,
        grad: &mut Gradients,
    ) -> f32 {
        let error = pass.prediction - target;

        // Linear output -> second hidden layer (Quantmoid4).
        let mut d2 = [0.0; HIDDEN_SIZE];
        grad.output_bias += error;
        for j in 0..HIDDEN_SIZE {
            grad.output_weights[j] += error * dequantize_activation(pass.h2[j]);
            d2[j] = error
                * (f32::from(tail.output_weights[j]) / f32::from(OUTPUT_WEIGHT_SCALE))
                * quantmoid4_derivative(pass.pre_h2[j]);
            grad.l2.biases[j] += d2[j];
        }

        // Second hidden -> first hidden.
        let mut d1 = [0.0; HIDDEN_SIZE];
        for i in 0..HIDDEN_SIZE {
            let mut upstream = 0.0;
            for j in 0..HIDDEN_SIZE {
                grad.l2.weights[i][j] += dequantize_activation(pass.h1[i]) * d2[j];
                upstream += (f32::from(tail.l2.weights[i][j]) / f32::from(WEIGHT_SCALE)) * d2[j];
            }
            d1[i] = upstream * quantmoid4_derivative(pass.pre_h1[i]);
            grad.l1.biases[i] += d1[i];
        }

        // First hidden -> mean of the two Quantmoid4 accumulator activations.
        let mut d_accum = [[0.0; ACCUM_SIZE]; 2];
        for i in 0..ACCUM_SIZE {
            let mut upstream = 0.0;
            for j in 0..HIDDEN_SIZE {
                grad.l1.weights[i][j] += dequantize_activation(pass.combined[i]) * d1[j];
                upstream += (f32::from(tail.l1.weights[i][j]) / f32::from(WEIGHT_SCALE)) * d1[j];
            }
            for perspective in 0..2 {
                let delta = upstream * 0.5 * quantmoid4_derivative(pass.pre_accum[perspective][i]);
                d_accum[perspective][i] = delta;
                grad.accum_biases[perspective][i] += delta;
            }
        }

        // Each active binary feature contributes its accumulator delta to
        // that row. Inactive feature rows have exactly zero derivative.
        for perspective in 0..2 {
            for &feature in &features.rows[perspective] {
                let row = grad.accum_weights[perspective]
                    .entry(feature)
                    .or_insert([0.0; ACCUM_SIZE]);
                for (g, &delta) in row.iter_mut().zip(&d_accum[perspective]) {
                    *g += delta;
                }
            }
        }
        error * error
    }

    /// One mini-batch update. Returns the pre-update mean squared error in cp².
    /// All gradients are calculated using the same model before any updates.
    pub fn train_batch(&mut self, samples: &[TrainingSample], learning_rate: f32) -> f64 {
        assert!(!samples.is_empty(), "empty training batch");
        assert!(learning_rate.is_finite() && learning_rate > 0.0);

        let mut grad = Gradients::new();
        let tail = self.quantized_tail();
        let mut squared_error = 0.0f64;
        for sample in samples {
            assert!(sample.target_cp.is_finite(), "non-finite training target");
            let features = Features::from_board(&sample.board);
            let pass = self.forward(&features, &tail);
            squared_error += f64::from(self.backprop(
                &features,
                &pass,
                &tail,
                sample.target() / CP_SCALE,
                &mut grad,
            ));
        }

        let inverse_batch = 1.0 / samples.len() as f32;
        for perspective in 0..2 {
            for (&feature, row) in &grad.accum_weights[perspective] {
                update_row(
                    &mut self.params.accum_weights[perspective][feature],
                    &mut self.grad_sq.accum_weights[perspective][feature],
                    row,
                    inverse_batch,
                    learning_rate,
                    1.0,
                );
            }
            update_row(
                &mut self.params.accum_biases[perspective],
                &mut self.grad_sq.accum_biases[perspective],
                &grad.accum_biases[perspective],
                inverse_batch,
                learning_rate,
                1.0,
            );
        }
        update_dense(
            &mut self.params.l1,
            &mut self.grad_sq.l1,
            &grad.l1,
            inverse_batch,
            learning_rate,
        );
        update_dense(
            &mut self.params.l2,
            &mut self.grad_sq.l2,
            &grad.l2,
            inverse_batch,
            learning_rate,
        );
        // The output uses signed Q3, so its master weights have a wider range.
        update_row(
            &mut self.params.output_weights,
            &mut self.grad_sq.output_weights,
            &grad.output_weights,
            inverse_batch,
            learning_rate,
            16.0,
        );
        update_scalar(
            &mut self.params.output_bias,
            &mut self.grad_sq.output_bias,
            grad.output_bias * inverse_batch,
            learning_rate,
            16.0,
        );
        squared_error * f64::from(CP_SCALE).powi(2) / samples.len() as f64
    }

    /// Quantize a snapshot; training itself keeps its floating-point weights.
    pub fn quantize(&self) -> NNuE {
        let mut params = Parameters::<i8>::zeroed();
        for perspective in 0..2 {
            for (dest, source) in params.accum_weights[perspective]
                .iter_mut()
                .zip(&self.params.accum_weights[perspective])
            {
                *dest = (*source).map(quantize_feature);
            }
            params.accum_biases[perspective] =
                self.params.accum_biases[perspective].map(quantize_feature);
        }
        let tail = self.quantized_tail();
        params.l1 = tail.l1;
        params.l2 = tail.l2;
        params.output_weights = tail.output_weights;
        params.output_bias = tail.output_bias;
        NNuE::from_params(params)
    }
}

fn update_scalar(parameter: &mut f32, sum_sq: &mut f32, gradient: f32, rate: f32, bound: f32) {
    // Clip large gradients and constrain parameters to their exportable range.
    let g = gradient.clamp(-1.0, 1.0);
    *sum_sq += g * g;
    *parameter = (*parameter - rate * g / (sum_sq.sqrt() + 1.0e-6)).clamp(-bound, bound);
}

fn update_row<const N: usize>(
    weights: &mut [f32; N],
    sum_sq: &mut [f32; N],
    gradients: &[f32; N],
    inverse_batch: f32,
    rate: f32,
    bound: f32,
) {
    for i in 0..N {
        update_scalar(
            &mut weights[i],
            &mut sum_sq[i],
            gradients[i] * inverse_batch,
            rate,
            bound,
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
    for i in 0..I {
        update_row(
            &mut weights.weights[i],
            &mut sum_sq.weights[i],
            &gradients.weights[i],
            inverse_batch,
            rate,
            1.0,
        );
    }
    update_row(
        &mut weights.biases,
        &mut sum_sq.biases,
        &gradients.biases,
        inverse_batch,
        rate,
        1.0,
    );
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
    quantize_scaled(value.clamp(-1.0, 1.0), WEIGHT_SCALE)
}

#[inline(always)]
fn quantize_output(value: f32) -> i8 {
    quantize_scaled(value, OUTPUT_WEIGHT_SCALE)
}

fn quantize_dense<const I: usize, const O: usize>(layer: &Dense<f32, I, O>) -> Dense<i8, I, O> {
    Dense {
        weights: layer.weights.map(|row| row.map(quantize_weight)),
        biases: layer.biases.map(quantize_feature),
    }
}

/// Small deterministic PRNG for initialization and data shuffling.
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
    use chess::ChessMove;
    use std::io::Cursor;

    #[test]
    fn features_exclude_kings_and_are_in_range() {
        let features = Features::from_board(&Board::default());
        for rows in &features.rows {
            assert_eq!(rows.len(), 30);
            assert!(rows.iter().all(|&row| row < NUM_FEATURES));
            assert!(rows.windows(2).all(|pair| pair[0] < pair[1]));
        }
    }

    #[test]
    fn quantmoid4_full_i16_domain_is_monotonic_and_exact() {
        let mut previous = 0i8;
        for x in i16::MIN..=i16::MAX {
            let x32 = i32::from(x);
            let v = (127 - x32.abs()).max(0);
            let squared = v * v / 256;
            let reference = if x > 0 { 126 - squared } else { squared } as i8;
            let actual: i8 = quantmoid4(x);
            assert_eq!(actual, reference);
            assert!(actual >= previous);
            assert!((0..=126).contains(&actual));
            previous = actual;
        }
        assert_eq!(quantmoid4(i16::MIN), 0);
        assert_eq!(quantmoid4(-127), 0);
        assert_eq!(quantmoid4(0), 63);
        assert_eq!(quantmoid4(127), 126);
        assert_eq!(quantmoid4(i16::MAX), 126);
    }

    #[test]
    fn sigmoid_surrogate_has_correct_gradient() {
        let sigmoid = |x: f64| 1.0 / (1.0 + (-4.0 * x).exp());
        for x in [-1024i16, -127, -64, -1, 0, 1, 64, 127, 1024] {
            let raw = f64::from(x) / f64::from(Q);
            let eps = 1.0e-5;
            let expected = (sigmoid(raw + eps) - sigmoid(raw - eps)) / (2.0 * eps);
            assert!((f64::from(quantmoid4_derivative(x)) - expected).abs() < 1e-5);
        }
        assert_eq!(quantmoid4_derivative(0), 1.0);
        assert!(quantmoid4_derivative(127) > 0.0);
        assert!(quantmoid4_derivative(-127) > 0.0);
    }

    #[test]
    fn sparse_surrogate_backprop_produces_finite_gradients() {
        // The true quantized activation is piecewise constant, so comparing
        // this surrogate with finite differences of the integer loss would
        // be invalid. Check the analytic output gradients and sparse routing.
        let model = TrainableNNuE::new(7);
        let features = Features::from_board(&Board::default());
        let tail = model.quantized_tail();
        let target = 0.7;
        let pass = model.forward(&features, &tail);
        let mut grad = Gradients::new();
        let err = pass.prediction - target;
        let squared = model.backprop(&features, &pass, &tail, target, &mut grad);
        assert_eq!(squared, err * err);
        assert_eq!(grad.output_bias, err);
        for i in 0..HIDDEN_SIZE {
            assert_eq!(
                grad.output_weights[i],
                err * dequantize_activation(pass.h2[i])
            );
        }
        assert_eq!(grad.accum_weights[0].len(), 30);
        assert_eq!(grad.accum_weights[1].len(), 30);
        for perspective in 0..2 {
            assert!(grad.accum_biases[perspective].iter().all(|x| x.is_finite()));
            assert!(grad.accum_biases[perspective].iter().any(|x| *x != 0.0));
            for row in grad.accum_weights[perspective].values() {
                assert_eq!(*row, grad.accum_biases[perspective]);
            }
        }
    }

    #[test]
    fn split_i16_dense_matches_wide_reference_even_at_extremes() {
        let mut rng = SplitMix64::new(11);
        let mut layer = Dense::<i8, ACCUM_SIZE, HIDDEN_SIZE>::zeroed();
        for case in 0..32 {
            let input: [i8; ACCUM_SIZE] = std::array::from_fn(|_| {
                if case < 2 {
                    126
                } else {
                    (rng.next_u64() % 127) as i8
                }
            });
            for row in &mut layer.weights {
                *row = std::array::from_fn(|_| match case {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    _ => rng.next_u64() as i8,
                });
            }
            layer.biases = std::array::from_fn(|_| rng.next_u64() as i8);
            let reference: [i16; HIDDEN_SIZE] = std::array::from_fn(|j| {
                let sum: i32 = input
                    .iter()
                    .zip(&layer.weights)
                    .map(|(&a, row)| i32::from(a) * i32::from(row[j]))
                    .sum();
                ((sum + 64).div_euclid(128) + i32::from(layer.biases[j])) as i16
            });
            assert_eq!(dense_preactivation(&layer, &input), reference);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx2") {
                assert_eq!(
                    unsafe { avx2::dense_preactivation(&layer, &input) },
                    reference
                );
            }
        }
        let h2 = [126i8; HIDDEN_SIZE];
        for w in [i8::MIN, i8::MAX] {
            let result = output_dot(&h2, &[w; HIDDEN_SIZE], w);
            assert_eq!(
                result.as_i32(),
                (HIDDEN_SIZE as i32 * 126 + 127) * i32::from(w)
            );
        }
    }

    #[test]
    fn training_forward_matches_exported_integer_network() {
        use chess::MoveGen;
        let mut model = TrainableNNuE::new(19);
        let mut board = Board::default();
        let mut rng = SplitMix64::new(17);
        for _ in 0..3 {
            let quantized = model.quantize();
            for _ in 0..24 {
                let features = Features::from_board(&board);
                let pass = model.forward(&features, &model.quantized_tail());
                let accumulator = quantized.refresh_accumulator(&board);
                assert_eq!(pass.pre_accum, accumulator.sums);
                assert_eq!(pass.h2, quantized.scalar_hidden(&accumulator));
                assert!(
                    (model.evaluate(&board) - quantized.evaluate(&board) as f32).abs() <= 0.501
                );
                let moves: Vec<_> = MoveGen::new_legal(&board).collect();
                if moves.is_empty() {
                    board = Board::default();
                } else {
                    board = board.make_move_new(moves[rng.next_u64() as usize % moves.len()]);
                }
            }
            model.train_batch(
                &[TrainingSample {
                    board,
                    target_cp: 350.0,
                }],
                0.01,
            );
        }
    }

    #[test]
    fn batch_updates_reduce_training_error() {
        let mut model = TrainableNNuE::new(7);
        let sample = TrainingSample {
            board: Board::default(),
            target_cp: 350.0,
        };
        let before = (model.evaluate(&sample.board) - sample.target()).abs();
        let features = Features::from_board(&sample.board);
        let inactive = (0..NUM_FEATURES)
            .find(|row| !features.rows[0].contains(row))
            .unwrap();
        let original_inactive = model.params.accum_weights[0][inactive];
        for _ in 0..30 {
            model.train_batch(&[sample], 0.01);
        }
        assert_eq!(model.params.accum_weights[0][inactive], original_inactive);
        let after = (model.evaluate(&sample.board) - sample.target()).abs();
        assert!(after < before, "{before} -> {after}");
    }

    // Independent scalar reference using the original sorted feature extraction.
    fn reference_sums(model: &NNuE, board: &Board) -> [[i16; ACCUM_SIZE]; 2] {
        let features = Features::from_board(board);
        let mut sums = model.params.accum_biases.map(|row| row.map(i32::from));
        for perspective in 0..2 {
            for &feature in &features.rows[perspective] {
                for (sum, &weight) in sums[perspective]
                    .iter_mut()
                    .zip(&model.params.accum_weights[perspective][feature])
                {
                    *sum += i32::from(weight);
                }
            }
        }
        sums.map(|row| row.map(|v| i16::try_from(v).unwrap()))
    }

    // Include the entire signed i8 range, including -128 from a loaded file.
    // A quantized trainer initialization alone exercises only small weights.
    fn inference_test_model() -> NNuE {
        let mut params = Parameters::<i8>::zeroed();
        let mut rng = SplitMix64::new(13);
        for p in 0..2 {
            for row in &mut params.accum_weights[p] {
                for block in row.chunks_exact_mut(8) {
                    for (weight, byte) in block.iter_mut().zip(rng.next_u64().to_le_bytes()) {
                        *weight = byte as i8;
                    }
                }
            }
            params.accum_biases[p] = std::array::from_fn(|_| rng.next_u64() as i8);
        }
        for row in &mut params.l1.weights {
            *row = std::array::from_fn(|_| rng.next_u64() as i8);
        }
        for row in &mut params.l2.weights {
            *row = std::array::from_fn(|_| rng.next_u64() as i8);
        }
        params.l1.biases = std::array::from_fn(|_| rng.next_u64() as i8);
        params.l2.biases = std::array::from_fn(|_| rng.next_u64() as i8);
        params.output_weights = std::array::from_fn(|_| rng.next_u64() as i8);
        params.output_bias = i8::MIN;
        NNuE::from_params(params)
    }

    fn assert_matches_reference(model: &NNuE, accumulator: &Accumulator, board: &Board) {
        let reference = Accumulator {
            board: *board,
            sums: reference_sums(model, board),
        };
        assert_eq!(accumulator.sums, reference.sums);
        assert_eq!(model.refresh_accumulator(board).sums, reference.sums);
        assert_eq!(model.forward(accumulator), model.forward(&reference));
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if model.has_avx2() {
            // Compare the hidden activations before any output-score saturation.
            assert_eq!(
                unsafe { avx2::hidden(&model.params, accumulator) },
                model.scalar_hidden(&reference),
            );
        }
    }

    #[test]
    fn incremental_accumulator_matches_refresh() {
        use chess::MoveGen;
        let model = inference_test_model();
        let mut rng = SplitMix64::new(7);
        let mut board = Board::default();
        let mut accumulator = model.refresh_accumulator(&board);
        let null_board = board.null_move().unwrap();
        model.update_accumulator(&mut accumulator, &null_board);
        assert_matches_reference(&model, &accumulator, &null_board);
        model.update_accumulator(&mut accumulator, &board);
        for _ in 0..256 {
            assert_matches_reference(&model, &accumulator, &board);
            let moves: Vec<_> = MoveGen::new_legal(&board).collect();
            if moves.is_empty() {
                board = Board::default();
                model.update_accumulator(&mut accumulator, &board);
                continue;
            }
            let next = board.make_move_new(moves[(rng.next_u64() as usize) % moves.len()]);
            // A cloned child must never modify the parent or a sibling.
            let mut child = accumulator.clone();
            model.update_accumulator(&mut child, &next);
            assert_matches_reference(&model, &child, &next);
            assert_matches_reference(&model, &accumulator, &board);
            // Updating back to the parent is also exact.
            let mut restored = child.clone();
            model.update_accumulator(&mut restored, &board);
            assert_eq!(restored.sums, accumulator.sums);
            accumulator = child;
            board = next;
        }
    }

    #[test]
    fn incremental_special_moves_and_scalar_fallback() {
        use chess::MoveGen;
        let mut model = inference_test_model();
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
        ];

        let run = |model: &NNuE| {
            let mut acc = model.refresh_accumulator(&Board::default());
            let mut scores = Vec::new();
            for (fen, mv) in cases {
                let board: Board = fen.parse().unwrap();
                let mv: ChessMove = mv.parse().unwrap();
                assert!(MoveGen::new_legal(&board).any(|legal| legal == mv));
                // Arbitrary position jumps and transitions with both kings moved.
                model.update_accumulator(&mut acc, &board);
                assert_matches_reference(model, &acc, &board);
                let next = board.make_move_new(mv);
                model.update_accumulator(&mut acc, &next);
                assert_matches_reference(model, &acc, &next);
                scores.push(model.forward(&acc));
                model.update_accumulator(&mut acc, &board);
                assert_matches_reference(model, &acc, &board);
            }
            scores
        };

        let native = run(&model);
        // Exercise the scalar fallback even on an AVX2-capable test machine.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            model.simd = false;
        }
        assert_eq!(native, run(&model));
    }

    #[test]
    fn quantized_output_has_correct_centipawn_scale_and_sign() {
        let mut params = Parameters::<i8>::zeroed();
        // Zero preactivations map to 63, not zero. One unit of output
        // weight therefore contributes 400*63/127 = 198.425... cp.
        params.output_weights[0] = OUTPUT_WEIGHT_SCALE as i8;
        let mut model = NNuE::from_params(params);
        assert_eq!(model.evaluate(&Board::default()), 198);
        model.params.output_weights[0] *= -1;
        assert_eq!(model.evaluate(&Board::default()), -198);
        model.params.output_bias = OUTPUT_WEIGHT_SCALE as i8;
        assert_eq!(model.evaluate(&Board::default()), 202);
    }

    #[test]
    fn quantized_round_trip_preserves_inference() {
        let model = TrainableNNuE::new(7).quantize();
        let mut bytes = Vec::new();
        model.write_to(&mut bytes).unwrap();
        let restored = NNuE::read_from(&mut Cursor::new(&bytes)).unwrap();
        let board = Board::default();
        assert_eq!(model.evaluate(&board), restored.evaluate(&board));
        assert_eq!(model.params.accum_weights, restored.params.accum_weights);
        assert_eq!(model.params.output_weights, restored.params.output_weights);
        assert_eq!(model.params.output_bias, restored.params.output_bias);
        assert_eq!(
            bytes.len(),
            8 + 7 * 4
                + 2 * (NUM_FEATURES * ACCUM_SIZE + ACCUM_SIZE)
                + ACCUM_SIZE * HIDDEN_SIZE
                + HIDDEN_SIZE
                + HIDDEN_SIZE * HIDDEN_SIZE
                + HIDDEN_SIZE
                + HIDDEN_SIZE
                + 1
        );
        assert!(NNuE::read_from(&mut Cursor::new(&bytes[..30])).is_err());
        bytes[..8].copy_from_slice(b"CBNNUE01");
        assert!(NNuE::read_from(&mut Cursor::new(&bytes)).is_err());
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::*;

use crate::nn::{f16_bits_to_f32, f32_to_f16_bits};
use crate::rl_v4::{
    ObsV4, CARD_BINS_V4, F_DISMISS_V4, F_GLOBAL_SCALARS_V4, F_MKT_SCALARS_V4, F_SEAT_SCALARS_V4,
    MARKET_SLOTS_V4, NUM_ACTIONS_V4,
};
use crate::rng::Xoshiro256PlusPlus;
use crate::state::MAX_PLAYERS;

// ============================================================================
// FTN4 Constants (exact match to .scratch/handoffs/ftn4-wire-contract.md)
// ============================================================================

pub const FTN4_MAGIC: [u8; 4] = *b"FTN4";
pub const FTN4_VERSION: u32 = 1;
pub const FTN4_HEADER_BYTES: usize = 64;
pub const FTN4_QUANT_F16: u32 = 0;
pub const FTN4_ARCH_STANDARD: u32 = 0;
pub const FTN4_ARCH_PMF_MIXTURE: u32 = 1;

pub const D_CARD: usize = 48;
pub const D_TOK: usize = 64;
pub const ATTN_LAYERS: usize = 2;
pub const ATTN_HEADS: usize = 4;
pub const D_HEAD: usize = D_TOK / ATTN_HEADS; // 16
pub const FFN_DIM: usize = 128;
pub const D_TRUNK: usize = 256;
pub const RES_BLOCKS: usize = 4;
pub const D_V: usize = 64;
pub const MODE_DIM: usize = 8;
pub const FILM_HID: usize = 16;

pub const SEAT_IN_DIM: usize = 5 * D_CARD + F_SEAT_SCALARS_V4; // 272
pub const MKT_IN_DIM: usize = D_CARD + F_MKT_SCALARS_V4; // 64
pub const TRUNK_IN_DIM: usize = 5 * D_TOK + D_CARD + F_GLOBAL_SCALARS_V4; // 416
pub const MAX_TOKS_V4: usize = MAX_PLAYERS + MARKET_SLOTS_V4; // 15

pub const V_AFTER_PMF_MODES: usize = 3;
pub const V_AFTER_PMF_BINS: usize = 32; // [0..62] with bin width 2.0
pub const V_AFTER_PMF_OUT: usize = V_AFTER_PMF_MODES * V_AFTER_PMF_BINS; // 96

/// Exact parameter counts per FTN4 wire contract §4 (includes v_dec_out.b [1] and v_after_out.b [1]).
pub const FTN4_EXPECTED_PARAMS_V0: usize = 879_856;
pub const FTN4_EXPECTED_PARAMS_V1: usize = 886_867;

pub const DEFAULT_SCRATCH_MAX_B: usize = 64;

const EMPTY_CARD_ID_V4: usize = CARD_BINS_V4; // 60
const LN_EPS: f32 = 1e-5;
const PMF_LOG_EPS: f32 = 1e-5;
const INACTIVE_LOGIT: f32 = -1.0e9;

const INV_SQRT_D_CARD: f32 = 0.144_337_57; // 1.0 / sqrt(48.0)
const INV_SQRT_D_TOK: f32 = 0.125; // 1.0 / sqrt(64.0)
const INV_SQRT_D_HEAD: f32 = 0.25; // 1.0 / sqrt(16.0)

// Action space offsets (NUM_ACTIONS_V4 = 147, wire contract §1).
const ACT_MKT_START: usize = 0;
const ACT_GRID_START: usize = 7;
const ACT_RACC_CARD_START: usize = 67;
const ACT_PIG_START: usize = 127;
const ACT_PIG_TOON: usize = 135;
const ACT_RACC_PILE_START: usize = 136;
const ACT_HORSE_START: usize = 144;
const ACT_PASS_V4: usize = 146;

// Global scalar indices (wire contract §2.7).
const GLOB_FINAL_FLIP_IDX: usize = 6;
const GLOB_IS_AFTERSTATE_IDX: usize = 7;
const GLOB_SUBPHASE_START: usize = 12;
const NUM_SUBPHASES: usize = 10;
const MODE_FILM_INDICES: [usize; MODE_DIM] = [1, 2, 3, 4, 6, 8, 9, 10];

// ============================================================================
// Core Primitives (LinearV4 with wasm32::simd128 f32x4 2x4 GEMM + LayerNormV4)
// ============================================================================

#[derive(Clone, Debug)]
struct LinearV4 {
    in_dim: usize,
    out_dim: usize,
    /// Row-major `[out_dim, in_dim]`.
    weight: Vec<f32>,
    /// Optional bias `[out_dim]`.
    bias: Option<Vec<f32>>,
}

impl LinearV4 {
    fn param_count(&self) -> usize {
        self.weight.len() + self.bias.as_ref().map_or(0, |b| b.len())
    }

    fn init_xavier(rng: &mut Xoshiro256PlusPlus, in_dim: usize, out_dim: usize, has_bias: bool) -> Self {
        let limit = (6.0f32 / ((in_dim + out_dim) as f32)).sqrt();
        let mut weight = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            weight.push(next_uniform_sym(rng) * limit);
        }
        let bias = if has_bias {
            Some(vec![0.0f32; out_dim])
        } else {
            None
        };
        Self {
            in_dim,
            out_dim,
            weight,
            bias,
        }
    }

    #[inline]
    fn forward_one(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        let in_dim = self.in_dim;
        let n4 = in_dim & !3;
        for o in 0..self.out_dim {
            let row = &self.weight[o * in_dim..(o + 1) * in_dim];
            let mut acc = self.bias.as_ref().map_or(0.0, |b| b[o]);
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut i = 0;
            while i < n4 {
                s0 += row[i] * input[i];
                s1 += row[i + 1] * input[i + 1];
                s2 += row[i + 2] * input[i + 2];
                s3 += row[i + 3] * input[i + 3];
                i += 4;
            }
            acc += (s0 + s1) + (s2 + s3);
            while i < in_dim {
                acc += row[i] * input[i];
                i += 1;
            }
            output[o] = acc;
        }
    }

    /// Dispatches to explicit `wasm32::simd128` `f32x4` `2-out x 4-batch` tiled GEMM on WASM SIMD,
    /// or 4-way unrolled scalar tiled GEMM on native / non-SIMD targets.
    #[inline]
    fn forward_batch(&self, inputs: &[f32], outputs: &mut [f32], batch_size: usize) {
        debug_assert_eq!(inputs.len(), batch_size * self.in_dim);
        debug_assert_eq!(outputs.len(), batch_size * self.out_dim);
        if batch_size == 0 {
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            self.forward_batch_f32x4(inputs, outputs, batch_size);
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            self.forward_batch_scalar(inputs, outputs, batch_size);
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    fn forward_batch_scalar(&self, inputs: &[f32], outputs: &mut [f32], batch_size: usize) {
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let n4 = in_dim & !3;
        let b4 = batch_size & !3;

        for o in 0..out_dim {
            let row = &self.weight[o * in_dim..(o + 1) * in_dim];
            let bias = self.bias.as_ref().map_or(0.0, |b| b[o]);

            let mut b = 0;
            while b < b4 {
                let x0 = &inputs[b * in_dim..(b + 1) * in_dim];
                let x1 = &inputs[(b + 1) * in_dim..(b + 2) * in_dim];
                let x2 = &inputs[(b + 2) * in_dim..(b + 3) * in_dim];
                let x3 = &inputs[(b + 3) * in_dim..(b + 4) * in_dim];

                let (mut s00, mut s01, mut s02, mut s03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (mut s10, mut s11, mut s12, mut s13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (mut s20, mut s21, mut s22, mut s23) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (mut s30, mut s31, mut s32, mut s33) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

                let mut i = 0;
                while i < n4 {
                    let w0 = row[i];
                    let w1 = row[i + 1];
                    let w2 = row[i + 2];
                    let w3 = row[i + 3];
                    s00 += w0 * x0[i];
                    s01 += w1 * x0[i + 1];
                    s02 += w2 * x0[i + 2];
                    s03 += w3 * x0[i + 3];
                    s10 += w0 * x1[i];
                    s11 += w1 * x1[i + 1];
                    s12 += w2 * x1[i + 2];
                    s13 += w3 * x1[i + 3];
                    s20 += w0 * x2[i];
                    s21 += w1 * x2[i + 1];
                    s22 += w2 * x2[i + 2];
                    s23 += w3 * x2[i + 3];
                    s30 += w0 * x3[i];
                    s31 += w1 * x3[i + 1];
                    s32 += w2 * x3[i + 2];
                    s33 += w3 * x3[i + 3];
                    i += 4;
                }
                let mut a0 = bias + (s00 + s01) + (s02 + s03);
                let mut a1 = bias + (s10 + s11) + (s12 + s13);
                let mut a2 = bias + (s20 + s21) + (s22 + s23);
                let mut a3 = bias + (s30 + s31) + (s32 + s33);
                while i < in_dim {
                    let w = row[i];
                    a0 += w * x0[i];
                    a1 += w * x1[i];
                    a2 += w * x2[i];
                    a3 += w * x3[i];
                    i += 1;
                }
                outputs[b * out_dim + o] = a0;
                outputs[(b + 1) * out_dim + o] = a1;
                outputs[(b + 2) * out_dim + o] = a2;
                outputs[(b + 3) * out_dim + o] = a3;
                b += 4;
            }

            while b < batch_size {
                let x = &inputs[b * in_dim..(b + 1) * in_dim];
                let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut i = 0;
                while i < n4 {
                    s0 += row[i] * x[i];
                    s1 += row[i + 1] * x[i + 1];
                    s2 += row[i + 2] * x[i + 2];
                    s3 += row[i + 3] * x[i + 3];
                    i += 4;
                }
                let mut acc = bias + (s0 + s1) + (s2 + s3);
                while i < in_dim {
                    acc += row[i] * x[i];
                    i += 1;
                }
                outputs[b * out_dim + o] = acc;
                b += 1;
            }
        }
    }

    /// Explicit `wasm32::simd128` `f32x4` `2-out x 4-batch` tiled GEMM (verified 375ms / 1800 4P evals).
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    fn forward_batch_f32x4(&self, inputs: &[f32], outputs: &mut [f32], batch_size: usize) {
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let k4 = in_dim & !3;
        let b4 = batch_size & !3;
        let o2 = out_dim & !1;
        let w_ptr = self.weight.as_ptr();
        let x_ptr = inputs.as_ptr();
        let out_ptr = outputs.as_mut_ptr();

        unsafe {
            let mut o = 0;
            while o < o2 {
                let r0 = w_ptr.add(o * in_dim);
                let r1 = w_ptr.add((o + 1) * in_dim);
                let bias0 = self.bias.as_ref().map_or(0.0, |b| b[o]);
                let bias1 = self.bias.as_ref().map_or(0.0, |b| b[o + 1]);

                let mut b = 0;
                while b < b4 {
                    let x0 = x_ptr.add(b * in_dim);
                    let x1 = x_ptr.add((b + 1) * in_dim);
                    let x2 = x_ptr.add((b + 2) * in_dim);
                    let x3 = x_ptr.add((b + 3) * in_dim);

                    let mut a00 = f32x4_splat(0.0);
                    let mut a01 = f32x4_splat(0.0);
                    let mut a02 = f32x4_splat(0.0);
                    let mut a03 = f32x4_splat(0.0);
                    let mut a10 = f32x4_splat(0.0);
                    let mut a11 = f32x4_splat(0.0);
                    let mut a12 = f32x4_splat(0.0);
                    let mut a13 = f32x4_splat(0.0);

                    let mut k = 0;
                    while k < k4 {
                        let w0 = v128_load(r0.add(k) as *const v128);
                        let w1 = v128_load(r1.add(k) as *const v128);

                        let vx0 = v128_load(x0.add(k) as *const v128);
                        a00 = f32x4_add(a00, f32x4_mul(w0, vx0));
                        a10 = f32x4_add(a10, f32x4_mul(w1, vx0));

                        let vx1 = v128_load(x1.add(k) as *const v128);
                        a01 = f32x4_add(a01, f32x4_mul(w0, vx1));
                        a11 = f32x4_add(a11, f32x4_mul(w1, vx1));

                        let vx2 = v128_load(x2.add(k) as *const v128);
                        a02 = f32x4_add(a02, f32x4_mul(w0, vx2));
                        a12 = f32x4_add(a12, f32x4_mul(w1, vx2));

                        let vx3 = v128_load(x3.add(k) as *const v128);
                        a03 = f32x4_add(a03, f32x4_mul(w0, vx3));
                        a13 = f32x4_add(a13, f32x4_mul(w1, vx3));

                        k += 4;
                    }

                    let mut s00 = bias0 + hsum_f32x4(a00);
                    let mut s01 = bias0 + hsum_f32x4(a01);
                    let mut s02 = bias0 + hsum_f32x4(a02);
                    let mut s03 = bias0 + hsum_f32x4(a03);
                    let mut s10 = bias1 + hsum_f32x4(a10);
                    let mut s11 = bias1 + hsum_f32x4(a11);
                    let mut s12 = bias1 + hsum_f32x4(a12);
                    let mut s13 = bias1 + hsum_f32x4(a13);

                    while k < in_dim {
                        let w0 = *r0.add(k);
                        let w1 = *r1.add(k);
                        let v0 = *x0.add(k);
                        let v1 = *x1.add(k);
                        let v2 = *x2.add(k);
                        let v3 = *x3.add(k);
                        s00 += w0 * v0;
                        s01 += w0 * v1;
                        s02 += w0 * v2;
                        s03 += w0 * v3;
                        s10 += w1 * v0;
                        s11 += w1 * v1;
                        s12 += w1 * v2;
                        s13 += w1 * v3;
                        k += 1;
                    }

                    *out_ptr.add(b * out_dim + o) = s00;
                    *out_ptr.add((b + 1) * out_dim + o) = s01;
                    *out_ptr.add((b + 2) * out_dim + o) = s02;
                    *out_ptr.add((b + 3) * out_dim + o) = s03;

                    *out_ptr.add(b * out_dim + o + 1) = s10;
                    *out_ptr.add((b + 1) * out_dim + o + 1) = s11;
                    *out_ptr.add((b + 2) * out_dim + o + 1) = s12;
                    *out_ptr.add((b + 3) * out_dim + o + 1) = s13;

                    b += 4;
                }

                while b < batch_size {
                    let x = x_ptr.add(b * in_dim);
                    let mut a0 = f32x4_splat(0.0);
                    let mut a1 = f32x4_splat(0.0);
                    let mut k = 0;
                    while k < k4 {
                        let vx = v128_load(x.add(k) as *const v128);
                        let w0 = v128_load(r0.add(k) as *const v128);
                        let w1 = v128_load(r1.add(k) as *const v128);
                        a0 = f32x4_add(a0, f32x4_mul(w0, vx));
                        a1 = f32x4_add(a1, f32x4_mul(w1, vx));
                        k += 4;
                    }
                    let mut s0 = bias0 + hsum_f32x4(a0);
                    let mut s1 = bias1 + hsum_f32x4(a1);
                    while k < in_dim {
                        let vx = *x.add(k);
                        s0 += *r0.add(k) * vx;
                        s1 += *r1.add(k) * vx;
                        k += 1;
                    }
                    *out_ptr.add(b * out_dim + o) = s0;
                    *out_ptr.add(b * out_dim + o + 1) = s1;
                    b += 1;
                }

                o += 2;
            }

            while o < out_dim {
                let r0 = w_ptr.add(o * in_dim);
                let bias0 = self.bias.as_ref().map_or(0.0, |b| b[o]);
                for b in 0..batch_size {
                    let x = x_ptr.add(b * in_dim);
                    let mut a0 = f32x4_splat(0.0);
                    let mut k = 0;
                    while k < k4 {
                        let vx = v128_load(x.add(k) as *const v128);
                        let w0 = v128_load(r0.add(k) as *const v128);
                        a0 = f32x4_add(a0, f32x4_mul(w0, vx));
                        k += 4;
                    }
                    let mut s0 = bias0 + hsum_f32x4(a0);
                    while k < in_dim {
                        s0 += *r0.add(k) * *x.add(k);
                        k += 1;
                    }
                    *out_ptr.add(b * out_dim + o) = s0;
                }
                o += 1;
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn hsum_f32x4(v: v128) -> f32 {
    let hi = i32x4_shuffle::<2, 3, 0, 1>(v, v);
    let s1 = f32x4_add(v, hi);
    let shuf = i32x4_shuffle::<1, 0, 3, 2>(s1, s1);
    let s2 = f32x4_add(s1, shuf);
    f32x4_extract_lane::<0>(s2)
}

#[derive(Clone, Debug)]
struct LayerNormV4 {
    dim: usize,
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

impl LayerNormV4 {
    fn ones_zeros(dim: usize) -> Self {
        Self {
            dim,
            gamma: vec![1.0f32; dim],
            beta: vec![0.0f32; dim],
        }
    }

    fn param_count(&self) -> usize {
        self.gamma.len() + self.beta.len()
    }

    #[inline]
    fn forward_in_place(&self, x: &mut [f32]) {
        debug_assert_eq!(x.len(), self.dim);
        let inv_n = 1.0 / (self.dim as f32);
        let mut mean = 0.0f32;
        for &v in x.iter() {
            mean += v;
        }
        mean *= inv_n;
        let mut var = 0.0f32;
        for &v in x.iter() {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0 / (var * inv_n + LN_EPS).sqrt();
        for i in 0..self.dim {
            x[i] = (x[i] - mean) * inv_std * self.gamma[i] + self.beta[i];
        }
    }

    #[inline]
    fn forward(&self, input: &[f32], output: &mut [f32]) {
        output.copy_from_slice(input);
        self.forward_in_place(output);
    }
}

#[inline]
fn next_uniform_sym(rng: &mut Xoshiro256PlusPlus) -> f32 {
    let u = ((rng.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
    u * 2.0 - 1.0
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_in_place(xs: &mut [f32]) {
    for v in xs.iter_mut() {
        *v = silu(*v);
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[inline]
fn softmax_in_place(xs: &mut [f32]) {
    if xs.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in xs.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_e = 0.0f32;
    for v in xs.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum_e += e;
    }
    let inv = 1.0 / sum_e;
    for v in xs.iter_mut() {
        *v *= inv;
    }
}

#[inline]
fn masked_softmax_prefix(logits: &[f32; MAX_PLAYERS], active_count: usize, out: &mut [f32; MAX_PLAYERS]) {
    out.fill(0.0);
    if active_count == 0 {
        return;
    }
    let n = active_count.min(MAX_PLAYERS);
    let mut max_v = f32::NEG_INFINITY;
    for k in 0..n {
        if logits[k] > max_v {
            max_v = logits[k];
        }
    }
    let mut sum_e = 0.0f32;
    for k in 0..n {
        let e = (logits[k] - max_v).exp();
        out[k] = e;
        sum_e += e;
    }
    let inv = 1.0 / sum_e;
    for k in 0..n {
        out[k] *= inv;
    }
}

/// Standard IEEE 802.3 CRC-32 (matches Python `zlib.crc32(payload) & 0xFFFF_FFFF`).
fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

// ============================================================================
// Exact Tie-Splitting Win Probability DP for arch_variant = 1 (F7 K=3 PMF)
// ============================================================================

/// Computes exact independent tie-splitting win probabilities across `n_seats` active seats
/// for a single horizon mode given per-seat PMFs `pmf[s][b]` (`s in 0..n_seats`, `b in 0..32`).
///
/// Exact formula:
/// For each seat `s` and bin `b in 0..32`, let `F[j, b] = sum_{k < b} pmf[j][k]` be the strict
/// prefix CDF. Let `dp[t]` (`t in 0..n_seats`) be the probability that among the `n_seats - 1`
/// opponents `j != s`, exactly `t` score bin `b` and the remaining `(n_seats - 1 - t)` score `< b`.
/// Computed via 1D convolution over `j != s`:
///   `dp[0] = 1.0`, then for each `j != s` and `t = cur..=0`:
///     `dp[t + 1] += dp[t] * pmf[j][b]`
///     `dp[t]     *= F[j, b]`
/// Then:
///   `P_win[s] = sum_{b=0}^{31} pmf[s][b] * sum_{t=0}^{n_seats - 1} dp[t] / (t + 1)`.
///
/// Always satisfies `sum_{s=0}^{n_seats-1} P_win[s] == 1.0` with zero divisions by `F` or `pmf`.
pub fn pmf_tie_split_win_probs(
    pmf: &[[f32; V_AFTER_PMF_BINS]; MAX_PLAYERS],
    n_seats: usize,
) -> [f32; MAX_PLAYERS] {
    let mut out = [0.0f32; MAX_PLAYERS];
    let n = n_seats.min(MAX_PLAYERS);
    if n == 0 {
        return out;
    }
    if n == 1 {
        out[0] = 1.0;
        return out;
    }

    // Strict prefix CDF F[s][b] = P(S_s < b).
    let mut cdf = [[0.0f32; V_AFTER_PMF_BINS]; MAX_PLAYERS];
    for s in 0..n {
        let mut acc = 0.0f32;
        for b in 0..V_AFTER_PMF_BINS {
            cdf[s][b] = acc;
            acc += pmf[s][b];
        }
    }

    let inv_t1: [f32; MAX_PLAYERS] = [
        1.0,
        1.0 / 2.0,
        1.0 / 3.0,
        1.0 / 4.0,
        1.0 / 5.0,
        1.0 / 6.0,
        1.0 / 7.0,
        1.0 / 8.0,
    ];

    for b in 0..V_AFTER_PMF_BINS {
        for s in 0..n {
            let ps = pmf[s][b];
            if ps == 0.0 {
                continue;
            }
            let mut dp = [0.0f32; MAX_PLAYERS];
            dp[0] = 1.0;
            let mut max_t = 0usize;
            for j in 0..n {
                if j == s {
                    continue;
                }
                let pj = pmf[j][b];
                let fj = cdf[j][b];
                for t in (0..=max_t).rev() {
                    let cur = dp[t];
                    dp[t + 1] += cur * pj;
                    dp[t] = cur * fj;
                }
                max_t += 1;
            }
            let mut tie_ev = 0.0f32;
            for t in 0..n {
                tie_ev += dp[t] * inv_t1[t];
            }
            out[s] += ps * tie_ev;
        }
    }

    out
}

// ============================================================================
// Sub-blocks & Value Head Variants
// ============================================================================

#[derive(Clone, Debug)]
struct AttnFfnLayerV4 {
    attn_ln: LayerNormV4,
    attn_qkv: LinearV4,
    attn_o: LinearV4,
    ffn_ln: LayerNormV4,
    ffn_fc1: LinearV4,
    ffn_fc2: LinearV4,
}

impl AttnFfnLayerV4 {
    fn param_count(&self) -> usize {
        self.attn_ln.param_count()
            + self.attn_qkv.param_count()
            + self.attn_o.param_count()
            + self.ffn_ln.param_count()
            + self.ffn_fc1.param_count()
            + self.ffn_fc2.param_count()
    }
}

#[derive(Clone, Debug)]
struct ResBlockV4 {
    ln: LayerNormV4,
    fc1: LinearV4,
    fc2: LinearV4,
}

impl ResBlockV4 {
    fn param_count(&self) -> usize {
        self.ln.param_count() + self.fc1.param_count() + self.fc2.param_count()
    }
}

#[derive(Clone, Debug)]
enum VAfterHeadV4 {
    /// `arch_variant = 0`: standard equivariant scalar logit head (`20,609` params).
    Standard {
        ws: LinearV4,  // [64, 64] no bias
        wc: LinearV4,  // [64, 256] + bias
        out: LinearV4, // [1, 64] + bias
    },
    /// `arch_variant = 1`: F7 `K=3` Horizon-Mixture PMF `[0..62]` (`27,620` params).
    PmfMixture {
        ws: LinearV4,  // [64, 64] no bias
        wc: LinearV4,  // [64, 256] + bias
        pmf: LinearV4, // [96, 64] + bias (3 modes x 32 bins)
        res: LinearV4, // [1, 64] + bias
        pi: LinearV4,  // [3, 256] + bias
    },
}

impl VAfterHeadV4 {
    fn arch_variant(&self) -> u32 {
        match self {
            Self::Standard { .. } => FTN4_ARCH_STANDARD,
            Self::PmfMixture { .. } => FTN4_ARCH_PMF_MIXTURE,
        }
    }

    fn param_count(&self) -> usize {
        match self {
            Self::Standard { ws, wc, out } => ws.param_count() + wc.param_count() + out.param_count(),
            Self::PmfMixture { ws, wc, pmf, res, pi } => {
                ws.param_count()
                    + wc.param_count()
                    + pmf.param_count()
                    + res.param_count()
                    + pi.param_count()
            }
        }
    }
}

// ============================================================================
// Reusable Scratch Arena (Zero Per-Batch Heap Allocations for B <= max_b)
// ============================================================================

/// Reusable pre-allocated scratch arena for `PolicyValueNetV4` (`B <= max_b`, default `64`).
/// Zero per-batch heap allocations in hot search loops once allocated.
#[derive(Clone, Debug)]
pub struct NnScratchV4 {
    max_b: usize,
    seat_meta: Vec<(usize, usize)>,
    mkt_meta: Vec<(usize, usize)>,
    sample_seat_starts: Vec<usize>,
    sample_mkt_starts: Vec<usize>,
    sample_tok_starts: Vec<usize>,
    seat_in: Vec<f32>,
    seat_h1: Vec<f32>,
    seat_h2: Vec<f32>,
    mkt_in: Vec<f32>,
    mkt_h1: Vec<f32>,
    mkt_h2: Vec<f32>,
    tok_buf: Vec<f32>,
    u_buf: Vec<f32>,
    qkv_buf: Vec<f32>,
    ctx_buf: Vec<f32>,
    o_buf: Vec<f32>,
    ffn_mid: Vec<f32>,
    seat_tok_pack: Vec<f32>,
    trunk_in: Vec<f32>,
    h_trunk: Vec<f32>,
    tmp_norm: Vec<f32>,
    tmp_mid: Vec<f32>,
    tmp_out: Vec<f32>,
    vc_all: Vec<f32>,
    vs_all: Vec<f32>,
    pi_all: Vec<f32>,
    pmf_z_buf: Vec<f32>,
    pmf_logits_all: Vec<f32>,
    res_all: Vec<f32>,
}

impl Default for NnScratchV4 {
    fn default() -> Self {
        Self::new(DEFAULT_SCRATCH_MAX_B)
    }
}

impl NnScratchV4 {
    pub fn new(max_b: usize) -> Self {
        let cap_b = max_b.max(1);
        let max_seats = cap_b * MAX_PLAYERS;
        let max_mkt = cap_b * MARKET_SLOTS_V4;
        let max_toks = max_seats + max_mkt;
        Self {
            max_b: cap_b,
            seat_meta: Vec::with_capacity(max_seats),
            mkt_meta: Vec::with_capacity(max_mkt),
            sample_seat_starts: vec![0; cap_b + 1],
            sample_mkt_starts: vec![0; cap_b + 1],
            sample_tok_starts: vec![0; cap_b + 1],
            seat_in: vec![0.0; max_seats * SEAT_IN_DIM],
            seat_h1: vec![0.0; max_seats * D_TOK],
            seat_h2: vec![0.0; max_seats * D_TOK],
            mkt_in: vec![0.0; max_mkt * MKT_IN_DIM],
            mkt_h1: vec![0.0; max_mkt * D_TOK],
            mkt_h2: vec![0.0; max_mkt * D_TOK],
            tok_buf: vec![0.0; max_toks * D_TOK],
            u_buf: vec![0.0; max_toks * D_TOK],
            qkv_buf: vec![0.0; max_toks * D_TOK * 3],
            ctx_buf: vec![0.0; max_toks * D_TOK],
            o_buf: vec![0.0; max_toks * D_TOK],
            ffn_mid: vec![0.0; max_toks * FFN_DIM],
            seat_tok_pack: vec![0.0; max_seats * D_TOK],
            trunk_in: vec![0.0; cap_b * TRUNK_IN_DIM],
            h_trunk: vec![0.0; cap_b * D_TRUNK],
            tmp_norm: vec![0.0; cap_b * D_TRUNK],
            tmp_mid: vec![0.0; cap_b * D_TRUNK],
            tmp_out: vec![0.0; cap_b * D_TRUNK],
            vc_all: vec![0.0; cap_b * D_V],
            vs_all: vec![0.0; max_seats * D_V],
            pi_all: vec![0.0; cap_b * V_AFTER_PMF_MODES],
            pmf_z_buf: vec![0.0; max_seats * D_V],
            pmf_logits_all: vec![0.0; max_seats * V_AFTER_PMF_OUT],
            res_all: vec![0.0; max_seats],
        }
    }

    #[inline]
    pub fn max_batch_size(&self) -> usize {
        self.max_b
    }

    #[inline]
    fn ensure_capacity(&mut self, batch_size: usize) {
        if batch_size > self.max_b {
            *self = Self::new(batch_size);
        }
    }
}

// ============================================================================
// Binary F16 Reader / Writer
// ============================================================================

struct F16Reader<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> F16Reader<'a> {
    fn read_vec(&mut self, len: usize) -> Result<Vec<f32>, String> {
        let byte_len = len * 2;
        if self.cursor + byte_len > self.bytes.len() {
            return Err("unexpected EOF while unpacking FTN4 f16 weights".into());
        }
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            let bits = u16::from_le_bytes([self.bytes[self.cursor], self.bytes[self.cursor + 1]]);
            v.push(f16_bits_to_f32(bits));
            self.cursor += 2;
        }
        Ok(v)
    }

    fn read_linear(&mut self, in_dim: usize, out_dim: usize, has_bias: bool) -> Result<LinearV4, String> {
        let weight = self.read_vec(out_dim * in_dim)?;
        let bias = if has_bias {
            Some(self.read_vec(out_dim)?)
        } else {
            None
        };
        Ok(LinearV4 {
            in_dim,
            out_dim,
            weight,
            bias,
        })
    }

    fn read_ln(&mut self, dim: usize) -> Result<LayerNormV4, String> {
        let gamma = self.read_vec(dim)?;
        let beta = self.read_vec(dim)?;
        Ok(LayerNormV4 { dim, gamma, beta })
    }
}

#[inline]
fn write_f16_slice(buf: &mut Vec<u8>, xs: &[f32]) {
    for &v in xs {
        buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
}

#[inline]
fn write_f16_linear(buf: &mut Vec<u8>, l: &LinearV4) {
    write_f16_slice(buf, &l.weight);
    if let Some(b) = &l.bias {
        write_f16_slice(buf, b);
    }
}

#[inline]
fn write_f16_ln(buf: &mut Vec<u8>, ln: &LayerNormV4) {
    write_f16_slice(buf, &ln.gamma);
    write_f16_slice(buf, &ln.beta);
}

// ============================================================================
// PolicyValueNetV4 (FTN4 — arch_variant 0 & 1)
// ============================================================================

/// Pure-Rust FTN4 Policy-Value Neural Network (`arch_variant = 0` standard dual equivariant
/// `879,856` params; `arch_variant = 1` F7 `K=3` Horizon-Mixture PMF `886,867` params).
#[derive(Clone, Debug)]
pub struct PolicyValueNetV4 {
    // 1. CardEmbed + PMA-1
    card_embed: [[f32; D_CARD]; CARD_BINS_V4],
    count_emb: [[f32; D_CARD]; 4],
    pma_q: [f32; D_CARD],

    // 2. SeatEncoder
    seat_fc1: LinearV4,
    seat_ln1: LayerNormV4,
    seat_fc2: LinearV4,
    seat_ln2: LayerNormV4,
    seat_order_emb: [[f32; D_TOK]; MAX_PLAYERS],

    // 3. MarketEncoder
    mkt_fc1: LinearV4,
    mkt_ln1: LayerNormV4,
    mkt_fc2: LinearV4,
    mkt_ln2: LayerNormV4,
    mkt_slot_emb: [[f32; D_TOK]; MARKET_SLOTS_V4],

    // 4. Joint Masked Attention (2x Pre-LN 4-head + FFN)
    attn_layers: [AttnFfnLayerV4; ATTN_LAYERS],

    // 5. Trunk + Single FiLM + 4x ResBlocks + Trunk LN
    trunk_in_fc: LinearV4,
    film_fc1: LinearV4, // [16, 8] + b[16]
    film_fc2: LinearV4, // [512, 16] + b[512]
    res_blocks: [ResBlockV4; RES_BLOCKS],
    trunk_ln: LayerNormV4,

    // 6. Value Heads
    v_dec_ws: LinearV4,  // [64, 64] no bias
    v_dec_wc: LinearV4,  // [64, 256] + b[64]
    v_dec_out: LinearV4, // [1, 64] + b[1]
    v_after_head: VAfterHeadV4,

    // 7. Policy Heads
    q_mkt: LinearV4,       // [64, 256] + b[64]
    b_mkt: [f32; MARKET_SLOTS_V4],
    q_crow: LinearV4,      // [64, 256] + b[64]
    b_crow: [f32; MARKET_SLOTS_V4],
    q_grid: LinearV4,      // [48, 256] + b[48]
    b_grid: [f32; CARD_BINS_V4],
    w_dis: LinearV4,       // [4, 256] + b[4]
    q_racc_card: LinearV4, // [48, 256] + b[48]
    b_racc_card: [f32; CARD_BINS_V4],
    q_pig: LinearV4,         // [64, 256] + b[64]
    head_pig_toon: LinearV4, // [1, 256] + b[1]
    q_racc_pile: LinearV4,   // [64, 256] + b[64]
    head_horse: LinearV4,    // [2, 256] + b[2]
    head_pass: LinearV4,     // [1, 256] + b[1]
}

impl PolicyValueNetV4 {
    /// Deterministic Xavier initialization for testing and cold-start checks.
    pub fn new_deterministic(seed: u64, arch_variant: u32) -> Result<Self, String> {
        if arch_variant != FTN4_ARCH_STANDARD && arch_variant != FTN4_ARCH_PMF_MIXTURE {
            return Err(format!("unsupported FTN4 arch_variant {arch_variant}"));
        }
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);

        let mut card_embed = [[0.0f32; D_CARD]; CARD_BINS_V4];
        for row in &mut card_embed {
            for v in row.iter_mut() {
                *v = next_uniform_sym(&mut rng) * 0.1;
            }
        }
        let mut count_emb = [[0.0f32; D_CARD]; 4];
        for row in &mut count_emb {
            for v in row.iter_mut() {
                *v = next_uniform_sym(&mut rng) * 0.05;
            }
        }
        let mut pma_q = [0.0f32; D_CARD];
        for v in &mut pma_q {
            *v = next_uniform_sym(&mut rng) * 0.1;
        }

        let mut seat_order_emb = [[0.0f32; D_TOK]; MAX_PLAYERS];
        for row in &mut seat_order_emb {
            for v in row.iter_mut() {
                *v = next_uniform_sym(&mut rng) * 0.05;
            }
        }
        let mut mkt_slot_emb = [[0.0f32; D_TOK]; MARKET_SLOTS_V4];
        for row in &mut mkt_slot_emb {
            for v in row.iter_mut() {
                *v = next_uniform_sym(&mut rng) * 0.05;
            }
        }

        let make_attn = |rng: &mut Xoshiro256PlusPlus| AttnFfnLayerV4 {
            attn_ln: LayerNormV4::ones_zeros(D_TOK),
            attn_qkv: LinearV4::init_xavier(rng, D_TOK, D_TOK * 3, true),
            attn_o: LinearV4::init_xavier(rng, D_TOK, D_TOK, true),
            ffn_ln: LayerNormV4::ones_zeros(D_TOK),
            ffn_fc1: LinearV4::init_xavier(rng, D_TOK, FFN_DIM, true),
            ffn_fc2: LinearV4::init_xavier(rng, FFN_DIM, D_TOK, true),
        };
        let make_res = |rng: &mut Xoshiro256PlusPlus| ResBlockV4 {
            ln: LayerNormV4::ones_zeros(D_TRUNK),
            fc1: LinearV4::init_xavier(rng, D_TRUNK, D_TRUNK, true),
            fc2: LinearV4::init_xavier(rng, D_TRUNK, D_TRUNK, true),
        };

        let attn0 = make_attn(&mut rng);
        let attn1 = make_attn(&mut rng);
        let res0 = make_res(&mut rng);
        let res1 = make_res(&mut rng);
        let res2 = make_res(&mut rng);
        let res3 = make_res(&mut rng);

        let v_after_head = if arch_variant == FTN4_ARCH_STANDARD {
            VAfterHeadV4::Standard {
                ws: LinearV4::init_xavier(&mut rng, D_TOK, D_V, false),
                wc: LinearV4::init_xavier(&mut rng, D_TRUNK, D_V, true),
                out: LinearV4::init_xavier(&mut rng, D_V, 1, true),
            }
        } else {
            VAfterHeadV4::PmfMixture {
                ws: LinearV4::init_xavier(&mut rng, D_TOK, D_V, false),
                wc: LinearV4::init_xavier(&mut rng, D_TRUNK, D_V, true),
                pmf: LinearV4::init_xavier(&mut rng, D_V, V_AFTER_PMF_OUT, true),
                res: LinearV4::init_xavier(&mut rng, D_V, 1, true),
                pi: LinearV4::init_xavier(&mut rng, D_TRUNK, V_AFTER_PMF_MODES, true),
            }
        };

        Ok(Self {
            card_embed,
            count_emb,
            pma_q,
            seat_fc1: LinearV4::init_xavier(&mut rng, SEAT_IN_DIM, D_TOK, true),
            seat_ln1: LayerNormV4::ones_zeros(D_TOK),
            seat_fc2: LinearV4::init_xavier(&mut rng, D_TOK, D_TOK, true),
            seat_ln2: LayerNormV4::ones_zeros(D_TOK),
            seat_order_emb,
            mkt_fc1: LinearV4::init_xavier(&mut rng, MKT_IN_DIM, D_TOK, true),
            mkt_ln1: LayerNormV4::ones_zeros(D_TOK),
            mkt_fc2: LinearV4::init_xavier(&mut rng, D_TOK, D_TOK, true),
            mkt_ln2: LayerNormV4::ones_zeros(D_TOK),
            mkt_slot_emb,
            attn_layers: [attn0, attn1],
            trunk_in_fc: LinearV4::init_xavier(&mut rng, TRUNK_IN_DIM, D_TRUNK, true),
            film_fc1: LinearV4::init_xavier(&mut rng, MODE_DIM, FILM_HID, true),
            film_fc2: LinearV4::init_xavier(&mut rng, FILM_HID, D_TRUNK * 2, true),
            res_blocks: [res0, res1, res2, res3],
            trunk_ln: LayerNormV4::ones_zeros(D_TRUNK),
            v_dec_ws: LinearV4::init_xavier(&mut rng, D_TOK, D_V, false),
            v_dec_wc: LinearV4::init_xavier(&mut rng, D_TRUNK, D_V, true),
            v_dec_out: LinearV4::init_xavier(&mut rng, D_V, 1, true),
            v_after_head,
            q_mkt: LinearV4::init_xavier(&mut rng, D_TRUNK, D_TOK, true),
            b_mkt: [0.0f32; MARKET_SLOTS_V4],
            q_crow: LinearV4::init_xavier(&mut rng, D_TRUNK, D_TOK, true),
            b_crow: [0.0f32; MARKET_SLOTS_V4],
            q_grid: LinearV4::init_xavier(&mut rng, D_TRUNK, D_CARD, true),
            b_grid: [0.0f32; CARD_BINS_V4],
            w_dis: LinearV4::init_xavier(&mut rng, D_TRUNK, F_DISMISS_V4, true),
            q_racc_card: LinearV4::init_xavier(&mut rng, D_TRUNK, D_CARD, true),
            b_racc_card: [0.0f32; CARD_BINS_V4],
            q_pig: LinearV4::init_xavier(&mut rng, D_TRUNK, D_TOK, true),
            head_pig_toon: LinearV4::init_xavier(&mut rng, D_TRUNK, 1, true),
            q_racc_pile: LinearV4::init_xavier(&mut rng, D_TRUNK, D_TOK, true),
            head_horse: LinearV4::init_xavier(&mut rng, D_TRUNK, 2, true),
            head_pass: LinearV4::init_xavier(&mut rng, D_TRUNK, 1, true),
        })
    }

    #[inline]
    pub fn arch_variant(&self) -> u32 {
        self.v_after_head.arch_variant()
    }

    pub fn param_count(&self) -> usize {
        let p_card = CARD_BINS_V4 * D_CARD + 4 * D_CARD + D_CARD;
        let p_seat = self.seat_fc1.param_count()
            + self.seat_ln1.param_count()
            + self.seat_fc2.param_count()
            + self.seat_ln2.param_count()
            + MAX_PLAYERS * D_TOK;
        let p_mkt = self.mkt_fc1.param_count()
            + self.mkt_ln1.param_count()
            + self.mkt_fc2.param_count()
            + self.mkt_ln2.param_count()
            + MARKET_SLOTS_V4 * D_TOK;
        let p_attn: usize = self.attn_layers.iter().map(|l| l.param_count()).sum();
        let p_res: usize = self.res_blocks.iter().map(|b| b.param_count()).sum();
        let p_trunk = self.trunk_in_fc.param_count()
            + self.film_fc1.param_count()
            + self.film_fc2.param_count()
            + p_res
            + self.trunk_ln.param_count();
        let p_val = self.v_dec_ws.param_count()
            + self.v_dec_wc.param_count()
            + self.v_dec_out.param_count()
            + self.v_after_head.param_count();
        let p_pol = self.q_mkt.param_count()
            + self.b_mkt.len()
            + self.q_crow.param_count()
            + self.b_crow.len()
            + self.q_grid.param_count()
            + self.b_grid.len()
            + self.w_dis.param_count()
            + self.q_racc_card.param_count()
            + self.b_racc_card.len()
            + self.q_pig.param_count()
            + self.head_pig_toon.param_count()
            + self.q_racc_pile.param_count()
            + self.head_horse.param_count()
            + self.head_pass.param_count();
        p_card + p_seat + p_mkt + p_attn + p_trunk + p_val + p_pol
    }

    /// Serializes weights to the exact 64-byte `FTN4` little-endian `f16` binary format with CRC-32.
    pub fn to_bytes(&self) -> Vec<u8> {
        let num_params = self.param_count();
        let mut out = Vec::with_capacity(FTN4_HEADER_BYTES + num_params * 2);

        // 64-byte header (CRC placeholder at bytes 60..64 filled after payload).
        out.extend_from_slice(&FTN4_MAGIC);
        out.extend_from_slice(&FTN4_VERSION.to_le_bytes());
        out.extend_from_slice(&self.arch_variant().to_le_bytes());
        out.extend_from_slice(&FTN4_QUANT_F16.to_le_bytes());
        out.extend_from_slice(&(CARD_BINS_V4 as u32).to_le_bytes());
        out.extend_from_slice(&(MARKET_SLOTS_V4 as u32).to_le_bytes());
        out.extend_from_slice(&(NUM_ACTIONS_V4 as u32).to_le_bytes());
        out.extend_from_slice(&(D_CARD as u32).to_le_bytes());
        out.extend_from_slice(&(D_TOK as u32).to_le_bytes());
        let attn_packed = ((ATTN_LAYERS as u32) << 16) | (ATTN_HEADS as u32);
        out.extend_from_slice(&attn_packed.to_le_bytes());
        out.extend_from_slice(&(FFN_DIM as u32).to_le_bytes());
        out.extend_from_slice(&(D_TRUNK as u32).to_le_bytes());
        let res_dv_packed = ((RES_BLOCKS as u32) << 16) | (D_V as u32);
        out.extend_from_slice(&res_dv_packed.to_le_bytes());
        let obs_dims_packed = ((F_SEAT_SCALARS_V4 as u32) << 16)
            | ((F_MKT_SCALARS_V4 as u32) << 8)
            | (F_GLOBAL_SCALARS_V4 as u32);
        out.extend_from_slice(&obs_dims_packed.to_le_bytes());
        out.extend_from_slice(&(num_params as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        debug_assert_eq!(out.len(), FTN4_HEADER_BYTES);

        // 1. CardEmbed + PMA-1
        for row in &self.card_embed {
            write_f16_slice(&mut out, row);
        }
        for row in &self.count_emb {
            write_f16_slice(&mut out, row);
        }
        write_f16_slice(&mut out, &self.pma_q);

        // 2. SeatEncoder
        write_f16_linear(&mut out, &self.seat_fc1);
        write_f16_ln(&mut out, &self.seat_ln1);
        write_f16_linear(&mut out, &self.seat_fc2);
        write_f16_ln(&mut out, &self.seat_ln2);
        for row in &self.seat_order_emb {
            write_f16_slice(&mut out, row);
        }

        // 3. MarketEncoder
        write_f16_linear(&mut out, &self.mkt_fc1);
        write_f16_ln(&mut out, &self.mkt_ln1);
        write_f16_linear(&mut out, &self.mkt_fc2);
        write_f16_ln(&mut out, &self.mkt_ln2);
        for row in &self.mkt_slot_emb {
            write_f16_slice(&mut out, row);
        }

        // 4. Joint Masked Attention
        for layer in &self.attn_layers {
            write_f16_ln(&mut out, &layer.attn_ln);
            write_f16_linear(&mut out, &layer.attn_qkv);
            write_f16_linear(&mut out, &layer.attn_o);
            write_f16_ln(&mut out, &layer.ffn_ln);
            write_f16_linear(&mut out, &layer.ffn_fc1);
            write_f16_linear(&mut out, &layer.ffn_fc2);
        }

        // 5. Trunk + Single FiLM + 4x ResBlocks + Trunk LN
        write_f16_linear(&mut out, &self.trunk_in_fc);
        write_f16_linear(&mut out, &self.film_fc1);
        write_f16_linear(&mut out, &self.film_fc2);
        for blk in &self.res_blocks {
            write_f16_ln(&mut out, &blk.ln);
            write_f16_linear(&mut out, &blk.fc1);
            write_f16_linear(&mut out, &blk.fc2);
        }
        write_f16_ln(&mut out, &self.trunk_ln);

        // 6. Value Heads
        write_f16_linear(&mut out, &self.v_dec_ws);
        write_f16_linear(&mut out, &self.v_dec_wc);
        write_f16_linear(&mut out, &self.v_dec_out);
        match &self.v_after_head {
            VAfterHeadV4::Standard { ws, wc, out: v_out } => {
                write_f16_linear(&mut out, ws);
                write_f16_linear(&mut out, wc);
                write_f16_linear(&mut out, v_out);
            }
            VAfterHeadV4::PmfMixture { ws, wc, pmf, res, pi } => {
                write_f16_linear(&mut out, ws);
                write_f16_linear(&mut out, wc);
                write_f16_linear(&mut out, pmf);
                write_f16_linear(&mut out, res);
                write_f16_linear(&mut out, pi);
            }
        }

        // 7. Policy Heads
        write_f16_linear(&mut out, &self.q_mkt);
        write_f16_slice(&mut out, &self.b_mkt);
        write_f16_linear(&mut out, &self.q_crow);
        write_f16_slice(&mut out, &self.b_crow);
        write_f16_linear(&mut out, &self.q_grid);
        write_f16_slice(&mut out, &self.b_grid);
        write_f16_linear(&mut out, &self.w_dis);
        write_f16_linear(&mut out, &self.q_racc_card);
        write_f16_slice(&mut out, &self.b_racc_card);
        write_f16_linear(&mut out, &self.q_pig);
        write_f16_linear(&mut out, &self.head_pig_toon);
        write_f16_linear(&mut out, &self.q_racc_pile);
        write_f16_linear(&mut out, &self.head_horse);
        write_f16_linear(&mut out, &self.head_pass);

        debug_assert_eq!(out.len(), FTN4_HEADER_BYTES + num_params * 2);
        let crc = crc32_ieee(&out[FTN4_HEADER_BYTES..]);
        out[60..64].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Parses the exact 64-byte `FTN4` header and little-endian `f16` payload in §4 tensor order.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < FTN4_HEADER_BYTES {
            return Err(format!(
                "FTN4 buffer shorter than {FTN4_HEADER_BYTES}-byte header (got {})",
                bytes.len()
            ));
        }
        if bytes[0..4] != FTN4_MAGIC {
            return Err("invalid FTN4 magic (expected b\"FTN4\")".into());
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };

        let version = read_u32(4);
        let arch_variant = read_u32(8);
        let quant_dtype = read_u32(12);
        let card_bins = read_u32(16) as usize;
        let market_slots = read_u32(20) as usize;
        let num_actions = read_u32(24) as usize;
        let d_card = read_u32(28) as usize;
        let d_tok = read_u32(32) as usize;
        let attn_layers_heads = read_u32(36);
        let ffn_dim = read_u32(40) as usize;
        let d_trunk = read_u32(44) as usize;
        let res_blocks_dv = read_u32(48);
        let obs_dims_packed = read_u32(52);
        let num_params = read_u32(56) as usize;
        let payload_crc32 = read_u32(60);

        if version != FTN4_VERSION {
            return Err(format!("unsupported FTN4 version {version} (expected {FTN4_VERSION})"));
        }
        if arch_variant != FTN4_ARCH_STANDARD && arch_variant != FTN4_ARCH_PMF_MIXTURE {
            return Err(format!("unsupported FTN4 arch_variant {arch_variant} (expected 0 or 1)"));
        }
        if quant_dtype != FTN4_QUANT_F16 {
            return Err(format!("unsupported FTN4 quant_dtype {quant_dtype} (expected 0=f16)"));
        }

        let expected_attn = ((ATTN_LAYERS as u32) << 16) | (ATTN_HEADS as u32);
        let expected_res_dv = ((RES_BLOCKS as u32) << 16) | (D_V as u32);
        let expected_obs_dims = ((F_SEAT_SCALARS_V4 as u32) << 16)
            | ((F_MKT_SCALARS_V4 as u32) << 8)
            | (F_GLOBAL_SCALARS_V4 as u32);

        if card_bins != CARD_BINS_V4
            || market_slots != MARKET_SLOTS_V4
            || num_actions != NUM_ACTIONS_V4
            || d_card != D_CARD
            || d_tok != D_TOK
            || attn_layers_heads != expected_attn
            || ffn_dim != FFN_DIM
            || d_trunk != D_TRUNK
            || res_blocks_dv != expected_res_dv
            || obs_dims_packed != expected_obs_dims
        {
            return Err(format!(
                "FTN4 header dimension mismatch: card_bins={card_bins}, mkt={market_slots}, actions={num_actions}, d_card={d_card}, d_tok={d_tok}, attn=0x{attn_layers_heads:08x}, ffn={ffn_dim}, d_trunk={d_trunk}, res_dv=0x{res_blocks_dv:08x}, obs=0x{obs_dims_packed:08x}"
            ));
        }

        let expected_params = if arch_variant == FTN4_ARCH_STANDARD {
            FTN4_EXPECTED_PARAMS_V0
        } else {
            FTN4_EXPECTED_PARAMS_V1
        };
        if num_params != expected_params {
            return Err(format!(
                "FTN4 num_params mismatch for arch_variant={arch_variant}: header={num_params}, expected={expected_params}"
            ));
        }

        let expected_bytes = FTN4_HEADER_BYTES + num_params * 2;
        if bytes.len() != expected_bytes {
            return Err(format!(
                "FTN4 byte length mismatch: got {}, expected {expected_bytes}",
                bytes.len()
            ));
        }

        if payload_crc32 != 0 {
            let actual_crc = crc32_ieee(&bytes[FTN4_HEADER_BYTES..]);
            if actual_crc != payload_crc32 {
                return Err(format!(
                    "FTN4 payload CRC-32 mismatch: header=0x{payload_crc32:08x}, actual=0x{actual_crc:08x}"
                ));
            }
        }

        let mut r = F16Reader {
            bytes,
            cursor: FTN4_HEADER_BYTES,
        };

        // 1. CardEmbed + PMA-1
        let card_flat = r.read_vec(CARD_BINS_V4 * D_CARD)?;
        let mut card_embed = [[0.0f32; D_CARD]; CARD_BINS_V4];
        for c in 0..CARD_BINS_V4 {
            card_embed[c].copy_from_slice(&card_flat[c * D_CARD..(c + 1) * D_CARD]);
        }
        let count_flat = r.read_vec(4 * D_CARD)?;
        let mut count_emb = [[0.0f32; D_CARD]; 4];
        for i in 0..4 {
            count_emb[i].copy_from_slice(&count_flat[i * D_CARD..(i + 1) * D_CARD]);
        }
        let pma_vec = r.read_vec(D_CARD)?;
        let mut pma_q = [0.0f32; D_CARD];
        pma_q.copy_from_slice(&pma_vec);

        // 2. SeatEncoder
        let seat_fc1 = r.read_linear(SEAT_IN_DIM, D_TOK, true)?;
        let seat_ln1 = r.read_ln(D_TOK)?;
        let seat_fc2 = r.read_linear(D_TOK, D_TOK, true)?;
        let seat_ln2 = r.read_ln(D_TOK)?;
        let seat_order_flat = r.read_vec(MAX_PLAYERS * D_TOK)?;
        let mut seat_order_emb = [[0.0f32; D_TOK]; MAX_PLAYERS];
        for s in 0..MAX_PLAYERS {
            seat_order_emb[s].copy_from_slice(&seat_order_flat[s * D_TOK..(s + 1) * D_TOK]);
        }

        // 3. MarketEncoder
        let mkt_fc1 = r.read_linear(MKT_IN_DIM, D_TOK, true)?;
        let mkt_ln1 = r.read_ln(D_TOK)?;
        let mkt_fc2 = r.read_linear(D_TOK, D_TOK, true)?;
        let mkt_ln2 = r.read_ln(D_TOK)?;
        let mkt_slot_flat = r.read_vec(MARKET_SLOTS_V4 * D_TOK)?;
        let mut mkt_slot_emb = [[0.0f32; D_TOK]; MARKET_SLOTS_V4];
        for m in 0..MARKET_SLOTS_V4 {
            mkt_slot_emb[m].copy_from_slice(&mkt_slot_flat[m * D_TOK..(m + 1) * D_TOK]);
        }

        // 4. Joint Masked Attention (2 layers)
        let read_attn = |r: &mut F16Reader<'_>| -> Result<AttnFfnLayerV4, String> {
            Ok(AttnFfnLayerV4 {
                attn_ln: r.read_ln(D_TOK)?,
                attn_qkv: r.read_linear(D_TOK, D_TOK * 3, true)?,
                attn_o: r.read_linear(D_TOK, D_TOK, true)?,
                ffn_ln: r.read_ln(D_TOK)?,
                ffn_fc1: r.read_linear(D_TOK, FFN_DIM, true)?,
                ffn_fc2: r.read_linear(FFN_DIM, D_TOK, true)?,
            })
        };
        let attn0 = read_attn(&mut r)?;
        let attn1 = read_attn(&mut r)?;

        // 5. Trunk + Single FiLM + 4x ResBlocks + Trunk LN
        let trunk_in_fc = r.read_linear(TRUNK_IN_DIM, D_TRUNK, true)?;
        let film_fc1 = r.read_linear(MODE_DIM, FILM_HID, true)?;
        let film_fc2 = r.read_linear(FILM_HID, D_TRUNK * 2, true)?;
        let read_res = |r: &mut F16Reader<'_>| -> Result<ResBlockV4, String> {
            Ok(ResBlockV4 {
                ln: r.read_ln(D_TRUNK)?,
                fc1: r.read_linear(D_TRUNK, D_TRUNK, true)?,
                fc2: r.read_linear(D_TRUNK, D_TRUNK, true)?,
            })
        };
        let res0 = read_res(&mut r)?;
        let res1 = read_res(&mut r)?;
        let res2 = read_res(&mut r)?;
        let res3 = read_res(&mut r)?;
        let trunk_ln = r.read_ln(D_TRUNK)?;

        // 6. Value Heads
        let v_dec_ws = r.read_linear(D_TOK, D_V, false)?;
        let v_dec_wc = r.read_linear(D_TRUNK, D_V, true)?;
        let v_dec_out = r.read_linear(D_V, 1, true)?;
        let v_after_head = if arch_variant == FTN4_ARCH_STANDARD {
            VAfterHeadV4::Standard {
                ws: r.read_linear(D_TOK, D_V, false)?,
                wc: r.read_linear(D_TRUNK, D_V, true)?,
                out: r.read_linear(D_V, 1, true)?,
            }
        } else {
            VAfterHeadV4::PmfMixture {
                ws: r.read_linear(D_TOK, D_V, false)?,
                wc: r.read_linear(D_TRUNK, D_V, true)?,
                pmf: r.read_linear(D_V, V_AFTER_PMF_OUT, true)?,
                res: r.read_linear(D_V, 1, true)?,
                pi: r.read_linear(D_TRUNK, V_AFTER_PMF_MODES, true)?,
            }
        };

        // 7. Policy Heads
        let q_mkt = r.read_linear(D_TRUNK, D_TOK, true)?;
        let b_mkt_vec = r.read_vec(MARKET_SLOTS_V4)?;
        let mut b_mkt = [0.0f32; MARKET_SLOTS_V4];
        b_mkt.copy_from_slice(&b_mkt_vec);

        let q_crow = r.read_linear(D_TRUNK, D_TOK, true)?;
        let b_crow_vec = r.read_vec(MARKET_SLOTS_V4)?;
        let mut b_crow = [0.0f32; MARKET_SLOTS_V4];
        b_crow.copy_from_slice(&b_crow_vec);

        let q_grid = r.read_linear(D_TRUNK, D_CARD, true)?;
        let b_grid_vec = r.read_vec(CARD_BINS_V4)?;
        let mut b_grid = [0.0f32; CARD_BINS_V4];
        b_grid.copy_from_slice(&b_grid_vec);

        let w_dis = r.read_linear(D_TRUNK, F_DISMISS_V4, true)?;

        let q_racc_card = r.read_linear(D_TRUNK, D_CARD, true)?;
        let b_racc_card_vec = r.read_vec(CARD_BINS_V4)?;
        let mut b_racc_card = [0.0f32; CARD_BINS_V4];
        b_racc_card.copy_from_slice(&b_racc_card_vec);

        let q_pig = r.read_linear(D_TRUNK, D_TOK, true)?;
        let head_pig_toon = r.read_linear(D_TRUNK, 1, true)?;
        let q_racc_pile = r.read_linear(D_TRUNK, D_TOK, true)?;
        let head_horse = r.read_linear(D_TRUNK, 2, true)?;
        let head_pass = r.read_linear(D_TRUNK, 1, true)?;

        if r.cursor != bytes.len() {
            return Err(format!(
                "trailing bytes after FTN4 unpack: consumed {}, total {}",
                r.cursor,
                bytes.len()
            ));
        }

        let net = Self {
            card_embed,
            count_emb,
            pma_q,
            seat_fc1,
            seat_ln1,
            seat_fc2,
            seat_ln2,
            seat_order_emb,
            mkt_fc1,
            mkt_ln1,
            mkt_fc2,
            mkt_ln2,
            mkt_slot_emb,
            attn_layers: [attn0, attn1],
            trunk_in_fc,
            film_fc1,
            film_fc2,
            res_blocks: [res0, res1, res2, res3],
            trunk_ln,
            v_dec_ws,
            v_dec_wc,
            v_dec_out,
            v_after_head,
            q_mkt,
            b_mkt,
            q_crow,
            b_crow,
            q_grid,
            b_grid,
            w_dis,
            q_racc_card,
            b_racc_card,
            q_pig,
            head_pig_toon,
            q_racc_pile,
            head_horse,
            head_pass,
        };
        if net.param_count() != num_params {
            return Err(format!(
                "FTN4 param_count mismatch: header={num_params}, actual={}",
                net.param_count()
            ));
        }
        Ok(net)
    }

    // ========================================================================
    // Internal Shared Backbone (CardEmbed + PMA-1 + Encoders + Attn + Trunk)
    // ========================================================================

    /// Runs the shared FTN4 backbone on `obs`, populating `scratch.tok_buf`,
    /// `scratch.seat_tok_pack`, and `scratch.h_trunk`.
    /// Returns `(total_seats, total_mkt)`.
    fn forward_backbone(&self, obs: &[ObsV4], scratch: &mut NnScratchV4) -> (usize, usize) {
        let batch_size = obs.len();
        scratch.ensure_capacity(batch_size);
        scratch.seat_meta.clear();
        scratch.mkt_meta.clear();

        // 1. Sparse CardEmbed + PMA-1 pooling into packed seat_in & mkt_in.
        for (b, o) in obs.iter().enumerate() {
            scratch.sample_seat_starts[b] = scratch.seat_meta.len();
            let n_seats = (o.active_seats as usize).min(MAX_PLAYERS);
            for s in 0..n_seats {
                let seat_idx = scratch.seat_meta.len();
                scratch.seat_meta.push((b, s));
                let dst = &mut scratch.seat_in[seat_idx * SEAT_IN_DIM..(seat_idx + 1) * SEAT_IN_DIM];
                let sc_off = s * 4 * CARD_BINS_V4;
                let ss_off = s * F_SEAT_SCALARS_V4;
                self.encode_seat_input(&o.seat_cards[sc_off..sc_off + 4 * CARD_BINS_V4], &o.seat_scalars[ss_off..ss_off + F_SEAT_SCALARS_V4], dst);
            }

            scratch.sample_mkt_starts[b] = scratch.mkt_meta.len();
            for m in 0..MARKET_SLOTS_V4 {
                if o.mkt_mask[m] == 0 {
                    continue;
                }
                let mkt_idx = scratch.mkt_meta.len();
                scratch.mkt_meta.push((b, m));
                let dst = &mut scratch.mkt_in[mkt_idx * MKT_IN_DIM..(mkt_idx + 1) * MKT_IN_DIM];
                let cid = o.mkt_cards[m] as usize;
                if cid < EMPTY_CARD_ID_V4 {
                    dst[0..D_CARD].copy_from_slice(&self.card_embed[cid]);
                } else {
                    dst[0..D_CARD].fill(0.0);
                }
                let ms_off = m * F_MKT_SCALARS_V4;
                dst[D_CARD..MKT_IN_DIM].copy_from_slice(&o.mkt_scalars[ms_off..ms_off + F_MKT_SCALARS_V4]);
            }
        }
        let total_seats = scratch.seat_meta.len();
        let total_mkt = scratch.mkt_meta.len();
        scratch.sample_seat_starts[batch_size] = total_seats;
        scratch.sample_mkt_starts[batch_size] = total_mkt;

        // 2. SeatEncoder: 272 -> 64 (LN+SiLU) -> 64 (LN+SiLU) + conditional seat_order_emb.
        if total_seats > 0 {
            self.seat_fc1.forward_batch(
                &scratch.seat_in[..total_seats * SEAT_IN_DIM],
                &mut scratch.seat_h1[..total_seats * D_TOK],
                total_seats,
            );
            for idx in 0..total_seats {
                let row = &mut scratch.seat_h1[idx * D_TOK..(idx + 1) * D_TOK];
                self.seat_ln1.forward_in_place(row);
                silu_in_place(row);
            }
            self.seat_fc2.forward_batch(
                &scratch.seat_h1[..total_seats * D_TOK],
                &mut scratch.seat_h2[..total_seats * D_TOK],
                total_seats,
            );
            for idx in 0..total_seats {
                let (b, s) = scratch.seat_meta[idx];
                let row = &mut scratch.seat_h2[idx * D_TOK..(idx + 1) * D_TOK];
                self.seat_ln2.forward_in_place(row);
                silu_in_place(row);
                // Wire contract §3: zero seat_order_emb when is_afterstate > 0.5 && final_flip_triggered > 0.5.
                let g = &obs[b].global_scalars;
                let suppress_order_emb =
                    g[GLOB_IS_AFTERSTATE_IDX] > 0.5 && g[GLOB_FINAL_FLIP_IDX] > 0.5;
                if !suppress_order_emb {
                    let emb = &self.seat_order_emb[s];
                    for d in 0..D_TOK {
                        row[d] += emb[d];
                    }
                }
            }
        }

        // 3. MarketEncoder: 64 -> 64 (LN+SiLU) -> 64 (LN+SiLU) + mkt_slot_emb.
        if total_mkt > 0 {
            self.mkt_fc1.forward_batch(
                &scratch.mkt_in[..total_mkt * MKT_IN_DIM],
                &mut scratch.mkt_h1[..total_mkt * D_TOK],
                total_mkt,
            );
            for idx in 0..total_mkt {
                let row = &mut scratch.mkt_h1[idx * D_TOK..(idx + 1) * D_TOK];
                self.mkt_ln1.forward_in_place(row);
                silu_in_place(row);
            }
            self.mkt_fc2.forward_batch(
                &scratch.mkt_h1[..total_mkt * D_TOK],
                &mut scratch.mkt_h2[..total_mkt * D_TOK],
                total_mkt,
            );
            for idx in 0..total_mkt {
                let (_, m) = scratch.mkt_meta[idx];
                let row = &mut scratch.mkt_h2[idx * D_TOK..(idx + 1) * D_TOK];
                self.mkt_ln2.forward_in_place(row);
                silu_in_place(row);
                let emb = &self.mkt_slot_emb[m];
                for d in 0..D_TOK {
                    row[d] += emb[d];
                }
            }
        }

        // 4. Pack per-sample tokens [active_seats[0..N], active_mkt[..]] into tok_buf.
        let mut tok_cursor = 0usize;
        for b in 0..batch_size {
            scratch.sample_tok_starts[b] = tok_cursor;
            let s0 = scratch.sample_seat_starts[b];
            let s1 = scratch.sample_seat_starts[b + 1];
            let n_s = s1 - s0;
            if n_s > 0 {
                scratch.tok_buf[tok_cursor * D_TOK..(tok_cursor + n_s) * D_TOK]
                    .copy_from_slice(&scratch.seat_h2[s0 * D_TOK..s1 * D_TOK]);
                tok_cursor += n_s;
            }
            let m0 = scratch.sample_mkt_starts[b];
            let m1 = scratch.sample_mkt_starts[b + 1];
            let n_m = m1 - m0;
            if n_m > 0 {
                scratch.tok_buf[tok_cursor * D_TOK..(tok_cursor + n_m) * D_TOK]
                    .copy_from_slice(&scratch.mkt_h2[m0 * D_TOK..m1 * D_TOK]);
                tok_cursor += n_m;
            }
        }
        let total_toks = tok_cursor;
        scratch.sample_tok_starts[batch_size] = total_toks;

        // 5. Joint Masked Attention (2x Pre-LN 4-head + FFN 64->128->64).
        if total_toks > 0 {
            for layer in &self.attn_layers {
                for t in 0..total_toks {
                    let off = t * D_TOK;
                    layer.attn_ln.forward(
                        &scratch.tok_buf[off..off + D_TOK],
                        &mut scratch.u_buf[off..off + D_TOK],
                    );
                }
                layer.attn_qkv.forward_batch(
                    &scratch.u_buf[..total_toks * D_TOK],
                    &mut scratch.qkv_buf[..total_toks * D_TOK * 3],
                    total_toks,
                );

                scratch.ctx_buf[..total_toks * D_TOK].fill(0.0);
                for b in 0..batch_size {
                    let start = scratch.sample_tok_starts[b];
                    let end = scratch.sample_tok_starts[b + 1];
                    let n_tok = end - start;
                    for i_local in 0..n_tok {
                        let i_tok = start + i_local;
                        let q_base = i_tok * (D_TOK * 3);
                        let ctx_row = &mut scratch.ctx_buf[i_tok * D_TOK..(i_tok + 1) * D_TOK];
                        for h in 0..ATTN_HEADS {
                            let off = h * D_HEAD;
                            let qi = &scratch.qkv_buf[q_base + off..q_base + off + D_HEAD];
                            let mut scores = [f32::NEG_INFINITY; MAX_TOKS_V4];
                            let mut max_s = f32::NEG_INFINITY;
                            for j_local in 0..n_tok {
                                let k_base = (start + j_local) * (D_TOK * 3) + D_TOK;
                                let kj = &scratch.qkv_buf[k_base + off..k_base + off + D_HEAD];
                                let sc = dot(qi, kj) * INV_SQRT_D_HEAD;
                                scores[j_local] = sc;
                                if sc > max_s {
                                    max_s = sc;
                                }
                            }
                            let mut sum_exp = 0.0f32;
                            let mut weights = [0.0f32; MAX_TOKS_V4];
                            for j_local in 0..n_tok {
                                let w = (scores[j_local] - max_s).exp();
                                weights[j_local] = w;
                                sum_exp += w;
                            }
                            let inv_sum = 1.0 / sum_exp;
                            for j_local in 0..n_tok {
                                let w = weights[j_local] * inv_sum;
                                let v_base = (start + j_local) * (D_TOK * 3) + D_TOK * 2;
                                let vj = &scratch.qkv_buf[v_base + off..v_base + off + D_HEAD];
                                for d in 0..D_HEAD {
                                    ctx_row[off + d] += w * vj[d];
                                }
                            }
                        }
                    }
                }

                layer.attn_o.forward_batch(
                    &scratch.ctx_buf[..total_toks * D_TOK],
                    &mut scratch.o_buf[..total_toks * D_TOK],
                    total_toks,
                );
                for i in 0..total_toks * D_TOK {
                    scratch.tok_buf[i] += scratch.o_buf[i];
                }

                for t in 0..total_toks {
                    let off = t * D_TOK;
                    layer.ffn_ln.forward(
                        &scratch.tok_buf[off..off + D_TOK],
                        &mut scratch.u_buf[off..off + D_TOK],
                    );
                }
                layer.ffn_fc1.forward_batch(
                    &scratch.u_buf[..total_toks * D_TOK],
                    &mut scratch.ffn_mid[..total_toks * FFN_DIM],
                    total_toks,
                );
                silu_in_place(&mut scratch.ffn_mid[..total_toks * FFN_DIM]);
                layer.ffn_fc2.forward_batch(
                    &scratch.ffn_mid[..total_toks * FFN_DIM],
                    &mut scratch.o_buf[..total_toks * D_TOK],
                    total_toks,
                );
                for i in 0..total_toks * D_TOK {
                    scratch.tok_buf[i] += scratch.o_buf[i];
                }
            }
        }

        // 6. Trunk Pooling + pack post-attention seat tokens for batched value heads.
        // Wire contract §3: [h_seat[0]*(1-is_afterstate), mean_active_seats, max_active_seats,
        //                    mean_active_mkt, max_active_mkt, unseen_mean, global_scalars].
        for b in 0..batch_size {
            let tok_start = scratch.sample_tok_starts[b];
            let s0 = scratch.sample_seat_starts[b];
            let s1 = scratch.sample_seat_starts[b + 1];
            let n_s = s1 - s0;
            let m0 = scratch.sample_mkt_starts[b];
            let m1 = scratch.sample_mkt_starts[b + 1];
            let n_m = m1 - m0;

            let ti = &mut scratch.trunk_in[b * TRUNK_IN_DIM..(b + 1) * TRUNK_IN_DIM];
            let hero_scale = 1.0 - obs[b].global_scalars[GLOB_IS_AFTERSTATE_IDX];

            if n_s > 0 {
                // Pack seat tokens contiguously for batched v_ws.
                scratch.seat_tok_pack[s0 * D_TOK..s1 * D_TOK]
                    .copy_from_slice(&scratch.tok_buf[tok_start * D_TOK..(tok_start + n_s) * D_TOK]);

                let seat0 = &scratch.tok_buf[tok_start * D_TOK..(tok_start + 1) * D_TOK];
                for d in 0..D_TOK {
                    ti[d] = seat0[d] * hero_scale;
                }

                let mut mean_s = [0.0f32; D_TOK];
                let mut max_s = [f32::NEG_INFINITY; D_TOK];
                for k in 0..n_s {
                    let src = (tok_start + k) * D_TOK;
                    let row = &scratch.tok_buf[src..src + D_TOK];
                    for d in 0..D_TOK {
                        let v = row[d];
                        mean_s[d] += v;
                        if v > max_s[d] {
                            max_s[d] = v;
                        }
                    }
                }
                let inv_s = 1.0 / (n_s as f32);
                for d in 0..D_TOK {
                    mean_s[d] *= inv_s;
                }
                ti[D_TOK..D_TOK * 2].copy_from_slice(&mean_s);
                ti[D_TOK * 2..D_TOK * 3].copy_from_slice(&max_s);
            } else {
                ti[0..D_TOK * 3].fill(0.0);
            }

            if n_m > 0 {
                let mut mean_m = [0.0f32; D_TOK];
                let mut max_m = [f32::NEG_INFINITY; D_TOK];
                for k in 0..n_m {
                    let src = (tok_start + n_s + k) * D_TOK;
                    let row = &scratch.tok_buf[src..src + D_TOK];
                    for d in 0..D_TOK {
                        let v = row[d];
                        mean_m[d] += v;
                        if v > max_m[d] {
                            max_m[d] = v;
                        }
                    }
                }
                let inv_m = 1.0 / (n_m as f32);
                for d in 0..D_TOK {
                    mean_m[d] *= inv_m;
                }
                ti[D_TOK * 3..D_TOK * 4].copy_from_slice(&mean_m);
                ti[D_TOK * 4..D_TOK * 5].copy_from_slice(&max_m);
            } else {
                ti[D_TOK * 3..D_TOK * 5].fill(0.0);
            }

            // Unseen Toon deck mean embedding [48] + global_scalars [48].
            let mut unseen_mean = [0.0f32; D_CARD];
            self.pool_card_mean(&obs[b].unseen_cards, &mut unseen_mean);
            ti[D_TOK * 5..D_TOK * 5 + D_CARD].copy_from_slice(&unseen_mean);
            ti[D_TOK * 5 + D_CARD..TRUNK_IN_DIM].copy_from_slice(&obs[b].global_scalars);
        }

        // 7. Trunk 416->256 + Single FiLM + 4x Pre-LN ResBlocks + Trunk LN.
        self.trunk_in_fc.forward_batch(
            &scratch.trunk_in[..batch_size * TRUNK_IN_DIM],
            &mut scratch.h_trunk[..batch_size * D_TRUNK],
            batch_size,
        );

        let mut cond = [0.0f32; MODE_DIM];
        let mut film_hid = [0.0f32; FILM_HID];
        let mut film_gb = [0.0f32; D_TRUNK * 2];
        for b in 0..batch_size {
            let g = &obs[b].global_scalars;
            for (i, &gi) in MODE_FILM_INDICES.iter().enumerate() {
                cond[i] = g[gi];
            }
            self.film_fc1.forward_one(&cond, &mut film_hid);
            silu_in_place(&mut film_hid);
            self.film_fc2.forward_one(&film_hid, &mut film_gb);

            let h_row = &mut scratch.h_trunk[b * D_TRUNK..(b + 1) * D_TRUNK];
            for d in 0..D_TRUNK {
                h_row[d] = (1.0 + film_gb[d]) * h_row[d] + film_gb[D_TRUNK + d];
            }
        }

        for blk in &self.res_blocks {
            for b in 0..batch_size {
                let off = b * D_TRUNK;
                blk.ln.forward(
                    &scratch.h_trunk[off..off + D_TRUNK],
                    &mut scratch.tmp_norm[off..off + D_TRUNK],
                );
            }
            blk.fc1.forward_batch(
                &scratch.tmp_norm[..batch_size * D_TRUNK],
                &mut scratch.tmp_mid[..batch_size * D_TRUNK],
                batch_size,
            );
            silu_in_place(&mut scratch.tmp_mid[..batch_size * D_TRUNK]);
            blk.fc2.forward_batch(
                &scratch.tmp_mid[..batch_size * D_TRUNK],
                &mut scratch.tmp_out[..batch_size * D_TRUNK],
                batch_size,
            );
            for i in 0..batch_size * D_TRUNK {
                scratch.h_trunk[i] += scratch.tmp_out[i];
            }
        }

        for b in 0..batch_size {
            let off = b * D_TRUNK;
            self.trunk_ln
                .forward_in_place(&mut scratch.h_trunk[off..off + D_TRUNK]);
        }

        (total_seats, total_mkt)
    }

    /// Sparse CardEmbed + PMA-1 seat encoder input (`5 * 48 + 32 = 272`).
    fn encode_seat_input(
        &self,
        seat_cards: &[u8],
        seat_scalars: &[f32],
        dst: &mut [f32],
    ) {
        debug_assert_eq!(dst.len(), SEAT_IN_DIM);
        // 0..48: owned_sum / 6.0
        // 48..96: owned_pma1 (1-query attention over unique owned cards using E_card[c] + count_emb[min(cnt,4)-1])
        let owned = &seat_cards[0..CARD_BINS_V4];
        let mut owned_sum = [0.0f32; D_CARD];
        let mut uniq_ids = [0usize; CARD_BINS_V4];
        let mut uniq_ci = [0usize; CARD_BINS_V4];
        let mut uniq_scores = [0.0f32; CARD_BINS_V4];
        let mut n_uniq = 0usize;
        let mut max_score = f32::NEG_INFINITY;

        for c in 0..CARD_BINS_V4 {
            let cnt = owned[c];
            if cnt == 0 {
                continue;
            }
            let cf = cnt as f32;
            let emb = &self.card_embed[c];
            for d in 0..D_CARD {
                owned_sum[d] += cf * emb[d];
            }
            let ci = (cnt as usize).min(4) - 1;
            let cemb = &self.count_emb[ci];
            let mut sc = 0.0f32;
            for d in 0..D_CARD {
                sc += self.pma_q[d] * (emb[d] + cemb[d]);
            }
            sc *= INV_SQRT_D_CARD;
            uniq_ids[n_uniq] = c;
            uniq_ci[n_uniq] = ci;
            uniq_scores[n_uniq] = sc;
            if sc > max_score {
                max_score = sc;
            }
            n_uniq += 1;
        }
        let inv6 = 1.0 / 6.0;
        for d in 0..D_CARD {
            dst[d] = owned_sum[d] * inv6;
        }

        let pma_dst = &mut dst[D_CARD..D_CARD * 2];
        pma_dst.fill(0.0);
        if n_uniq > 0 {
            let mut sum_exp = 0.0f32;
            for i in 0..n_uniq {
                let w = (uniq_scores[i] - max_score).exp();
                uniq_scores[i] = w;
                sum_exp += w;
            }
            let inv_sum = 1.0 / sum_exp;
            for i in 0..n_uniq {
                let w = uniq_scores[i] * inv_sum;
                let emb = &self.card_embed[uniq_ids[i]];
                let cemb = &self.count_emb[uniq_ci[i]];
                for d in 0..D_CARD {
                    pma_dst[d] += w * (emb[d] + cemb[d]);
                }
            }
        }

        // 96..144: undrawn_mean
        self.pool_card_mean(&seat_cards[CARD_BINS_V4..2 * CARD_BINS_V4], &mut dst[D_CARD * 2..D_CARD * 3]);
        // 144..192: dismissed_mean
        self.pool_card_mean(&seat_cards[2 * CARD_BINS_V4..3 * CARD_BINS_V4], &mut dst[D_CARD * 3..D_CARD * 4]);
        // 192..240: grid_face_up_mean
        self.pool_card_mean(&seat_cards[3 * CARD_BINS_V4..4 * CARD_BINS_V4], &mut dst[D_CARD * 4..D_CARD * 5]);
        // 240..272: seat_scalars[32]
        dst[D_CARD * 5..SEAT_IN_DIM].copy_from_slice(seat_scalars);
    }

    #[inline]
    fn pool_card_mean(&self, counts: &[u8], dst: &mut [f32]) {
        dst.fill(0.0);
        let mut total = 0u32;
        for c in 0..CARD_BINS_V4 {
            let cnt = counts[c];
            if cnt == 0 {
                continue;
            }
            total += cnt as u32;
            let cf = cnt as f32;
            let emb = &self.card_embed[c];
            for d in 0..D_CARD {
                dst[d] += cf * emb[d];
            }
        }
        if total > 0 {
            let inv = 1.0 / (total as f32);
            for v in dst.iter_mut() {
                *v *= inv;
            }
        }
    }

    /// Computes subphase-gated policy logits (`NUM_ACTIONS_V4 = 147`) for sample `b`.
    fn compute_policy_logits(
        &self,
        obs: &ObsV4,
        h_trunk: &[f32],
        tok_buf: &[f32],
        tok_start: usize,
        n_seats: usize,
        mkt_meta: &[(usize, usize)],
        mkt_start: usize,
        mkt_end: usize,
        out_logits: &mut [f32; NUM_ACTIONS_V4],
    ) {
        out_logits.fill(INACTIVE_LOGIT);

        // Decode active subphase from global_scalars[12..22] (default to 0=MarketAction if unset).
        let mut subphase = 0usize;
        let mut best_sp = 0.5f32;
        for sp in 0..NUM_SUBPHASES {
            let v = obs.global_scalars[GLOB_SUBPHASE_START + sp];
            if v > best_sp {
                best_sp = v;
                subphase = sp;
            }
        }

        let mkt_tok_base = tok_start + n_seats;
        match subphase {
            0 => {
                // MarketAction: market hire (0..7) + grid dismiss target (7..67) + pass (146).
                let mut q_vec = [0.0f32; D_TOK];
                self.q_mkt.forward_one(h_trunk, &mut q_vec);
                for (k, &(_, m)) in mkt_meta[mkt_start..mkt_end].iter().enumerate() {
                    let h_m = &tok_buf[(mkt_tok_base + k) * D_TOK..(mkt_tok_base + k + 1) * D_TOK];
                    out_logits[ACT_MKT_START + m] =
                        dot(&q_vec, h_m) * INV_SQRT_D_TOK + self.b_mkt[m];
                }
                self.fill_grid_target_logits(obs, h_trunk, out_logits);
                self.head_pass
                    .forward_one(h_trunk, &mut out_logits[ACT_PASS_V4..ACT_PASS_V4 + 1]);
            }
            1 => {
                // CrowHire: crow hire (0..7) + pass (146).
                let mut q_vec = [0.0f32; D_TOK];
                self.q_crow.forward_one(h_trunk, &mut q_vec);
                for (k, &(_, m)) in mkt_meta[mkt_start..mkt_end].iter().enumerate() {
                    let h_m = &tok_buf[(mkt_tok_base + k) * D_TOK..(mkt_tok_base + k + 1) * D_TOK];
                    out_logits[ACT_MKT_START + m] =
                        dot(&q_vec, h_m) * INV_SQRT_D_TOK + self.b_crow[m];
                }
                self.head_pass
                    .forward_one(h_trunk, &mut out_logits[ACT_PASS_V4..ACT_PASS_V4 + 1]);
            }
            2 | 5 | 6 | 9 => {
                // PantherDismiss, ButterflyDismiss, SkunkDismiss, AlligatorDismiss: grid target (7..67) + pass (146).
                self.fill_grid_target_logits(obs, h_trunk, out_logits);
                self.head_pass
                    .forward_one(h_trunk, &mut out_logits[ACT_PASS_V4..ACT_PASS_V4 + 1]);
            }
            3 => {
                // RaccoonPile: relative seat (136..136+N) + pass (146).
                let mut q_vec = [0.0f32; D_TOK];
                self.q_racc_pile.forward_one(h_trunk, &mut q_vec);
                for s in 0..n_seats {
                    let h_s = &tok_buf[(tok_start + s) * D_TOK..(tok_start + s + 1) * D_TOK];
                    out_logits[ACT_RACC_PILE_START + s] = dot(&q_vec, h_s) * INV_SQRT_D_TOK;
                }
                self.head_pass
                    .forward_one(h_trunk, &mut out_logits[ACT_PASS_V4..ACT_PASS_V4 + 1]);
            }
            4 => {
                // RaccoonCard: card-bilinear (67..127) + pass (146).
                let mut q_vec = [0.0f32; D_CARD];
                self.q_racc_card.forward_one(h_trunk, &mut q_vec);
                for c in 0..CARD_BINS_V4 {
                    out_logits[ACT_RACC_CARD_START + c] =
                        dot(&q_vec, &self.card_embed[c]) * INV_SQRT_D_CARD + self.b_racc_card[c];
                }
                self.head_pass
                    .forward_one(h_trunk, &mut out_logits[ACT_PASS_V4..ACT_PASS_V4 + 1]);
            }
            7 => {
                // HorseMarketCycle: keep (144) / discard (145).
                self.head_horse
                    .forward_one(h_trunk, &mut out_logits[ACT_HORSE_START..ACT_HORSE_START + 2]);
            }
            8 => {
                // PigPlacement: relative seat (127..127+N) + toon deck (135).
                let mut q_vec = [0.0f32; D_TOK];
                self.q_pig.forward_one(h_trunk, &mut q_vec);
                for s in 0..n_seats {
                    let h_s = &tok_buf[(tok_start + s) * D_TOK..(tok_start + s + 1) * D_TOK];
                    out_logits[ACT_PIG_START + s] = dot(&q_vec, h_s) * INV_SQRT_D_TOK;
                }
                self.head_pig_toon
                    .forward_one(h_trunk, &mut out_logits[ACT_PIG_TOON..ACT_PIG_TOON + 1]);
            }
            _ => {}
        }
    }

    #[inline]
    fn fill_grid_target_logits(
        &self,
        obs: &ObsV4,
        h_trunk: &[f32],
        out_logits: &mut [f32; NUM_ACTIONS_V4],
    ) {
        let mut q_grid = [0.0f32; D_CARD];
        self.q_grid.forward_one(h_trunk, &mut q_grid);
        let mut w_dis = [0.0f32; F_DISMISS_V4];
        self.w_dis.forward_one(h_trunk, &mut w_dis);
        for c in 0..CARD_BINS_V4 {
            out_logits[ACT_GRID_START + c] = dot(&q_grid, &self.card_embed[c]) * INV_SQRT_D_CARD
                + self.b_grid[c]
                + dot(&w_dis, &obs.obs_dismiss[c * F_DISMISS_V4..(c + 1) * F_DISMISS_V4]);
        }
    }

    // ========================================================================
    // Public Forward API
    // ========================================================================

    /// Batched forward pass returning subphase-gated policy logits (`[B, 147]`)
    /// and equivariant decision value probabilities `v_dec` (`[B, 8]`).
    pub fn forward_batch(
        &self,
        obs: &[ObsV4],
        scratch: &mut NnScratchV4,
        out_logits: &mut [[f32; NUM_ACTIONS_V4]],
        out_v_dec: &mut [[f32; MAX_PLAYERS]],
    ) {
        let batch_size = obs.len();
        assert_eq!(out_logits.len(), batch_size);
        assert_eq!(out_v_dec.len(), batch_size);
        if batch_size == 0 {
            return;
        }

        let (total_seats, _) = self.forward_backbone(obs, scratch);

        // Batched V_dec head: vc = v_dec_wc(h_trunk), vs = v_dec_ws(seat_tok_pack).
        self.v_dec_wc.forward_batch(
            &scratch.h_trunk[..batch_size * D_TRUNK],
            &mut scratch.vc_all[..batch_size * D_V],
            batch_size,
        );
        if total_seats > 0 {
            self.v_dec_ws.forward_batch(
                &scratch.seat_tok_pack[..total_seats * D_TOK],
                &mut scratch.vs_all[..total_seats * D_V],
                total_seats,
            );
        }

        let v_dec_w = &self.v_dec_out.weight;
        let v_dec_b = self.v_dec_out.bias.as_ref().map_or(0.0, |b| b[0]);

        for b in 0..batch_size {
            let s0 = scratch.sample_seat_starts[b];
            let s1 = scratch.sample_seat_starts[b + 1];
            let n_s = s1 - s0;
            let vc = &scratch.vc_all[b * D_V..(b + 1) * D_V];

            let mut v_logits = [f32::NEG_INFINITY; MAX_PLAYERS];
            for k in 0..n_s {
                let vs = &scratch.vs_all[(s0 + k) * D_V..(s0 + k + 1) * D_V];
                let mut acc = v_dec_b;
                for d in 0..D_V {
                    acc += v_dec_w[d] * silu(vs[d] + vc[d]);
                }
                v_logits[k] = acc;
            }
            masked_softmax_prefix(&v_logits, n_s, &mut out_v_dec[b]);

            let h_trunk = &scratch.h_trunk[b * D_TRUNK..(b + 1) * D_TRUNK];
            let tok_start = scratch.sample_tok_starts[b];
            let m0 = scratch.sample_mkt_starts[b];
            let m1 = scratch.sample_mkt_starts[b + 1];
            self.compute_policy_logits(
                &obs[b],
                h_trunk,
                &scratch.tok_buf,
                tok_start,
                n_s,
                &scratch.mkt_meta,
                m0,
                m1,
                &mut out_logits[b],
            );
        }
    }

    /// Batched `V_after` evaluation (`[B, 8]`), skipping all policy heads.
    /// Enforces exact §3 `V_after` canonical equivariance (zero `seat_order_emb` when
    /// `is_afterstate > 0.5 && final_flip_triggered > 0.5`, and `h_seat[0] * (1.0 - is_afterstate)`).
    pub fn forward_v_after_batch(
        &self,
        obs: &[ObsV4],
        scratch: &mut NnScratchV4,
        out_v_after: &mut [[f32; MAX_PLAYERS]],
    ) {
        let batch_size = obs.len();
        assert_eq!(out_v_after.len(), batch_size);
        if batch_size == 0 {
            return;
        }

        let (total_seats, _) = self.forward_backbone(obs, scratch);

        match &self.v_after_head {
            VAfterHeadV4::Standard { ws, wc, out } => {
                wc.forward_batch(
                    &scratch.h_trunk[..batch_size * D_TRUNK],
                    &mut scratch.vc_all[..batch_size * D_V],
                    batch_size,
                );
                if total_seats > 0 {
                    ws.forward_batch(
                        &scratch.seat_tok_pack[..total_seats * D_TOK],
                        &mut scratch.vs_all[..total_seats * D_V],
                        total_seats,
                    );
                }
                let w_out = &out.weight;
                let b_out = out.bias.as_ref().map_or(0.0, |b| b[0]);

                for b in 0..batch_size {
                    let s0 = scratch.sample_seat_starts[b];
                    let s1 = scratch.sample_seat_starts[b + 1];
                    let n_s = s1 - s0;
                    let vc = &scratch.vc_all[b * D_V..(b + 1) * D_V];

                    let mut v_logits = [f32::NEG_INFINITY; MAX_PLAYERS];
                    for k in 0..n_s {
                        let vs = &scratch.vs_all[(s0 + k) * D_V..(s0 + k + 1) * D_V];
                        let mut acc = b_out;
                        for d in 0..D_V {
                            acc += w_out[d] * silu(vs[d] + vc[d]);
                        }
                        v_logits[k] = acc;
                    }
                    masked_softmax_prefix(&v_logits, n_s, &mut out_v_after[b]);
                }
            }
            VAfterHeadV4::PmfMixture { ws, wc, pmf, res, pi } => {
                wc.forward_batch(
                    &scratch.h_trunk[..batch_size * D_TRUNK],
                    &mut scratch.vc_all[..batch_size * D_V],
                    batch_size,
                );
                pi.forward_batch(
                    &scratch.h_trunk[..batch_size * D_TRUNK],
                    &mut scratch.pi_all[..batch_size * V_AFTER_PMF_MODES],
                    batch_size,
                );
                if total_seats > 0 {
                    ws.forward_batch(
                        &scratch.seat_tok_pack[..total_seats * D_TOK],
                        &mut scratch.vs_all[..total_seats * D_V],
                        total_seats,
                    );
                    // Compute z = silu(vs + vc) per active seat.
                    for b in 0..batch_size {
                        let s0 = scratch.sample_seat_starts[b];
                        let s1 = scratch.sample_seat_starts[b + 1];
                        let vc = &scratch.vc_all[b * D_V..(b + 1) * D_V];
                        for idx in s0..s1 {
                            let vs = &scratch.vs_all[idx * D_V..(idx + 1) * D_V];
                            let z = &mut scratch.pmf_z_buf[idx * D_V..(idx + 1) * D_V];
                            for d in 0..D_V {
                                z[d] = silu(vs[d] + vc[d]);
                            }
                        }
                    }
                    pmf.forward_batch(
                        &scratch.pmf_z_buf[..total_seats * D_V],
                        &mut scratch.pmf_logits_all[..total_seats * V_AFTER_PMF_OUT],
                        total_seats,
                    );
                    res.forward_batch(
                        &scratch.pmf_z_buf[..total_seats * D_V],
                        &mut scratch.res_all[..total_seats],
                        total_seats,
                    );
                }

                for b in 0..batch_size {
                    let s0 = scratch.sample_seat_starts[b];
                    let s1 = scratch.sample_seat_starts[b + 1];
                    let n_s = s1 - s0;
                    if n_s == 0 {
                        out_v_after[b].fill(0.0);
                        continue;
                    }

                    // Mixture weights pi_m = softmax_3(pi_logits).
                    let mut pi_m = [0.0f32; V_AFTER_PMF_MODES];
                    pi_m.copy_from_slice(
                        &scratch.pi_all[b * V_AFTER_PMF_MODES..(b + 1) * V_AFTER_PMF_MODES],
                    );
                    softmax_in_place(&mut pi_m);

                    // Per-mode tie-splitting win probabilities marginalized by pi_m.
                    let mut p_dist = [0.0f32; MAX_PLAYERS];
                    let mut mode_pmfs = [[0.0f32; V_AFTER_PMF_BINS]; MAX_PLAYERS];
                    for m in 0..V_AFTER_PMF_MODES {
                        let m_off = m * V_AFTER_PMF_BINS;
                        for k in 0..n_s {
                            let base = (s0 + k) * V_AFTER_PMF_OUT + m_off;
                            mode_pmfs[k]
                                .copy_from_slice(&scratch.pmf_logits_all[base..base + V_AFTER_PMF_BINS]);
                            softmax_in_place(&mut mode_pmfs[k]);
                        }
                        let p_win_m = pmf_tie_split_win_probs(&mode_pmfs, n_s);
                        let w_m = pi_m[m];
                        for k in 0..n_s {
                            p_dist[k] += w_m * p_win_m[k];
                        }
                    }

                    // Final calibrated win probability: masked_softmax(ln(P_dist[s] + 1e-5) + r_s).
                    let mut v_logits = [f32::NEG_INFINITY; MAX_PLAYERS];
                    for k in 0..n_s {
                        v_logits[k] = (p_dist[k] + PMF_LOG_EPS).ln() + scratch.res_all[s0 + k];
                    }
                    masked_softmax_prefix(&v_logits, n_s, &mut out_v_after[b]);
                }
            }
        }
    }

    /// Single-sample forward pass returning `(logits, v_dec)`.
    #[inline]
    pub fn forward(
        &self,
        obs: &ObsV4,
        scratch: &mut NnScratchV4,
    ) -> ([f32; NUM_ACTIONS_V4], [f32; MAX_PLAYERS]) {
        let mut logits = [[0.0f32; NUM_ACTIONS_V4]; 1];
        let mut v_dec = [[0.0f32; MAX_PLAYERS]; 1];
        self.forward_batch(core::slice::from_ref(obs), scratch, &mut logits, &mut v_dec);
        (logits[0], v_dec[0])
    }

    /// Single-sample `V_after` forward pass (skips policy heads).
    #[inline]
    pub fn forward_v_after(&self, obs: &ObsV4, scratch: &mut NnScratchV4) -> [f32; MAX_PLAYERS] {
        let mut v_after = [[0.0f32; MAX_PLAYERS]; 1];
        self.forward_v_after_batch(core::slice::from_ref(obs), scratch, &mut v_after);
        v_after[0]
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_obs(seed: u64, n_seats: u8, n_mkt: usize, afterstate: bool, final_flip: bool) -> ObsV4 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut seat_cards = [0u8; MAX_PLAYERS * 4 * CARD_BINS_V4];
        let mut seat_scalars = [0.0f32; MAX_PLAYERS * F_SEAT_SCALARS_V4];
        let n = (n_seats as usize).min(MAX_PLAYERS);

        for s in 0..n {
            for ch in 0..4 {
                for _ in 0..5 {
                    let c = (rng.next_u64() as usize) % CARD_BINS_V4;
                    let idx = (s * 4 + ch) * CARD_BINS_V4 + c;
                    seat_cards[idx] = seat_cards[idx].saturating_add(1).min(4);
                }
            }
            for d in 0..F_SEAT_SCALARS_V4 {
                seat_scalars[s * F_SEAT_SCALARS_V4 + d] = next_uniform_sym(&mut rng) * 0.5;
            }
            seat_scalars[s * F_SEAT_SCALARS_V4] = if afterstate { 0.0 } else { if s == 0 { 1.0 } else { 0.0 } };
        }

        let mut mkt_cards = [EMPTY_CARD_ID_V4 as u8; MARKET_SLOTS_V4];
        let mut mkt_mask = [0u8; MARKET_SLOTS_V4];
        let mut mkt_scalars = [0.0f32; MARKET_SLOTS_V4 * F_MKT_SCALARS_V4];
        for m in 0..n_mkt.min(MARKET_SLOTS_V4) {
            mkt_cards[m] = ((rng.next_u64() as usize) % CARD_BINS_V4) as u8;
            mkt_mask[m] = 1;
            for d in 0..F_MKT_SCALARS_V4 {
                mkt_scalars[m * F_MKT_SCALARS_V4 + d] = next_uniform_sym(&mut rng) * 0.5;
            }
        }

        let mut unseen_cards = [0u8; CARD_BINS_V4];
        for c in 0..CARD_BINS_V4 {
            unseen_cards[c] = (rng.next_u64() % 3) as u8;
        }

        let mut global_scalars = [0.0f32; F_GLOBAL_SCALARS_V4];
        global_scalars[0] = 0.6;
        global_scalars[3] = 1.0; // combined
        global_scalars[4] = 1.0; // include_pig
        global_scalars[5] = (n_mkt as f32) / 7.0;
        global_scalars[GLOB_FINAL_FLIP_IDX] = if final_flip { 1.0 } else { 0.0 };
        global_scalars[GLOB_IS_AFTERSTATE_IDX] = if afterstate { 1.0 } else { 0.0 };
        global_scalars[8] = if n == 2 { 1.0 } else { 0.0 };
        global_scalars[9] = 0.4;
        global_scalars[10] = 1.0 / (n as f32);
        global_scalars[11] = (n as f32) / 8.0;
        if !afterstate {
            global_scalars[GLOB_SUBPHASE_START] = 1.0; // MarketAction
        }

        let mut obs_dismiss = [0.0f32; CARD_BINS_V4 * F_DISMISS_V4];
        if !afterstate {
            for c in 0..10 {
                for d in 0..F_DISMISS_V4 {
                    obs_dismiss[c * F_DISMISS_V4 + d] = next_uniform_sym(&mut rng) * 0.3;
                }
            }
        }

        ObsV4 {
            seat_cards,
            seat_scalars,
            mkt_cards,
            mkt_mask,
            mkt_scalars,
            unseen_cards,
            global_scalars,
            obs_dismiss,
            active_seats: n_seats,
        }
    }

    #[test]
    fn ftn4_param_counts_and_serialization_validation() {
        for (variant, expected_params) in [
            (FTN4_ARCH_STANDARD, FTN4_EXPECTED_PARAMS_V0),
            (FTN4_ARCH_PMF_MIXTURE, FTN4_EXPECTED_PARAMS_V1),
        ] {
            let net = PolicyValueNetV4::new_deterministic(2027 + variant as u64, variant).unwrap();
            assert_eq!(net.arch_variant(), variant);
            assert_eq!(net.param_count(), expected_params);

            let bytes = net.to_bytes();
            assert_eq!(&bytes[0..4], &FTN4_MAGIC);
            assert_eq!(bytes.len(), FTN4_HEADER_BYTES + expected_params * 2);

            // Valid round-trip with CRC-32 check.
            let loaded = PolicyValueNetV4::from_bytes(&bytes).expect("FTN4 load must succeed");
            assert_eq!(loaded.arch_variant(), variant);
            assert_eq!(loaded.param_count(), expected_params);
            assert_eq!(loaded.to_bytes(), bytes, "FTN4 f16 round-trip must be idempotent");

            // CRC-32 = 0 skips CRC check.
            let mut no_crc = bytes.clone();
            no_crc[60..64].copy_from_slice(&0u32.to_le_bytes());
            assert!(PolicyValueNetV4::from_bytes(&no_crc).is_ok());

            // Corrupted payload must fail CRC check.
            let mut bad_crc = bytes.clone();
            bad_crc[FTN4_HEADER_BYTES] ^= 0xFF;
            assert!(PolicyValueNetV4::from_bytes(&bad_crc).is_err());

            // Bad magic must fail.
            let mut bad_magic = bytes.clone();
            bad_magic[3] = b'3';
            assert!(PolicyValueNetV4::from_bytes(&bad_magic).is_err());

            // Truncated buffer must fail.
            assert!(PolicyValueNetV4::from_bytes(&bytes[..bytes.len() - 2]).is_err());
        }

        // Unsupported arch_variant must fail.
        let net0 = PolicyValueNetV4::new_deterministic(1, FTN4_ARCH_STANDARD).unwrap();
        let mut bad_var = net0.to_bytes();
        bad_var[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(PolicyValueNetV4::from_bytes(&bad_var).is_err());
    }

    #[test]
    fn ftn4_batch_vs_single_and_valid_distributions() {
        let obs_list = [
            make_synthetic_obs(101, 2, 5, false, false),
            make_synthetic_obs(102, 3, 5, false, false),
            make_synthetic_obs(103, 4, 7, false, false),
            make_synthetic_obs(104, 4, 7, true, true),
        ];

        for variant in [FTN4_ARCH_STANDARD, FTN4_ARCH_PMF_MIXTURE] {
            let net = PolicyValueNetV4::new_deterministic(77 + variant as u64, variant).unwrap();
            let bytes = net.to_bytes();
            let loaded = PolicyValueNetV4::from_bytes(&bytes).unwrap();
            let mut scratch = NnScratchV4::new(8);

            let mut b_logits = [[0.0f32; NUM_ACTIONS_V4]; 4];
            let mut b_v_dec = [[0.0f32; MAX_PLAYERS]; 4];
            let mut b_v_after = [[0.0f32; MAX_PLAYERS]; 4];

            loaded.forward_batch(&obs_list, &mut scratch, &mut b_logits, &mut b_v_dec);
            loaded.forward_v_after_batch(&obs_list, &mut scratch, &mut b_v_after);

            for i in 0..4 {
                let (s_logits, s_v_dec) = loaded.forward(&obs_list[i], &mut scratch);
                let s_v_after = loaded.forward_v_after(&obs_list[i], &mut scratch);

                let n = obs_list[i].active_seats as usize;
                let sum_dec: f32 = b_v_dec[i].iter().sum();
                let sum_after: f32 = b_v_after[i].iter().sum();
                assert!((sum_dec - 1.0).abs() < 1e-5, "v_dec sum={sum_dec}");
                assert!((sum_after - 1.0).abs() < 1e-5, "v_after sum={sum_after}");
                for k in 0..n {
                    assert!(b_v_dec[i][k].is_finite() && b_v_dec[i][k] >= 0.0);
                    assert!(b_v_after[i][k].is_finite() && b_v_after[i][k] >= 0.0);
                    assert!(
                        (b_v_dec[i][k] - s_v_dec[k]).abs() < 1e-5,
                        "B=4 vs B=1 v_dec diff at i={i}, k={k}"
                    );
                    assert!(
                        (b_v_after[i][k] - s_v_after[k]).abs() < 1e-5,
                        "B=4 vs B=1 v_after diff at i={i}, k={k}"
                    );
                }
                for k in n..MAX_PLAYERS {
                    assert_eq!(b_v_dec[i][k], 0.0);
                    assert_eq!(b_v_after[i][k], 0.0);
                }
                for a in 0..NUM_ACTIONS_V4 {
                    assert!(b_logits[i][a].is_finite());
                    assert!(
                        (b_logits[i][a] - s_logits[a]).abs() < 1e-5,
                        "B=4 vs B=1 logit diff at i={i}, a={a}"
                    );
                }
            }
        }
    }

    #[test]
    fn ftn4_v_after_exact_permutation_equivariance() {
        // When is_afterstate=1.0 and final_flip_triggered=1.0, seat_order_emb is suppressed
        // and h_seat[0]*(1 - is_afterstate) == 0, so V_after MUST be strictly equivariant
        // under any permutation of the active seats for both arch_variant 0 and 1.
        let base_obs = make_synthetic_obs(9001, 4, 7, true, true);
        let perm = [2usize, 0, 3, 1]; // new seat p gets old seat perm[p]

        let mut perm_obs = base_obs.clone();
        for p in 0..4 {
            let dst_c = p * 4 * CARD_BINS_V4;
            let src_c = perm[p] * 4 * CARD_BINS_V4;
            perm_obs.seat_cards[dst_c..dst_c + 4 * CARD_BINS_V4]
                .copy_from_slice(&base_obs.seat_cards[src_c..src_c + 4 * CARD_BINS_V4]);
            let dst_s = p * F_SEAT_SCALARS_V4;
            let src_s = perm[p] * F_SEAT_SCALARS_V4;
            perm_obs.seat_scalars[dst_s..dst_s + F_SEAT_SCALARS_V4]
                .copy_from_slice(&base_obs.seat_scalars[src_s..src_s + F_SEAT_SCALARS_V4]);
        }

        for variant in [FTN4_ARCH_STANDARD, FTN4_ARCH_PMF_MIXTURE] {
            let net = PolicyValueNetV4::new_deterministic(555 + variant as u64, variant).unwrap();
            let mut scratch = NnScratchV4::new(4);

            let v_base = net.forward_v_after(&base_obs, &mut scratch);
            let v_perm = net.forward_v_after(&perm_obs, &mut scratch);

            for p in 0..4 {
                let diff = (v_perm[p] - v_base[perm[p]]).abs();
                assert!(
                    diff < 1e-5,
                    "V_after permutation equivariance failed (variant={variant}, p={p}): v_perm={} vs v_base[{}]={}",
                    v_perm[p],
                    perm[p],
                    v_base[perm[p]]
                );
            }
        }
    }

    #[test]
    fn ftn4_pmf_tie_split_dp_exactness() {
        // 1. Identical distributions across N seats -> exact 1/N each.
        let mut uniform = [[0.0f32; V_AFTER_PMF_BINS]; MAX_PLAYERS];
        for s in 0..4 {
            for b in 0..V_AFTER_PMF_BINS {
                uniform[s][b] = 1.0 / (V_AFTER_PMF_BINS as f32);
            }
        }
        for n in 2..=4 {
            let p = pmf_tie_split_win_probs(&uniform, n);
            for s in 0..n {
                assert!((p[s] - 1.0 / (n as f32)).abs() < 1e-6);
            }
            assert!((p[..n].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        }

        // 2. Exact point-mass 2-way tie beating a 3rd player: [0.5, 0.5, 0.0].
        let mut point = [[0.0f32; V_AFTER_PMF_BINS]; MAX_PLAYERS];
        point[0][15] = 1.0;
        point[1][15] = 1.0;
        point[2][10] = 1.0;
        let p = pmf_tie_split_win_probs(&point, 3);
        assert!((p[0] - 0.5).abs() < 1e-6);
        assert!((p[1] - 0.5).abs() < 1e-6);
        assert!(p[2].abs() < 1e-6);

        // 3. Exact 3-way tie at bin 0 (tests F[s][0] == 0 edge case): [1/3, 1/3, 1/3].
        let mut tie0 = [[0.0f32; V_AFTER_PMF_BINS]; MAX_PLAYERS];
        tie0[0][0] = 1.0;
        tie0[1][0] = 1.0;
        tie0[2][0] = 1.0;
        let p0 = pmf_tie_split_win_probs(&tie0, 3);
        for s in 0..3 {
            assert!((p0[s] - 1.0 / 3.0).abs() < 1e-6);
        }
    }
}

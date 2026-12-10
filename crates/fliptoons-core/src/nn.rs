use crate::rl::{
    RlSubphase, ACT_GRID_TARGET_START, ACT_HORSE_KEEP, ACT_MARKET_START, ACT_PASS, ACT_PIG_START,
    ACT_PIG_TOON_DECK, ACT_RACCOON_CARD_START, ACT_RACCOON_PILE_START, CARD_BINS, F_GLOBAL, F_SEAT,
    MARKET_SLOT_FEATURES, NUM_ACTIONS,
};
use crate::rng::Xoshiro256PlusPlus;
use crate::state::{MARKET_SLOTS, MAX_PLAYERS};

// ============================================================================
// v2 Constants (FTN2 — preserved unchanged for 100% backward compatibility)
// ============================================================================

pub const D_SEAT: usize = 64;
pub const ATTN_HEADS: usize = 2;
pub const HEAD_DIM: usize = D_SEAT / ATTN_HEADS;
pub const D_TRUNK: usize = 192;
pub const D_V: usize = 64;
pub const TRUNK_IN: usize = D_SEAT * 3 + F_GLOBAL;

pub const WEIGHT_MAGIC: [u8; 4] = *b"FTN2";
pub const WEIGHT_VERSION: u32 = 1;
pub const WEIGHT_HEADER_BYTES: usize = 32;

// ============================================================================
// v3-Slot64 Constants (FTN3 — exact match to .scratch/v3-contract.md)
// ============================================================================

pub const WEIGHT_MAGIC_V3: [u8; 4] = *b"FTN3";
pub const V3_D_TOK: usize = 64;
pub const V3_ATTN_HEADS: usize = 4;
pub const V3_HEAD_DIM: usize = V3_D_TOK / V3_ATTN_HEADS; // 16
pub const V3_FFN_DIM: usize = 128;
pub const V3_ATTN_LAYERS: usize = 2;
pub const V3_D_TRUNK: usize = 256;
pub const V3_RES_BLOCKS: usize = 3;
pub const V3_D_V: usize = 64;
pub const V3_GLOBAL_SCALARS: usize = F_GLOBAL - MARKET_SLOTS * MARKET_SLOT_FEATURES; // 89
pub const V3_TRUNK_IN: usize = V3_D_TOK * 5 + V3_GLOBAL_SCALARS; // 409
pub const V3_NUM_TOKENS: usize = MAX_PLAYERS + MARKET_SLOTS; // 13
pub const V3_EXPECTED_PARAMS: usize = 694_090;

const LN_EPS: f32 = 1e-5;
const INACTIVE_LOGIT: f32 = -1.0e9;
const V3_INV_SQRT_D: f32 = 1.0 / 8.0; // 1 / sqrt(64)

#[derive(Clone, Debug)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `[out_dim, in_dim]`.
    pub weight: Vec<f32>,
    /// Optional bias `[out_dim]`.
    pub bias: Option<Vec<f32>>,
}

impl Linear {
    pub fn param_count(&self) -> usize {
        self.weight.len() + self.bias.as_ref().map_or(0, |b| b.len())
    }

    #[inline]
    pub fn forward(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        for o in 0..self.out_dim {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.bias.as_ref().map_or(0.0, |b| b[o]);
            let mut i = 0;
            // 4-way unrolled dot product auto-vectorizes cleanly on x86_64 and wasm32 SIMD128.
            let n4 = self.in_dim & !3;
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            while i < n4 {
                s0 += row[i] * input[i];
                s1 += row[i + 1] * input[i + 1];
                s2 += row[i + 2] * input[i + 2];
                s3 += row[i + 3] * input[i + 3];
                i += 4;
            }
            acc += (s0 + s1) + (s2 + s3);
            while i < self.in_dim {
                acc += row[i] * input[i];
                i += 1;
            }
            output[o] = acc;
        }
    }

    /// 4-sample tiled batched matrix multiply (`inputs: [B, in_dim]`, `outputs: [B, out_dim]`).
    /// Keeps each weight row hot in L1/SIMD registers across 4 samples while matching `forward()` bit-for-bit.
    pub fn forward_batch_tiled(&self, inputs: &[f32], outputs: &mut [f32], batch_size: usize) {
        debug_assert_eq!(inputs.len(), batch_size * self.in_dim);
        debug_assert_eq!(outputs.len(), batch_size * self.out_dim);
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

                let mut s00 = 0.0f32; let mut s01 = 0.0f32; let mut s02 = 0.0f32; let mut s03 = 0.0f32;
                let mut s10 = 0.0f32; let mut s11 = 0.0f32; let mut s12 = 0.0f32; let mut s13 = 0.0f32;
                let mut s20 = 0.0f32; let mut s21 = 0.0f32; let mut s22 = 0.0f32; let mut s23 = 0.0f32;
                let mut s30 = 0.0f32; let mut s31 = 0.0f32; let mut s32 = 0.0f32; let mut s33 = 0.0f32;

                let mut i = 0;
                while i < n4 {
                    let w0 = row[i];
                    let w1 = row[i + 1];
                    let w2 = row[i + 2];
                    let w3 = row[i + 3];
                    s00 += w0 * x0[i]; s01 += w1 * x0[i + 1]; s02 += w2 * x0[i + 2]; s03 += w3 * x0[i + 3];
                    s10 += w0 * x1[i]; s11 += w1 * x1[i + 1]; s12 += w2 * x1[i + 2]; s13 += w3 * x1[i + 3];
                    s20 += w0 * x2[i]; s21 += w1 * x2[i + 1]; s22 += w2 * x2[i + 2]; s23 += w3 * x2[i + 3];
                    s30 += w0 * x3[i]; s31 += w1 * x3[i + 1]; s32 += w2 * x3[i + 2]; s33 += w3 * x3[i + 3];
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
                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                let mut s3 = 0.0f32;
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

    fn init_xavier(rng: &mut Xoshiro256PlusPlus, in_dim: usize, out_dim: usize, has_bias: bool) -> Self {
        let limit = (6.0f32 / ((in_dim + out_dim) as f32)).sqrt();
        let mut weight = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            let u = ((rng.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            weight.push((u * 2.0 - 1.0) * limit);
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
}

#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub dim: usize,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

impl LayerNorm {
    pub fn param_count(&self) -> usize {
        self.gamma.len() + self.beta.len()
    }

    pub fn ones_zeros(dim: usize) -> Self {
        Self {
            dim,
            gamma: vec![1.0f32; dim],
            beta: vec![0.0f32; dim],
        }
    }

    #[inline]
    pub fn forward_in_place(&self, x: &mut [f32]) {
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
    pub fn forward(&self, input: &[f32], output: &mut [f32]) {
        output.copy_from_slice(input);
        self.forward_in_place(output);
    }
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

#[derive(Clone, Debug)]
pub struct ResBlock {
    pub ln: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
}

impl ResBlock {
    pub fn param_count(&self) -> usize {
        self.ln.param_count() + self.fc1.param_count() + self.fc2.param_count()
    }
}

#[derive(Clone, Debug)]
pub struct AttnFfnLayer {
    pub attn_ln: LayerNorm,
    pub attn_qkv: Linear,
    pub attn_o: Linear,
    pub ffn_ln: LayerNorm,
    pub ffn_fc1: Linear,
    pub ffn_fc2: Linear,
}

impl AttnFfnLayer {
    pub fn param_count(&self) -> usize {
        self.attn_ln.param_count()
            + self.attn_qkv.param_count()
            + self.attn_o.param_count()
            + self.ffn_ln.param_count()
            + self.ffn_fc1.param_count()
            + self.ffn_fc2.param_count()
    }
}

struct F16Reader<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> F16Reader<'a> {
    fn read_vec(&mut self, len: usize) -> Result<Vec<f32>, String> {
        let byte_len = len * 2;
        if self.cursor + byte_len > self.bytes.len() {
            return Err("unexpected EOF while unpacking f16 weights".into());
        }
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            let bits = u16::from_le_bytes([self.bytes[self.cursor], self.bytes[self.cursor + 1]]);
            v.push(f16_bits_to_f32(bits));
            self.cursor += 2;
        }
        Ok(v)
    }

    fn read_linear(&mut self, in_dim: usize, out_dim: usize, has_bias: bool) -> Result<Linear, String> {
        let weight = self.read_vec(out_dim * in_dim)?;
        let bias = if has_bias {
            Some(self.read_vec(out_dim)?)
        } else {
            None
        };
        Ok(Linear { in_dim, out_dim, weight, bias })
    }

    fn read_ln(&mut self, dim: usize) -> Result<LayerNorm, String> {
        let gamma = self.read_vec(dim)?;
        let beta = self.read_vec(dim)?;
        Ok(LayerNorm { dim, gamma, beta })
    }
}

#[inline]
fn write_f16_slice(buf: &mut Vec<u8>, xs: &[f32]) {
    for &v in xs {
        buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
}

#[inline]
fn write_f16_linear(buf: &mut Vec<u8>, l: &Linear) {
    write_f16_slice(buf, &l.weight);
    if let Some(b) = &l.bias {
        write_f16_slice(buf, b);
    }
}

#[inline]
fn write_f16_ln(buf: &mut Vec<u8>, ln: &LayerNorm) {
    write_f16_slice(buf, &ln.gamma);
    write_f16_slice(buf, &ln.beta);
}

#[inline]
fn masked_softmax_8(logits: &[f32; MAX_PLAYERS], seat_mask: &[bool], active_count: usize, out: &mut [f32]) {
    out.fill(0.0);
    if active_count == 0 {
        return;
    }
    let mut v_max = f32::NEG_INFINITY;
    for k in 0..MAX_PLAYERS {
        if seat_mask[k] && logits[k] > v_max {
            v_max = logits[k];
        }
    }
    let mut sum_exp = 0.0f32;
    for k in 0..MAX_PLAYERS {
        if seat_mask[k] {
            let e = (logits[k] - v_max).exp();
            out[k] = e;
            sum_exp += e;
        }
    }
    let inv_sum = 1.0 / sum_exp;
    for k in 0..MAX_PLAYERS {
        if seat_mask[k] {
            out[k] *= inv_sum;
        }
    }
}

// ============================================================================
// Unified PolicyValueNet Enum (Auto-detects FTN2 vs FTN3)
// ============================================================================

/// Pure-Rust Policy-Value Neural Network supporting both `FTN2` (v2) and `FTN3` (v3-Slot64).
#[derive(Clone, Debug)]
pub enum PolicyValueNet {
    V2(PolicyValueNetV2),
    V3(PolicyValueNetV3),
}

impl PolicyValueNet {
    /// Deterministic Xavier initialization for v2 (`FTN2`, 326,090 params).
    pub fn new_deterministic(seed: u64) -> Self {
        Self::V2(PolicyValueNetV2::new_deterministic(seed))
    }

    /// Deterministic Xavier initialization for v3-Slot64 (`FTN3`, 694,090 params).
    pub fn new_v3_deterministic(seed: u64) -> Self {
        Self::V3(PolicyValueNetV3::new_deterministic(seed))
    }

    #[inline]
    pub fn is_v3(&self) -> bool {
        matches!(self, Self::V3(_))
    }

    pub fn param_count(&self) -> usize {
        match self {
            Self::V2(n) => n.param_count(),
            Self::V3(n) => n.param_count(),
        }
    }

    pub fn to_f16_bytes(&self) -> Vec<u8> {
        match self {
            Self::V2(n) => n.to_f16_bytes(),
            Self::V3(n) => n.to_f16_bytes(),
        }
    }

    /// Loads versioned little-endian `.bin` `f16` weights, auto-detecting `FTN2` vs `FTN3`.
    pub fn from_f16_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < WEIGHT_HEADER_BYTES {
            return Err("weight buffer shorter than 32-byte header".into());
        }
        if bytes[0..4] == WEIGHT_MAGIC {
            Ok(Self::V2(PolicyValueNetV2::from_f16_bytes(bytes)?))
        } else if bytes[0..4] == WEIGHT_MAGIC_V3 {
            Ok(Self::V3(PolicyValueNetV3::from_f16_bytes(bytes)?))
        } else {
            Err("invalid weight magic (expected FTN2 or FTN3)".into())
        }
    }

    /// Single-sample forward pass returning policy `logits` and decision value `v_dec`.
    pub fn forward_one(
        &self,
        x_seat: &[[f32; F_SEAT]; MAX_PLAYERS],
        x_global: &[f32; F_GLOBAL],
        seat_mask: &[bool; MAX_PLAYERS],
        subphase: RlSubphase,
        out_logits: &mut [f32; NUM_ACTIONS],
        out_v_vec: &mut [f32; MAX_PLAYERS],
    ) {
        match self {
            Self::V2(n) => n.forward_one(x_seat, x_global, seat_mask, subphase, out_logits, out_v_vec),
            Self::V3(n) => {
                let mut v_after_unused = [0.0f32; MAX_PLAYERS];
                n.forward_one_full(
                    x_seat,
                    x_global,
                    seat_mask,
                    subphase,
                    out_logits,
                    out_v_vec,
                    &mut v_after_unused,
                );
            }
        }
    }

    /// Single-sample forward pass returning policy `logits`, `v_dec`, and `v_after`.
    /// On `FTN2`, `out_v_after` equals `out_v_dec`.
    pub fn forward_one_with_v_after(
        &self,
        x_seat: &[[f32; F_SEAT]; MAX_PLAYERS],
        x_global: &[f32; F_GLOBAL],
        seat_mask: &[bool; MAX_PLAYERS],
        subphase: RlSubphase,
        out_logits: &mut [f32; NUM_ACTIONS],
        out_v_dec: &mut [f32; MAX_PLAYERS],
        out_v_after: &mut [f32; MAX_PLAYERS],
    ) {
        match self {
            Self::V2(n) => {
                n.forward_one(x_seat, x_global, seat_mask, subphase, out_logits, out_v_dec);
                *out_v_after = *out_v_dec;
            }
            Self::V3(n) => {
                n.forward_one_full(
                    x_seat,
                    x_global,
                    seat_mask,
                    subphase,
                    out_logits,
                    out_v_dec,
                    out_v_after,
                );
            }
        }
    }

    /// Evaluates the pre-flip afterstate value head `v_after` (skips policy heads on `FTN3`).
    /// On `FTN2`, falls back to `v_dec` for compatibility.
    pub fn forward_v_after(
        &self,
        x_seat: &[[f32; F_SEAT]; MAX_PLAYERS],
        x_global: &[f32; F_GLOBAL],
        seat_mask: &[bool; MAX_PLAYERS],
    ) -> [f32; MAX_PLAYERS] {
        match self {
            Self::V2(n) => {
                let mut logits = [0.0f32; NUM_ACTIONS];
                let mut v_vec = [0.0f32; MAX_PLAYERS];
                n.forward_one(x_seat, x_global, seat_mask, RlSubphase::MarketAction, &mut logits, &mut v_vec);
                v_vec
            }
            Self::V3(n) => n.forward_v_after(x_seat, x_global, seat_mask),
        }
    }

    /// Batched `v_after` evaluation (`B >= 1`, skips policy heads on `FTN3`).
    pub fn forward_v_after_batch(
        &self,
        x_seat: &[f32],
        x_global: &[f32],
        seat_mask: &[bool],
        batch_size: usize,
        out_v_after: &mut [f32],
    ) {
        match self {
            Self::V2(n) => {
                let subs = vec![RlSubphase::MarketAction; batch_size];
                let mut logits = vec![0.0f32; batch_size * NUM_ACTIONS];
                n.forward_batch(x_seat, x_global, seat_mask, &subs, batch_size, &mut logits, out_v_after);
            }
            Self::V3(n) => n.forward_v_after_batch(x_seat, x_global, seat_mask, batch_size, out_v_after),
        }
    }

    /// Batched forward pass (`B >= 1`) returning policy `logits` and `v_dec`.
    pub fn forward_batch(
        &self,
        x_seat: &[f32],
        x_global: &[f32],
        seat_mask: &[bool],
        subphases: &[RlSubphase],
        batch_size: usize,
        out_logits: &mut [f32],
        out_v_vec: &mut [f32],
    ) {
        match self {
            Self::V2(n) => {
                n.forward_batch(x_seat, x_global, seat_mask, subphases, batch_size, out_logits, out_v_vec);
            }
            Self::V3(n) => {
                let mut v_after_unused = vec![0.0f32; batch_size * MAX_PLAYERS];
                n.forward_batch_full(
                    x_seat,
                    x_global,
                    seat_mask,
                    subphases,
                    batch_size,
                    out_logits,
                    out_v_vec,
                    &mut v_after_unused,
                );
            }
        }
    }

    /// Batched forward pass (`B >= 1`) returning policy `logits`, `v_dec`, and `v_after`.
    /// On `FTN2`, `out_v_after` copies `out_v_dec`.
    pub fn forward_batch_with_v_after(
        &self,
        x_seat: &[f32],
        x_global: &[f32],
        seat_mask: &[bool],
        subphases: &[RlSubphase],
        batch_size: usize,
        out_logits: &mut [f32],
        out_v_dec: &mut [f32],
        out_v_after: &mut [f32],
    ) {
        match self {
            Self::V2(n) => {
                n.forward_batch(x_seat, x_global, seat_mask, subphases, batch_size, out_logits, out_v_dec);
                out_v_after.copy_from_slice(out_v_dec);
            }
            Self::V3(n) => {
                n.forward_batch_full(
                    x_seat,
                    x_global,
                    seat_mask,
                    subphases,
                    batch_size,
                    out_logits,
                    out_v_dec,
                    out_v_after,
                );
            }
        }
    }
}

// ============================================================================
// PolicyValueNetV2 (FTN2 — unchanged)
// ============================================================================

/// Pure-Rust v2 Policy-Value Neural Network (~326k params, ~652 KB f16, ~1.30 MB f32 RAM).
#[derive(Clone, Debug)]
pub struct PolicyValueNetV2 {
    // SeatEncoder
    pub seat_fc1: Linear,
    pub seat_ln1: LayerNorm,
    pub seat_fc2: Linear,
    pub seat_ln2: LayerNorm,

    // SeatSelfAttn (1 Pre-LN 2-head Attention, QKV+O only, no FFN)
    pub attn_ln: LayerNorm,
    pub attn_qkv: Linear,
    pub attn_o: Linear,

    // Trunk (ResMLP: in_proj + 2 two-layer Pre-LN ResBlocks + final_ln)
    pub trunk_in: Linear,
    pub res_blocks: [ResBlock; 2],
    pub trunk_ln: LayerNorm,

    // Factorized V_vec Head
    pub v_ws: Linear,
    pub v_wc: Linear,
    pub v_out: Linear,

    // Subphase-gated Policy Heads
    pub head_market_hire: Linear,
    pub head_crow_hire: Linear,
    pub head_grid_target: Linear,
    pub head_raccoon_card: Linear,
    pub q_pig: Linear,
    pub head_pig_toon: Linear,
    pub q_raccoon_pile: Linear,
    pub head_horse: Linear,
    pub head_pass: Linear,
}

impl PolicyValueNetV2 {
    /// Deterministic Xavier initialization (useful for unit tests and cold-start checks).
    pub fn new_deterministic(seed: u64) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        Self {
            seat_fc1: Linear::init_xavier(&mut rng, F_SEAT, D_SEAT, true),
            seat_ln1: LayerNorm::ones_zeros(D_SEAT),
            seat_fc2: Linear::init_xavier(&mut rng, D_SEAT, D_SEAT, true),
            seat_ln2: LayerNorm::ones_zeros(D_SEAT),

            attn_ln: LayerNorm::ones_zeros(D_SEAT),
            attn_qkv: Linear::init_xavier(&mut rng, D_SEAT, D_SEAT * 3, true),
            attn_o: Linear::init_xavier(&mut rng, D_SEAT, D_SEAT, true),

            trunk_in: Linear::init_xavier(&mut rng, TRUNK_IN, D_TRUNK, true),
            res_blocks: [
                ResBlock {
                    ln: LayerNorm::ones_zeros(D_TRUNK),
                    fc1: Linear::init_xavier(&mut rng, D_TRUNK, D_TRUNK, true),
                    fc2: Linear::init_xavier(&mut rng, D_TRUNK, D_TRUNK, true),
                },
                ResBlock {
                    ln: LayerNorm::ones_zeros(D_TRUNK),
                    fc1: Linear::init_xavier(&mut rng, D_TRUNK, D_TRUNK, true),
                    fc2: Linear::init_xavier(&mut rng, D_TRUNK, D_TRUNK, true),
                },
            ],
            trunk_ln: LayerNorm::ones_zeros(D_TRUNK),

            v_ws: Linear::init_xavier(&mut rng, D_SEAT, D_V, false),
            v_wc: Linear::init_xavier(&mut rng, D_TRUNK, D_V, true),
            v_out: Linear::init_xavier(&mut rng, D_V, 1, false),

            head_market_hire: Linear::init_xavier(&mut rng, D_TRUNK, MARKET_SLOTS, true),
            head_crow_hire: Linear::init_xavier(&mut rng, D_TRUNK, MARKET_SLOTS, true),
            head_grid_target: Linear::init_xavier(&mut rng, D_TRUNK, CARD_BINS, true),
            head_raccoon_card: Linear::init_xavier(&mut rng, D_TRUNK, CARD_BINS, true),
            q_pig: Linear::init_xavier(&mut rng, D_TRUNK, D_SEAT, true),
            head_pig_toon: Linear::init_xavier(&mut rng, D_TRUNK, 1, true),
            q_raccoon_pile: Linear::init_xavier(&mut rng, D_TRUNK, D_SEAT, true),
            head_horse: Linear::init_xavier(&mut rng, D_TRUNK, 2, true),
            head_pass: Linear::init_xavier(&mut rng, D_TRUNK, 1, true),
        }
    }

    pub fn param_count(&self) -> usize {
        self.seat_fc1.param_count()
            + self.seat_ln1.param_count()
            + self.seat_fc2.param_count()
            + self.seat_ln2.param_count()
            + self.attn_ln.param_count()
            + self.attn_qkv.param_count()
            + self.attn_o.param_count()
            + self.trunk_in.param_count()
            + self.res_blocks[0].param_count()
            + self.res_blocks[1].param_count()
            + self.trunk_ln.param_count()
            + self.v_ws.param_count()
            + self.v_wc.param_count()
            + self.v_out.param_count()
            + self.head_market_hire.param_count()
            + self.head_crow_hire.param_count()
            + self.head_grid_target.param_count()
            + self.head_raccoon_card.param_count()
            + self.q_pig.param_count()
            + self.head_pig_toon.param_count()
            + self.q_raccoon_pile.param_count()
            + self.head_horse.param_count()
            + self.head_pass.param_count()
    }

    /// Single-sample forward pass.
    pub fn forward_one(
        &self,
        x_seat: &[[f32; F_SEAT]; MAX_PLAYERS],
        x_global: &[f32; F_GLOBAL],
        seat_mask: &[bool; MAX_PLAYERS],
        subphase: RlSubphase,
        out_logits: &mut [f32; NUM_ACTIONS],
        out_v_vec: &mut [f32; MAX_PLAYERS],
    ) {
        // 1. SeatEncoder (shared across active seats)
        let mut e_enc = [[0.0f32; D_SEAT]; MAX_PLAYERS];
        let mut active_count = 0usize;
        for k in 0..MAX_PLAYERS {
            if !seat_mask[k] {
                continue;
            }
            active_count += 1;
            let mut h = [0.0f32; D_SEAT];
            self.seat_fc1.forward(&x_seat[k], &mut h);
            self.seat_ln1.forward_in_place(&mut h);
            silu_in_place(&mut h);
            self.seat_fc2.forward(&h, &mut e_enc[k]);
            self.seat_ln2.forward_in_place(&mut e_enc[k]);
            silu_in_place(&mut e_enc[k]);
        }

        // 2. SeatSelfAttn (Pre-LN, 2-head, QKV+O, residual)
        let mut q = [[0.0f32; D_SEAT]; MAX_PLAYERS];
        let mut k_mat = [[0.0f32; D_SEAT]; MAX_PLAYERS];
        let mut v_mat = [[0.0f32; D_SEAT]; MAX_PLAYERS];
        for s in 0..MAX_PLAYERS {
            if !seat_mask[s] {
                continue;
            }
            let mut normed = [0.0f32; D_SEAT];
            self.attn_ln.forward(&e_enc[s], &mut normed);
            let mut qkv = [0.0f32; D_SEAT * 3];
            self.attn_qkv.forward(&normed, &mut qkv);
            q[s].copy_from_slice(&qkv[0..D_SEAT]);
            k_mat[s].copy_from_slice(&qkv[D_SEAT..D_SEAT * 2]);
            v_mat[s].copy_from_slice(&qkv[D_SEAT * 2..D_SEAT * 3]);
        }

        let attn_scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let mut e_seat = [[0.0f32; D_SEAT]; MAX_PLAYERS];
        for i in 0..MAX_PLAYERS {
            if !seat_mask[i] {
                continue;
            }
            let mut ctx = [0.0f32; D_SEAT];
            for h_idx in 0..ATTN_HEADS {
                let off = h_idx * HEAD_DIM;
                let qi = &q[i][off..off + HEAD_DIM];
                let mut scores = [f32::NEG_INFINITY; MAX_PLAYERS];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..MAX_PLAYERS {
                    if !seat_mask[j] {
                        continue;
                    }
                    let sc = dot(qi, &k_mat[j][off..off + HEAD_DIM]) * attn_scale;
                    scores[j] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_exp = 0.0f32;
                let mut weights = [0.0f32; MAX_PLAYERS];
                for j in 0..MAX_PLAYERS {
                    if seat_mask[j] {
                        let w = (scores[j] - max_s).exp();
                        weights[j] = w;
                        sum_exp += w;
                    }
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                for j in 0..MAX_PLAYERS {
                    if seat_mask[j] {
                        let w = weights[j] * inv_sum;
                        let vj = &v_mat[j][off..off + HEAD_DIM];
                        for d in 0..HEAD_DIM {
                            ctx[off + d] += w * vj[d];
                        }
                    }
                }
            }
            let mut proj = [0.0f32; D_SEAT];
            self.attn_o.forward(&ctx, &mut proj);
            for d in 0..D_SEAT {
                e_seat[i][d] = e_enc[i][d] + proj[d];
            }
        }

        // 3. Opponent pooling & Trunk ResMLP
        let mut max_opp = [f32::NEG_INFINITY; D_SEAT];
        let mut mean_opp = [0.0f32; D_SEAT];
        let mut opp_count = 0usize;
        for k in 1..MAX_PLAYERS {
            if !seat_mask[k] {
                continue;
            }
            opp_count += 1;
            for d in 0..D_SEAT {
                let v = e_seat[k][d];
                if v > max_opp[d] {
                    max_opp[d] = v;
                }
                mean_opp[d] += v;
            }
        }
        if opp_count > 0 {
            let inv_opp = 1.0 / (opp_count as f32);
            for d in 0..D_SEAT {
                mean_opp[d] *= inv_opp;
            }
        } else {
            max_opp.fill(0.0);
        }

        let mut trunk_input = [0.0f32; TRUNK_IN];
        trunk_input[0..D_SEAT].copy_from_slice(&e_seat[0]);
        trunk_input[D_SEAT..D_SEAT + F_GLOBAL].copy_from_slice(x_global);
        trunk_input[D_SEAT + F_GLOBAL..D_SEAT * 2 + F_GLOBAL].copy_from_slice(&max_opp);
        trunk_input[D_SEAT * 2 + F_GLOBAL..TRUNK_IN].copy_from_slice(&mean_opp);

        let mut h_ctx = [0.0f32; D_TRUNK];
        self.trunk_in.forward(&trunk_input, &mut h_ctx);

        let mut tmp_norm = [0.0f32; D_TRUNK];
        let mut tmp_mid = [0.0f32; D_TRUNK];
        let mut tmp_out = [0.0f32; D_TRUNK];
        for blk in &self.res_blocks {
            blk.ln.forward(&h_ctx, &mut tmp_norm);
            blk.fc1.forward(&tmp_norm, &mut tmp_mid);
            silu_in_place(&mut tmp_mid);
            blk.fc2.forward(&tmp_mid, &mut tmp_out);
            for d in 0..D_TRUNK {
                h_ctx[d] += tmp_out[d];
            }
        }
        self.trunk_ln.forward_in_place(&mut h_ctx);

        // 4. Factorized V_vec Head (W_c h_ctx computed once)
        let mut vc = [0.0f32; D_V];
        self.v_wc.forward(&h_ctx, &mut vc);
        let mut v_logits = [f32::NEG_INFINITY; MAX_PLAYERS];
        let mut vs = [0.0f32; D_V];
        for k in 0..MAX_PLAYERS {
            if !seat_mask[k] {
                continue;
            }
            self.v_ws.forward(&e_seat[k], &mut vs);
            for d in 0..D_V {
                vs[d] = silu(vs[d] + vc[d]);
            }
            v_logits[k] = dot(&self.v_out.weight, &vs);
        }
        masked_softmax_8(&v_logits, seat_mask, active_count, out_v_vec);

        // 5. Subphase-gated Policy Heads (only active head(s) execute)
        out_logits.fill(INACTIVE_LOGIT);
        let bilinear_scale = 1.0f32 / (D_SEAT as f32).sqrt();
        match subphase {
            RlSubphase::MarketAction => {
                self.head_market_hire
                    .forward(&h_ctx, &mut out_logits[ACT_MARKET_START..ACT_MARKET_START + MARKET_SLOTS]);
                self.head_grid_target
                    .forward(&h_ctx, &mut out_logits[ACT_GRID_TARGET_START..ACT_GRID_TARGET_START + CARD_BINS]);
                self.head_pass
                    .forward(&h_ctx, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::CrowHire => {
                self.head_crow_hire
                    .forward(&h_ctx, &mut out_logits[ACT_MARKET_START..ACT_MARKET_START + MARKET_SLOTS]);
                self.head_pass
                    .forward(&h_ctx, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::PantherDismiss
            | RlSubphase::SkunkDismiss
            | RlSubphase::ButterflyDismiss => {
                self.head_grid_target
                    .forward(&h_ctx, &mut out_logits[ACT_GRID_TARGET_START..ACT_GRID_TARGET_START + CARD_BINS]);
                self.head_pass
                    .forward(&h_ctx, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::AlligatorDismiss => {
                self.head_grid_target
                    .forward(&h_ctx, &mut out_logits[ACT_GRID_TARGET_START..ACT_GRID_TARGET_START + CARD_BINS]);
            }
            RlSubphase::RaccoonPile => {
                let mut q_vec = [0.0f32; D_SEAT];
                self.q_raccoon_pile.forward(&h_ctx, &mut q_vec);
                for k in 0..MAX_PLAYERS {
                    if seat_mask[k] {
                        out_logits[ACT_RACCOON_PILE_START + k] = dot(&q_vec, &e_seat[k]) * bilinear_scale;
                    }
                }
                self.head_pass
                    .forward(&h_ctx, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::RaccoonCard => {
                self.head_raccoon_card
                    .forward(&h_ctx, &mut out_logits[ACT_RACCOON_CARD_START..ACT_RACCOON_CARD_START + CARD_BINS]);
                self.head_pass
                    .forward(&h_ctx, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::HorseMarketCycle => {
                self.head_horse
                    .forward(&h_ctx, &mut out_logits[ACT_HORSE_KEEP..ACT_HORSE_KEEP + 2]);
            }
            RlSubphase::PigPlacement => {
                let mut q_vec = [0.0f32; D_SEAT];
                self.q_pig.forward(&h_ctx, &mut q_vec);
                for k in 0..MAX_PLAYERS {
                    if seat_mask[k] {
                        out_logits[ACT_PIG_START + k] = dot(&q_vec, &e_seat[k]) * bilinear_scale;
                    }
                }
                self.head_pig_toon
                    .forward(&h_ctx, &mut out_logits[ACT_PIG_TOON_DECK..ACT_PIG_TOON_DECK + 1]);
            }
        }
    }

    /// Batched forward pass (`B >= 1`) over contiguous flattened buffers.
    pub fn forward_batch(
        &self,
        x_seat: &[f32],
        x_global: &[f32],
        seat_mask: &[bool],
        subphases: &[RlSubphase],
        batch_size: usize,
        out_logits: &mut [f32],
        out_v_vec: &mut [f32],
    ) {
        assert_eq!(x_seat.len(), batch_size * MAX_PLAYERS * F_SEAT);
        assert_eq!(x_global.len(), batch_size * F_GLOBAL);
        assert_eq!(seat_mask.len(), batch_size * MAX_PLAYERS);
        assert_eq!(subphases.len(), batch_size);
        assert_eq!(out_logits.len(), batch_size * NUM_ACTIONS);
        assert_eq!(out_v_vec.len(), batch_size * MAX_PLAYERS);

        if batch_size == 0 {
            return;
        }
        if batch_size == 1 {
            let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
            for k in 0..MAX_PLAYERS {
                let off = k * F_SEAT;
                xs[k].copy_from_slice(&x_seat[off..off + F_SEAT]);
            }
            let mut xg = [0.0f32; F_GLOBAL];
            xg.copy_from_slice(x_global);
            let mut sm = [false; MAX_PLAYERS];
            sm.copy_from_slice(seat_mask);
            let mut logits = [0.0f32; NUM_ACTIONS];
            let mut v_vec = [0.0f32; MAX_PLAYERS];
            self.forward_one(&xs, &xg, &sm, subphases[0], &mut logits, &mut v_vec);
            out_logits.copy_from_slice(&logits);
            out_v_vec.copy_from_slice(&v_vec);
            return;
        }

        // 1-2. Per-sample SeatEncoder + SeatSelfAttn + Opponent pooling -> assemble batched trunk_in.
        let mut all_e_seat = vec![[[0.0f32; D_SEAT]; MAX_PLAYERS]; batch_size];
        let mut active_counts = vec![0usize; batch_size];
        let mut trunk_inputs = vec![0.0f32; batch_size * TRUNK_IN];
        let attn_scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

        for b in 0..batch_size {
            let sm = &seat_mask[b * MAX_PLAYERS..(b + 1) * MAX_PLAYERS];
            let mut e_enc = [[0.0f32; D_SEAT]; MAX_PLAYERS];
            let mut active_count = 0usize;
            for k in 0..MAX_PLAYERS {
                if !sm[k] {
                    continue;
                }
                active_count += 1;
                let off = (b * MAX_PLAYERS + k) * F_SEAT;
                let mut h = [0.0f32; D_SEAT];
                self.seat_fc1.forward(&x_seat[off..off + F_SEAT], &mut h);
                self.seat_ln1.forward_in_place(&mut h);
                silu_in_place(&mut h);
                self.seat_fc2.forward(&h, &mut e_enc[k]);
                self.seat_ln2.forward_in_place(&mut e_enc[k]);
                silu_in_place(&mut e_enc[k]);
            }
            active_counts[b] = active_count;

            let mut q = [[0.0f32; D_SEAT]; MAX_PLAYERS];
            let mut k_mat = [[0.0f32; D_SEAT]; MAX_PLAYERS];
            let mut v_mat = [[0.0f32; D_SEAT]; MAX_PLAYERS];
            for s in 0..MAX_PLAYERS {
                if !sm[s] {
                    continue;
                }
                let mut normed = [0.0f32; D_SEAT];
                self.attn_ln.forward(&e_enc[s], &mut normed);
                let mut qkv = [0.0f32; D_SEAT * 3];
                self.attn_qkv.forward(&normed, &mut qkv);
                q[s].copy_from_slice(&qkv[0..D_SEAT]);
                k_mat[s].copy_from_slice(&qkv[D_SEAT..D_SEAT * 2]);
                v_mat[s].copy_from_slice(&qkv[D_SEAT * 2..D_SEAT * 3]);
            }

            let e_seat = &mut all_e_seat[b];
            for i in 0..MAX_PLAYERS {
                if !sm[i] {
                    continue;
                }
                let mut ctx = [0.0f32; D_SEAT];
                for h_idx in 0..ATTN_HEADS {
                    let off = h_idx * HEAD_DIM;
                    let qi = &q[i][off..off + HEAD_DIM];
                    let mut scores = [f32::NEG_INFINITY; MAX_PLAYERS];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..MAX_PLAYERS {
                        if !sm[j] {
                            continue;
                        }
                        let sc = dot(qi, &k_mat[j][off..off + HEAD_DIM]) * attn_scale;
                        scores[j] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    let mut weights = [0.0f32; MAX_PLAYERS];
                    for j in 0..MAX_PLAYERS {
                        if sm[j] {
                            let w = (scores[j] - max_s).exp();
                            weights[j] = w;
                            sum_exp += w;
                        }
                    }
                    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                    for j in 0..MAX_PLAYERS {
                        if sm[j] {
                            let w = weights[j] * inv_sum;
                            let vj = &v_mat[j][off..off + HEAD_DIM];
                            for d in 0..HEAD_DIM {
                                ctx[off + d] += w * vj[d];
                            }
                        }
                    }
                }
                let mut proj = [0.0f32; D_SEAT];
                self.attn_o.forward(&ctx, &mut proj);
                for d in 0..D_SEAT {
                    e_seat[i][d] = e_enc[i][d] + proj[d];
                }
            }

            let mut max_opp = [f32::NEG_INFINITY; D_SEAT];
            let mut mean_opp = [0.0f32; D_SEAT];
            let mut opp_count = 0usize;
            for k in 1..MAX_PLAYERS {
                if !sm[k] {
                    continue;
                }
                opp_count += 1;
                for d in 0..D_SEAT {
                    let v = e_seat[k][d];
                    if v > max_opp[d] {
                        max_opp[d] = v;
                    }
                    mean_opp[d] += v;
                }
            }
            if opp_count > 0 {
                let inv_opp = 1.0 / (opp_count as f32);
                for d in 0..D_SEAT {
                    mean_opp[d] *= inv_opp;
                }
            } else {
                max_opp.fill(0.0);
            }

            let ti = &mut trunk_inputs[b * TRUNK_IN..(b + 1) * TRUNK_IN];
            ti[0..D_SEAT].copy_from_slice(&e_seat[0]);
            ti[D_SEAT..D_SEAT + F_GLOBAL]
                .copy_from_slice(&x_global[b * F_GLOBAL..(b + 1) * F_GLOBAL]);
            ti[D_SEAT + F_GLOBAL..D_SEAT * 2 + F_GLOBAL].copy_from_slice(&max_opp);
            ti[D_SEAT * 2 + F_GLOBAL..TRUNK_IN].copy_from_slice(&mean_opp);
        }

        // 3. Cross-rollout batched Trunk ResMLP GEMMs.
        let mut h_ctx_all = vec![0.0f32; batch_size * D_TRUNK];
        self.trunk_in.forward_batch_tiled(&trunk_inputs, &mut h_ctx_all, batch_size);

        let mut tmp_norm = vec![0.0f32; batch_size * D_TRUNK];
        let mut tmp_mid = vec![0.0f32; batch_size * D_TRUNK];
        let mut tmp_out = vec![0.0f32; batch_size * D_TRUNK];
        for blk in &self.res_blocks {
            for b in 0..batch_size {
                let off = b * D_TRUNK;
                blk.ln.forward(&h_ctx_all[off..off + D_TRUNK], &mut tmp_norm[off..off + D_TRUNK]);
            }
            blk.fc1.forward_batch_tiled(&tmp_norm, &mut tmp_mid, batch_size);
            silu_in_place(&mut tmp_mid);
            blk.fc2.forward_batch_tiled(&tmp_mid, &mut tmp_out, batch_size);
            for i in 0..(batch_size * D_TRUNK) {
                h_ctx_all[i] += tmp_out[i];
            }
        }
        for b in 0..batch_size {
            let off = b * D_TRUNK;
            self.trunk_ln.forward_in_place(&mut h_ctx_all[off..off + D_TRUNK]);
        }

        // 4-5. Dispatch each h_ctx to V_vec head and its active subphase policy head.
        let bilinear_scale = 1.0f32 / (D_SEAT as f32).sqrt();
        for b in 0..batch_size {
            let h_ctx = &h_ctx_all[b * D_TRUNK..(b + 1) * D_TRUNK];
            let sm = &seat_mask[b * MAX_PLAYERS..(b + 1) * MAX_PLAYERS];
            let e_seat = &all_e_seat[b];

            let mut vc = [0.0f32; D_V];
            self.v_wc.forward(h_ctx, &mut vc);
            let mut v_logits = [f32::NEG_INFINITY; MAX_PLAYERS];
            let mut vs = [0.0f32; D_V];
            for k in 0..MAX_PLAYERS {
                if !sm[k] {
                    continue;
                }
                self.v_ws.forward(&e_seat[k], &mut vs);
                for d in 0..D_V {
                    vs[d] = silu(vs[d] + vc[d]);
                }
                v_logits[k] = dot(&self.v_out.weight, &vs);
            }
            let v_out = &mut out_v_vec[b * MAX_PLAYERS..(b + 1) * MAX_PLAYERS];
            masked_softmax_8(&v_logits, sm, active_counts[b], v_out);

            let logits = &mut out_logits[b * NUM_ACTIONS..(b + 1) * NUM_ACTIONS];
            logits.fill(INACTIVE_LOGIT);
            match subphases[b] {
                RlSubphase::MarketAction => {
                    self.head_market_hire
                        .forward(h_ctx, &mut logits[ACT_MARKET_START..ACT_MARKET_START + MARKET_SLOTS]);
                    self.head_grid_target
                        .forward(h_ctx, &mut logits[ACT_GRID_TARGET_START..ACT_GRID_TARGET_START + CARD_BINS]);
                    self.head_pass
                        .forward(h_ctx, &mut logits[ACT_PASS..ACT_PASS + 1]);
                }
                RlSubphase::CrowHire => {
                    self.head_crow_hire
                        .forward(h_ctx, &mut logits[ACT_MARKET_START..ACT_MARKET_START + MARKET_SLOTS]);
                    self.head_pass
                        .forward(h_ctx, &mut logits[ACT_PASS..ACT_PASS + 1]);
                }
                RlSubphase::PantherDismiss
                | RlSubphase::SkunkDismiss
                | RlSubphase::ButterflyDismiss => {
                    self.head_grid_target
                        .forward(h_ctx, &mut logits[ACT_GRID_TARGET_START..ACT_GRID_TARGET_START + CARD_BINS]);
                    self.head_pass
                        .forward(h_ctx, &mut logits[ACT_PASS..ACT_PASS + 1]);
                }
                RlSubphase::AlligatorDismiss => {
                    self.head_grid_target
                        .forward(h_ctx, &mut logits[ACT_GRID_TARGET_START..ACT_GRID_TARGET_START + CARD_BINS]);
                }
                RlSubphase::RaccoonPile => {
                    let mut q_vec = [0.0f32; D_SEAT];
                    self.q_raccoon_pile.forward(h_ctx, &mut q_vec);
                    for k in 0..MAX_PLAYERS {
                        if sm[k] {
                            logits[ACT_RACCOON_PILE_START + k] = dot(&q_vec, &e_seat[k]) * bilinear_scale;
                        }
                    }
                    self.head_pass
                        .forward(h_ctx, &mut logits[ACT_PASS..ACT_PASS + 1]);
                }
                RlSubphase::RaccoonCard => {
                    self.head_raccoon_card
                        .forward(h_ctx, &mut logits[ACT_RACCOON_CARD_START..ACT_RACCOON_CARD_START + CARD_BINS]);
                    self.head_pass
                        .forward(h_ctx, &mut logits[ACT_PASS..ACT_PASS + 1]);
                }
                RlSubphase::HorseMarketCycle => {
                    self.head_horse
                        .forward(h_ctx, &mut logits[ACT_HORSE_KEEP..ACT_HORSE_KEEP + 2]);
                }
                RlSubphase::PigPlacement => {
                    let mut q_vec = [0.0f32; D_SEAT];
                    self.q_pig.forward(h_ctx, &mut q_vec);
                    for k in 0..MAX_PLAYERS {
                        if sm[k] {
                            logits[ACT_PIG_START + k] = dot(&q_vec, &e_seat[k]) * bilinear_scale;
                        }
                    }
                    self.head_pig_toon
                        .forward(h_ctx, &mut logits[ACT_PIG_TOON_DECK..ACT_PIG_TOON_DECK + 1]);
                }
            }
        }
    }

    /// Serializes weights to versioned little-endian `.bin` `f16` format (`FTN2`).
    pub fn to_f16_bytes(&self) -> Vec<u8> {
        let num_params = self.param_count();
        let mut out = Vec::with_capacity(WEIGHT_HEADER_BYTES + num_params * 2);
        out.extend_from_slice(&WEIGHT_MAGIC);
        out.extend_from_slice(&WEIGHT_VERSION.to_le_bytes());
        out.extend_from_slice(&(F_SEAT as u32).to_le_bytes());
        out.extend_from_slice(&(F_GLOBAL as u32).to_le_bytes());
        out.extend_from_slice(&(D_SEAT as u32).to_le_bytes());
        out.extend_from_slice(&(D_TRUNK as u32).to_le_bytes());
        out.extend_from_slice(&(NUM_ACTIONS as u32).to_le_bytes());
        out.extend_from_slice(&(num_params as u32).to_le_bytes());

        write_f16_linear(&mut out, &self.seat_fc1);
        write_f16_ln(&mut out, &self.seat_ln1);
        write_f16_linear(&mut out, &self.seat_fc2);
        write_f16_ln(&mut out, &self.seat_ln2);
        write_f16_ln(&mut out, &self.attn_ln);
        write_f16_linear(&mut out, &self.attn_qkv);
        write_f16_linear(&mut out, &self.attn_o);
        write_f16_linear(&mut out, &self.trunk_in);
        for blk in &self.res_blocks {
            write_f16_ln(&mut out, &blk.ln);
            write_f16_linear(&mut out, &blk.fc1);
            write_f16_linear(&mut out, &blk.fc2);
        }
        write_f16_ln(&mut out, &self.trunk_ln);
        write_f16_linear(&mut out, &self.v_ws);
        write_f16_linear(&mut out, &self.v_wc);
        write_f16_linear(&mut out, &self.v_out);
        write_f16_linear(&mut out, &self.head_market_hire);
        write_f16_linear(&mut out, &self.head_crow_hire);
        write_f16_linear(&mut out, &self.head_grid_target);
        write_f16_linear(&mut out, &self.head_raccoon_card);
        write_f16_linear(&mut out, &self.q_pig);
        write_f16_linear(&mut out, &self.head_pig_toon);
        write_f16_linear(&mut out, &self.q_raccoon_pile);
        write_f16_linear(&mut out, &self.head_horse);
        write_f16_linear(&mut out, &self.head_pass);

        debug_assert_eq!(out.len(), WEIGHT_HEADER_BYTES + num_params * 2);
        out
    }

    /// Loads versioned little-endian `.bin` `f16` weights (`FTN2`) and unpacks once to `f32`.
    pub fn from_f16_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < WEIGHT_HEADER_BYTES {
            return Err("weight buffer shorter than 32-byte header".into());
        }
        if bytes[0..4] != WEIGHT_MAGIC {
            return Err("invalid weight magic (expected FTN2)".into());
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let version = read_u32(4);
        let f_seat = read_u32(8) as usize;
        let f_global = read_u32(12) as usize;
        let d_seat = read_u32(16) as usize;
        let d_trunk = read_u32(20) as usize;
        let num_actions = read_u32(24) as usize;
        let num_params = read_u32(28) as usize;

        if version != WEIGHT_VERSION {
            return Err(format!("unsupported weight version {version}"));
        }
        if f_seat != F_SEAT
            || f_global != F_GLOBAL
            || d_seat != D_SEAT
            || d_trunk != D_TRUNK
            || num_actions != NUM_ACTIONS
        {
            return Err(format!(
                "dimension mismatch: got ({f_seat},{f_global},{d_seat},{d_trunk},{num_actions}), expected ({F_SEAT},{F_GLOBAL},{D_SEAT},{D_TRUNK},{NUM_ACTIONS})"
            ));
        }
        let expected_bytes = WEIGHT_HEADER_BYTES + num_params * 2;
        if bytes.len() != expected_bytes {
            return Err(format!(
                "byte length mismatch: got {}, expected {expected_bytes}",
                bytes.len()
            ));
        }

        let mut r = F16Reader { bytes, cursor: WEIGHT_HEADER_BYTES };
        let seat_fc1 = r.read_linear(F_SEAT, D_SEAT, true)?;
        let seat_ln1 = r.read_ln(D_SEAT)?;
        let seat_fc2 = r.read_linear(D_SEAT, D_SEAT, true)?;
        let seat_ln2 = r.read_ln(D_SEAT)?;
        let attn_ln = r.read_ln(D_SEAT)?;
        let attn_qkv = r.read_linear(D_SEAT, D_SEAT * 3, true)?;
        let attn_o = r.read_linear(D_SEAT, D_SEAT, true)?;
        let trunk_in = r.read_linear(TRUNK_IN, D_TRUNK, true)?;
        let res0 = ResBlock {
            ln: r.read_ln(D_TRUNK)?,
            fc1: r.read_linear(D_TRUNK, D_TRUNK, true)?,
            fc2: r.read_linear(D_TRUNK, D_TRUNK, true)?,
        };
        let res1 = ResBlock {
            ln: r.read_ln(D_TRUNK)?,
            fc1: r.read_linear(D_TRUNK, D_TRUNK, true)?,
            fc2: r.read_linear(D_TRUNK, D_TRUNK, true)?,
        };
        let trunk_ln = r.read_ln(D_TRUNK)?;
        let v_ws = r.read_linear(D_SEAT, D_V, false)?;
        let v_wc = r.read_linear(D_TRUNK, D_V, true)?;
        let v_out = r.read_linear(D_V, 1, false)?;
        let head_market_hire = r.read_linear(D_TRUNK, MARKET_SLOTS, true)?;
        let head_crow_hire = r.read_linear(D_TRUNK, MARKET_SLOTS, true)?;
        let head_grid_target = r.read_linear(D_TRUNK, CARD_BINS, true)?;
        let head_raccoon_card = r.read_linear(D_TRUNK, CARD_BINS, true)?;
        let q_pig = r.read_linear(D_TRUNK, D_SEAT, true)?;
        let head_pig_toon = r.read_linear(D_TRUNK, 1, true)?;
        let q_raccoon_pile = r.read_linear(D_TRUNK, D_SEAT, true)?;
        let head_horse = r.read_linear(D_TRUNK, 2, true)?;
        let head_pass = r.read_linear(D_TRUNK, 1, true)?;

        if r.cursor != bytes.len() {
            return Err(format!(
                "trailing bytes after weight unpack: consumed {}, total {}",
                r.cursor,
                bytes.len()
            ));
        }

        let net = Self {
            seat_fc1,
            seat_ln1,
            seat_fc2,
            seat_ln2,
            attn_ln,
            attn_qkv,
            attn_o,
            trunk_in,
            res_blocks: [res0, res1],
            trunk_ln,
            v_ws,
            v_wc,
            v_out,
            head_market_hire,
            head_crow_hire,
            head_grid_target,
            head_raccoon_card,
            q_pig,
            head_pig_toon,
            q_raccoon_pile,
            head_horse,
            head_pass,
        };
        if net.param_count() != num_params {
            return Err(format!(
                "param_count mismatch: header={num_params}, actual={}",
                net.param_count()
            ));
        }
        Ok(net)
    }
}

// ============================================================================
// PolicyValueNetV3 (FTN3 — v3-Slot64, 694,090 params)
// ============================================================================

/// Pure-Rust v3-Slot64 Policy-Value Neural Network (694,090 params, ~1.39 MB f16).
#[derive(Clone, Debug)]
pub struct PolicyValueNetV3 {
    // 1. SeatEncoder
    pub seat_fc1: Linear,
    pub seat_ln1: LayerNorm,
    pub seat_fc2: Linear,
    pub seat_ln2: LayerNorm,
    pub seat_order_emb: [[f32; V3_D_TOK]; MAX_PLAYERS],

    // 2. MarketSlotEncoder
    pub mkt_fc1: Linear,
    pub mkt_ln1: LayerNorm,
    pub mkt_fc2: Linear,
    pub mkt_ln2: LayerNorm,
    pub mkt_slot_emb: [[f32; V3_D_TOK]; MARKET_SLOTS],

    // 3. Joint Seat-Market Attention (2 Pre-LN 4-head layers + FFN)
    pub attn_layers: [AttnFfnLayer; V3_ATTN_LAYERS],

    // 4. Trunk ResMLP (409 -> 256 + 3 Pre-LN ResBlocks + final_ln)
    pub trunk_in_fc: Linear,
    pub res_blocks: [ResBlock; V3_RES_BLOCKS],
    pub trunk_ln: LayerNorm,

    // 5. Dual Equivariant Value Heads (v_dec = ch0, v_after = ch1)
    pub v_ws: Linear,
    pub v_wc: Linear,
    pub v_out: Linear,

    // 6. Subphase-Gated Policy Heads
    pub q_market_hire: Linear,
    pub b_market_hire: [f32; MARKET_SLOTS],
    pub q_crow_hire: Linear,
    pub b_crow_hire: [f32; MARKET_SLOTS],
    pub head_grid_target: Linear,
    pub head_raccoon_card: Linear,
    pub q_pig: Linear,
    pub head_pig_toon: Linear,
    pub q_raccoon_pile: Linear,
    pub head_horse: Linear,
    pub head_pass: Linear,
}

impl PolicyValueNetV3 {
    pub fn new_deterministic(seed: u64) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let rand_small = |rng: &mut Xoshiro256PlusPlus| -> f32 {
            let u = ((rng.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            (u * 2.0 - 1.0) * 0.05
        };

        let mut seat_order_emb = [[0.0f32; V3_D_TOK]; MAX_PLAYERS];
        for row in &mut seat_order_emb {
            for v in row.iter_mut() {
                *v = rand_small(&mut rng);
            }
        }
        let mut mkt_slot_emb = [[0.0f32; V3_D_TOK]; MARKET_SLOTS];
        for row in &mut mkt_slot_emb {
            for v in row.iter_mut() {
                *v = rand_small(&mut rng);
            }
        }
        let mut b_market_hire = [0.0f32; MARKET_SLOTS];
        for v in &mut b_market_hire {
            *v = rand_small(&mut rng);
        }
        let mut b_crow_hire = [0.0f32; MARKET_SLOTS];
        for v in &mut b_crow_hire {
            *v = rand_small(&mut rng);
        }

        let make_attn_layer = |rng: &mut Xoshiro256PlusPlus| AttnFfnLayer {
            attn_ln: LayerNorm::ones_zeros(V3_D_TOK),
            attn_qkv: Linear::init_xavier(rng, V3_D_TOK, V3_D_TOK * 3, true),
            attn_o: Linear::init_xavier(rng, V3_D_TOK, V3_D_TOK, true),
            ffn_ln: LayerNorm::ones_zeros(V3_D_TOK),
            ffn_fc1: Linear::init_xavier(rng, V3_D_TOK, V3_FFN_DIM, true),
            ffn_fc2: Linear::init_xavier(rng, V3_FFN_DIM, V3_D_TOK, true),
        };
        let make_res_block = |rng: &mut Xoshiro256PlusPlus| ResBlock {
            ln: LayerNorm::ones_zeros(V3_D_TRUNK),
            fc1: Linear::init_xavier(rng, V3_D_TRUNK, V3_D_TRUNK, true),
            fc2: Linear::init_xavier(rng, V3_D_TRUNK, V3_D_TRUNK, true),
        };

        Self {
            seat_fc1: Linear::init_xavier(&mut rng, F_SEAT, V3_D_TOK, true),
            seat_ln1: LayerNorm::ones_zeros(V3_D_TOK),
            seat_fc2: Linear::init_xavier(&mut rng, V3_D_TOK, V3_D_TOK, true),
            seat_ln2: LayerNorm::ones_zeros(V3_D_TOK),
            seat_order_emb,

            mkt_fc1: Linear::init_xavier(&mut rng, MARKET_SLOT_FEATURES, V3_D_TOK, true),
            mkt_ln1: LayerNorm::ones_zeros(V3_D_TOK),
            mkt_fc2: Linear::init_xavier(&mut rng, V3_D_TOK, V3_D_TOK, true),
            mkt_ln2: LayerNorm::ones_zeros(V3_D_TOK),
            mkt_slot_emb,

            attn_layers: [make_attn_layer(&mut rng), make_attn_layer(&mut rng)],

            trunk_in_fc: Linear::init_xavier(&mut rng, V3_TRUNK_IN, V3_D_TRUNK, true),
            res_blocks: [
                make_res_block(&mut rng),
                make_res_block(&mut rng),
                make_res_block(&mut rng),
            ],
            trunk_ln: LayerNorm::ones_zeros(V3_D_TRUNK),

            v_ws: Linear::init_xavier(&mut rng, V3_D_TOK, V3_D_V, false),
            v_wc: Linear::init_xavier(&mut rng, V3_D_TRUNK, V3_D_V, true),
            v_out: Linear::init_xavier(&mut rng, V3_D_V, 2, false),

            q_market_hire: Linear::init_xavier(&mut rng, V3_D_TRUNK, V3_D_TOK, true),
            b_market_hire,
            q_crow_hire: Linear::init_xavier(&mut rng, V3_D_TRUNK, V3_D_TOK, true),
            b_crow_hire,
            head_grid_target: Linear::init_xavier(&mut rng, V3_D_TRUNK, CARD_BINS, true),
            head_raccoon_card: Linear::init_xavier(&mut rng, V3_D_TRUNK, CARD_BINS, true),
            q_pig: Linear::init_xavier(&mut rng, V3_D_TRUNK, V3_D_TOK, true),
            head_pig_toon: Linear::init_xavier(&mut rng, V3_D_TRUNK, 1, true),
            q_raccoon_pile: Linear::init_xavier(&mut rng, V3_D_TRUNK, V3_D_TOK, true),
            head_horse: Linear::init_xavier(&mut rng, V3_D_TRUNK, 2, true),
            head_pass: Linear::init_xavier(&mut rng, V3_D_TRUNK, 1, true),
        }
    }

    pub fn param_count(&self) -> usize {
        self.seat_fc1.param_count()
            + self.seat_ln1.param_count()
            + self.seat_fc2.param_count()
            + self.seat_ln2.param_count()
            + MAX_PLAYERS * V3_D_TOK
            + self.mkt_fc1.param_count()
            + self.mkt_ln1.param_count()
            + self.mkt_fc2.param_count()
            + self.mkt_ln2.param_count()
            + MARKET_SLOTS * V3_D_TOK
            + self.attn_layers[0].param_count()
            + self.attn_layers[1].param_count()
            + self.trunk_in_fc.param_count()
            + self.res_blocks[0].param_count()
            + self.res_blocks[1].param_count()
            + self.res_blocks[2].param_count()
            + self.trunk_ln.param_count()
            + self.v_ws.param_count()
            + self.v_wc.param_count()
            + self.v_out.param_count()
            + self.q_market_hire.param_count()
            + MARKET_SLOTS
            + self.q_crow_hire.param_count()
            + MARKET_SLOTS
            + self.head_grid_target.param_count()
            + self.head_raccoon_card.param_count()
            + self.q_pig.param_count()
            + self.head_pig_toon.param_count()
            + self.q_raccoon_pile.param_count()
            + self.head_horse.param_count()
            + self.head_pass.param_count()
    }

    /// Runs encoder + joint attention + trunk for a single sample, returning `(x_tokens, h_trunk, active_count)`.
    fn encode_trunk_one(
        &self,
        x_seat: &[[f32; F_SEAT]; MAX_PLAYERS],
        x_global: &[f32; F_GLOBAL],
        seat_mask: &[bool; MAX_PLAYERS],
    ) -> ([[f32; V3_D_TOK]; V3_NUM_TOKENS], [f32; V3_D_TRUNK], usize) {
        let mut x = [[0.0f32; V3_D_TOK]; V3_NUM_TOKENS];
        let mut tok_mask = [false; V3_NUM_TOKENS];
        let mut active_count = 0usize;

        // 1. SeatEncoder (masked by seat_mask)
        for k in 0..MAX_PLAYERS {
            if !seat_mask[k] {
                continue;
            }
            tok_mask[k] = true;
            active_count += 1;
            let mut h = [0.0f32; V3_D_TOK];
            self.seat_fc1.forward(&x_seat[k], &mut h);
            self.seat_ln1.forward_in_place(&mut h);
            silu_in_place(&mut h);
            self.seat_fc2.forward(&h, &mut x[k]);
            self.seat_ln2.forward_in_place(&mut x[k]);
            silu_in_place(&mut x[k]);
            for d in 0..V3_D_TOK {
                x[k][d] += self.seat_order_emb[k][d];
            }
        }

        // 2. MarketSlotEncoder (slots 0..5, always active)
        for m in 0..MARKET_SLOTS {
            let idx = MAX_PLAYERS + m;
            tok_mask[idx] = true;
            let slot_in = &x_global[m * MARKET_SLOT_FEATURES..(m + 1) * MARKET_SLOT_FEATURES];
            let mut h = [0.0f32; V3_D_TOK];
            self.mkt_fc1.forward(slot_in, &mut h);
            self.mkt_ln1.forward_in_place(&mut h);
            silu_in_place(&mut h);
            self.mkt_fc2.forward(&h, &mut x[idx]);
            self.mkt_ln2.forward_in_place(&mut x[idx]);
            silu_in_place(&mut x[idx]);
            for d in 0..V3_D_TOK {
                x[idx][d] += self.mkt_slot_emb[m][d];
            }
        }

        // 3. Joint Seat-Market Attention (2 Pre-LN layers, 4 heads, head_dim=16 + FFN 64->128->64)
        let attn_scale = 1.0f32 / (V3_HEAD_DIM as f32).sqrt(); // 0.25
        for layer in &self.attn_layers {
            let mut q = [[0.0f32; V3_D_TOK]; V3_NUM_TOKENS];
            let mut k_mat = [[0.0f32; V3_D_TOK]; V3_NUM_TOKENS];
            let mut v_mat = [[0.0f32; V3_D_TOK]; V3_NUM_TOKENS];

            for t in 0..V3_NUM_TOKENS {
                if !tok_mask[t] {
                    continue;
                }
                let mut u = [0.0f32; V3_D_TOK];
                layer.attn_ln.forward(&x[t], &mut u);
                let mut qkv = [0.0f32; V3_D_TOK * 3];
                layer.attn_qkv.forward(&u, &mut qkv);
                q[t].copy_from_slice(&qkv[0..V3_D_TOK]);
                k_mat[t].copy_from_slice(&qkv[V3_D_TOK..V3_D_TOK * 2]);
                v_mat[t].copy_from_slice(&qkv[V3_D_TOK * 2..V3_D_TOK * 3]);
            }

            for i in 0..V3_NUM_TOKENS {
                if !tok_mask[i] {
                    continue;
                }
                let mut ctx = [0.0f32; V3_D_TOK];
                for h_idx in 0..V3_ATTN_HEADS {
                    let off = h_idx * V3_HEAD_DIM;
                    let qi = &q[i][off..off + V3_HEAD_DIM];
                    let mut scores = [f32::NEG_INFINITY; V3_NUM_TOKENS];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..V3_NUM_TOKENS {
                        if !tok_mask[j] {
                            continue;
                        }
                        let sc = dot(qi, &k_mat[j][off..off + V3_HEAD_DIM]) * attn_scale;
                        scores[j] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    let mut weights = [0.0f32; V3_NUM_TOKENS];
                    for j in 0..V3_NUM_TOKENS {
                        if tok_mask[j] {
                            let w = (scores[j] - max_s).exp();
                            weights[j] = w;
                            sum_exp += w;
                        }
                    }
                    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                    for j in 0..V3_NUM_TOKENS {
                        if tok_mask[j] {
                            let w = weights[j] * inv_sum;
                            let vj = &v_mat[j][off..off + V3_HEAD_DIM];
                            for d in 0..V3_HEAD_DIM {
                                ctx[off + d] += w * vj[d];
                            }
                        }
                    }
                }
                let mut proj = [0.0f32; V3_D_TOK];
                layer.attn_o.forward(&ctx, &mut proj);
                for d in 0..V3_D_TOK {
                    x[i][d] += proj[d];
                }
            }

            // Pre-LN FFN residual
            let mut u = [0.0f32; V3_D_TOK];
            let mut mid = [0.0f32; V3_FFN_DIM];
            let mut ffn_out = [0.0f32; V3_D_TOK];
            for i in 0..V3_NUM_TOKENS {
                if !tok_mask[i] {
                    continue;
                }
                layer.ffn_ln.forward(&x[i], &mut u);
                layer.ffn_fc1.forward(&u, &mut mid);
                silu_in_place(&mut mid);
                layer.ffn_fc2.forward(&mid, &mut ffn_out);
                for d in 0..V3_D_TOK {
                    x[i][d] += ffn_out[d];
                }
            }
        }

        // 4. Pooling & Trunk ResMLP
        let mut mean_opp = [0.0f32; V3_D_TOK];
        let mut max_opp = [f32::NEG_INFINITY; V3_D_TOK];
        let mut opp_count = 0usize;
        for k in 1..MAX_PLAYERS {
            if !seat_mask[k] {
                continue;
            }
            opp_count += 1;
            for d in 0..V3_D_TOK {
                let v = x[k][d];
                mean_opp[d] += v;
                if v > max_opp[d] {
                    max_opp[d] = v;
                }
            }
        }
        if opp_count > 0 {
            let inv_opp = 1.0 / (opp_count as f32);
            for d in 0..V3_D_TOK {
                mean_opp[d] *= inv_opp;
            }
        } else {
            max_opp.fill(0.0);
        }

        let mut mean_mkt = [0.0f32; V3_D_TOK];
        let mut max_mkt = [f32::NEG_INFINITY; V3_D_TOK];
        for m in 0..MARKET_SLOTS {
            let row = &x[MAX_PLAYERS + m];
            for d in 0..V3_D_TOK {
                let v = row[d];
                mean_mkt[d] += v;
                if v > max_mkt[d] {
                    max_mkt[d] = v;
                }
            }
        }
        let inv_mkt = 1.0 / (MARKET_SLOTS as f32);
        for d in 0..V3_D_TOK {
            mean_mkt[d] *= inv_mkt;
        }

        let mut trunk_in = [0.0f32; V3_TRUNK_IN];
        trunk_in[0..V3_D_TOK].copy_from_slice(&x[0]);
        trunk_in[V3_D_TOK..V3_D_TOK * 2].copy_from_slice(&mean_opp);
        trunk_in[V3_D_TOK * 2..V3_D_TOK * 3].copy_from_slice(&max_opp);
        trunk_in[V3_D_TOK * 3..V3_D_TOK * 4].copy_from_slice(&mean_mkt);
        trunk_in[V3_D_TOK * 4..V3_D_TOK * 5].copy_from_slice(&max_mkt);
        trunk_in[V3_D_TOK * 5..V3_TRUNK_IN]
            .copy_from_slice(&x_global[MARKET_SLOTS * MARKET_SLOT_FEATURES..F_GLOBAL]);

        let mut h_trunk = [0.0f32; V3_D_TRUNK];
        self.trunk_in_fc.forward(&trunk_in, &mut h_trunk);

        let mut tmp_norm = [0.0f32; V3_D_TRUNK];
        let mut tmp_mid = [0.0f32; V3_D_TRUNK];
        let mut tmp_out = [0.0f32; V3_D_TRUNK];
        for blk in &self.res_blocks {
            blk.ln.forward(&h_trunk, &mut tmp_norm);
            blk.fc1.forward(&tmp_norm, &mut tmp_mid);
            silu_in_place(&mut tmp_mid);
            blk.fc2.forward(&tmp_mid, &mut tmp_out);
            for d in 0..V3_D_TRUNK {
                h_trunk[d] += tmp_out[d];
            }
        }
        self.trunk_ln.forward_in_place(&mut h_trunk);

        (x, h_trunk, active_count)
    }

    #[inline]
    fn compute_dual_values(
        &self,
        h_seat: &[[f32; V3_D_TOK]; MAX_PLAYERS],
        h_trunk: &[f32; V3_D_TRUNK],
        seat_mask: &[bool],
        active_count: usize,
        out_v_dec: &mut [f32],
        out_v_after: &mut [f32],
    ) {
        let mut vc = [0.0f32; V3_D_V];
        self.v_wc.forward(h_trunk, &mut vc);
        let mut logits_dec = [f32::NEG_INFINITY; MAX_PLAYERS];
        let mut logits_after = [f32::NEG_INFINITY; MAX_PLAYERS];
        let mut vs = [0.0f32; V3_D_V];
        let w_dec = &self.v_out.weight[0..V3_D_V];
        let w_after = &self.v_out.weight[V3_D_V..V3_D_V * 2];

        for k in 0..MAX_PLAYERS {
            if !seat_mask[k] {
                continue;
            }
            self.v_ws.forward(&h_seat[k], &mut vs);
            for d in 0..V3_D_V {
                vs[d] = silu(vs[d] + vc[d]);
            }
            logits_dec[k] = dot(w_dec, &vs);
            logits_after[k] = dot(w_after, &vs);
        }
        masked_softmax_8(&logits_dec, seat_mask, active_count, out_v_dec);
        masked_softmax_8(&logits_after, seat_mask, active_count, out_v_after);
    }

    #[inline]
    fn compute_policy_logits(
        &self,
        h_seat: &[[f32; V3_D_TOK]; MAX_PLAYERS],
        h_mkt: &[[f32; V3_D_TOK]; MARKET_SLOTS],
        h_trunk: &[f32; V3_D_TRUNK],
        seat_mask: &[bool],
        subphase: RlSubphase,
        out_logits: &mut [f32],
    ) {
        out_logits.fill(INACTIVE_LOGIT);
        match subphase {
            RlSubphase::MarketAction => {
                let mut q_vec = [0.0f32; V3_D_TOK];
                self.q_market_hire.forward(h_trunk, &mut q_vec);
                for m in 0..MARKET_SLOTS {
                    out_logits[ACT_MARKET_START + m] =
                        dot(&q_vec, &h_mkt[m]) * V3_INV_SQRT_D + self.b_market_hire[m];
                }
                self.head_grid_target.forward(
                    h_trunk,
                    &mut out_logits[ACT_GRID_TARGET_START..ACT_GRID_TARGET_START + CARD_BINS],
                );
                self.head_pass
                    .forward(h_trunk, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::CrowHire => {
                let mut q_vec = [0.0f32; V3_D_TOK];
                self.q_crow_hire.forward(h_trunk, &mut q_vec);
                for m in 0..MARKET_SLOTS {
                    out_logits[ACT_MARKET_START + m] =
                        dot(&q_vec, &h_mkt[m]) * V3_INV_SQRT_D + self.b_crow_hire[m];
                }
                self.head_pass
                    .forward(h_trunk, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::PantherDismiss
            | RlSubphase::ButterflyDismiss
            | RlSubphase::SkunkDismiss
            | RlSubphase::AlligatorDismiss => {
                self.head_grid_target.forward(
                    h_trunk,
                    &mut out_logits[ACT_GRID_TARGET_START..ACT_GRID_TARGET_START + CARD_BINS],
                );
                self.head_pass
                    .forward(h_trunk, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::RaccoonPile => {
                let mut q_vec = [0.0f32; V3_D_TOK];
                self.q_raccoon_pile.forward(h_trunk, &mut q_vec);
                for j in 0..MAX_PLAYERS {
                    if seat_mask[j] {
                        out_logits[ACT_RACCOON_PILE_START + j] =
                            dot(&q_vec, &h_seat[j]) * V3_INV_SQRT_D;
                    }
                }
                self.head_pass
                    .forward(h_trunk, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::RaccoonCard => {
                self.head_raccoon_card.forward(
                    h_trunk,
                    &mut out_logits[ACT_RACCOON_CARD_START..ACT_RACCOON_CARD_START + CARD_BINS],
                );
                self.head_pass
                    .forward(h_trunk, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::HorseMarketCycle => {
                self.head_horse
                    .forward(h_trunk, &mut out_logits[ACT_HORSE_KEEP..ACT_HORSE_KEEP + 2]);
            }
            RlSubphase::PigPlacement => {
                let mut q_vec = [0.0f32; V3_D_TOK];
                self.q_pig.forward(h_trunk, &mut q_vec);
                for j in 0..MAX_PLAYERS {
                    if seat_mask[j] {
                        out_logits[ACT_PIG_START + j] = dot(&q_vec, &h_seat[j]) * V3_INV_SQRT_D;
                    }
                }
                self.head_pig_toon
                    .forward(h_trunk, &mut out_logits[ACT_PIG_TOON_DECK..ACT_PIG_TOON_DECK + 1]);
            }
        }
    }

    pub fn forward_one_full(
        &self,
        x_seat: &[[f32; F_SEAT]; MAX_PLAYERS],
        x_global: &[f32; F_GLOBAL],
        seat_mask: &[bool; MAX_PLAYERS],
        subphase: RlSubphase,
        out_logits: &mut [f32; NUM_ACTIONS],
        out_v_dec: &mut [f32; MAX_PLAYERS],
        out_v_after: &mut [f32; MAX_PLAYERS],
    ) {
        let (x, h_trunk, active_count) = self.encode_trunk_one(x_seat, x_global, seat_mask);
        let mut h_seat = [[0.0f32; V3_D_TOK]; MAX_PLAYERS];
        h_seat.copy_from_slice(&x[0..MAX_PLAYERS]);
        let mut h_mkt = [[0.0f32; V3_D_TOK]; MARKET_SLOTS];
        h_mkt.copy_from_slice(&x[MAX_PLAYERS..V3_NUM_TOKENS]);

        self.compute_dual_values(&h_seat, &h_trunk, seat_mask, active_count, out_v_dec, out_v_after);
        self.compute_policy_logits(&h_seat, &h_mkt, &h_trunk, seat_mask, subphase, out_logits);
    }

    /// Evaluates channel-1 `v_after` softmax directly (skips policy heads).
    pub fn forward_v_after(
        &self,
        x_seat: &[[f32; F_SEAT]; MAX_PLAYERS],
        x_global: &[f32; F_GLOBAL],
        seat_mask: &[bool; MAX_PLAYERS],
    ) -> [f32; MAX_PLAYERS] {
        let (x, h_trunk, active_count) = self.encode_trunk_one(x_seat, x_global, seat_mask);
        let mut vc = [0.0f32; V3_D_V];
        self.v_wc.forward(&h_trunk, &mut vc);
        let mut logits_after = [f32::NEG_INFINITY; MAX_PLAYERS];
        let mut vs = [0.0f32; V3_D_V];
        let w_after = &self.v_out.weight[V3_D_V..V3_D_V * 2];
        for k in 0..MAX_PLAYERS {
            if !seat_mask[k] {
                continue;
            }
            self.v_ws.forward(&x[k], &mut vs);
            for d in 0..V3_D_V {
                vs[d] = silu(vs[d] + vc[d]);
            }
            logits_after[k] = dot(w_after, &vs);
        }
        let mut out_v_after = [0.0f32; MAX_PLAYERS];
        masked_softmax_8(&logits_after, seat_mask, active_count, &mut out_v_after);
        out_v_after
    }

    /// Batched forward pass using tiled GEMMs across seat/market encoders, attention/FFN, and trunk.
    #[allow(clippy::too_many_arguments)]
    fn forward_batch_internal(
        &self,
        x_seat: &[f32],
        x_global: &[f32],
        seat_mask: &[bool],
        subphases: Option<&[RlSubphase]>,
        batch_size: usize,
        mut out_logits: Option<&mut [f32]>,
        mut out_v_dec: Option<&mut [f32]>,
        out_v_after: &mut [f32],
    ) {
        assert_eq!(x_seat.len(), batch_size * MAX_PLAYERS * F_SEAT);
        assert_eq!(x_global.len(), batch_size * F_GLOBAL);
        assert_eq!(seat_mask.len(), batch_size * MAX_PLAYERS);
        assert_eq!(out_v_after.len(), batch_size * MAX_PLAYERS);
        if let Some(subs) = subphases {
            assert_eq!(subs.len(), batch_size);
        }
        if let Some(ref l) = out_logits {
            assert_eq!(l.len(), batch_size * NUM_ACTIONS);
        }
        if let Some(ref vd) = out_v_dec {
            assert_eq!(vd.len(), batch_size * MAX_PLAYERS);
        }

        if batch_size == 0 {
            return;
        }
        if batch_size == 1 {
            let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
            for k in 0..MAX_PLAYERS {
                let off = k * F_SEAT;
                xs[k].copy_from_slice(&x_seat[off..off + F_SEAT]);
            }
            let mut xg = [0.0f32; F_GLOBAL];
            xg.copy_from_slice(x_global);
            let mut sm = [false; MAX_PLAYERS];
            sm.copy_from_slice(seat_mask);
            if let (Some(subs), Some(ol), Some(ovd)) = (subphases, out_logits.as_deref_mut(), out_v_dec.as_deref_mut()) {
                let mut logits = [0.0f32; NUM_ACTIONS];
                let mut v_dec = [0.0f32; MAX_PLAYERS];
                let mut v_after = [0.0f32; MAX_PLAYERS];
                self.forward_one_full(&xs, &xg, &sm, subs[0], &mut logits, &mut v_dec, &mut v_after);
                ol.copy_from_slice(&logits);
                ovd.copy_from_slice(&v_dec);
                out_v_after.copy_from_slice(&v_after);
            } else {
                let v_after = self.forward_v_after(&xs, &xg, &sm);
                out_v_after.copy_from_slice(&v_after);
            }
            return;
        }

        // 1. Pack active seat inputs across the batch and run tiled SeatEncoder.
        let mut active_seat_meta: Vec<(usize, usize)> = Vec::with_capacity(batch_size * 4);
        let mut active_counts = vec![0usize; batch_size];
        for b in 0..batch_size {
            let sm = &seat_mask[b * MAX_PLAYERS..(b + 1) * MAX_PLAYERS];
            let mut cnt = 0usize;
            for k in 0..MAX_PLAYERS {
                if sm[k] {
                    active_seat_meta.push((b, k));
                    cnt += 1;
                }
            }
            active_counts[b] = cnt;
        }
        let n_active_seats = active_seat_meta.len();
        let mut seat_in_packed = vec![0.0f32; n_active_seats * F_SEAT];
        for (idx, &(b, k)) in active_seat_meta.iter().enumerate() {
            let src = (b * MAX_PLAYERS + k) * F_SEAT;
            seat_in_packed[idx * F_SEAT..(idx + 1) * F_SEAT]
                .copy_from_slice(&x_seat[src..src + F_SEAT]);
        }
        let mut seat_h1 = vec![0.0f32; n_active_seats * V3_D_TOK];
        let mut seat_h2 = vec![0.0f32; n_active_seats * V3_D_TOK];
        if n_active_seats > 0 {
            self.seat_fc1
                .forward_batch_tiled(&seat_in_packed, &mut seat_h1, n_active_seats);
            for idx in 0..n_active_seats {
                let row = &mut seat_h1[idx * V3_D_TOK..(idx + 1) * V3_D_TOK];
                self.seat_ln1.forward_in_place(row);
                silu_in_place(row);
            }
            self.seat_fc2
                .forward_batch_tiled(&seat_h1, &mut seat_h2, n_active_seats);
            for (idx, &(_, k)) in active_seat_meta.iter().enumerate() {
                let row = &mut seat_h2[idx * V3_D_TOK..(idx + 1) * V3_D_TOK];
                self.seat_ln2.forward_in_place(row);
                silu_in_place(row);
                for d in 0..V3_D_TOK {
                    row[d] += self.seat_order_emb[k][d];
                }
            }
        }

        // 2. Pack all market slot inputs (`B * 5`) and run tiled MarketSlotEncoder.
        let n_mkt = batch_size * MARKET_SLOTS;
        let mut mkt_in_packed = vec![0.0f32; n_mkt * MARKET_SLOT_FEATURES];
        for b in 0..batch_size {
            let g_off = b * F_GLOBAL;
            let dst = b * MARKET_SLOTS * MARKET_SLOT_FEATURES;
            mkt_in_packed[dst..dst + MARKET_SLOTS * MARKET_SLOT_FEATURES]
                .copy_from_slice(&x_global[g_off..g_off + MARKET_SLOTS * MARKET_SLOT_FEATURES]);
        }
        let mut mkt_h1 = vec![0.0f32; n_mkt * V3_D_TOK];
        let mut mkt_h2 = vec![0.0f32; n_mkt * V3_D_TOK];
        self.mkt_fc1
            .forward_batch_tiled(&mkt_in_packed, &mut mkt_h1, n_mkt);
        for idx in 0..n_mkt {
            let row = &mut mkt_h1[idx * V3_D_TOK..(idx + 1) * V3_D_TOK];
            self.mkt_ln1.forward_in_place(row);
            silu_in_place(row);
        }
        self.mkt_fc2
            .forward_batch_tiled(&mkt_h1, &mut mkt_h2, n_mkt);
        for idx in 0..n_mkt {
            let m = idx % MARKET_SLOTS;
            let row = &mut mkt_h2[idx * V3_D_TOK..(idx + 1) * V3_D_TOK];
            self.mkt_ln2.forward_in_place(row);
            silu_in_place(row);
            for d in 0..V3_D_TOK {
                row[d] += self.mkt_slot_emb[m][d];
            }
        }

        // 3. Assemble packed active tokens per sample `[active_seats[b]..., mkt_0..5]`.
        let total_toks = n_active_seats + n_mkt;
        let mut sample_tok_starts = vec![0usize; batch_size + 1];
        let mut tok_buf = vec![0.0f32; total_toks * V3_D_TOK];
        let mut seat_cursor = 0usize;
        let mut tok_cursor = 0usize;
        for b in 0..batch_size {
            sample_tok_starts[b] = tok_cursor;
            let cnt = active_counts[b];
            for _ in 0..cnt {
                tok_buf[tok_cursor * V3_D_TOK..(tok_cursor + 1) * V3_D_TOK]
                    .copy_from_slice(&seat_h2[seat_cursor * V3_D_TOK..(seat_cursor + 1) * V3_D_TOK]);
                seat_cursor += 1;
                tok_cursor += 1;
            }
            for m in 0..MARKET_SLOTS {
                let m_idx = b * MARKET_SLOTS + m;
                tok_buf[tok_cursor * V3_D_TOK..(tok_cursor + 1) * V3_D_TOK]
                    .copy_from_slice(&mkt_h2[m_idx * V3_D_TOK..(m_idx + 1) * V3_D_TOK]);
                tok_cursor += 1;
            }
        }
        sample_tok_starts[batch_size] = tok_cursor;

        // 4. Joint Seat-Market Attention (2 layers, tiled QKV/O/FFN across all active tokens).
        let mut u_buf = vec![0.0f32; total_toks * V3_D_TOK];
        let mut qkv_buf = vec![0.0f32; total_toks * V3_D_TOK * 3];
        let mut ctx_buf = vec![0.0f32; total_toks * V3_D_TOK];
        let mut o_buf = vec![0.0f32; total_toks * V3_D_TOK];
        let mut ffn_mid = vec![0.0f32; total_toks * V3_FFN_DIM];
        let attn_scale = 1.0f32 / (V3_HEAD_DIM as f32).sqrt();

        for layer in &self.attn_layers {
            for t in 0..total_toks {
                let off = t * V3_D_TOK;
                layer
                    .attn_ln
                    .forward(&tok_buf[off..off + V3_D_TOK], &mut u_buf[off..off + V3_D_TOK]);
            }
            layer
                .attn_qkv
                .forward_batch_tiled(&u_buf, &mut qkv_buf, total_toks);

            ctx_buf.fill(0.0);
            for b in 0..batch_size {
                let start = sample_tok_starts[b];
                let end = sample_tok_starts[b + 1];
                let n_tok = end - start;
                for i_local in 0..n_tok {
                    let i_tok = start + i_local;
                    let q_base = i_tok * (V3_D_TOK * 3);
                    let ctx_row = &mut ctx_buf[i_tok * V3_D_TOK..(i_tok + 1) * V3_D_TOK];
                    for h_idx in 0..V3_ATTN_HEADS {
                        let off = h_idx * V3_HEAD_DIM;
                        let qi = &qkv_buf[q_base + off..q_base + off + V3_HEAD_DIM];
                        let mut scores = [f32::NEG_INFINITY; V3_NUM_TOKENS];
                        let mut max_s = f32::NEG_INFINITY;
                        for j_local in 0..n_tok {
                            let j_tok = start + j_local;
                            let k_base = j_tok * (V3_D_TOK * 3) + V3_D_TOK;
                            let sc = dot(qi, &qkv_buf[k_base + off..k_base + off + V3_HEAD_DIM])
                                * attn_scale;
                            scores[j_local] = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        let mut weights = [0.0f32; V3_NUM_TOKENS];
                        for j_local in 0..n_tok {
                            let w = (scores[j_local] - max_s).exp();
                            weights[j_local] = w;
                            sum_exp += w;
                        }
                        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                        for j_local in 0..n_tok {
                            let w = weights[j_local] * inv_sum;
                            let j_tok = start + j_local;
                            let v_base = j_tok * (V3_D_TOK * 3) + V3_D_TOK * 2;
                            let vj = &qkv_buf[v_base + off..v_base + off + V3_HEAD_DIM];
                            for d in 0..V3_HEAD_DIM {
                                ctx_row[off + d] += w * vj[d];
                            }
                        }
                    }
                }
            }

            layer.attn_o.forward_batch_tiled(&ctx_buf, &mut o_buf, total_toks);
            for i in 0..tok_buf.len() {
                tok_buf[i] += o_buf[i];
            }

            for t in 0..total_toks {
                let off = t * V3_D_TOK;
                layer
                    .ffn_ln
                    .forward(&tok_buf[off..off + V3_D_TOK], &mut u_buf[off..off + V3_D_TOK]);
            }
            layer
                .ffn_fc1
                .forward_batch_tiled(&u_buf, &mut ffn_mid, total_toks);
            silu_in_place(&mut ffn_mid);
            layer
                .ffn_fc2
                .forward_batch_tiled(&ffn_mid, &mut o_buf, total_toks);
            for i in 0..tok_buf.len() {
                tok_buf[i] += o_buf[i];
            }
        }

        // 5. Unpack h_seat / h_mkt per sample and assemble batched trunk_inputs.
        let mut all_h_seat = vec![[[0.0f32; V3_D_TOK]; MAX_PLAYERS]; batch_size];
        let mut all_h_mkt = vec![[[0.0f32; V3_D_TOK]; MARKET_SLOTS]; batch_size];
        let mut trunk_inputs = vec![0.0f32; batch_size * V3_TRUNK_IN];
        let inv_mkt = 1.0 / (MARKET_SLOTS as f32);

        for b in 0..batch_size {
            let sm = &seat_mask[b * MAX_PLAYERS..(b + 1) * MAX_PLAYERS];
            let mut t = sample_tok_starts[b];
            for k in 0..MAX_PLAYERS {
                if sm[k] {
                    all_h_seat[b][k].copy_from_slice(&tok_buf[t * V3_D_TOK..(t + 1) * V3_D_TOK]);
                    t += 1;
                }
            }
            for m in 0..MARKET_SLOTS {
                all_h_mkt[b][m].copy_from_slice(&tok_buf[t * V3_D_TOK..(t + 1) * V3_D_TOK]);
                t += 1;
            }

            let mut mean_opp = [0.0f32; V3_D_TOK];
            let mut max_opp = [f32::NEG_INFINITY; V3_D_TOK];
            let mut opp_count = 0usize;
            for k in 1..MAX_PLAYERS {
                if !sm[k] {
                    continue;
                }
                opp_count += 1;
                for d in 0..V3_D_TOK {
                    let v = all_h_seat[b][k][d];
                    mean_opp[d] += v;
                    if v > max_opp[d] {
                        max_opp[d] = v;
                    }
                }
            }
            if opp_count > 0 {
                let inv_opp = 1.0 / (opp_count as f32);
                for d in 0..V3_D_TOK {
                    mean_opp[d] *= inv_opp;
                }
            } else {
                max_opp.fill(0.0);
            }

            let mut mean_mkt = [0.0f32; V3_D_TOK];
            let mut max_mkt = [f32::NEG_INFINITY; V3_D_TOK];
            for m in 0..MARKET_SLOTS {
                for d in 0..V3_D_TOK {
                    let v = all_h_mkt[b][m][d];
                    mean_mkt[d] += v;
                    if v > max_mkt[d] {
                        max_mkt[d] = v;
                    }
                }
            }
            for d in 0..V3_D_TOK {
                mean_mkt[d] *= inv_mkt;
            }

            let ti = &mut trunk_inputs[b * V3_TRUNK_IN..(b + 1) * V3_TRUNK_IN];
            ti[0..V3_D_TOK].copy_from_slice(&all_h_seat[b][0]);
            ti[V3_D_TOK..V3_D_TOK * 2].copy_from_slice(&mean_opp);
            ti[V3_D_TOK * 2..V3_D_TOK * 3].copy_from_slice(&max_opp);
            ti[V3_D_TOK * 3..V3_D_TOK * 4].copy_from_slice(&mean_mkt);
            ti[V3_D_TOK * 4..V3_D_TOK * 5].copy_from_slice(&max_mkt);
            let g_off = b * F_GLOBAL + MARKET_SLOTS * MARKET_SLOT_FEATURES;
            ti[V3_D_TOK * 5..V3_TRUNK_IN]
                .copy_from_slice(&x_global[g_off..g_off + V3_GLOBAL_SCALARS]);
        }

        // 6. Batched Trunk ResMLP (409 -> 256, 3 ResBlocks, final_ln).
        let mut h_trunk_all = vec![0.0f32; batch_size * V3_D_TRUNK];
        self.trunk_in_fc
            .forward_batch_tiled(&trunk_inputs, &mut h_trunk_all, batch_size);

        let mut tmp_norm = vec![0.0f32; batch_size * V3_D_TRUNK];
        let mut tmp_mid = vec![0.0f32; batch_size * V3_D_TRUNK];
        let mut tmp_out = vec![0.0f32; batch_size * V3_D_TRUNK];
        for blk in &self.res_blocks {
            for b in 0..batch_size {
                let off = b * V3_D_TRUNK;
                blk.ln.forward(
                    &h_trunk_all[off..off + V3_D_TRUNK],
                    &mut tmp_norm[off..off + V3_D_TRUNK],
                );
            }
            blk.fc1
                .forward_batch_tiled(&tmp_norm, &mut tmp_mid, batch_size);
            silu_in_place(&mut tmp_mid);
            blk.fc2
                .forward_batch_tiled(&tmp_mid, &mut tmp_out, batch_size);
            for i in 0..h_trunk_all.len() {
                h_trunk_all[i] += tmp_out[i];
            }
        }
        for b in 0..batch_size {
            let off = b * V3_D_TRUNK;
            self.trunk_ln
                .forward_in_place(&mut h_trunk_all[off..off + V3_D_TRUNK]);
        }

        // 7. Dual Value Heads (batched v_wc) + optional Subphase Policy Heads.
        let mut vc_all = vec![0.0f32; batch_size * V3_D_V];
        self.v_wc
            .forward_batch_tiled(&h_trunk_all, &mut vc_all, batch_size);
        let w_dec = &self.v_out.weight[0..V3_D_V];
        let w_after = &self.v_out.weight[V3_D_V..V3_D_V * 2];

        for b in 0..batch_size {
            let sm = &seat_mask[b * MAX_PLAYERS..(b + 1) * MAX_PLAYERS];
            let vc = &vc_all[b * V3_D_V..(b + 1) * V3_D_V];
            let mut logits_dec = [f32::NEG_INFINITY; MAX_PLAYERS];
            let mut logits_after = [f32::NEG_INFINITY; MAX_PLAYERS];
            let mut vs = [0.0f32; V3_D_V];
            for k in 0..MAX_PLAYERS {
                if !sm[k] {
                    continue;
                }
                self.v_ws.forward(&all_h_seat[b][k], &mut vs);
                for d in 0..V3_D_V {
                    vs[d] = silu(vs[d] + vc[d]);
                }
                if out_v_dec.is_some() {
                    logits_dec[k] = dot(w_dec, &vs);
                }
                logits_after[k] = dot(w_after, &vs);
            }
            if let Some(ref mut ovd) = out_v_dec {
                masked_softmax_8(
                    &logits_dec,
                    sm,
                    active_counts[b],
                    &mut ovd[b * MAX_PLAYERS..(b + 1) * MAX_PLAYERS],
                );
            }
            masked_softmax_8(
                &logits_after,
                sm,
                active_counts[b],
                &mut out_v_after[b * MAX_PLAYERS..(b + 1) * MAX_PLAYERS],
            );

            if let (Some(subs), Some(ref mut ol)) = (subphases, &mut out_logits) {
                let mut h_trunk = [0.0f32; V3_D_TRUNK];
                h_trunk.copy_from_slice(&h_trunk_all[b * V3_D_TRUNK..(b + 1) * V3_D_TRUNK]);
                self.compute_policy_logits(
                    &all_h_seat[b],
                    &all_h_mkt[b],
                    &h_trunk,
                    sm,
                    subs[b],
                    &mut ol[b * NUM_ACTIONS..(b + 1) * NUM_ACTIONS],
                );
            }
        }
    }

    pub fn forward_batch_full(
        &self,
        x_seat: &[f32],
        x_global: &[f32],
        seat_mask: &[bool],
        subphases: &[RlSubphase],
        batch_size: usize,
        out_logits: &mut [f32],
        out_v_dec: &mut [f32],
        out_v_after: &mut [f32],
    ) {
        self.forward_batch_internal(
            x_seat,
            x_global,
            seat_mask,
            Some(subphases),
            batch_size,
            Some(out_logits),
            Some(out_v_dec),
            out_v_after,
        );
    }

    pub fn forward_v_after_batch(
        &self,
        x_seat: &[f32],
        x_global: &[f32],
        seat_mask: &[bool],
        batch_size: usize,
        out_v_after: &mut [f32],
    ) {
        self.forward_batch_internal(
            x_seat,
            x_global,
            seat_mask,
            None,
            batch_size,
            None,
            None,
            out_v_after,
        );
    }

    /// Serializes weights to versioned little-endian `.bin` `f16` format (`FTN3`).
    pub fn to_f16_bytes(&self) -> Vec<u8> {
        let num_params = self.param_count();
        let mut out = Vec::with_capacity(WEIGHT_HEADER_BYTES + num_params * 2);
        out.extend_from_slice(&WEIGHT_MAGIC_V3);
        out.extend_from_slice(&WEIGHT_VERSION.to_le_bytes());
        out.extend_from_slice(&(F_SEAT as u32).to_le_bytes());
        out.extend_from_slice(&(F_GLOBAL as u32).to_le_bytes());
        out.extend_from_slice(&(V3_D_TOK as u32).to_le_bytes());
        out.extend_from_slice(&(V3_D_TRUNK as u32).to_le_bytes());
        out.extend_from_slice(&(NUM_ACTIONS as u32).to_le_bytes());
        out.extend_from_slice(&(num_params as u32).to_le_bytes());

        // 1. SeatEncoder
        write_f16_linear(&mut out, &self.seat_fc1);
        write_f16_ln(&mut out, &self.seat_ln1);
        write_f16_linear(&mut out, &self.seat_fc2);
        write_f16_ln(&mut out, &self.seat_ln2);
        for row in &self.seat_order_emb {
            write_f16_slice(&mut out, row);
        }

        // 2. MarketSlotEncoder
        write_f16_linear(&mut out, &self.mkt_fc1);
        write_f16_ln(&mut out, &self.mkt_ln1);
        write_f16_linear(&mut out, &self.mkt_fc2);
        write_f16_ln(&mut out, &self.mkt_ln2);
        for row in &self.mkt_slot_emb {
            write_f16_slice(&mut out, row);
        }

        // 3. Joint Seat-Market Attention layers 0, 1
        for layer in &self.attn_layers {
            write_f16_ln(&mut out, &layer.attn_ln);
            write_f16_linear(&mut out, &layer.attn_qkv);
            write_f16_linear(&mut out, &layer.attn_o);
            write_f16_ln(&mut out, &layer.ffn_ln);
            write_f16_linear(&mut out, &layer.ffn_fc1);
            write_f16_linear(&mut out, &layer.ffn_fc2);
        }

        // 4-6. Trunk ResMLP
        write_f16_linear(&mut out, &self.trunk_in_fc);
        for blk in &self.res_blocks {
            write_f16_ln(&mut out, &blk.ln);
            write_f16_linear(&mut out, &blk.fc1);
            write_f16_linear(&mut out, &blk.fc2);
        }
        write_f16_ln(&mut out, &self.trunk_ln);

        // 7. Dual Value Heads
        write_f16_linear(&mut out, &self.v_ws);
        write_f16_linear(&mut out, &self.v_wc);
        write_f16_linear(&mut out, &self.v_out);

        // 8-12. Policy Heads
        write_f16_linear(&mut out, &self.q_market_hire);
        write_f16_slice(&mut out, &self.b_market_hire);
        write_f16_linear(&mut out, &self.q_crow_hire);
        write_f16_slice(&mut out, &self.b_crow_hire);
        write_f16_linear(&mut out, &self.head_grid_target);
        write_f16_linear(&mut out, &self.head_raccoon_card);
        write_f16_linear(&mut out, &self.q_pig);
        write_f16_linear(&mut out, &self.head_pig_toon);
        write_f16_linear(&mut out, &self.q_raccoon_pile);
        write_f16_linear(&mut out, &self.head_horse);
        write_f16_linear(&mut out, &self.head_pass);

        debug_assert_eq!(out.len(), WEIGHT_HEADER_BYTES + num_params * 2);
        out
    }

    /// Loads versioned little-endian `.bin` `f16` weights (`FTN3`) and unpacks once to `f32`.
    pub fn from_f16_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < WEIGHT_HEADER_BYTES {
            return Err("weight buffer shorter than 32-byte header".into());
        }
        if bytes[0..4] != WEIGHT_MAGIC_V3 {
            return Err("invalid weight magic (expected FTN3)".into());
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let version = read_u32(4);
        let f_seat = read_u32(8) as usize;
        let f_global = read_u32(12) as usize;
        let d_tok = read_u32(16) as usize;
        let d_trunk = read_u32(20) as usize;
        let num_actions = read_u32(24) as usize;
        let num_params = read_u32(28) as usize;

        if version != WEIGHT_VERSION {
            return Err(format!("unsupported FTN3 weight version {version}"));
        }
        if f_seat != F_SEAT
            || f_global != F_GLOBAL
            || d_tok != V3_D_TOK
            || d_trunk != V3_D_TRUNK
            || num_actions != NUM_ACTIONS
        {
            return Err(format!(
                "FTN3 dimension mismatch: got ({f_seat},{f_global},{d_tok},{d_trunk},{num_actions}), expected ({F_SEAT},{F_GLOBAL},{V3_D_TOK},{V3_D_TRUNK},{NUM_ACTIONS})"
            ));
        }
        let expected_bytes = WEIGHT_HEADER_BYTES + num_params * 2;
        if bytes.len() != expected_bytes {
            return Err(format!(
                "FTN3 byte length mismatch: got {}, expected {expected_bytes}",
                bytes.len()
            ));
        }

        let mut r = F16Reader { bytes, cursor: WEIGHT_HEADER_BYTES };

        // 1. SeatEncoder
        let seat_fc1 = r.read_linear(F_SEAT, V3_D_TOK, true)?;
        let seat_ln1 = r.read_ln(V3_D_TOK)?;
        let seat_fc2 = r.read_linear(V3_D_TOK, V3_D_TOK, true)?;
        let seat_ln2 = r.read_ln(V3_D_TOK)?;
        let seat_order_flat = r.read_vec(MAX_PLAYERS * V3_D_TOK)?;
        let mut seat_order_emb = [[0.0f32; V3_D_TOK]; MAX_PLAYERS];
        for k in 0..MAX_PLAYERS {
            seat_order_emb[k].copy_from_slice(&seat_order_flat[k * V3_D_TOK..(k + 1) * V3_D_TOK]);
        }

        // 2. MarketSlotEncoder
        let mkt_fc1 = r.read_linear(MARKET_SLOT_FEATURES, V3_D_TOK, true)?;
        let mkt_ln1 = r.read_ln(V3_D_TOK)?;
        let mkt_fc2 = r.read_linear(V3_D_TOK, V3_D_TOK, true)?;
        let mkt_ln2 = r.read_ln(V3_D_TOK)?;
        let mkt_slot_flat = r.read_vec(MARKET_SLOTS * V3_D_TOK)?;
        let mut mkt_slot_emb = [[0.0f32; V3_D_TOK]; MARKET_SLOTS];
        for m in 0..MARKET_SLOTS {
            mkt_slot_emb[m].copy_from_slice(&mkt_slot_flat[m * V3_D_TOK..(m + 1) * V3_D_TOK]);
        }

        // 3. Joint Seat-Market Attention layers 0, 1
        let read_attn_layer = |r: &mut F16Reader<'_>| -> Result<AttnFfnLayer, String> {
            Ok(AttnFfnLayer {
                attn_ln: r.read_ln(V3_D_TOK)?,
                attn_qkv: r.read_linear(V3_D_TOK, V3_D_TOK * 3, true)?,
                attn_o: r.read_linear(V3_D_TOK, V3_D_TOK, true)?,
                ffn_ln: r.read_ln(V3_D_TOK)?,
                ffn_fc1: r.read_linear(V3_D_TOK, V3_FFN_DIM, true)?,
                ffn_fc2: r.read_linear(V3_FFN_DIM, V3_D_TOK, true)?,
            })
        };
        let attn0 = read_attn_layer(&mut r)?;
        let attn1 = read_attn_layer(&mut r)?;

        // 4-6. Trunk ResMLP
        let trunk_in_fc = r.read_linear(V3_TRUNK_IN, V3_D_TRUNK, true)?;
        let read_res_block = |r: &mut F16Reader<'_>| -> Result<ResBlock, String> {
            Ok(ResBlock {
                ln: r.read_ln(V3_D_TRUNK)?,
                fc1: r.read_linear(V3_D_TRUNK, V3_D_TRUNK, true)?,
                fc2: r.read_linear(V3_D_TRUNK, V3_D_TRUNK, true)?,
            })
        };
        let res0 = read_res_block(&mut r)?;
        let res1 = read_res_block(&mut r)?;
        let res2 = read_res_block(&mut r)?;
        let trunk_ln = r.read_ln(V3_D_TRUNK)?;

        // 7. Dual Value Heads
        let v_ws = r.read_linear(V3_D_TOK, V3_D_V, false)?;
        let v_wc = r.read_linear(V3_D_TRUNK, V3_D_V, true)?;
        let v_out = r.read_linear(V3_D_V, 2, false)?;

        // 8-12. Policy Heads
        let q_market_hire = r.read_linear(V3_D_TRUNK, V3_D_TOK, true)?;
        let b_market_vec = r.read_vec(MARKET_SLOTS)?;
        let mut b_market_hire = [0.0f32; MARKET_SLOTS];
        b_market_hire.copy_from_slice(&b_market_vec);

        let q_crow_hire = r.read_linear(V3_D_TRUNK, V3_D_TOK, true)?;
        let b_crow_vec = r.read_vec(MARKET_SLOTS)?;
        let mut b_crow_hire = [0.0f32; MARKET_SLOTS];
        b_crow_hire.copy_from_slice(&b_crow_vec);

        let head_grid_target = r.read_linear(V3_D_TRUNK, CARD_BINS, true)?;
        let head_raccoon_card = r.read_linear(V3_D_TRUNK, CARD_BINS, true)?;
        let q_pig = r.read_linear(V3_D_TRUNK, V3_D_TOK, true)?;
        let head_pig_toon = r.read_linear(V3_D_TRUNK, 1, true)?;
        let q_raccoon_pile = r.read_linear(V3_D_TRUNK, V3_D_TOK, true)?;
        let head_horse = r.read_linear(V3_D_TRUNK, 2, true)?;
        let head_pass = r.read_linear(V3_D_TRUNK, 1, true)?;

        if r.cursor != bytes.len() {
            return Err(format!(
                "trailing bytes after FTN3 weight unpack: consumed {}, total {}",
                r.cursor,
                bytes.len()
            ));
        }

        let net = Self {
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
            res_blocks: [res0, res1, res2],
            trunk_ln,
            v_ws,
            v_wc,
            v_out,
            q_market_hire,
            b_market_hire,
            q_crow_hire,
            b_crow_hire,
            head_grid_target,
            head_raccoon_card,
            q_pig,
            head_pig_toon,
            q_raccoon_pile,
            head_horse,
            head_pass,
        };
        if net.param_count() != num_params {
            return Err(format!(
                "FTN3 param_count mismatch: header={num_params}, actual={}",
                net.param_count()
            ));
        }
        Ok(net)
    }
}

/// Pure-Rust IEEE-754 binary16 -> binary32 conversion (zero external deps, wasm32-safe).
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normal f32
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Pure-Rust IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 112;
    if half_exp >= 31 {
        return sign | 0x7C00; // overflow to Inf
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign; // underflow to 0
        }
        let m = (mant | 0x0080_0000) >> (1 - half_exp);
        let round = (m + 0x0000_1000 + ((m >> 13) & 1)) >> 13;
        return sign | (round as u16);
    }
    let round_bit = 0x0000_1000 + ((mant >> 13) & 1);
    let rounded = mant + round_bit;
    if rounded >= 0x0080_0000 {
        let new_exp = half_exp + 1;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((new_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | ((rounded >> 13) as u16)
}

#[cfg(test)]
mod v3_tests {
    use super::*;
    use crate::card::{CardRegistry, Season};
    use crate::rl::encode_observation;
    use crate::state::GameState;

    #[test]
    fn v3_param_count_and_ftn3_round_trip() {
        let net = PolicyValueNet::new_v3_deterministic(2027);
        assert!(net.is_v3());
        let params = net.param_count();
        assert_eq!(params, V3_EXPECTED_PARAMS, "exact v3-Slot64 param count mismatch");

        let bytes = net.to_f16_bytes();
        assert_eq!(&bytes[0..4], &WEIGHT_MAGIC_V3);
        assert_eq!(bytes.len(), WEIGHT_HEADER_BYTES + V3_EXPECTED_PARAMS * 2);

        let loaded = PolicyValueNet::from_f16_bytes(&bytes).expect("FTN3 deserialization must succeed");
        assert!(loaded.is_v3());
        assert_eq!(loaded.param_count(), V3_EXPECTED_PARAMS);
        assert_eq!(loaded.to_f16_bytes(), bytes, "FTN3 f16 round-trip must be idempotent");
    }

    #[test]
    fn v3_seat_masking_invariance_and_subphase_gating() {
        let reg = CardRegistry::new();
        let mut game = GameState::new(&reg, Season::Season2, 3, 101, 102);
        game.advance_until_decision(&reg);

        let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
        let mut xg = [0.0f32; F_GLOBAL];
        let mut sm = [false; MAX_PLAYERS];
        encode_observation(&game, &reg, &mut xs, &mut xg, &mut sm);
        assert_eq!(sm, [true, true, true, false, false, false, false, false]);

        let mut xs_junk = xs;
        for k in 3..MAX_PLAYERS {
            for d in 0..F_SEAT {
                xs_junk[k][d] = ((k * 31 + d * 17) as f32) * 123.45 - 5000.0;
            }
        }

        let net = PolicyValueNet::new_v3_deterministic(42);
        let bytes = net.to_f16_bytes();
        let loaded = PolicyValueNet::from_f16_bytes(&bytes).unwrap();

        for sp_u8 in 0..10u8 {
            let sp = RlSubphase::from_u8(sp_u8).unwrap();
            let mut l1 = [0.0f32; NUM_ACTIONS];
            let mut vd1 = [0.0f32; MAX_PLAYERS];
            let mut va1 = [0.0f32; MAX_PLAYERS];
            loaded.forward_one_with_v_after(&xs, &xg, &sm, sp, &mut l1, &mut vd1, &mut va1);

            let mut l2 = [0.0f32; NUM_ACTIONS];
            let mut vd2 = [0.0f32; MAX_PLAYERS];
            let mut va2 = [0.0f32; MAX_PLAYERS];
            loaded.forward_one_with_v_after(&xs_junk, &xg, &sm, sp, &mut l2, &mut vd2, &mut va2);

            assert_eq!(l1, l2, "logits must be bit-for-bit invariant to inactive seat junk in {sp:?}");
            assert_eq!(vd1, vd2, "v_dec must be bit-for-bit invariant to inactive seat junk in {sp:?}");
            assert_eq!(va1, va2, "v_after must be bit-for-bit invariant to inactive seat junk in {sp:?}");

            // Value heads must be valid distributions on active seats and exact 0.0 on inactive seats.
            assert!((vd1.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            assert!((va1.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            for k in 3..MAX_PLAYERS {
                assert_eq!(vd1[k], 0.0);
                assert_eq!(va1[k], 0.0);
            }

            // Subphase gating: verify exact active vs INACTIVE_LOGIT (-1e9) slots.
            for a in 0..NUM_ACTIONS {
                let expected_active = match sp {
                    RlSubphase::MarketAction => a < 35 || a == ACT_PASS,
                    RlSubphase::CrowHire => a < 5 || a == ACT_PASS,
                    RlSubphase::PantherDismiss
                    | RlSubphase::ButterflyDismiss
                    | RlSubphase::SkunkDismiss
                    | RlSubphase::AlligatorDismiss => (5..35).contains(&a) || a == ACT_PASS,
                    RlSubphase::RaccoonPile => ((74..74 + 3).contains(&a)) || a == ACT_PASS,
                    RlSubphase::RaccoonCard => (35..65).contains(&a) || a == ACT_PASS,
                    RlSubphase::HorseMarketCycle => (82..84).contains(&a),
                    RlSubphase::PigPlacement => (65..65 + 3).contains(&a) || a == ACT_PIG_TOON_DECK,
                };
                if expected_active {
                    assert!(
                        l1[a] > -1e8 && l1[a].is_finite(),
                        "expected active logit at action {a} in {sp:?}, got {}",
                        l1[a]
                    );
                } else {
                    assert_eq!(
                        l1[a], INACTIVE_LOGIT,
                        "expected INACTIVE_LOGIT at action {a} in {sp:?}, got {}",
                        l1[a]
                    );
                }
            }
        }

        // forward_v_after must match channel 1 of forward_one_with_v_after bit-for-bit.
        let va_direct = loaded.forward_v_after(&xs, &xg, &sm);
        let mut l = [0.0f32; NUM_ACTIONS];
        let mut vd = [0.0f32; MAX_PLAYERS];
        let mut va = [0.0f32; MAX_PLAYERS];
        loaded.forward_one_with_v_after(&xs, &xg, &sm, RlSubphase::MarketAction, &mut l, &mut vd, &mut va);
        assert_eq!(va_direct, va);
    }

    #[test]
    fn v3_forward_one_vs_batch_parity() {
        let reg = CardRegistry::new();
        let net = PolicyValueNet::new_v3_deterministic(99);
        let b = 16usize;

        let mut all_xs = Vec::with_capacity(b * MAX_PLAYERS * F_SEAT);
        let mut all_xg = Vec::with_capacity(b * F_GLOBAL);
        let mut all_sm = Vec::with_capacity(b * MAX_PLAYERS);
        let mut subs = Vec::with_capacity(b);
        let mut single_xs = Vec::with_capacity(b);
        let mut single_xg = Vec::with_capacity(b);
        let mut single_sm = Vec::with_capacity(b);

        for i in 0..b {
            let n_players = [2u8, 3, 4, 5, 6][i % 5];
            let mut game = GameState::new(&reg, Season::Season2, n_players, 1000 + i as u64, 2000 + i as u64);
            game.advance_until_decision(&reg);
            let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
            let mut xg = [0.0f32; F_GLOBAL];
            let mut sm = [false; MAX_PLAYERS];
            encode_observation(&game, &reg, &mut xs, &mut xg, &mut sm);
            for k in 0..MAX_PLAYERS {
                all_xs.extend_from_slice(&xs[k]);
            }
            all_xg.extend_from_slice(&xg);
            all_sm.extend_from_slice(&sm);
            subs.push(RlSubphase::from_u8((i % 10) as u8).unwrap());
            single_xs.push(xs);
            single_xg.push(xg);
            single_sm.push(sm);
        }

        let mut b_logits = vec![0.0f32; b * NUM_ACTIONS];
        let mut b_vd = vec![0.0f32; b * MAX_PLAYERS];
        let mut b_va = vec![0.0f32; b * MAX_PLAYERS];
        net.forward_batch_with_v_after(
            &all_xs,
            &all_xg,
            &all_sm,
            &subs,
            b,
            &mut b_logits,
            &mut b_vd,
            &mut b_va,
        );

        let mut b_va_only = vec![0.0f32; b * MAX_PLAYERS];
        net.forward_v_after_batch(&all_xs, &all_xg, &all_sm, b, &mut b_va_only);

        let mut max_logit_diff = 0.0f32;
        let mut max_vd_diff = 0.0f32;
        let mut max_va_diff = 0.0f32;

        for i in 0..b {
            let mut l1 = [0.0f32; NUM_ACTIONS];
            let mut vd1 = [0.0f32; MAX_PLAYERS];
            let mut va1 = [0.0f32; MAX_PLAYERS];
            net.forward_one_with_v_after(
                &single_xs[i],
                &single_xg[i],
                &single_sm[i],
                subs[i],
                &mut l1,
                &mut vd1,
                &mut va1,
            );
            for a in 0..NUM_ACTIONS {
                max_logit_diff = max_logit_diff.max((b_logits[i * NUM_ACTIONS + a] - l1[a]).abs());
            }
            for k in 0..MAX_PLAYERS {
                max_vd_diff = max_vd_diff.max((b_vd[i * MAX_PLAYERS + k] - vd1[k]).abs());
                max_va_diff = max_va_diff.max((b_va[i * MAX_PLAYERS + k] - va1[k]).abs());
                assert_eq!(b_va_only[i * MAX_PLAYERS + k], b_va[i * MAX_PLAYERS + k]);
            }
        }
        assert!(max_logit_diff < 1e-5, "batch vs single logit diff {max_logit_diff}");
        assert!(max_vd_diff < 1e-5, "batch vs single v_dec diff {max_vd_diff}");
        assert!(max_va_diff < 1e-5, "batch vs single v_after diff {max_va_diff}");
    }

    #[test]
    #[ignore]
    fn bench_v3_slot64_native_throughput() {
        use std::time::Instant;

        let reg = CardRegistry::new();
        let net_v3 = PolicyValueNet::new_v3_deterministic(7);
        let net_v2 = PolicyValueNet::new_deterministic(7);

        let b = 16usize;
        let mut all_xs = Vec::with_capacity(b * MAX_PLAYERS * F_SEAT);
        let mut all_xg = Vec::with_capacity(b * F_GLOBAL);
        let mut all_sm = Vec::with_capacity(b * MAX_PLAYERS);
        let mut subs = Vec::with_capacity(b);
        let mut xs0 = [[0.0f32; F_SEAT]; MAX_PLAYERS];
        let mut xg0 = [0.0f32; F_GLOBAL];
        let mut sm0 = [false; MAX_PLAYERS];

        for i in 0..b {
            let n_players = [2u8, 3, 4][i % 3];
            let mut game = GameState::new(&reg, Season::Season2, n_players, 100 + i as u64, 200 + i as u64);
            game.advance_until_decision(&reg);
            let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
            let mut xg = [0.0f32; F_GLOBAL];
            let mut sm = [false; MAX_PLAYERS];
            encode_observation(&game, &reg, &mut xs, &mut xg, &mut sm);
            if i == 0 {
                xs0 = xs;
                xg0 = xg;
                sm0 = sm;
            }
            for k in 0..MAX_PLAYERS {
                all_xs.extend_from_slice(&xs[k]);
            }
            all_xg.extend_from_slice(&xg);
            all_sm.extend_from_slice(&sm);
            subs.push(RlSubphase::MarketAction);
        }

        let mut logits = [0.0f32; NUM_ACTIONS];
        let mut vd = [0.0f32; MAX_PLAYERS];
        let mut va = [0.0f32; MAX_PLAYERS];

        let n_single = 2000usize;
        let t0 = Instant::now();
        for _ in 0..n_single {
            net_v3.forward_one_with_v_after(&xs0, &xg0, &sm0, RlSubphase::MarketAction, &mut logits, &mut vd, &mut va);
        }
        let dt_s = t0.elapsed().as_secs_f64();
        let single_eps = (n_single as f64) / dt_s;

        let t0 = Instant::now();
        let mut acc_va = 0.0f32;
        for _ in 0..n_single {
            let v = net_v3.forward_v_after(&xs0, &xg0, &sm0);
            acc_va += v[0];
        }
        let dt_va = t0.elapsed().as_secs_f64();
        let va_single_eps = (n_single as f64) / dt_va;

        let mut b_logits = vec![0.0f32; b * NUM_ACTIONS];
        let mut b_vd = vec![0.0f32; b * MAX_PLAYERS];
        let mut b_va = vec![0.0f32; b * MAX_PLAYERS];
        let n_batches = 250usize;
        let t0 = Instant::now();
        for _ in 0..n_batches {
            net_v3.forward_batch_with_v_after(&all_xs, &all_xg, &all_sm, &subs, b, &mut b_logits, &mut b_vd, &mut b_va);
        }
        let dt_b = t0.elapsed().as_secs_f64();
        let batch_eps = ((n_batches * b) as f64) / dt_b;

        let t0 = Instant::now();
        for _ in 0..n_batches {
            net_v3.forward_v_after_batch(&all_xs, &all_xg, &all_sm, b, &mut b_va);
        }
        let dt_b_va = t0.elapsed().as_secs_f64();
        let batch_va_eps = ((n_batches * b) as f64) / dt_b_va;

        // v2 baseline comparison
        let t0 = Instant::now();
        for _ in 0..n_single {
            net_v2.forward_one(&xs0, &xg0, &sm0, RlSubphase::MarketAction, &mut logits, &mut vd);
        }
        let v2_single_eps = (n_single as f64) / t0.elapsed().as_secs_f64();

        let t0 = Instant::now();
        for _ in 0..n_batches {
            net_v2.forward_batch(&all_xs, &all_xg, &all_sm, &subs, b, &mut b_logits, &mut b_vd);
        }
        let v2_batch_eps = ((n_batches * b) as f64) / t0.elapsed().as_secs_f64();

        println!(
            "BENCH v3-Slot64 (1T): single={single_eps:.1} evals/s ({:.3} ms), v_after_single={va_single_eps:.1} evals/s, B=16={batch_eps:.1} evals/s ({:.3} ms/eval), B=16_v_after={batch_va_eps:.1} evals/s | v2: single={v2_single_eps:.1}, B=16={v2_batch_eps:.1} (sink={:.3})",
            1000.0 / single_eps,
            1000.0 / batch_eps,
            acc_va + b_logits[0] + b_va[0] + logits[0]
        );
    }
}

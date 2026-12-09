use crate::rl::{
    RlSubphase, ACT_GRID_TARGET_START, ACT_HORSE_KEEP, ACT_MARKET_START, ACT_PASS, ACT_PIG_START,
    ACT_PIG_TOON_DECK, ACT_RACCOON_CARD_START, ACT_RACCOON_PILE_START, CARD_BINS, F_GLOBAL, F_SEAT,
    NUM_ACTIONS,
};
use crate::rng::Xoshiro256PlusPlus;
use crate::state::{MARKET_SLOTS, MAX_PLAYERS};

pub const D_SEAT: usize = 64;
pub const ATTN_HEADS: usize = 2;
pub const HEAD_DIM: usize = D_SEAT / ATTN_HEADS;
pub const D_TRUNK: usize = 192;
pub const D_V: usize = 64;
pub const TRUNK_IN: usize = D_SEAT * 3 + F_GLOBAL;

pub const WEIGHT_MAGIC: [u8; 4] = *b"FTN2";
pub const WEIGHT_VERSION: u32 = 1;
pub const WEIGHT_HEADER_BYTES: usize = 32;

const LN_EPS: f32 = 1e-5;
const INACTIVE_LOGIT: f32 = -1.0e9;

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

/// Pure-Rust v2 Policy-Value Neural Network (~326k params, ~652 KB f16, ~1.30 MB f32 RAM).
#[derive(Clone, Debug)]
pub struct PolicyValueNet {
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

impl PolicyValueNet {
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
        let mut v_max = f32::NEG_INFINITY;
        let mut vs = [0.0f32; D_V];
        for k in 0..MAX_PLAYERS {
            if !seat_mask[k] {
                continue;
            }
            self.v_ws.forward(&e_seat[k], &mut vs);
            for d in 0..D_V {
                vs[d] = silu(vs[d] + vc[d]);
            }
            let logit = dot(&self.v_out.weight, &vs);
            v_logits[k] = logit;
            if logit > v_max {
                v_max = logit;
            }
        }
        out_v_vec.fill(0.0);
        if active_count > 0 {
            let mut sum_exp = 0.0f32;
            for k in 0..MAX_PLAYERS {
                if seat_mask[k] {
                    let e = (v_logits[k] - v_max).exp();
                    out_v_vec[k] = e;
                    sum_exp += e;
                }
            }
            let inv_sum = 1.0 / sum_exp;
            for k in 0..MAX_PLAYERS {
                if seat_mask[k] {
                    out_v_vec[k] *= inv_sum;
                }
            }
        }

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

    /// Batched forward pass (`B >= 1`) over contiguous flattened buffers:
    /// - `x_seat`: `[B * MAX_PLAYERS * F_SEAT]`
    /// - `x_global`: `[B * F_GLOBAL]`
    /// - `seat_mask`: `[B * MAX_PLAYERS]`
    /// - `subphases`: `[B]`
    /// - `out_logits`: `[B * NUM_ACTIONS]`
    /// - `out_v_vec`: `[B * MAX_PLAYERS]`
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
            let mut v_max = f32::NEG_INFINITY;
            let mut vs = [0.0f32; D_V];
            for k in 0..MAX_PLAYERS {
                if !sm[k] {
                    continue;
                }
                self.v_ws.forward(&e_seat[k], &mut vs);
                for d in 0..D_V {
                    vs[d] = silu(vs[d] + vc[d]);
                }
                let logit = dot(&self.v_out.weight, &vs);
                v_logits[k] = logit;
                if logit > v_max {
                    v_max = logit;
                }
            }
            let v_out = &mut out_v_vec[b * MAX_PLAYERS..(b + 1) * MAX_PLAYERS];
            v_out.fill(0.0);
            if active_counts[b] > 0 {
                let mut sum_exp = 0.0f32;
                for k in 0..MAX_PLAYERS {
                    if sm[k] {
                        let e = (v_logits[k] - v_max).exp();
                        v_out[k] = e;
                        sum_exp += e;
                    }
                }
                let inv_sum = 1.0 / sum_exp;
                for k in 0..MAX_PLAYERS {
                    if sm[k] {
                        v_out[k] *= inv_sum;
                    }
                }
            }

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

    /// Serializes weights to versioned little-endian `.bin` `f16` format.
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

        let write_slice = |buf: &mut Vec<u8>, xs: &[f32]| {
            for &v in xs {
                buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
        };
        let write_linear = |buf: &mut Vec<u8>, l: &Linear| {
            write_slice(buf, &l.weight);
            if let Some(b) = &l.bias {
                write_slice(buf, b);
            }
        };
        let write_ln = |buf: &mut Vec<u8>, ln: &LayerNorm| {
            write_slice(buf, &ln.gamma);
            write_slice(buf, &ln.beta);
        };

        write_linear(&mut out, &self.seat_fc1);
        write_ln(&mut out, &self.seat_ln1);
        write_linear(&mut out, &self.seat_fc2);
        write_ln(&mut out, &self.seat_ln2);
        write_ln(&mut out, &self.attn_ln);
        write_linear(&mut out, &self.attn_qkv);
        write_linear(&mut out, &self.attn_o);
        write_linear(&mut out, &self.trunk_in);
        for blk in &self.res_blocks {
            write_ln(&mut out, &blk.ln);
            write_linear(&mut out, &blk.fc1);
            write_linear(&mut out, &blk.fc2);
        }
        write_ln(&mut out, &self.trunk_ln);
        write_linear(&mut out, &self.v_ws);
        write_linear(&mut out, &self.v_wc);
        write_linear(&mut out, &self.v_out);
        write_linear(&mut out, &self.head_market_hire);
        write_linear(&mut out, &self.head_crow_hire);
        write_linear(&mut out, &self.head_grid_target);
        write_linear(&mut out, &self.head_raccoon_card);
        write_linear(&mut out, &self.q_pig);
        write_linear(&mut out, &self.head_pig_toon);
        write_linear(&mut out, &self.q_raccoon_pile);
        write_linear(&mut out, &self.head_horse);
        write_linear(&mut out, &self.head_pass);

        debug_assert_eq!(out.len(), WEIGHT_HEADER_BYTES + num_params * 2);
        out
    }

    /// Loads versioned little-endian `.bin` `f16` weights and unpacks once to `f32`.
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

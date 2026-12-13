use std::fs;

use fliptoons_core::card::{CardRegistry, Season};
use fliptoons_core::nn::{
    Linear, PolicyValueNet, PolicyValueNetV3, V3_ATTN_HEADS, V3_D_TOK, V3_D_TRUNK, V3_D_V,
    V3_FFN_DIM, V3_GLOBAL_SCALARS, V3_HEAD_DIM, V3_NUM_TOKENS, V3_TRUNK_IN,
};
use fliptoons_core::rl::{
    encode_afterstate_observation, RlState, RlSubphase, ACT_GRID_TARGET_START, ACT_HORSE_KEEP,
    ACT_MARKET_START, ACT_PASS, ACT_PIG_START, ACT_PIG_TOON_DECK, ACT_RACCOON_CARD_START,
    ACT_RACCOON_PILE_START, CARD_BINS, F_GLOBAL, F_SEAT, MARKET_SLOT_FEATURES, NUM_ACTIONS,
};
use fliptoons_core::rng::{splitmix64, Xoshiro256PlusPlus};
use fliptoons_core::state::{GameState, Phase, MARKET_SLOTS, MAX_PLAYERS};

const INACTIVE_LOGIT: f32 = -1.0e9;
const V3_INV_SQRT_D: f32 = 1.0 / 8.0;
const F1_V_AFTER_MAE_GATE: f64 = 0.001;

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
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[inline]
fn masked_softmax_8(
    logits: &[f32; MAX_PLAYERS],
    seat_mask: &[bool; MAX_PLAYERS],
    active_count: usize,
    out: &mut [f32; MAX_PLAYERS],
) {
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

struct W8A16Linear {
    in_dim: usize,
    out_dim: usize,
    weight_q: Vec<i8>,
    scale_w: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl W8A16Linear {
    fn from_linear(l: &Linear) -> Self {
        let in_dim = l.in_dim;
        let out_dim = l.out_dim;
        let mut weight_q = vec![0i8; out_dim * in_dim];
        let mut scale_w = vec![0.0f32; out_dim];

        for o in 0..out_dim {
            let row = &l.weight[o * in_dim..(o + 1) * in_dim];
            let mut max_abs = 0.0f32;
            for &v in row {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let scale = max_abs / 127.0;
            let inv_scale = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
            scale_w[o] = scale;
            let qrow = &mut weight_q[o * in_dim..(o + 1) * in_dim];
            for i in 0..in_dim {
                qrow[i] = (row[i] * inv_scale).round().clamp(-127.0, 127.0) as i8;
            }
        }

        Self {
            in_dim,
            out_dim,
            weight_q,
            scale_w,
            bias: l.bias.clone(),
        }
    }

    fn forward(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);

        let mut max_abs = 0.0f32;
        for &v in input {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale_x = max_abs / 16383.0;
        let inv_sx = if max_abs > 0.0 { 16383.0 / max_abs } else { 0.0 };

        let mut x_q = [0i16; 512];
        debug_assert!(self.in_dim <= x_q.len());
        for i in 0..self.in_dim {
            x_q[i] = (input[i] * inv_sx).round().clamp(-16383.0, 16383.0) as i16;
        }

        for o in 0..self.out_dim {
            let qrow = &self.weight_q[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = 0i32;
            for i in 0..self.in_dim {
                acc += (qrow[i] as i32) * (x_q[i] as i32);
            }
            let bias = self.bias.as_ref().map_or(0.0, |b| b[o]);
            output[o] = bias + (acc as f32) * (self.scale_w[o] * scale_x);
        }
    }
}

struct W8A16AttnLayer {
    attn_qkv: W8A16Linear,
    attn_o: W8A16Linear,
    ffn_fc1: W8A16Linear,
    ffn_fc2: W8A16Linear,
}

struct W8A16ResBlock {
    fc1: W8A16Linear,
    fc2: W8A16Linear,
}

/// Hybrid W8A16 mirror of PolicyValueNetV3: all backbone GEMMs quantized to row-wise i8 weights
/// + dynamic i16 activations; LN, embeddings, scaled dot-product attention, and value/policy heads in f32.
struct W8A16V3Eval<'a> {
    base: &'a PolicyValueNetV3,
    seat_fc1: W8A16Linear,
    seat_fc2: W8A16Linear,
    mkt_fc1: W8A16Linear,
    mkt_fc2: W8A16Linear,
    attn_layers: [W8A16AttnLayer; 2],
    trunk_in_fc: W8A16Linear,
    res_blocks: [W8A16ResBlock; 3],
}

impl<'a> W8A16V3Eval<'a> {
    fn from_v3(base: &'a PolicyValueNetV3) -> Self {
        let q_attn = |i: usize| W8A16AttnLayer {
            attn_qkv: W8A16Linear::from_linear(&base.attn_layers[i].attn_qkv),
            attn_o: W8A16Linear::from_linear(&base.attn_layers[i].attn_o),
            ffn_fc1: W8A16Linear::from_linear(&base.attn_layers[i].ffn_fc1),
            ffn_fc2: W8A16Linear::from_linear(&base.attn_layers[i].ffn_fc2),
        };
        let q_res = |i: usize| W8A16ResBlock {
            fc1: W8A16Linear::from_linear(&base.res_blocks[i].fc1),
            fc2: W8A16Linear::from_linear(&base.res_blocks[i].fc2),
        };
        Self {
            base,
            seat_fc1: W8A16Linear::from_linear(&base.seat_fc1),
            seat_fc2: W8A16Linear::from_linear(&base.seat_fc2),
            mkt_fc1: W8A16Linear::from_linear(&base.mkt_fc1),
            mkt_fc2: W8A16Linear::from_linear(&base.mkt_fc2),
            attn_layers: [q_attn(0), q_attn(1)],
            trunk_in_fc: W8A16Linear::from_linear(&base.trunk_in_fc),
            res_blocks: [q_res(0), q_res(1), q_res(2)],
        }
    }

    fn encode_trunk_one(
        &self,
        x_seat: &[[f32; F_SEAT]; MAX_PLAYERS],
        x_global: &[f32; F_GLOBAL],
        seat_mask: &[bool; MAX_PLAYERS],
    ) -> ([[f32; V3_D_TOK]; V3_NUM_TOKENS], [f32; V3_D_TRUNK], usize) {
        let mut x = [[0.0f32; V3_D_TOK]; V3_NUM_TOKENS];
        let mut tok_mask = [false; V3_NUM_TOKENS];
        let mut active_count = 0usize;

        for k in 0..MAX_PLAYERS {
            if !seat_mask[k] {
                continue;
            }
            tok_mask[k] = true;
            active_count += 1;
            let mut h = [0.0f32; V3_D_TOK];
            self.seat_fc1.forward(&x_seat[k], &mut h);
            self.base.seat_ln1.forward_in_place(&mut h);
            silu_in_place(&mut h);
            self.seat_fc2.forward(&h, &mut x[k]);
            self.base.seat_ln2.forward_in_place(&mut x[k]);
            silu_in_place(&mut x[k]);
            for d in 0..V3_D_TOK {
                x[k][d] += self.base.seat_order_emb[k][d];
            }
        }

        for m in 0..MARKET_SLOTS {
            let idx = MAX_PLAYERS + m;
            tok_mask[idx] = true;
            let slot_in = &x_global[m * MARKET_SLOT_FEATURES..(m + 1) * MARKET_SLOT_FEATURES];
            let mut h = [0.0f32; V3_D_TOK];
            self.mkt_fc1.forward(slot_in, &mut h);
            self.base.mkt_ln1.forward_in_place(&mut h);
            silu_in_place(&mut h);
            self.mkt_fc2.forward(&h, &mut x[idx]);
            self.base.mkt_ln2.forward_in_place(&mut x[idx]);
            silu_in_place(&mut x[idx]);
            for d in 0..V3_D_TOK {
                x[idx][d] += self.base.mkt_slot_emb[m][d];
            }
        }

        let attn_scale = 1.0f32 / (V3_HEAD_DIM as f32).sqrt();
        for (l_idx, q_layer) in self.attn_layers.iter().enumerate() {
            let f_layer = &self.base.attn_layers[l_idx];
            let mut q = [[0.0f32; V3_D_TOK]; V3_NUM_TOKENS];
            let mut k_mat = [[0.0f32; V3_D_TOK]; V3_NUM_TOKENS];
            let mut v_mat = [[0.0f32; V3_D_TOK]; V3_NUM_TOKENS];

            for t in 0..V3_NUM_TOKENS {
                if !tok_mask[t] {
                    continue;
                }
                let mut u = [0.0f32; V3_D_TOK];
                f_layer.attn_ln.forward(&x[t], &mut u);
                let mut qkv = [0.0f32; V3_D_TOK * 3];
                q_layer.attn_qkv.forward(&u, &mut qkv);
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
                q_layer.attn_o.forward(&ctx, &mut proj);
                for d in 0..V3_D_TOK {
                    x[i][d] += proj[d];
                }
            }

            let mut u = [0.0f32; V3_D_TOK];
            let mut mid = [0.0f32; V3_FFN_DIM];
            let mut ffn_out = [0.0f32; V3_D_TOK];
            for i in 0..V3_NUM_TOKENS {
                if !tok_mask[i] {
                    continue;
                }
                f_layer.ffn_ln.forward(&x[i], &mut u);
                q_layer.ffn_fc1.forward(&u, &mut mid);
                silu_in_place(&mut mid);
                q_layer.ffn_fc2.forward(&mid, &mut ffn_out);
                for d in 0..V3_D_TOK {
                    x[i][d] += ffn_out[d];
                }
            }
        }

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
        trunk_in[V3_D_TOK * 5..V3_D_TOK * 5 + V3_GLOBAL_SCALARS]
            .copy_from_slice(&x_global[MARKET_SLOTS * MARKET_SLOT_FEATURES..F_GLOBAL]);

        let mut h_trunk = [0.0f32; V3_D_TRUNK];
        self.trunk_in_fc.forward(&trunk_in, &mut h_trunk);

        let mut tmp_norm = [0.0f32; V3_D_TRUNK];
        let mut tmp_mid = [0.0f32; V3_D_TRUNK];
        let mut tmp_out = [0.0f32; V3_D_TRUNK];
        for (b_idx, q_blk) in self.res_blocks.iter().enumerate() {
            let f_blk = &self.base.res_blocks[b_idx];
            f_blk.ln.forward(&h_trunk, &mut tmp_norm);
            q_blk.fc1.forward(&tmp_norm, &mut tmp_mid);
            silu_in_place(&mut tmp_mid);
            q_blk.fc2.forward(&tmp_mid, &mut tmp_out);
            for d in 0..V3_D_TRUNK {
                h_trunk[d] += tmp_out[d];
            }
        }
        self.base.trunk_ln.forward_in_place(&mut h_trunk);

        (x, h_trunk, active_count)
    }

    fn forward_one_full(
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

        // Value heads (f32)
        let mut vc = [0.0f32; V3_D_V];
        self.base.v_wc.forward(&h_trunk, &mut vc);
        let mut logits_dec = [f32::NEG_INFINITY; MAX_PLAYERS];
        let mut logits_after = [f32::NEG_INFINITY; MAX_PLAYERS];
        let mut vs = [0.0f32; V3_D_V];
        let w_dec = &self.base.v_out.weight[0..V3_D_V];
        let w_after = &self.base.v_out.weight[V3_D_V..V3_D_V * 2];
        for k in 0..MAX_PLAYERS {
            if !seat_mask[k] {
                continue;
            }
            self.base.v_ws.forward(&x[k], &mut vs);
            for d in 0..V3_D_V {
                vs[d] = silu(vs[d] + vc[d]);
            }
            logits_dec[k] = dot(w_dec, &vs);
            logits_after[k] = dot(w_after, &vs);
        }
        masked_softmax_8(&logits_dec, seat_mask, active_count, out_v_dec);
        masked_softmax_8(&logits_after, seat_mask, active_count, out_v_after);

        // Policy heads (f32)
        out_logits.fill(INACTIVE_LOGIT);
        match subphase {
            RlSubphase::MarketAction => {
                let mut q_vec = [0.0f32; V3_D_TOK];
                self.base.q_market_hire.forward(&h_trunk, &mut q_vec);
                for m in 0..MARKET_SLOTS {
                    out_logits[ACT_MARKET_START + m] =
                        dot(&q_vec, &x[MAX_PLAYERS + m]) * V3_INV_SQRT_D
                            + self.base.b_market_hire[m];
                }
                self.base.head_grid_target.forward(
                    &h_trunk,
                    &mut out_logits[ACT_GRID_TARGET_START..ACT_GRID_TARGET_START + CARD_BINS],
                );
                self.base
                    .head_pass
                    .forward(&h_trunk, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::CrowHire => {
                let mut q_vec = [0.0f32; V3_D_TOK];
                self.base.q_crow_hire.forward(&h_trunk, &mut q_vec);
                for m in 0..MARKET_SLOTS {
                    out_logits[ACT_MARKET_START + m] =
                        dot(&q_vec, &x[MAX_PLAYERS + m]) * V3_INV_SQRT_D + self.base.b_crow_hire[m];
                }
                self.base
                    .head_pass
                    .forward(&h_trunk, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::PantherDismiss
            | RlSubphase::ButterflyDismiss
            | RlSubphase::SkunkDismiss
            | RlSubphase::AlligatorDismiss => {
                self.base.head_grid_target.forward(
                    &h_trunk,
                    &mut out_logits[ACT_GRID_TARGET_START..ACT_GRID_TARGET_START + CARD_BINS],
                );
                self.base
                    .head_pass
                    .forward(&h_trunk, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::RaccoonPile => {
                let mut q_vec = [0.0f32; V3_D_TOK];
                self.base.q_raccoon_pile.forward(&h_trunk, &mut q_vec);
                for j in 0..MAX_PLAYERS {
                    if seat_mask[j] {
                        out_logits[ACT_RACCOON_PILE_START + j] =
                            dot(&q_vec, &x[j]) * V3_INV_SQRT_D;
                    }
                }
                self.base
                    .head_pass
                    .forward(&h_trunk, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::RaccoonCard => {
                self.base.head_raccoon_card.forward(
                    &h_trunk,
                    &mut out_logits[ACT_RACCOON_CARD_START..ACT_RACCOON_CARD_START + CARD_BINS],
                );
                self.base
                    .head_pass
                    .forward(&h_trunk, &mut out_logits[ACT_PASS..ACT_PASS + 1]);
            }
            RlSubphase::HorseMarketCycle => {
                self.base
                    .head_horse
                    .forward(&h_trunk, &mut out_logits[ACT_HORSE_KEEP..ACT_HORSE_KEEP + 2]);
            }
            RlSubphase::PigPlacement => {
                let mut q_vec = [0.0f32; V3_D_TOK];
                self.base.q_pig.forward(&h_trunk, &mut q_vec);
                for j in 0..MAX_PLAYERS {
                    if seat_mask[j] {
                        out_logits[ACT_PIG_START + j] = dot(&q_vec, &x[j]) * V3_INV_SQRT_D;
                    }
                }
                self.base.head_pig_toon.forward(
                    &h_trunk,
                    &mut out_logits[ACT_PIG_TOON_DECK..ACT_PIG_TOON_DECK + 1],
                );
            }
        }
    }

    fn forward_v_after(
        &self,
        x_seat: &[[f32; F_SEAT]; MAX_PLAYERS],
        x_global: &[f32; F_GLOBAL],
        seat_mask: &[bool; MAX_PLAYERS],
    ) -> [f32; MAX_PLAYERS] {
        let (x, h_trunk, active_count) = self.encode_trunk_one(x_seat, x_global, seat_mask);
        let mut vc = [0.0f32; V3_D_V];
        self.base.v_wc.forward(&h_trunk, &mut vc);
        let mut logits_after = [f32::NEG_INFINITY; MAX_PLAYERS];
        let mut vs = [0.0f32; V3_D_V];
        let w_after = &self.base.v_out.weight[V3_D_V..V3_D_V * 2];
        for k in 0..MAX_PLAYERS {
            if !seat_mask[k] {
                continue;
            }
            self.base.v_ws.forward(&x[k], &mut vs);
            for d in 0..V3_D_V {
                vs[d] = silu(vs[d] + vc[d]);
            }
            logits_after[k] = dot(w_after, &vs);
        }
        let mut out_v_after = [0.0f32; MAX_PLAYERS];
        masked_softmax_8(&logits_after, seat_mask, active_count, &mut out_v_after);
        out_v_after
    }
}

#[derive(Default)]
struct ScalarStats {
    pairs: Vec<(f64, f64)>,
}

impl ScalarStats {
    fn push(&mut self, y_ref: f32, y_q: f32) {
        self.pairs.push((y_ref as f64, y_q as f64));
    }

    fn mae(&self) -> f64 {
        if self.pairs.is_empty() {
            return 0.0;
        }
        let s: f64 = self.pairs.iter().map(|(a, b)| (a - b).abs()).sum();
        s / (self.pairs.len() as f64)
    }

    fn max_abs_diff(&self) -> f64 {
        self.pairs
            .iter()
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()))
    }

    fn r2(&self) -> f64 {
        if self.pairs.is_empty() {
            return 0.0;
        }
        let n = self.pairs.len() as f64;
        let mean_y: f64 = self.pairs.iter().map(|(y, _)| *y).sum::<f64>() / n;
        let ss_res: f64 = self.pairs.iter().map(|(y, q)| (y - q) * (y - q)).sum();
        let ss_tot: f64 = self
            .pairs
            .iter()
            .map(|(y, _)| (y - mean_y) * (y - mean_y))
            .sum();
        if ss_tot <= 1e-12 {
            1.0
        } else {
            1.0 - ss_res / ss_tot
        }
    }
}

fn sample_softmax_legal(
    logits: &[f32; NUM_ACTIONS],
    mask: &[bool; NUM_ACTIONS],
    rng: &mut Xoshiro256PlusPlus,
) -> Option<usize> {
    let mut max_l = f32::NEG_INFINITY;
    let mut count = 0usize;
    for a in 0..NUM_ACTIONS {
        if mask[a] {
            count += 1;
            if logits[a] > max_l {
                max_l = logits[a];
            }
        }
    }
    if count == 0 {
        return None;
    }
    let mut weights = [0.0f64; NUM_ACTIONS];
    let mut sum_w = 0.0f64;
    for a in 0..NUM_ACTIONS {
        if mask[a] {
            let w = ((logits[a] - max_l) as f64).exp();
            weights[a] = w;
            sum_w += w;
        }
    }
    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * sum_w;
    let mut acc = 0.0f64;
    let mut last_legal = 0usize;
    for a in 0..NUM_ACTIONS {
        if mask[a] {
            last_legal = a;
            acc += weights[a];
            if acc >= u {
                return Some(a);
            }
        }
    }
    Some(last_legal)
}

fn argmax_legal(logits: &[f32; NUM_ACTIONS], mask: &[bool; NUM_ACTIONS]) -> usize {
    let mut best_a = 0usize;
    let mut best_l = f32::NEG_INFINITY;
    for a in 0..NUM_ACTIONS {
        if mask[a] && logits[a] > best_l {
            best_l = logits[a];
            best_a = a;
        }
    }
    best_a
}

pub fn run_diag_f1(weights_path: &str, seed: u64) -> Result<(), String> {
    let bytes = fs::read(weights_path)
        .map_err(|e| format!("failed to read weights '{weights_path}': {e}"))?;
    let net = PolicyValueNet::from_f16_bytes(&bytes)
        .map_err(|e| format!("failed to parse weights '{weights_path}': {e}"))?;
    let v3 = match &net {
        PolicyValueNet::V3(v3) => v3,
        PolicyValueNet::V2(_) => {
            return Err(format!(
                "diag-f1 requires an FTN3 (v3) checkpoint, got FTN2 at '{weights_path}'"
            ));
        }
    };

    let q_net = W8A16V3Eval::from_v3(v3);
    let reg = CardRegistry::default();

    let per_n_target = 100usize; // 100 each for 2P/3P/4P = 300 total states
    let mut all_v_after = ScalarStats::default();
    let mut all_v_dec = ScalarStats::default();
    let mut total_dec_states = 0usize;
    let mut total_after_states = 0usize;
    let mut total_argmax_match = 0usize;

    println!("=== Gate F1 PTQ W8A16 Drift Diagnostic (FTN3) ===");
    println!("weights: {weights_path} (params={}) | seed={seed}", v3.param_count());
    println!("N  | DecN | AfterN | V_after MAE | V_after Max | V_after R2 | V_dec MAE  | Argmax Match");
    println!("---+------+--------+-------------+-------------+------------+------------+-------------");

    for &n_players in &[2u8, 3u8, 4u8] {
        let mut n_v_after = ScalarStats::default();
        let mut n_v_dec = ScalarStats::default();
        let mut dec_count = 0usize;
        let mut after_count = 0usize;
        let mut argmax_match = 0usize;
        let mut game_idx = 0u64;

        while (dec_count < per_n_target || after_count < per_n_target) && game_idx < 4000 {
            let g_seed = splitmix64(
                seed ^ ((n_players as u64) << 48)
                    ^ game_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            game_idx += 1;
            let mut rl = RlState::new(GameState::new(
                &reg,
                Season::Season2,
                n_players,
                g_seed,
                g_seed ^ 0x55AA,
            ));
            let mut meta = rl.advance_to_decision_or_terminal(&reg);
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(g_seed ^ 0xCAFE);
            let mut step_idx = 0usize;

            while !meta.done && (dec_count < per_n_target || after_count < per_n_target) {
                let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                let mut xg = [0.0f32; F_GLOBAL];
                let mut sm = [false; MAX_PLAYERS];
                rl.encode_observation(&reg, &mut xs, &mut xg, &mut sm);
                let sp = rl.rl_subphase();

                let mut mask = [false; NUM_ACTIONS];
                rl.fill_action_mask(&reg, &mut mask);

                let mut logits_f = [0.0f32; NUM_ACTIONS];
                let mut v_dec_f = [0.0f32; MAX_PLAYERS];
                let mut v_after_f = [0.0f32; MAX_PLAYERS];
                v3.forward_one_full(
                    &xs,
                    &xg,
                    &sm,
                    sp,
                    &mut logits_f,
                    &mut v_dec_f,
                    &mut v_after_f,
                );

                // Stride sampling across turns for diverse rounds/subphases.
                if dec_count < per_n_target && (step_idx % 3 == 0) {
                    let mut logits_q = [0.0f32; NUM_ACTIONS];
                    let mut v_dec_q = [0.0f32; MAX_PLAYERS];
                    let mut v_after_q = [0.0f32; MAX_PLAYERS];
                    q_net.forward_one_full(
                        &xs,
                        &xg,
                        &sm,
                        sp,
                        &mut logits_q,
                        &mut v_dec_q,
                        &mut v_after_q,
                    );

                    for k in 0..MAX_PLAYERS {
                        if sm[k] {
                            n_v_dec.push(v_dec_f[k], v_dec_q[k]);
                            all_v_dec.push(v_dec_f[k], v_dec_q[k]);
                        }
                    }
                    if argmax_legal(&logits_f, &mask) == argmax_legal(&logits_q, &mask) {
                        argmax_match += 1;
                        total_argmax_match += 1;
                    }
                    dec_count += 1;
                    total_dec_states += 1;
                }

                let Some(act) = sample_softmax_legal(&logits_f, &mask, &mut rng) else {
                    break;
                };
                let (next_meta, after_opt) = rl
                    .step_with_afterstate(&reg, act)
                    .map_err(|e| format!("step_with_afterstate failed: {e:?}"))?;
                meta = next_meta;
                step_idx += 1;

                if after_count < per_n_target {
                    if let Some(sa) = after_opt {
                        if sa.phase == Phase::Flip {
                            let mut axs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                            let mut axg = [0.0f32; F_GLOBAL];
                            let mut asm = [false; MAX_PLAYERS];
                            encode_afterstate_observation(&sa, &reg, &mut axs, &mut axg, &mut asm);
                            let va_f = v3.forward_v_after(&axs, &axg, &asm);
                            let va_q = q_net.forward_v_after(&axs, &axg, &asm);
                            for k in 0..MAX_PLAYERS {
                                if asm[k] {
                                    n_v_after.push(va_f[k], va_q[k]);
                                    all_v_after.push(va_f[k], va_q[k]);
                                }
                            }
                            after_count += 1;
                            total_after_states += 1;
                        }
                    }
                }
            }
        }

        let match_pct = 100.0 * (argmax_match as f64) / (dec_count.max(1) as f64);
        println!(
            "{n_players}P | {dec_count:>4} | {after_count:>6} | {:>11.6} | {:>11.6} | {:>10.6} | {:>10.6} | {:>5.1}% ({argmax_match}/{dec_count})",
            n_v_after.mae(),
            n_v_after.max_abs_diff(),
            n_v_after.r2(),
            n_v_dec.mae(),
            match_pct,
        );
    }

    let overall_mae = all_v_after.mae();
    let overall_max = all_v_after.max_abs_diff();
    let overall_r2 = all_v_after.r2();
    let overall_vdec_mae = all_v_dec.mae();
    let overall_match_pct =
        100.0 * (total_argmax_match as f64) / (total_dec_states.max(1) as f64);

    println!("---+------+--------+-------------+-------------+------------+------------+-------------");
    println!(
        "ALL| {total_dec_states:>4} | {total_after_states:>6} | {overall_mae:>11.6} | {overall_max:>11.6} | {overall_r2:>10.6} | {overall_vdec_mae:>10.6} | {overall_match_pct:>5.1}% ({total_argmax_match}/{total_dec_states})"
    );
    let pass = overall_mae <= F1_V_AFTER_MAE_GATE;
    println!(
        "\nGate F1 PTQ verdict (V_after MAE <= {F1_V_AFTER_MAE_GATE:.3}): {} (measured MAE = {overall_mae:.6})",
        if pass { "PASS" } else { "FAIL" }
    );

    Ok(())
}

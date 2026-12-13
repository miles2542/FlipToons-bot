use crate::card::{CardId, CardRegistry};
use crate::nn::PolicyValueNet;
use crate::rl::{
    encode_afterstate_observation, RlState, ACT_MARKET_START, ACT_PASS, F_GLOBAL, F_SEAT,
    NUM_ACTIONS,
};
use crate::rng::splitmix64;
use crate::search::is_final_market_turn;
use crate::search_v3::{
    advance_until_decision_or_flip, evaluate_final_state_win_probs, is_special_subphase,
    legal_softmax, rotate_v_vec_to_absolute, MAX_NN_BATCH,
};
use crate::state::{Phase, MAX_PLAYERS};

const NO_CHILD: u32 = u32::MAX;
const PUCT_FINAL_LEAF_MC_FLIPS: u32 = 128;
const MAX_SELECT_DEPTH: usize = 128;

#[derive(Clone, Copy, Debug)]
pub(crate) struct MctsEdge {
    pub(crate) action_id: u16,
    pub(crate) prior: f32,
    pub(crate) child: u32,
}

#[derive(Clone, Debug)]
pub(crate) enum MctsNodeKind {
    Decision {
        expanded: bool,
        edges_start: u32,
        edges_len: u16,
    },
    FlipChance {
        cached_v: Option<[f64; MAX_PLAYERS]>,
    },
    Terminal {
        cached_v: Option<[f64; MAX_PLAYERS]>,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct MctsNode {
    pub(crate) state: RlState,
    pub(crate) depth: u16,
    pub(crate) visits: u32,
    pub(crate) w_vec: [f64; MAX_PLAYERS],
    pub(crate) v_prior: [f64; MAX_PLAYERS],
    pub(crate) kind: MctsNodeKind,
}

#[derive(Clone, Debug)]
pub(crate) struct MctsTree {
    pub(crate) cand_idx: usize,
    pub(crate) world_idx: u32,
    pub(crate) num_players: usize,
    pub(crate) nodes: Vec<MctsNode>,
    pub(crate) edges: Vec<MctsEdge>,
}

/// Selects top-B legal canonical actions (B=4 in market, B=6 in Final Market or special subphases),
/// always retaining `Pass` and special-power market hires (Crow/Raccoon/Pig) when legal.
pub(crate) fn select_top_b_actions(
    rl: &RlState,
    probs: &[f32; NUM_ACTIONS],
    mask: &[bool; NUM_ACTIONS],
) -> Vec<(usize, f32)> {
    let b = if is_final_market_turn(&rl.game) || is_special_subphase(rl.game.subphase) {
        6
    } else {
        4
    };

    let mut legal: Vec<(usize, f32)> = (0..NUM_ACTIONS)
        .filter(|&a| mask[a])
        .map(|a| (a, probs[a]))
        .collect();
    // Deterministic descending prior order with ascending action_id tie-break.
    legal.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut chosen: Vec<(usize, f32)> = legal.into_iter().take(b).collect();

    if mask[ACT_PASS] && !chosen.iter().any(|&(a, _)| a == ACT_PASS) {
        chosen.push((ACT_PASS, probs[ACT_PASS]));
    }

    if !is_special_subphase(rl.game.subphase) {
        for slot in 0..rl.game.market.len() {
            let aid = ACT_MARKET_START + slot;
            if aid < NUM_ACTIONS && mask[aid] {
                if let Some(ci) = rl.game.market[slot] {
                    if matches!(ci.card, CardId::CROW | CardId::RACCOON | CardId::PIG)
                        && !chosen.iter().any(|&(a, _)| a == aid)
                    {
                        chosen.push((aid, probs[aid]));
                    }
                }
            }
        }
    }

    let mut sum = 0.0f32;
    for &mut (_, ref mut p) in &mut chosen {
        *p = p.max(1e-5);
        sum += *p;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for &mut (_, ref mut p) in &mut chosen {
            *p *= inv;
        }
    }
    chosen
}

impl MctsTree {
    pub(crate) fn new_terminal(
        cand_idx: usize,
        world_idx: u32,
        num_players: usize,
        state: RlState,
        v_vec: [f64; MAX_PLAYERS],
    ) -> Self {
        let node = MctsNode {
            state,
            depth: 0,
            visits: 1,
            w_vec: v_vec,
            v_prior: v_vec,
            kind: MctsNodeKind::Terminal {
                cached_v: Some(v_vec),
            },
        };
        Self {
            cand_idx,
            world_idx,
            num_players,
            nodes: vec![node],
            edges: Vec::new(),
        }
    }

    pub(crate) fn new_decision_root(
        cand_idx: usize,
        world_idx: u32,
        num_players: usize,
        state: RlState,
        v_dec: [f64; MAX_PLAYERS],
        top_actions: &[(usize, f32)],
    ) -> Self {
        let mut edges = Vec::with_capacity(top_actions.len() * 8);
        for &(aid, pr) in top_actions {
            edges.push(MctsEdge {
                action_id: aid as u16,
                prior: pr,
                child: NO_CHILD,
            });
        }
        let edges_len = edges.len() as u16;
        let root = MctsNode {
            state,
            depth: 0,
            visits: 1,
            w_vec: v_dec,
            v_prior: v_dec,
            kind: MctsNodeKind::Decision {
                expanded: true,
                edges_start: 0,
                edges_len,
            },
        };
        let mut nodes = Vec::with_capacity(32);
        nodes.push(root);
        Self {
            cand_idx,
            world_idx,
            num_players,
            nodes,
            edges,
        }
    }

    #[inline]
    pub(crate) fn is_terminal_root(&self) -> bool {
        matches!(self.nodes[0].kind, MctsNodeKind::Terminal { .. })
    }

    #[inline]
    pub(crate) fn root_q_hero(&self, hero: usize) -> f64 {
        let root = &self.nodes[0];
        if root.visits == 0 {
            return 0.0;
        }
        let (edges_start, edges_len) = match root.kind {
            MctsNodeKind::Decision {
                expanded: true,
                edges_start,
                edges_len,
            } if edges_len > 0 => (edges_start as usize, edges_len as usize),
            _ => return root.w_vec[hero] / (root.visits as f64),
        };

        let mut max_visits = 0u32;
        for ei in edges_start..(edges_start + edges_len) {
            let child = self.edges[ei].child;
            if child != NO_CHILD {
                let v = self.nodes[child as usize].visits;
                if v > max_visits {
                    max_visits = v;
                }
            }
        }
        if max_visits == 0 {
            return root.w_vec[hero] / (root.visits as f64);
        }

        if max_visits == 1 {
            let p = root.state.game.active_player as usize;
            let mut best_q_p = f64::NEG_INFINITY;
            let mut best_q_hero = root.w_vec[hero] / (root.visits as f64);
            for ei in edges_start..(edges_start + edges_len) {
                let child = self.edges[ei].child;
                if child != NO_CHILD {
                    let cn = &self.nodes[child as usize];
                    if cn.visits > 0 {
                        let q_p = cn.w_vec[p] / (cn.visits as f64);
                        if q_p > best_q_p {
                            best_q_p = q_p;
                            best_q_hero = cn.w_vec[hero] / (cn.visits as f64);
                        }
                    }
                }
            }
            return best_q_hero;
        }

        // Concentrate on top-visited root children (>= 2/3 of max_visits) with quadratic
        // visit weights so suboptimal exploratory root edges do not bias root_q_hero.
        let mut w_sum = 0.0f64;
        let mut q_sum = 0.0f64;
        for ei in edges_start..(edges_start + edges_len) {
            let child = self.edges[ei].child;
            if child != NO_CHILD {
                let cn = &self.nodes[child as usize];
                if cn.visits > 0 && cn.visits.saturating_mul(3) >= max_visits.saturating_mul(2) {
                    let vf = cn.visits as f64;
                    let weight = vf * vf;
                    w_sum += weight;
                    q_sum += weight * (cn.w_vec[hero] / vf);
                }
            }
        }
        if w_sum > 0.0 {
            q_sum / w_sum
        } else {
            root.w_vec[hero] / (root.visits as f64)
        }
    }

    #[inline]
    fn backup(&mut self, path: &[u32], val: &[f64; MAX_PLAYERS]) {
        let n = self.num_players;
        for &ni in path {
            let node = &mut self.nodes[ni as usize];
            node.visits += 1;
            for s in 0..n {
                node.w_vec[s] += val[s];
            }
        }
    }

    /// Selects the child edge maximizing Max-N PUCT for the node's active player `p`.
    pub(crate) fn select_decision_edge(
        &self,
        node_idx: u32,
        c_puct: f64,
        fpu_penalty: f64,
    ) -> Option<usize> {
        let node = &self.nodes[node_idx as usize];
        let (edges_start, edges_len) = match node.kind {
            MctsNodeKind::Decision {
                expanded: true,
                edges_start,
                edges_len,
            } => (edges_start as usize, edges_len as usize),
            _ => return None,
        };
        if edges_len == 0 {
            return None;
        }
        let p = node.state.game.active_player as usize;
        let sqrt_n = (node.visits.max(1) as f64).sqrt();
        let fpu = (node.v_prior[p] - fpu_penalty).clamp(0.0, 1.0);

        let mut best_edge_idx = edges_start;
        let mut best_score = f64::NEG_INFINITY;
        for ei in edges_start..(edges_start + edges_len) {
            let e = self.edges[ei];
            let (n_child, q_p) = if e.child == NO_CHILD {
                (0u32, fpu)
            } else {
                let cn = &self.nodes[e.child as usize];
                if cn.visits == 0 {
                    (0u32, fpu)
                } else {
                    (cn.visits, cn.w_vec[p] / (cn.visits as f64))
                }
            };
            let score = q_p + c_puct * (e.prior as f64) * sqrt_n / (1.0 + (n_child as f64));
            if score > best_score {
                best_score = score;
                best_edge_idx = ei;
            }
        }
        Some(best_edge_idx)
    }

    fn expand_decision_node(
        &mut self,
        node_idx: u32,
        v_dec: [f64; MAX_PLAYERS],
        top_actions: &[(usize, f32)],
    ) {
        let edges_start = self.edges.len() as u32;
        for &(aid, pr) in top_actions {
            self.edges.push(MctsEdge {
                action_id: aid as u16,
                prior: pr,
                child: NO_CHILD,
            });
        }
        let edges_len = top_actions.len() as u16;
        let node = &mut self.nodes[node_idx as usize];
        node.v_prior = v_dec;
        node.kind = MctsNodeKind::Decision {
            expanded: true,
            edges_start,
            edges_len,
        };
    }

    fn push_child_from_state(&mut self, rl: RlState, depth: u16, stopped: bool) -> u32 {
        let kind = if matches!(rl.game.phase, Phase::FinalFlip | Phase::GameOver) {
            MctsNodeKind::Terminal { cached_v: None }
        } else if rl.game.phase == Phase::Flip {
            MctsNodeKind::FlipChance { cached_v: None }
        } else if stopped {
            // Defensive fallback if 0 legal actions were reported in a non-terminal phase.
            MctsNodeKind::Terminal { cached_v: None }
        } else {
            MctsNodeKind::Decision {
                expanded: false,
                edges_start: 0,
                edges_len: 0,
            }
        };
        let idx = self.nodes.len() as u32;
        self.nodes.push(MctsNode {
            state: rl,
            depth,
            visits: 0,
            w_vec: [0.0; MAX_PLAYERS],
            v_prior: [0.0; MAX_PLAYERS],
            kind,
        });
        idx
    }
}

pub(crate) struct PuctEnsemble {
    trees: Vec<MctsTree>,
    cand_active: Vec<bool>,
    base_seed: u64,
    c_puct: f64,
    fpu_penalty: f64,
    sims_done: u32,
}

struct PendingLeaf {
    tree_idx: usize,
    node_idx: u32,
    path: Vec<u32>,
}

impl PuctEnsemble {
    pub(crate) fn new(
        num_cands: usize,
        base_seed: u64,
        c_puct: f64,
        fpu_penalty: f64,
    ) -> Self {
        Self {
            trees: Vec::new(),
            cand_active: vec![false; num_cands],
            base_seed,
            c_puct,
            fpu_penalty,
            sims_done: 0,
        }
    }

    pub(crate) fn set_cand_active(&mut self, cand_idx: usize, active: bool) {
        if cand_idx < self.cand_active.len() {
            self.cand_active[cand_idx] = active;
        }
    }

    pub(crate) fn push_tree(&mut self, tree: MctsTree) {
        self.trees.push(tree);
    }

    pub(crate) fn trees(&self) -> &[MctsTree] {
        &self.trees
    }

    pub(crate) fn sims_done(&self) -> u32 {
        self.sims_done
    }

    pub(crate) fn active_tree_count(&self) -> usize {
        self.trees
            .iter()
            .filter(|t| self.cand_active.get(t.cand_idx).copied().unwrap_or(false) && !t.is_terminal_root())
            .count()
    }

    /// Runs `n_sims` lockstep PUCT simulations across all active `(cand, world)` trees,
    /// batching all newly reached Decision and FlipChance leaves into `MAX_NN_BATCH = 64` chunks.
    pub(crate) fn run_lockstep_sims(
        &mut self,
        n_sims: u32,
        registry: &CardRegistry,
        net: &PolicyValueNet,
        nn_evals: &mut u32,
    ) {
        if n_sims == 0 || self.trees.is_empty() {
            return;
        }

        let mut pending_dec: Vec<PendingLeaf> = Vec::with_capacity(self.trees.len());
        let mut pending_flip: Vec<PendingLeaf> = Vec::with_capacity(self.trees.len());

        for _ in 0..n_sims {
            pending_dec.clear();
            pending_flip.clear();

            // 1. Lockstep selection pass across all active trees.
            for ti in 0..self.trees.len() {
                let ci = self.trees[ti].cand_idx;
                if !self.cand_active.get(ci).copied().unwrap_or(false) {
                    continue;
                }
                if self.trees[ti].is_terminal_root() {
                    continue;
                }

                let mut node_idx = 0u32;
                let mut path = Vec::with_capacity(16);
                path.push(0u32);

                for _step in 0..MAX_SELECT_DEPTH {
                    let kind_tag = match &self.trees[ti].nodes[node_idx as usize].kind {
                        MctsNodeKind::Terminal { cached_v } => {
                            if let Some(v) = *cached_v {
                                self.trees[ti].backup(&path, &v);
                                break;
                            }
                            0u8
                        }
                        MctsNodeKind::FlipChance { cached_v } => {
                            if let Some(v) = *cached_v {
                                self.trees[ti].backup(&path, &v);
                                break;
                            }
                            1u8
                        }
                        MctsNodeKind::Decision { expanded, .. } => {
                            if *expanded {
                                3u8
                            } else {
                                2u8
                            }
                        }
                    };

                    match kind_tag {
                        0 => {
                            // Uncached Terminal leaf: exact/MC PMF DP (0 NN evals).
                            let depth = self.trees[ti].nodes[node_idx as usize].depth;
                            let world_idx = self.trees[ti].world_idx;
                            let leaf_seed = splitmix64(
                                self.base_seed
                                    ^ 0xF1A1_7E00
                                    ^ ((world_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                    ^ ((node_idx as u64) << 16)
                                    ^ (depth as u64),
                            );
                            let v = evaluate_final_state_win_probs(
                                &self.trees[ti].nodes[node_idx as usize].state.game,
                                registry,
                                PUCT_FINAL_LEAF_MC_FLIPS,
                                leaf_seed,
                            );
                            self.trees[ti].nodes[node_idx as usize].kind =
                                MctsNodeKind::Terminal { cached_v: Some(v) };
                            self.trees[ti].backup(&path, &v);
                            break;
                        }
                        1 => {
                            // Stop PUCT at Round r+1 FlipChance V_after leaf (no un-CV'd Round r+2 widening).
                            pending_flip.push(PendingLeaf {
                                tree_idx: ti,
                                node_idx,
                                path,
                            });
                            break;
                        }
                        2 => {
                            // Unexpanded Decision leaf: queue for batched NN forward_batch.
                            pending_dec.push(PendingLeaf {
                                tree_idx: ti,
                                node_idx,
                                path,
                            });
                            break;
                        }
                        _ => {
                            // Expanded Decision node: Max-N PUCT selection.
                            let Some(edge_idx) = self.trees[ti].select_decision_edge(
                                node_idx,
                                self.c_puct,
                                self.fpu_penalty,
                            ) else {
                                let v = self.trees[ti].nodes[node_idx as usize].v_prior;
                                self.trees[ti].backup(&path, &v);
                                break;
                            };
                            let existing_child = self.trees[ti].edges[edge_idx].child;
                            let next_child = if existing_child != NO_CHILD {
                                existing_child
                            } else {
                                let act_id = self.trees[ti].edges[edge_idx].action_id as usize;
                                let depth = self.trees[ti].nodes[node_idx as usize].depth;
                                let mut child_rl = self.trees[ti].nodes[node_idx as usize].state.clone();
                                if child_rl.apply_single_canonical_action(registry, act_id).is_err() {
                                    let v = self.trees[ti].nodes[node_idx as usize].v_prior;
                                    self.trees[ti].backup(&path, &v);
                                    break;
                                }
                                let stopped = advance_until_decision_or_flip(&mut child_rl, registry);
                                let child_idx = self.trees[ti].push_child_from_state(
                                    child_rl,
                                    depth.saturating_add(1),
                                    stopped,
                                );
                                self.trees[ti].edges[edge_idx].child = child_idx;
                                child_idx
                            };
                            path.push(next_child);
                            node_idx = next_child;
                        }
                    }
                }
            }

            // 2. Batched NN forward for newly reached Decision leaves.
            for chunk in pending_dec.chunks(MAX_NN_BATCH) {
                let b = chunk.len();
                let mut batch_xs = vec![0.0f32; b * MAX_PLAYERS * F_SEAT];
                let mut batch_xg = vec![0.0f32; b * F_GLOBAL];
                let mut batch_sm = vec![false; b * MAX_PLAYERS];
                let mut batch_subs = Vec::with_capacity(b);
                let mut batch_masks = vec![[false; NUM_ACTIONS]; b];

                for (bi, leaf) in chunk.iter().enumerate() {
                    let rl = &self.trees[leaf.tree_idx].nodes[leaf.node_idx as usize].state;
                    let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                    let mut xg = [0.0f32; F_GLOBAL];
                    let mut sm = [false; MAX_PLAYERS];
                    rl.encode_observation(registry, &mut xs, &mut xg, &mut sm);
                    let flat_s =
                        &mut batch_xs[bi * MAX_PLAYERS * F_SEAT..(bi + 1) * MAX_PLAYERS * F_SEAT];
                    for s in 0..MAX_PLAYERS {
                        flat_s[s * F_SEAT..(s + 1) * F_SEAT].copy_from_slice(&xs[s]);
                    }
                    batch_xg[bi * F_GLOBAL..(bi + 1) * F_GLOBAL].copy_from_slice(&xg);
                    batch_sm[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS].copy_from_slice(&sm);
                    batch_subs.push(rl.rl_subphase());
                    rl.fill_action_mask(registry, &mut batch_masks[bi]);
                }

                let mut out_logits = vec![0.0f32; b * NUM_ACTIONS];
                let mut out_v = vec![0.0f32; b * MAX_PLAYERS];
                net.forward_batch(
                    &batch_xs,
                    &batch_xg,
                    &batch_sm,
                    &batch_subs,
                    b,
                    &mut out_logits,
                    &mut out_v,
                );
                *nn_evals += b as u32;

                for (bi, leaf) in chunk.iter().enumerate() {
                    let mut logits = [0.0f32; NUM_ACTIONS];
                    logits.copy_from_slice(&out_logits[bi * NUM_ACTIONS..(bi + 1) * NUM_ACTIONS]);
                    let mut rel_v = [0.0f32; MAX_PLAYERS];
                    rel_v.copy_from_slice(&out_v[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS]);

                    let tree = &mut self.trees[leaf.tree_idx];
                    let rl = &tree.nodes[leaf.node_idx as usize].state;
                    let abs_v_f32 =
                        rotate_v_vec_to_absolute(&rel_v, rl.game.active_player, rl.game.num_players);
                    let mut abs_v = [0.0f64; MAX_PLAYERS];
                    for s in 0..tree.num_players {
                        abs_v[s] = abs_v_f32[s] as f64;
                    }
                    let probs = legal_softmax(&logits, &batch_masks[bi]);
                    let top = select_top_b_actions(rl, &probs, &batch_masks[bi]);
                    tree.expand_decision_node(leaf.node_idx, abs_v, &top);
                    tree.backup(&leaf.path, &abs_v);
                }
            }

            // 3. Batched V_after forward for first-visit FlipChance leaves.
            for chunk in pending_flip.chunks(MAX_NN_BATCH) {
                let b = chunk.len();
                let mut batch_xs = vec![0.0f32; b * MAX_PLAYERS * F_SEAT];
                let mut batch_xg = vec![0.0f32; b * F_GLOBAL];
                let mut batch_sm = vec![false; b * MAX_PLAYERS];

                for (bi, leaf) in chunk.iter().enumerate() {
                    let st = &self.trees[leaf.tree_idx].nodes[leaf.node_idx as usize].state.game;
                    let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                    let mut xg = [0.0f32; F_GLOBAL];
                    let mut sm = [false; MAX_PLAYERS];
                    encode_afterstate_observation(st, registry, &mut xs, &mut xg, &mut sm);
                    let flat_s =
                        &mut batch_xs[bi * MAX_PLAYERS * F_SEAT..(bi + 1) * MAX_PLAYERS * F_SEAT];
                    for s in 0..MAX_PLAYERS {
                        flat_s[s * F_SEAT..(s + 1) * F_SEAT].copy_from_slice(&xs[s]);
                    }
                    batch_xg[bi * F_GLOBAL..(bi + 1) * F_GLOBAL].copy_from_slice(&xg);
                    batch_sm[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS].copy_from_slice(&sm);
                }

                let mut out_v_after = vec![0.0f32; b * MAX_PLAYERS];
                net.forward_v_after_batch(&batch_xs, &batch_xg, &batch_sm, b, &mut out_v_after);
                *nn_evals += b as u32;

                for (bi, leaf) in chunk.iter().enumerate() {
                    let tree = &mut self.trees[leaf.tree_idx];
                    let mut v_after = [0.0f64; MAX_PLAYERS];
                    for s in 0..tree.num_players {
                        // encode_afterstate_observation uses canonical seat order (perspective 0).
                        v_after[s] = out_v_after[bi * MAX_PLAYERS + s] as f64;
                    }
                    tree.nodes[leaf.node_idx as usize].kind = MctsNodeKind::FlipChance {
                        cached_v: Some(v_after),
                    };
                    tree.backup(&leaf.path, &v_after);
                }
            }

            self.sims_done += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{CardRegistry, Season};
    use crate::nn::PolicyValueNet;
    use crate::state::GameState;

    fn make_dummy_net() -> PolicyValueNet {
        PolicyValueNet::new_v3_deterministic(7)
    }

    fn advance_to_market(reg: &CardRegistry, num_players: u8, seed: u64) -> GameState {
        let mut st = GameState::new(reg, Season::Season2, num_players, seed, seed ^ 0x5A5A);
        while st.phase != Phase::Market {
            match st.phase {
                Phase::Flip => st.run_flip_phase(reg),
                Phase::CheckFame => st.resolve_check_fame(reg),
                Phase::AfterFlip => {
                    let legal = st.legal_actions(reg, false);
                    if let Some(&a) = legal.first() {
                        let _ = st.apply_action(reg, a);
                    } else {
                        break;
                    }
                }
                Phase::AfterMarket => st.resolve_after_market(reg),
                Phase::Cleanup => st.resolve_cleanup(reg),
                _ => break,
            }
        }
        st
    }

    #[test]
    fn max_n_opponent_selection_maximizes_own_q() {
        let reg = CardRegistry::new();
        let mut st = advance_to_market(&reg, 3, 101);
        st.active_player = 1; // Opponent seat 1 to act (hero is seat 0).
        let rl = RlState::new(st);

        let v_dec = [0.34, 0.33, 0.33, 0.0, 0.0, 0.0, 0.0, 0.0];
        let top = vec![(0usize, 0.5f32), (1usize, 0.5f32)];
        let mut tree = MctsTree::new_decision_root(0, 0, 3, rl.clone(), v_dec, &top);
        tree.nodes[0].visits = 20;

        // Child 0: great for hero (seat 0 = 0.90), terrible for opponent (seat 1 = 0.05).
        let c0 = MctsNode {
            state: rl.clone(),
            depth: 1,
            visits: 10,
            w_vec: [9.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            v_prior: [0.9, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0],
            kind: MctsNodeKind::Decision {
                expanded: false,
                edges_start: 0,
                edges_len: 0,
            },
        };
        // Child 1: terrible for hero (seat 0 = 0.05), great for opponent (seat 1 = 0.90).
        let c1 = MctsNode {
            state: rl,
            depth: 1,
            visits: 10,
            w_vec: [0.5, 9.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            v_prior: [0.05, 0.9, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0],
            kind: MctsNodeKind::Decision {
                expanded: false,
                edges_start: 0,
                edges_len: 0,
            },
        };
        tree.nodes.push(c0);
        tree.nodes.push(c1);
        tree.edges[0].child = 1;
        tree.edges[1].child = 2;

        // Active player is seat 1 -> MUST pick edge 1 (Q_1 = 0.90), NOT edge 0 (Q_0 = 0.90).
        let picked = tree.select_decision_edge(0, 0.65, 0.03).unwrap();
        assert_eq!(picked, 1, "seat 1 opponent must maximize Q_1, not Q_0");

        // Flip active player to seat 0 -> MUST pick edge 0 (Q_0 = 0.90).
        tree.nodes[0].state.game.active_player = 0;
        let picked_hero = tree.select_decision_edge(0, 0.65, 0.03).unwrap();
        assert_eq!(picked_hero, 0, "seat 0 hero must maximize Q_0");
    }

    #[test]
    fn flip_chance_leaf_caches_v_after_without_widening() {
        let reg = CardRegistry::new();
        let net = make_dummy_net();
        let mut st = advance_to_market(&reg, 2, 202);
        st.phase = Phase::Flip;
        let rl_flip = RlState::new(st);

        let flip_node = MctsNode {
            state: rl_flip,
            depth: 2,
            visits: 0,
            w_vec: [0.0; MAX_PLAYERS],
            v_prior: [0.0; MAX_PLAYERS],
            kind: MctsNodeKind::FlipChance { cached_v: None },
        };
        let tree = MctsTree {
            cand_idx: 0,
            world_idx: 3,
            num_players: 2,
            nodes: vec![flip_node],
            edges: Vec::new(),
        };

        let mut ens = PuctEnsemble::new(1, 0x1234_5678, 0.65, 0.03);
        ens.set_cand_active(0, true);
        ens.push_tree(tree);

        let mut evals = 0u32;
        // Sim 1 evaluates V_after once and caches it.
        ens.run_lockstep_sims(1, &reg, &net, &mut evals);
        assert_eq!(evals, 1);
        assert_eq!(ens.trees()[0].nodes.len(), 1);
        assert_eq!(ens.trees()[0].nodes[0].visits, 1);
        let cached = match ens.trees()[0].nodes[0].kind {
            MctsNodeKind::FlipChance { cached_v: Some(v) } => v,
            _ => panic!("expected cached FlipChance V_after"),
        };

        // Subsequent sims reuse cached V_after with 0 additional NN evals and 0 spawned children.
        ens.run_lockstep_sims(8, &reg, &net, &mut evals);
        assert_eq!(evals, 1, "re-visiting FlipChance leaf must not trigger extra NN evals");
        assert_eq!(ens.trees()[0].nodes.len(), 1, "FlipChance must not widen into Round r+2 children");
        assert_eq!(ens.trees()[0].nodes[0].visits, 9);
        for s in 0..2 {
            let q = ens.trees()[0].nodes[0].w_vec[s] / 9.0;
            assert!((q - cached[s]).abs() < 1e-12);
        }
    }

    #[test]
    fn root_q_hero_excludes_exploratory_suboptimal_edges() {
        let reg = CardRegistry::new();
        let mut st = advance_to_market(&reg, 2, 404);
        st.active_player = 0; // Hero acts first at Round r+1 root.
        let rl = RlState::new(st);

        let v_dec = [0.50, 0.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let top = vec![(0usize, 0.5f32), (1usize, 0.3f32), (2usize, 0.2f32)];
        let mut tree = MctsTree::new_decision_root(0, 0, 2, rl.clone(), v_dec, &top);
        // Before any child visits, root_q_hero equals v_dec[hero].
        assert!((tree.root_q_hero(0) - 0.50).abs() < 1e-12);

        // Edge 0 (best for hero): 30 visits, Q_hero = 0.60
        // Edge 1 (exploratory): 6 visits, Q_hero = 0.35
        // Edge 2 (exploratory): 3 visits, Q_hero = 0.20
        let mk_child = |visits: u32, q0: f64| MctsNode {
            state: rl.clone(),
            depth: 1,
            visits,
            w_vec: [q0 * visits as f64, (1.0 - q0) * visits as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            v_prior: [q0, 1.0 - q0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            kind: MctsNodeKind::Decision {
                expanded: false,
                edges_start: 0,
                edges_len: 0,
            },
        };
        tree.nodes.push(mk_child(30, 0.60));
        tree.nodes.push(mk_child(6, 0.35));
        tree.nodes.push(mk_child(3, 0.20));
        tree.edges[0].child = 1;
        tree.edges[1].child = 2;
        tree.edges[2].child = 3;
        tree.nodes[0].visits = 40;
        tree.nodes[0].w_vec[0] = 0.50 + 30.0 * 0.60 + 6.0 * 0.35 + 3.0 * 0.20; // raw mean = 0.530

        // Exploratory edges (6, 3 < 20) are excluded; root_q_hero must stay at 0.60, not 0.53.
        assert!((tree.root_q_hero(0) - 0.60).abs() < 1e-12);

        // Near-tied top-2 children (30 visits @ 0.60, 24 visits @ 0.56) blend smoothly by n^2
        // while still excluding low-visit exploratory edge 2 (3 visits @ 0.20).
        tree.nodes[2] = mk_child(24, 0.56);
        let expected = (900.0 * 0.60 + 576.0 * 0.56) / (900.0 + 576.0);
        assert!((tree.root_q_hero(0) - expected).abs() < 1e-12);
    }

    #[test]
    fn final_flip_pmf_leaf_backup_sums_to_one_with_zero_nn_evals() {
        let reg = CardRegistry::new();
        let net = make_dummy_net();
        let mut st = advance_to_market(&reg, 3, 303);
        let rl_root = RlState::new(st);

        // Create a FinalFlip child state under an expanded decision root.
        st.phase = Phase::FinalFlip;
        st.is_final_flip = true;
        for s in 0..3 {
            st.players[s].in_tiebreaker = true;
        }
        let rl_final = RlState::new(st);

        let v_dec = [0.33, 0.33, 0.34, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut tree = MctsTree::new_decision_root(0, 0, 3, rl_root, v_dec, &[(ACT_PASS, 1.0)]);
        let term_idx = tree.push_child_from_state(rl_final, 1, true);
        tree.edges[0].child = term_idx;

        let mut ens = PuctEnsemble::new(1, 0xABCD_EF01, 0.65, 0.03);
        ens.set_cand_active(0, true);
        ens.push_tree(tree);

        let mut evals = 0u32;
        ens.run_lockstep_sims(4, &reg, &net, &mut evals);
        assert_eq!(evals, 0, "FinalFlip PMF leaf must use 0 NN evals");

        let term_node = &ens.trees()[0].nodes[term_idx as usize];
        assert_eq!(term_node.visits, 4);
        let cached = match term_node.kind {
            MctsNodeKind::Terminal { cached_v: Some(v) } => v,
            _ => panic!("expected cached Terminal win_probs"),
        };
        let sum: f64 = (0..3).map(|s| cached[s]).sum();
        assert!(
            (sum - 1.0).abs() < 1e-9,
            "FinalFlip PMF win_probs across all seats must sum to 1.0, got {sum:.9}"
        );
        // Backed-up mean at terminal node must match cached_v across all 3 seats.
        for s in 0..3 {
            let q = term_node.w_vec[s] / (term_node.visits as f64);
            assert!((q - cached[s]).abs() < 1e-9);
        }
    }
}

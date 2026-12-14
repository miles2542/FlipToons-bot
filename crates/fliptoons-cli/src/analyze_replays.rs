use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use fliptoons_core::bot::{Bot, McEvBotConfig, NnBot, NnBotConfig};
use fliptoons_core::card::{CardId, CardRegistry, Season};
use fliptoons_core::eval::play_game;
use fliptoons_core::deck::CardInstance;
use fliptoons_core::grid::{bga_slot_to_idx, GridCard};
use fliptoons_core::nn::PolicyValueNet;
use fliptoons_core::nn_v4::{NnScratchV4, PolicyValueNetV4, FTN4_MAGIC};
use fliptoons_core::rl::{
    decode_canonical_action, encode_observation_with_raccoon, fill_action_mask_with_raccoon,
    rl_subphase_of, RlSubphase, ACT_PASS, ACT_RACCOON_PILE_START, F_GLOBAL, F_SEAT, NUM_ACTIONS,
};
use fliptoons_core::rl_v4::{
    encode_observation_v4_with_raccoon_into, fill_legal_action_mask_v4,
    index_to_action_v4_with_raccoon, ObsV4, ACT_PASS_V4, ACT_RACCOON_PILE_START_V4,
    NUM_ACTIONS_V4,
};
use fliptoons_core::rng::{splitmix64, SplitRng, Xoshiro256PlusPlus};
use fliptoons_core::search::{advise_search, is_final_market_turn, SearchConfig};
use fliptoons_core::search_v3::{advise_search_v3, DeepAlgo, SearchV3Config};
use fliptoons_core::solver::{enumerate_market_turn_candidates, solve_final_flip};
use fliptoons_core::state::{
    Action, GameState, PendingAfterFlip, Phase, SubPhase, MAX_MARKET_SLOTS, MAX_PLAYERS,
};
use serde_json::{json, Value};

use crate::diag_disagree::{
    actions_canonically_equal, classify_action, classify_round_bucket, ActionClass, RoundBucket,
};
use crate::{parse_flag, parse_search_preset, parse_v3_preset, BotSpec, NnV4Bot, SearchTelemetry};

const PROB_FLOOR: f64 = 1e-6;
const SEARCH_POLICY_TAU: f64 = 0.030;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModeFilter {
    Season1,
    Season2,
    Combined,
    All,
}

impl ModeFilter {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "s1" | "season1" => Ok(Self::Season1),
            "s2" | "season2" => Ok(Self::Season2),
            "combined" | "s1+s2" => Ok(Self::Combined),
            "all" => Ok(Self::All),
            other => Err(format!(
                "invalid --mode '{other}' (expected s1, s2, combined, or all)"
            )),
        }
    }

    fn matches(self, season: Season) -> bool {
        match self {
            Self::Season1 => season == Season::Season1,
            Self::Season2 => season == Season::Season2,
            Self::Combined => season == Season::Combined,
            Self::All => true,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Season1 => "s1",
            Self::Season2 => "s2",
            Self::Combined => "combined",
            Self::All => "all",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EloBucket {
    Under1400,
    From1400To1599,
    AtLeast1600,
    Unknown,
}

impl EloBucket {
    fn from_elo(elo: Option<f64>) -> Self {
        match elo {
            Some(e) if e < 1400.0 => Self::Under1400,
            Some(e) if e < 1600.0 => Self::From1400To1599,
            Some(_) => Self::AtLeast1600,
            None => Self::Unknown,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Under1400 => "<1400",
            Self::From1400To1599 => "1400-1599",
            Self::AtLeast1600 => "1600+",
            Self::Unknown => "Unknown",
        }
    }

    const ALL: [Self; 4] = [
        Self::Under1400,
        Self::From1400To1599,
        Self::AtLeast1600,
        Self::Unknown,
    ];
}

#[derive(Clone, Debug, Default)]
pub struct PlayerMeta {
    pub player_id: u64,
    pub name: String,
    pub rank: Option<u32>,
    pub elo_before: Option<f64>,
    pub elo_after: Option<f64>,
    pub elo_delta: Option<f64>,
    pub is_winner: bool,
}

#[derive(Clone, Debug)]
pub struct TableSummary {
    pub file: String,
    pub table_id: String,
    pub season: Season,
    pub num_players: u8,
    pub table_mean_elo: Option<f64>,
    pub evaluated: bool,
    pub skip_reason: Option<String>,
    pub reconstructed_decisions: usize,
    pub exact_legal_matches: usize,
    pub trivial_skipped: usize,
    pub unmapped_skipped: usize,
}

#[derive(Clone, Debug)]
pub struct ReconstructedDecision {
    pub table_id: String,
    pub num_players: u8,
    pub round: u32,
    pub seat: usize,
    pub player_name: String,
    pub acting_elo: Option<f64>,
    pub table_mean_elo: Option<f64>,
    pub is_winner: bool,
    pub state: GameState,
    pub human_action: Action,
    pub action_class: ActionClass,
    pub round_bucket: RoundBucket,
}

#[derive(Clone, Debug, Default)]
pub struct ReconstructionFidelity {
    pub total_observed_actions: usize,
    pub exact_legal_matches: usize,
    pub trivial_skipped: usize,
    pub skipped_reasons: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, Default)]
pub struct MetricAccum {
    pub count: usize,
    pub top1_hits: usize,
    pub top3_hits: usize,
    pub nll_sum: f64,
}

impl MetricAccum {
    fn record(&mut self, top1: bool, top3: bool, prob: f64) {
        self.count += 1;
        if top1 {
            self.top1_hits += 1;
        }
        if top3 {
            self.top3_hits += 1;
        }
        let clamped = prob.clamp(PROB_FLOOR, 1.0);
        self.nll_sum += -clamped.ln();
    }

    pub fn top1_rate(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            (self.top1_hits as f64) / (self.count as f64)
        }
    }

    pub fn top3_rate(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            (self.top3_hits as f64) / (self.count as f64)
        }
    }

    pub fn mean_nll(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.nll_sum / (self.count as f64)
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "n": self.count,
            "top1": self.top1_rate(),
            "top3": self.top3_rate(),
            "mean_nll": self.mean_nll(),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfScope {
    Top,
    All,
}

impl CfScope {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "top" => Ok(Self::Top),
            "all" => Ok(Self::All),
            other => Err(format!("invalid --cf-scope '{other}' (expected top or all)")),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ValueMetricAccum {
    pub count: usize,
    pub brier_sum: f64,
    pub logloss_sum: f64,
    pub win_v_sum: f64,
    pub win_count: usize,
    pub loss_v_sum: f64,
    pub loss_count: usize,
}

impl ValueMetricAccum {
    fn record(&mut self, pred_win_prob: f64, is_winner: bool) {
        if !pred_win_prob.is_finite() {
            return;
        }
        let p = pred_win_prob.clamp(PROB_FLOOR, 1.0 - PROB_FLOOR);
        let y = if is_winner { 1.0 } else { 0.0 };
        self.count += 1;
        let diff = p - y;
        self.brier_sum += diff * diff;
        self.logloss_sum += -(y * p.ln() + (1.0 - y) * (1.0 - p).ln());
        if is_winner {
            self.win_v_sum += pred_win_prob;
            self.win_count += 1;
        } else {
            self.loss_v_sum += pred_win_prob;
            self.loss_count += 1;
        }
    }

    pub fn mean_brier(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.brier_sum / (self.count as f64)
        }
    }

    pub fn mean_logloss(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.logloss_sum / (self.count as f64)
        }
    }

    pub fn mean_win_v(&self) -> f64 {
        if self.win_count == 0 {
            0.0
        } else {
            self.win_v_sum / (self.win_count as f64)
        }
    }

    pub fn mean_loss_v(&self) -> f64 {
        if self.loss_count == 0 {
            0.0
        } else {
            self.loss_v_sum / (self.loss_count as f64)
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "n": self.count,
            "brier": self.mean_brier(),
            "logloss": self.mean_logloss(),
            "mean_win_v": self.mean_win_v(),
            "mean_loss_v": self.mean_loss_v(),
            "win_n": self.win_count,
            "loss_n": self.loss_count,
        })
    }
}

#[derive(Clone, Debug)]
pub enum CfPolicyNet {
    V23(Arc<PolicyValueNet>),
    V4 {
        net: Arc<PolicyValueNetV4>,
        structural_only: bool,
    },
}

#[derive(Clone, Debug)]
pub struct CfConfig {
    pub rollouts: u32,
    pub scope: CfScope,
    pub policy_label: String,
    pub net: CfPolicyNet,
}

#[derive(Clone, Debug)]
pub struct CounterfactualEval {
    pub rollouts: u32,
    pub human_cf_wr: f64,
    pub bot_cf_wr: f64,
    pub delta_wr: f64,
    pub ci95: f64,
}

#[derive(Clone, Debug, Default)]
pub struct ClusterCfSummary {
    pub cluster: String,
    pub count: usize,
    pub total_rollouts: u64,
    pub mean_human_cf_wr: f64,
    pub mean_bot_cf_wr: f64,
    pub mean_delta_wr: f64,
    pub ci95: f64,
    pub genuine_blind_spots: usize,
    pub human_mistakes: usize,
    pub ties: usize,
}

#[derive(Clone, Debug)]
pub struct BlindSpot {
    pub table_id: String,
    pub round: u32,
    pub num_players: u8,
    pub player_name: String,
    pub elo: Option<f64>,
    pub is_winner: bool,
    pub fame: i16,
    pub spendable_fame: i16,
    pub actions_remaining: u8,
    pub market_summary: String,
    pub human_action: String,
    pub bot_top_action: String,
    pub bot_top_prob: f64,
    pub bot_prob: f64,
    pub bot_rank: usize,
    pub num_legal: usize,
    pub nll: f64,
    pub cluster: String,
    pub cf: Option<CounterfactualEval>,
}

#[derive(Clone, Debug)]
pub struct BotEvaluationReport {
    pub label: String,
    pub overall: MetricAccum,
    pub value_metrics: ValueMetricAccum,
    pub by_elo: BTreeMap<EloBucket, MetricAccum>,
    pub by_players: BTreeMap<u8, MetricAccum>,
    pub by_round: BTreeMap<RoundBucket, MetricAccum>,
    pub by_action_class: BTreeMap<ActionClass, MetricAccum>,
    pub blind_spots: Vec<BlindSpot>,
    pub cf_policy_label: Option<String>,
    pub cf_rollouts: u32,
    pub cf_overall: Option<ClusterCfSummary>,
    pub cf_by_cluster: Vec<ClusterCfSummary>,
}

#[derive(Clone, Debug)]
enum NormalizedEvent {
    State {
        name: String,
        state_obj: Value,
    },
    Notif {
        name: String,
        args: Value,
    },
}

fn val_u64(v: &Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_i64().and_then(|x| u64::try_from(x).ok()))
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
}

fn val_f64(v: &Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_i64().map(|x| x as f64))
        .or_else(|| v.as_u64().map(|x| x as f64))
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
}

fn val_i16(v: &Value) -> Option<i16> {
    v.as_i64()
        .and_then(|x| i16::try_from(x).ok())
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<i16>().ok()))
}

fn val_usize(v: &Value) -> Option<usize> {
    val_u64(v).map(|x| x as usize)
}

fn parse_bool(v: Option<&Value>) -> bool {
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0) != 0,
        Some(Value::String(s)) => s == "1" || s.eq_ignore_ascii_case("true"),
        _ => false,
    }
}

fn parse_display_slot(location: &str) -> Option<i8> {
    let rest = location.strip_prefix("display-")?;
    let dash_pos = rest.find('-')?;
    let slot_str = &rest[(dash_pos + 1)..];
    slot_str.parse::<i8>().ok()
}

fn resolve_card_id(card_val: &Value, id_cache: &mut HashMap<u16, CardId>) -> Option<(u16, CardId)> {
    let inst_id = val_u64(card_val.get("id")?)? as u16;
    if let Some(ta) = card_val.get("typeArg").and_then(val_u64) {
        if let Some(cid) = CardId::from_type_arg(ta as u16) {
            id_cache.insert(inst_id, cid);
            return Some((inst_id, cid));
        }
    }
    if let Some(&cid) = id_cache.get(&inst_id) {
        return Some((inst_id, cid));
    }
    if let Some(name) = card_val.get("name").and_then(|v| v.as_str()) {
        if let Some(cid) = CardId::from_name(name) {
            id_cache.insert(inst_id, cid);
            return Some((inst_id, cid));
        }
    }
    None
}

fn season_label(s: Season) -> &'static str {
    match s {
        Season::Season1 => "S1",
        Season::Season2 => "S2",
        Season::Combined => "Combined",
    }
}

/// Splits a comma-separated string at top-level commas only, ignoring commas inside `[...]` or `(...)`.
pub(crate) fn split_top_level_commas(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut bracket_depth = 0usize;
    let mut paren_depth = 0usize;
    for ch in input.chars() {
        match ch {
            '[' => {
                bracket_depth += 1;
                cur.push(ch);
            }
            ']' => {
                bracket_depth = bracket_depth.saturating_sub(1);
                cur.push(ch);
            }
            '(' => {
                paren_depth += 1;
                cur.push(ch);
            }
            ')' => {
                paren_depth = paren_depth.saturating_sub(1);
                cur.push(ch);
            }
            ',' if bracket_depth == 0 && paren_depth == 0 => {
                let trimmed = cur.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let trimmed = cur.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_string());
    }
    out
}

/// Parses a single BotSpec, including inline bracket parameters such as:
/// `v3search[puct(w=16,s=48),fw=16,m0=8.0,tp=0.005]:path/to/weights.bin`,
/// `v3search[mid-puct]:path/to/weights.bin`, `expectimax[fast]:path.bin`, `nn:path.bin`, `mc-ev`, `random`.
pub(crate) fn parse_analyze_bot_spec(spec: &str) -> Result<BotSpec, String> {
    let spec = spec.trim();
    let mcev_cfg = McEvBotConfig::default();
    let nn_cfg = NnBotConfig::default();

    if let Some(rest) = spec.strip_prefix("v3search[") {
        let Some((params_str, path)) = rest.split_once("]:") else {
            return Err(format!(
                "malformed v3search spec '{spec}' (expected v3search[...]:<weights.bin>)"
            ));
        };
        let cfg = parse_inline_v3_params(params_str)?;
        let bytes = fs::read(path)
            .map_err(|e| format!("failed to read NN weights '{path}': {e}"))?;
        let net = PolicyValueNet::from_f16_bytes(&bytes)
            .map_err(|e| format!("failed to parse FTN2/FTN3 weights '{path}': {e}"))?;
        return Ok(BotSpec::V3Search {
            label: spec.to_string(),
            net: Arc::new(net),
            cfg,
            telemetry: Arc::new(Mutex::new(SearchTelemetry::default())),
        });
    }

    if let Some(rest) = spec.strip_prefix("expectimax[") {
        let Some((preset, path)) = rest.split_once("]:") else {
            return Err(format!(
                "malformed expectimax spec '{spec}' (expected expectimax[<preset>]:<weights.bin>)"
            ));
        };
        let (preset_name, search_cfg) = parse_search_preset(preset)?;
        return BotSpec::parse(
            &format!("expectimax:{path}"),
            mcev_cfg,
            nn_cfg,
            preset_name,
            search_cfg,
            SearchV3Config::default(),
        );
    }

    BotSpec::parse(
        spec,
        mcev_cfg,
        nn_cfg,
        "fast",
        SearchConfig::fast_bench(),
        parse_v3_preset("mid-puct")?.1,
    )
}

fn parse_inline_v3_params(params: &str) -> Result<SearchV3Config, String> {
    let trimmed = params.trim();
    if let Ok((_, preset_cfg)) = parse_v3_preset(trimmed) {
        return Ok(preset_cfg);
    }

    let mut cfg = SearchV3Config {
        fast_budget_ms: 400.0,
        max_budget_ms: 2_500.0,
        fast_worlds: 16,
        max_deep_worlds: 64,
        m0_crn: 8.0,
        tau_phase: 0.005,
        ..SearchV3Config::default()
    };

    for tok in split_top_level_commas(trimmed) {
        let t = tok.trim();
        if let Some(inner) = t.strip_prefix("puct(").and_then(|s| s.strip_suffix(')')) {
            cfg.deep_algo = DeepAlgo::Puct;
            if cfg.max_budget_ms <= cfg.fast_budget_ms {
                cfg.max_budget_ms = 2_500.0;
            }
            for kv in inner.split(',') {
                let kv = kv.trim();
                if let Some((k, v)) = kv.split_once('=') {
                    match k.trim() {
                        "w" | "worlds" => {
                            cfg.puct_worlds = v
                                .trim()
                                .parse::<u32>()
                                .map_err(|_| format!("invalid puct w='{v}'"))?;
                        }
                        "s" | "sims" => {
                            cfg.puct_sims = v
                                .trim()
                                .parse::<u32>()
                                .map_err(|_| format!("invalid puct s='{v}'"))?;
                        }
                        "c" => {
                            cfg.puct_c = v
                                .trim()
                                .parse::<f64>()
                                .map_err(|_| format!("invalid puct c='{v}'"))?;
                        }
                        "fpu" => {
                            cfg.puct_fpu_penalty = v
                                .trim()
                                .parse::<f64>()
                                .map_err(|_| format!("invalid puct fpu='{v}'"))?;
                        }
                        other => return Err(format!("unknown puct parameter '{other}'")),
                    }
                }
            }
        } else if let Some((k, v)) = t.split_once('=') {
            match k.trim() {
                "fw" | "fast_worlds" => {
                    cfg.fast_worlds = v
                        .trim()
                        .parse::<u32>()
                        .map_err(|_| format!("invalid fw='{v}'"))?
                        .max(1);
                }
                "fast" => {
                    cfg.fast_worlds = v
                        .trim()
                        .parse::<u32>()
                        .map_err(|_| format!("invalid fast='{v}'"))?
                        .max(1);
                    cfg.max_deep_worlds = 0;
                    cfg.max_budget_ms = cfg.fast_budget_ms;
                }
                "w" | "worlds" => {
                    cfg.deep_algo = DeepAlgo::TwoRound;
                    cfg.max_deep_worlds = v
                        .trim()
                        .parse::<u32>()
                        .map_err(|_| format!("invalid w='{v}'"))?;
                    if cfg.max_deep_worlds == 0 {
                        cfg.max_budget_ms = cfg.fast_budget_ms;
                    }
                }
                "m0" => {
                    cfg.m0_crn = v
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| format!("invalid m0='{v}'"))?;
                }
                "tp" | "tau_phase" => {
                    cfg.tau_phase = v
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| format!("invalid tp='{v}'"))?;
                }
                "ts" | "tau_soft" => {
                    cfg.tau_soft = v
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| format!("invalid ts='{v}'"))?;
                }
                "c" => {
                    cfg.puct_c = v
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| format!("invalid c='{v}'"))?;
                }
                "fpu" => {
                    cfg.puct_fpu_penalty = v
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| format!("invalid fpu='{v}'"))?;
                }
                other => return Err(format!("unknown v3search parameter '{other}'")),
            }
        } else if let Ok((_, preset_cfg)) = parse_v3_preset(t) {
            cfg = preset_cfg;
        } else {
            return Err(format!("unknown v3search token '{t}'"));
        }
    }
    Ok(cfg)
}

pub(crate) fn is_skipped_non_replay_filename(path: &Path) -> bool {
    let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
        return true;
    };
    let lower = fname.to_ascii_lowercase();
    if !lower.ends_with(".json") {
        return true;
    }
    lower == "manifest.json"
        || lower.starts_with("s1_cards_")
        || lower.starts_with("s2_cards_")
        || lower.starts_with("global_card_catalog")
        || lower.starts_with("card_catalog")
        || lower.starts_with("probe_")
        || lower.starts_with("_sample_")
        || lower.starts_with("fliptoons_table_meta_")
}

fn collect_replay_paths(input: &Path) -> Result<(Vec<PathBuf>, usize), String> {
    if input.is_file() {
        return Ok((vec![input.to_path_buf()], 0));
    }
    if !input.is_dir() {
        return Err(format!("path '{}' does not exist", input.display()));
    }
    let mut replay_files = Vec::new();
    let mut skipped_non_replay = 0usize;
    let entries = fs::read_dir(input)
        .map_err(|e| format!("failed to read dir '{}': {e}", input.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("read_dir entry error: {e}"))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        if is_skipped_non_replay_filename(&path) {
            skipped_non_replay += 1;
            continue;
        }
        replay_files.push(path);
    }
    replay_files.sort();
    Ok((replay_files, skipped_non_replay))
}

fn extract_gamedatas(root: &Value) -> Option<&Value> {
    if let Some(gd) = root.get("gamedatas").filter(|v| v.is_object()) {
        return Some(gd);
    }
    root.get("initialGamedatasSnapshots")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .map(|snap| snap.get("gamedatas").unwrap_or(snap))
        .filter(|v| v.is_object())
}

fn detect_season(root: &Value, gd: &Value) -> Season {
    if parse_bool(gd.get("isCombiningGames"))
        || parse_bool(root.get("meta").and_then(|m| m.get("isCombiningGames")))
    {
        return Season::Combined;
    }
    if let Some(comb) = root
        .get("tableMeta")
        .and_then(|t| t.get("combineGames"))
        .and_then(|v| v.as_str())
    {
        if comb.contains('+') || comb.to_ascii_lowercase().contains("combin") {
            return Season::Combined;
        }
    }
    if let Some(base) = gd.get("baseGame").and_then(|v| v.as_str()) {
        if base.eq_ignore_ascii_case("fliptoons2") || base.contains('2') {
            return Season::Season2;
        }
        if base.eq_ignore_ascii_case("fliptoons") {
            return Season::Season1;
        }
    }
    // Fallback: inspect initial display cards for Season 2 typeArgs (101..=130).
    if let Some(disp) = gd.get("display").and_then(|v| v.as_array()) {
        let mut saw_s1 = false;
        let mut saw_s2 = false;
        for c in disp {
            if let Some(ta) = c.get("typeArg").and_then(val_u64) {
                if (1..=30).contains(&ta) {
                    saw_s1 = true;
                } else if (101..=130).contains(&ta) {
                    saw_s2 = true;
                }
            }
        }
        if saw_s1 && saw_s2 {
            return Season::Combined;
        }
        if saw_s2 {
            return Season::Season2;
        }
    }
    Season::Season1
}

fn extract_table_id(root: &Value, path: &Path) -> String {
    if let Some(s) = root
        .get("meta")
        .and_then(|m| m.get("tableId"))
        .and_then(|v| v.as_str().map(str::to_string).or_else(|| val_u64(v).map(|n| n.to_string())))
    {
        return s;
    }
    if let Some(s) = root
        .get("tableMeta")
        .and_then(|m| m.get("tableId"))
        .and_then(|v| v.as_str().map(str::to_string).or_else(|| val_u64(v).map(|n| n.to_string())))
    {
        return s;
    }
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string()
}

fn extract_player_meta(root: &Value, gd: &Value) -> HashMap<u64, PlayerMeta> {
    let mut map: HashMap<u64, PlayerMeta> = HashMap::new();

    // Seed names & scores from gamedatas.players.
    if let Some(players_obj) = gd.get("players").and_then(|v| v.as_object()) {
        for (pid_str, pval) in players_obj {
            if let Ok(pid) = pid_str.parse::<u64>() {
                let name = pval
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or(pid_str)
                    .to_string();
                let score = pval.get("score").and_then(val_u64).unwrap_or(0);
                map.insert(
                    pid,
                    PlayerMeta {
                        player_id: pid,
                        name,
                        rank: None,
                        elo_before: None,
                        elo_after: None,
                        elo_delta: None,
                        is_winner: score > 0,
                    },
                );
            }
        }
    }

    // Merge rich Elo/rank metadata from tableMeta.players OR tableMeta.result.player.
    let mut merge_player_obj = |p: &Value| {
        let pid = p
            .get("playerId")
            .or_else(|| p.get("player_id"))
            .or_else(|| p.get("id"))
            .and_then(val_u64);
        let name = p.get("name").and_then(|v| v.as_str()).map(str::to_string);

        let target_pid = pid.or_else(|| {
            name.as_ref().and_then(|n| {
                map.values()
                    .find(|pm| pm.name.eq_ignore_ascii_case(n))
                    .map(|pm| pm.player_id)
            })
        });
        let Some(pid) = target_pid else {
            return;
        };

        let entry = map.entry(pid).or_insert_with(|| PlayerMeta {
            player_id: pid,
            name: name.clone().unwrap_or_else(|| pid.to_string()),
            ..Default::default()
        });
        if let Some(n) = name {
            entry.name = n;
        }
        let rank = p
            .get("rank")
            .or_else(|| p.get("gamerank"))
            .and_then(val_u64)
            .map(|r| r as u32);
        if let Some(r) = rank {
            entry.rank = Some(r);
            if r == 1 {
                entry.is_winner = true;
            }
        }
        if let Some(sc) = p.get("score").and_then(val_u64) {
            if sc > 0 && entry.rank.is_none() {
                entry.is_winner = true;
            }
        }

        let elo_after = p
            .get("eloAfter")
            .or_else(|| p.get("elo_after"))
            .or_else(|| p.get("rank_after_game"))
            .and_then(val_f64);
        let elo_delta = p
            .get("eloDelta")
            .or_else(|| p.get("elo_delta"))
            .or_else(|| p.get("point_win"))
            .and_then(val_f64);
        let elo_before = p
            .get("eloBefore")
            .or_else(|| p.get("elo_before"))
            .and_then(val_f64)
            .or_else(|| match (elo_after, elo_delta) {
                (Some(a), Some(d)) => Some(a - d),
                _ => None,
            });
        if elo_before.is_some() {
            entry.elo_before = elo_before;
        }
        if elo_after.is_some() {
            entry.elo_after = elo_after;
        }
        if elo_delta.is_some() {
            entry.elo_delta = elo_delta;
        }
    };

    if let Some(tm) = root.get("tableMeta") {
        if let Some(arr) = tm.get("players").and_then(|v| v.as_array()) {
            for p in arr {
                merge_player_obj(p);
            }
        } else if let Some(obj) = tm.get("players").and_then(|v| v.as_object()) {
            for p in obj.values() {
                merge_player_obj(p);
            }
        }
        if let Some(res_players) = tm
            .get("result")
            .and_then(|r| r.get("player"))
            .and_then(|v| v.as_array())
        {
            for p in res_players {
                merge_player_obj(p);
            }
        }
    }

    map
}

fn normalize_events(root: &Value) -> Option<Vec<NormalizedEvent>> {
    // Prefer g_gamelogs when present and non-empty (standard full replay dump).
    if let Some(logs) = root.get("g_gamelogs").and_then(|v| v.as_array()) {
        if !logs.is_empty() {
            let mut out = Vec::new();
            for pkt in logs {
                if let Some(data_arr) = pkt.get("data").and_then(|v| v.as_array()) {
                    for item in data_arr {
                        let notif_type = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        let args = item.get("args").cloned().unwrap_or(Value::Null);
                        if notif_type == "gameStateChange" {
                            let sname = args
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            out.push(NormalizedEvent::State {
                                name: sname,
                                state_obj: args,
                            });
                        } else if !notif_type.is_empty() {
                            out.push(NormalizedEvent::Notif {
                                name: notif_type.to_string(),
                                args,
                            });
                        }
                    }
                } else if let Some(notif_type) = pkt.get("type").and_then(|v| v.as_str()) {
                    let args = pkt.get("args").cloned().unwrap_or(Value::Null);
                    if notif_type == "gameStateChange" {
                        let sname = args
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        out.push(NormalizedEvent::State {
                            name: sname,
                            state_obj: args,
                        });
                    } else {
                        out.push(NormalizedEvent::Notif {
                            name: notif_type.to_string(),
                            args,
                        });
                    }
                }
            }
            return Some(out);
        }
    }

    // Fallback: streamed play/capture `events` array.
    if let Some(events) = root.get("events").and_then(|v| v.as_array()) {
        let mut out = Vec::new();
        for ev in events {
            let kind = ev.get("kind").and_then(|v| v.as_str()).unwrap_or("");
            match kind {
                "state" => {
                    let sname = ev
                        .get("stateName")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let state_obj = ev.get("state").cloned().unwrap_or(Value::Null);
                    out.push(NormalizedEvent::State {
                        name: sname,
                        state_obj,
                    });
                }
                "notif" => {
                    let name = ev
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let args = ev.get("args").cloned().unwrap_or(Value::Null);
                    out.push(NormalizedEvent::Notif { name, args });
                }
                _ => {}
            }
        }
        return Some(out);
    }

    None
}

fn remove_from_deck_by_card(
    state: &mut GameState,
    seat: usize,
    inst_id: u16,
    cid: CardId,
) -> Option<CardInstance> {
    let deck = &mut state.players[seat].deck;
    if deck.is_empty() {
        return None;
    }
    let mut items: Vec<CardInstance> = Vec::with_capacity(deck.len());
    while let Some(c) = deck.pop_top() {
        items.push(c);
    }
    let remove_idx = if inst_id != 0 {
        items.iter().position(|c| c.instance_id == inst_id)
    } else {
        None
    }
    .or_else(|| items.iter().position(|c| c.card == cid))
    .unwrap_or(items.len() - 1);
    let removed = items.remove(remove_idx);
    for c in items {
        deck.push_bottom(c);
    }
    Some(removed)
}

fn remove_from_toon_deck(state: &mut GameState, inst_id: u16, cid: CardId) {
    let mut kept: Vec<CardInstance> = Vec::with_capacity(state.toon_deck.len());
    let mut removed = false;
    while let Some(c) = state.toon_deck.pop_top() {
        if !removed && ((inst_id != 0 && c.instance_id == inst_id) || c.card == cid) {
            removed = true;
            continue;
        }
        kept.push(c);
    }
    for c in kept.into_iter().rev() {
        state.toon_deck.push(c);
    }
}

fn sanitize_state_for_eval(state: &GameState, seed: u64) -> GameState {
    let mut s = *state;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(seed));
    s.toon_deck.shuffle(&mut rng);
    for p in 0..s.num_players as usize {
        s.players[p].deck.shuffle(&mut rng);
    }
    s.rng = SplitRng::new(splitmix64(seed ^ 0xA5A5_5A5A), splitmix64(seed ^ 0x5A5A_A5A5));
    s
}

fn sync_deck_len_preserving_cards(state: &mut GameState, seat: usize, target_len: usize) {
    let deck = &mut state.players[seat].deck;
    while deck.len() > target_len {
        let _ = deck.pop_bottom();
    }
    while deck.len() < target_len {
        deck.push_bottom(CardInstance::new(CardId::MOSQUITO, 0));
    }
}

fn count_canonical_legal(state: &GameState, registry: &CardRegistry) -> usize {
    let legal = state.legal_actions(registry, false);
    let mut unique: Vec<Action> = Vec::new();
    for a in legal {
        if !unique
            .iter()
            .any(|&u| actions_canonically_equal(state, registry, u, a))
        {
            unique.push(a);
        }
    }
    unique.len()
}

fn apply_action_preserving_toon_deck(
    state: &mut GameState,
    registry: &CardRegistry,
    action: Action,
) -> Result<(), fliptoons_core::state::IllegalActionReason> {
    let saved_toon = state.toon_deck;
    let saved_market = if matches!(action, Action::PassMarketTurn) {
        Some(state.market)
    } else {
        None
    };
    let res = state.apply_action(registry, action);
    state.toon_deck = saved_toon;
    if let Some(mkt) = saved_market {
        state.market = mkt;
    }
    res
}

fn record_skip(fidelity: &mut ReconstructionFidelity, reason: &str) {
    *fidelity.skipped_reasons.entry(reason.to_string()).or_insert(0) += 1;
}

/// Reconstructs all committed human decisions from a parsed BGA replay JSON bundle.
pub(crate) fn reconstruct_decisions(
    root: &Value,
    path: &Path,
    registry: &CardRegistry,
) -> Result<(TableSummary, Vec<ReconstructedDecision>, ReconstructionFidelity), String> {
    let gd = extract_gamedatas(root).ok_or_else(|| "missing gamedatas".to_string())?;
    let events = normalize_events(root)
        .ok_or_else(|| "missing g_gamelogs and events".to_string())?;

    let table_id = extract_table_id(root, path);
    let season = detect_season(root, gd);
    let player_meta = extract_player_meta(root, gd);

    let player_order: Vec<u64> = gd
        .get("playerorder")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(val_u64).collect())
        .filter(|v: &Vec<u64>| !v.is_empty())
        .or_else(|| {
            gd.get("players").and_then(|v| v.as_object()).map(|m| {
                let mut pairs: Vec<(u64, u64)> = m
                    .iter()
                    .filter_map(|(k, v)| {
                        let pid = k.parse::<u64>().ok()?;
                        let pno = v.get("playerNo").or_else(|| v.get("player_no")).and_then(val_u64).unwrap_or(0);
                        Some((pno, pid))
                    })
                    .collect();
                pairs.sort_by_key(|&(pno, pid)| (pno, pid));
                pairs.into_iter().map(|(_, pid)| pid).collect()
            })
        })
        .ok_or_else(|| "missing playerorder/players".to_string())?;

    if !(2..=MAX_PLAYERS).contains(&player_order.len()) {
        return Err(format!("unsupported player count {}", player_order.len()));
    }
    let num_players = player_order.len() as u8;
    let mut pid_to_seat: HashMap<u64, usize> = HashMap::new();
    for (seat, &pid) in player_order.iter().enumerate() {
        pid_to_seat.insert(pid, seat);
    }

    let mut elos: Vec<f64> = Vec::new();
    for &pid in &player_order {
        if let Some(e) = player_meta.get(&pid).and_then(|m| m.elo_before.or(m.elo_after)) {
            elos.push(e);
        }
    }
    let table_mean_elo = if elos.is_empty() {
        None
    } else {
        Some(elos.iter().sum::<f64>() / (elos.len() as f64))
    };

    let mut id_cache: HashMap<u16, CardId> = HashMap::new();
    if let Some(catalog) = root.get("cardCatalog").and_then(|v| v.as_object()) {
        for v in catalog.values() {
            let _ = resolve_card_id(v, &mut id_cache);
        }
    }

    let mut state = GameState::new(registry, season, num_players, 1, 2);
    state.market = [None; MAX_MARKET_SLOTS];
    for p in 0..num_players as usize {
        state.players[p].grid.clear();
        state.players[p].dismissed.clear();
    }

    // Track exact deck counts while keeping starter cards in each player's deck.
    let mut deck_counts: [usize; MAX_PLAYERS] = [0; MAX_PLAYERS];

    // Load initial market and remove those cards from toon_deck.
    if let Some(display) = gd.get("display").and_then(|v| v.as_array()) {
        for c in display {
            if let Some((inst_id, cid)) = resolve_card_id(c, &mut id_cache) {
                let slot = c.get("locationArg").and_then(val_usize).unwrap_or(0);
                if slot < state.market_slot_count() {
                    state.market[slot] = Some(CardInstance::new(cid, inst_id));
                    remove_from_toon_deck(&mut state, inst_id, cid);
                }
            }
        }
    }

    // Some BGA replay dumps snapshot `gamedatas.display` after the first player's R1 market refill.
    // Detect this deterministically: if non-undone R1 hire(s) before the first `marketRefilled` are
    // missing from `state.market` while the first `marketRefilled` draws card(s) already present in
    // `state.market`, swap them back and re-sort to recover the exact move-0 market.
    {
        let mut missing_hires: Vec<(u16, CardId)> = Vec::new();
        let mut premature_refills: Vec<(u16, CardId)> = Vec::new();
        for ev in &events {
            if let NormalizedEvent::Notif { name, args } = ev {
                match name.as_str() {
                    "toonCardHired" => {
                        if let Some(a) = args.as_object() {
                            let src = a.get("source").and_then(|v| v.as_str()).unwrap_or("");
                            if src == "RACCOON" {
                                continue;
                            }
                            if parse_bool(a.get("isUndo")) {
                                missing_hires.pop();
                            } else if let Some(card_v) = a.get("toonCard") {
                                if let Some((inst_id, cid)) = resolve_card_id(card_v, &mut id_cache) {
                                    let in_mkt = state.market.iter().any(|m| {
                                        m.map(|c| {
                                            (inst_id != 0 && c.instance_id == inst_id)
                                                || (inst_id == 0 && c.card == cid)
                                        })
                                        .unwrap_or(false)
                                    });
                                    if !in_mkt {
                                        missing_hires.push((inst_id, cid));
                                    }
                                }
                            }
                        }
                    }
                    "marketRefilled" => {
                        if let Some(cards) = args
                            .as_object()
                            .and_then(|m| m.get("newCards"))
                            .and_then(|v| v.as_array())
                        {
                            for c in cards {
                                if let Some((inst_id, cid)) = resolve_card_id(c, &mut id_cache) {
                                    let already_in_mkt = state.market.iter().any(|m| {
                                        m.map(|x| inst_id != 0 && x.instance_id == inst_id)
                                            .unwrap_or(false)
                                    });
                                    if already_in_mkt {
                                        premature_refills.push((inst_id, cid));
                                    }
                                }
                            }
                        }
                        break;
                    }
                    "cardsCollected" => break,
                    _ => {}
                }
            }
        }
        let swaps = missing_hires.len().min(premature_refills.len());
        if swaps > 0 {
            for i in 0..swaps {
                let (h_inst, h_cid) = missing_hires[i];
                let (r_inst, _r_cid) = premature_refills[i];
                if let Some(slot) = state.market.iter().position(|m| {
                    m.map(|x| x.instance_id == r_inst).unwrap_or(false)
                }) {
                    if let Some(old_c) = state.market[slot] {
                        state.toon_deck.push(old_c);
                    }
                    state.market[slot] = Some(CardInstance::new(h_cid, h_inst));
                    remove_from_toon_deck(&mut state, h_inst, h_cid);
                }
            }
            state.sort_existing_market(registry);
        }
    }

    // Load initial player grids, dismissed piles, deck counts, and flags.
    if let Some(players_obj) = gd.get("players").and_then(|v| v.as_object()) {
        for (pid_str, pval) in players_obj {
            let Ok(pid) = pid_str.parse::<u64>() else {
                continue;
            };
            let Some(&seat) = pid_to_seat.get(&pid) else {
                continue;
            };
            if parse_bool(pval.get("firstPlayer")) {
                state.first_player = seat as u8;
            }
            if parse_bool(pval.get("criticsChoice")) {
                state.critics_choice = Some(seat as u8);
            }

            if let Some(disp) = pval.get("display").and_then(|v| v.as_array()) {
                let mut cards_to_place: Vec<(usize, usize, GridCard)> = Vec::new();
                for c in disp {
                    if let Some((inst_id, cid)) = resolve_card_id(c, &mut id_cache) {
                        let loc = c.get("location").and_then(|v| v.as_str()).unwrap_or("");
                        if let Some(bga_slot) = parse_display_slot(loc) {
                            if let Some(slot_idx) = bga_slot_to_idx(bga_slot) {
                                let depth = c.get("locationArg").and_then(val_usize).unwrap_or(1);
                                let mut gc = GridCard::new(cid, inst_id);
                                gc.face_down = parse_bool(c.get("flipped"));
                                cards_to_place.push((slot_idx, depth, gc));
                                let _ = remove_from_deck_by_card(&mut state, seat, inst_id, cid);
                            }
                        }
                    }
                }
                cards_to_place.sort_by_key(|&(s, d, _)| (s, d));
                for (s, _, gc) in cards_to_place {
                    state.players[seat].grid.stacks[s].push(gc);
                }
            }
            if let Some(dism) = pval.get("dismiss").and_then(|v| v.as_array()) {
                for c in dism {
                    if let Some((inst_id, cid)) = resolve_card_id(c, &mut id_cache) {
                        state.players[seat]
                            .dismissed
                            .push(CardInstance::new(cid, inst_id));
                        let _ = remove_from_deck_by_card(&mut state, seat, inst_id, cid);
                    }
                }
            }
            deck_counts[seat] = pval
                .get("deck")
                .and_then(val_usize)
                .unwrap_or_else(|| state.players[seat].deck.len());
            sync_deck_len_preserving_cards(&mut state, seat, deck_counts[seat]);
        }
    }

    // If capture started mid-round in playerPerformAction, initialize Market phase.
    if gd
        .get("gamestate")
        .and_then(|g| g.get("name"))
        .and_then(|n| n.as_str())
        == Some("playerPerformAction")
    {
        state.resolve_check_fame(registry);
        if let Some(active_pid) = gd
            .get("gamestate")
            .and_then(|g| g.get("active_player"))
            .and_then(val_u64)
        {
            if let Some(&seat) = pid_to_seat.get(&active_pid) {
                state.active_player = seat as u8;
                state.phase = Phase::Market;
                state.subphase = SubPhase::MarketAction;
                if let Some(gs_args) = gd.get("gamestate").and_then(|g| g.get("args")) {
                    if let Some(rem_fame) = gs_args.get("iconFame").and_then(val_i16) {
                        let perf = gs_args
                            .get("performedActions")
                            .and_then(val_usize)
                            .unwrap_or(0) as u8;
                        let tot = gs_args
                            .get("totalActions")
                            .and_then(val_usize)
                            .unwrap_or(2) as u8;
                        state.players[seat].spendable_fame = rem_fame;
                        state.players[seat].actions_performed = perf.saturating_sub(1);
                        state.players[seat].total_actions = tot;
                        state.players[seat].actions_remaining =
                            tot.saturating_sub(perf.saturating_sub(1));
                    }
                }
            }
        }
    }

    // Also update winners from final scoreUpdated notifications if tableMeta lacked ranks.
    let mut final_winners: HashMap<u64, bool> = player_meta
        .iter()
        .map(|(&pid, pm)| (pid, pm.is_winner))
        .collect();
    for ev in &events {
        if let NormalizedEvent::Notif { name, args } = ev {
            if name == "scoreUpdated" {
                if let Some(a) = args.as_object() {
                    if let Some(pid) = a.get("playerId").and_then(val_u64) {
                        if a.get("score").and_then(val_u64).unwrap_or(0) > 0 {
                            final_winners.insert(pid, true);
                        }
                    }
                }
            }
        }
    }

    let mut committed_decisions: Vec<ReconstructedDecision> = Vec::new();
    let mut turn_decisions: Vec<ReconstructedDecision> = Vec::new();
    let mut fidelity = ReconstructionFidelity::default();

    let flush_turn_decisions =
        |turn_buf: &mut Vec<ReconstructedDecision>, out: &mut Vec<ReconstructedDecision>| {
            out.append(turn_buf);
        };

    let make_decision = |st: &GameState,
                         seat: usize,
                         action: Action|
     -> ReconstructedDecision {
        let pid = player_order[seat];
        let pm = player_meta.get(&pid);
        ReconstructedDecision {
            table_id: table_id.clone(),
            num_players,
            round: st.round,
            seat,
            player_name: pm
                .map(|m| m.name.clone())
                .unwrap_or_else(|| pid.to_string()),
            acting_elo: pm.and_then(|m| m.elo_before.or(m.elo_after)),
            table_mean_elo,
            is_winner: *final_winners.get(&pid).unwrap_or(&false),
            state: *st,
            human_action: action,
            action_class: classify_action(action),
            round_bucket: classify_round_bucket(st),
        }
    };

    // Helper: close any optional subphase (CrowHire / PantherDismiss / RaccoonHire / ButterflyDismiss)
    // or pending MarketAction pass when control moves to another player or phase.
    let finish_optional_subphase = |st: &mut GameState,
                                    turn_buf: &mut Vec<ReconstructedDecision>,
                                    fid: &mut ReconstructionFidelity| {
        if let SubPhase::HorseMarketCycle { market_slot, .. } = st.subphase {
            let m = st.market_slot_count();
            for _ in (market_slot as usize)..m {
                if !matches!(st.subphase, SubPhase::HorseMarketCycle { .. }) {
                    break;
                }
                let _ = apply_action_preserving_toon_deck(st, registry, Action::HorseDiscardSlot(false));
            }
            return;
        }
        let skip_act = match st.subphase {
            SubPhase::CrowHire { .. } => Some(Action::CrowChoose(None)),
            SubPhase::PantherDismiss { .. }
            | SubPhase::ButterflyDismiss { .. }
            | SubPhase::SkunkDismiss { .. } => Some(Action::TargetGridCard(None)),
            SubPhase::RaccoonHire { .. } => Some(Action::RaccoonChoose(None)),
            _ => None,
        };
        if let Some(act) = skip_act {
            let seat = st.active_player as usize;
            if st.is_action_legal(registry, act).is_ok() {
                fid.total_observed_actions += 1;
                fid.exact_legal_matches += 1;
                let n_can = count_canonical_legal(st, registry);
                if n_can >= 2 {
                    turn_buf.push(make_decision(st, seat, act));
                } else {
                    fid.trivial_skipped += 1;
                }
                let _ = apply_action_preserving_toon_deck(st, registry, act);
            }
        }
    };

    // Helper: advance Market turns via implicit PassMarketTurn until `target_seat` (or end of Market).
    let advance_market_passes_until = |st: &mut GameState,
                                       target_seat: Option<usize>,
                                       turn_buf: &mut Vec<ReconstructedDecision>,
                                       committed: &mut Vec<ReconstructedDecision>,
                                       fid: &mut ReconstructionFidelity| {
        let mut af_guard = 0usize;
        while st.phase == Phase::AfterFlip && af_guard < 32 {
            af_guard += 1;
            let prev = st.subphase;
            finish_optional_subphase(st, turn_buf, fid);
            if st.phase == Phase::AfterFlip && st.subphase == prev {
                break;
            }
        }
        if st.phase != Phase::Market {
            return;
        }
        let mut guard = 0usize;
        while st.phase == Phase::Market && guard < (MAX_PLAYERS * 2) {
            guard += 1;
            if let Some(ts) = target_seat {
                if st.active_player as usize == ts && st.subphase == SubPhase::MarketAction {
                    break;
                }
            }
            if st.subphase != SubPhase::MarketAction {
                finish_optional_subphase(st, turn_buf, fid);
                if st.subphase != SubPhase::MarketAction {
                    break;
                }
                continue;
            }
            let cur_seat = st.active_player as usize;
            if st.is_action_legal(registry, Action::PassMarketTurn).is_ok() {
                let n_can = count_canonical_legal(st, registry);
                fid.total_observed_actions += 1;
                fid.exact_legal_matches += 1;
                if n_can >= 2 {
                    turn_buf.push(make_decision(st, cur_seat, Action::PassMarketTurn));
                } else {
                    fid.trivial_skipped += 1;
                }
                flush_turn_decisions(turn_buf, committed);
                let _ = apply_action_preserving_toon_deck(st, registry, Action::PassMarketTurn);
            } else {
                flush_turn_decisions(turn_buf, committed);
                break;
            }
        }
    };

    let mut round_fame_count: usize = 0;
    let mut bga_checked_fame: [Option<i16>; MAX_PLAYERS] = [None; MAX_PLAYERS];
    let mut snake_pending_stack_slot: [Option<usize>; MAX_PLAYERS] = [None; MAX_PLAYERS];
    let mut snake_pending_dismiss_trig: [Option<PendingAfterFlip>; MAX_PLAYERS] = [None; MAX_PLAYERS];
    let mut snake_peacock_fame: [i16; MAX_PLAYERS] = [0; MAX_PLAYERS];
    let mut snake_peacock_actions: [u8; MAX_PLAYERS] = [0; MAX_PLAYERS];
    let mut undo_snapshots: Vec<(GameState, [usize; MAX_PLAYERS])> = Vec::new();
    let mut in_after_flip = false;
    let mut seen_any_flip_card_this_round = false;
    let mut round_started = state.phase == Phase::Market;
    let mut market_turn_seat: Option<usize> = if state.phase == Phase::Market {
        Some(state.active_player as usize)
    } else {
        None
    };

    for ev in &events {
        match ev {
            NormalizedEvent::State { name, state_obj } => {
                let s_args = state_obj.get("args");
                match name.as_str() {
                    "flipStart" => {
                        advance_market_passes_until(
                            &mut state,
                            None,
                            &mut turn_decisions,
                            &mut committed_decisions,
                            &mut fidelity,
                        );
                        flush_turn_decisions(&mut turn_decisions, &mut committed_decisions);
                        in_after_flip = false;
                        round_fame_count = 0;
                        bga_checked_fame = [None; MAX_PLAYERS];
                        snake_pending_stack_slot = [None; MAX_PLAYERS];
                        snake_pending_dismiss_trig = [None; MAX_PLAYERS];
                        snake_peacock_fame = [0; MAX_PLAYERS];
                        snake_peacock_actions = [0; MAX_PLAYERS];
                        undo_snapshots.clear();
                        market_turn_seat = None;
                        state.clear_pending_after_flip();
                        if round_started {
                            state.round += 1;
                        }
                        round_started = true;
                        seen_any_flip_card_this_round = false;
                        if state.final_flip_triggered {
                            state.is_final_flip = true;
                            state.phase = Phase::FinalFlip;
                        } else {
                            state.phase = Phase::Flip;
                        }
                        state.subphase = SubPhase::None;
                    }
                    "afterFlipStart" => {
                        in_after_flip = true;
                    }
                    "checkFame" => {
                        in_after_flip = false;
                    }
                    "marketStart" => {
                        in_after_flip = false;
                        market_turn_seat = None;
                        state.undo_stack.clear();
                    }
                    "playerPerformAction" => {
                        if let Some(active_pid) =
                            state_obj.get("active_player").and_then(val_u64)
                        {
                            if let Some(&seat) = pid_to_seat.get(&active_pid) {
                                let act_type = s_args
                                    .and_then(|a| a.get("action"))
                                    .and_then(|a| a.get("type"))
                                    .and_then(|t| t.as_str())
                                    .unwrap_or("");
                                if act_type == "MarketAction" {
                                    if state.phase == Phase::Market
                                        && state.active_player as usize != seat
                                    {
                                        advance_market_passes_until(
                                            &mut state,
                                            Some(seat),
                                            &mut turn_decisions,
                                            &mut committed_decisions,
                                            &mut fidelity,
                                        );
                                    }
                                    state.active_player = seat as u8;
                                    state.phase = Phase::Market;
                                    state.subphase = SubPhase::MarketAction;
                                    let perf = s_args
                                        .and_then(|a| a.get("performedActions"))
                                        .and_then(val_usize)
                                        .unwrap_or(1)
                                        as u8;
                                    let tot = s_args
                                        .and_then(|a| a.get("totalActions"))
                                        .and_then(val_usize)
                                        .unwrap_or(2)
                                        as u8;
                                    if market_turn_seat != Some(seat) {
                                        flush_turn_decisions(
                                            &mut turn_decisions,
                                            &mut committed_decisions,
                                        );
                                        market_turn_seat = Some(seat);
                                        state.players[seat].total_actions = tot;
                                        state.players[seat].actions_performed =
                                            perf.saturating_sub(1);
                                        state.players[seat].actions_remaining =
                                            tot.saturating_sub(perf.saturating_sub(1));
                                        state.undo_stack.clear();
                                    }
                                    if let Some(bga_fame) =
                                        s_args.and_then(|a| a.get("iconFame")).and_then(val_i16)
                                    {
                                        state.players[seat].spendable_fame = bga_fame;
                                    }
                                } else if act_type == "CrowAction" {
                                    state.active_player = seat as u8;
                                    state.subphase = SubPhase::CrowHire {
                                        seat: seat as u8,
                                        during_after_flip: in_after_flip,
                                    };
                                } else if act_type == "DismissAction" {
                                    state.active_player = seat as u8;
                                    state.subphase = SubPhase::PantherDismiss { seat: seat as u8 };
                                } else if act_type == "RaccoonAction" {
                                    state.active_player = seat as u8;
                                    state.subphase = SubPhase::RaccoonHire { seat: seat as u8 };
                                }
                            }
                        }
                    }
                    "cleanup" => {
                        advance_market_passes_until(
                            &mut state,
                            None,
                            &mut turn_decisions,
                            &mut committed_decisions,
                            &mut fidelity,
                        );
                        flush_turn_decisions(&mut turn_decisions, &mut committed_decisions);
                        market_turn_seat = None;
                        state.undo_stack.clear();
                    }
                    _ => {}
                }
            }
            NormalizedEvent::Notif { name, args, .. } => {
                let a = args.as_object();
                match name.as_str() {
                    "cardRevealed" => {
                        // In notification-only g_gamelogs, first cardRevealed of a round starts Flip.
                        if !seen_any_flip_card_this_round {
                            if state.phase == Phase::Market {
                                advance_market_passes_until(
                                    &mut state,
                                    None,
                                    &mut turn_decisions,
                                    &mut committed_decisions,
                                    &mut fidelity,
                                );
                            }
                            flush_turn_decisions(&mut turn_decisions, &mut committed_decisions);
                            if round_started && state.phase != Phase::Flip && state.phase != Phase::FinalFlip {
                                state.round += 1;
                            }
                            round_started = true;
                            seen_any_flip_card_this_round = true;
                            round_fame_count = 0;
                            bga_checked_fame = [None; MAX_PLAYERS];
                            snake_pending_stack_slot = [None; MAX_PLAYERS];
                            snake_pending_dismiss_trig = [None; MAX_PLAYERS];
                            snake_peacock_fame = [0; MAX_PLAYERS];
                            snake_peacock_actions = [0; MAX_PLAYERS];
                            undo_snapshots.clear();
                            market_turn_seat = None;
                            state.clear_pending_after_flip();
                            state.phase = if state.final_flip_triggered {
                                state.is_final_flip = true;
                                Phase::FinalFlip
                            } else {
                                Phase::Flip
                            };
                            state.subphase = SubPhase::None;
                        }
                        if let Some(a) = a {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                if let Some(card_v) =
                                    a.get("toonCard").or_else(|| a.get("toonCard1"))
                                {
                                    if let Some((inst_id, cid)) =
                                        resolve_card_id(card_v, &mut id_cache)
                                    {
                                        let loc = card_v
                                            .get("location")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("");
                                        if let Some(bga_slot) = parse_display_slot(loc) {
                                            if let Some(slot_idx) = bga_slot_to_idx(bga_slot) {
                                                let mut gc = GridCard::new(cid, inst_id);
                                                gc.face_down = parse_bool(card_v.get("flipped"));
                                                let is_snake_stack = snake_pending_stack_slot[seat] == Some(slot_idx);
                                                if is_snake_stack {
                                                    snake_pending_stack_slot[seat] = None;
                                                    state.players[seat].grid.stacks[slot_idx].push(gc);
                                                    remove_from_toon_deck(&mut state, inst_id, cid);
                                                    if !state.is_final_flip && !gc.face_down {
                                                        match registry.get(cid).on_hire {
                                                            fliptoons_core::card::OnHireKind::GainFameAndBonusAction { bonus_fame, bonus_actions } => {
                                                                snake_peacock_fame[seat] += bonus_fame.unwrap_or(0) as i16;
                                                                snake_peacock_actions[seat] += bonus_actions;
                                                            }
                                                            fliptoons_core::card::OnHireKind::DiscardAnyMarketAndRefill => {
                                                                state.push_pending_after_flip(seat, PendingAfterFlip::HorseMarketCycle);
                                                            }
                                                            fliptoons_core::card::OnHireKind::DismissCaterpillarInGrid => {
                                                                state.push_pending_after_flip(seat, PendingAfterFlip::ButterflyDismiss);
                                                            }
                                                            fliptoons_core::card::OnHireKind::DismissFaceUpInGridFree => {
                                                                state.push_pending_after_flip(seat, PendingAfterFlip::PantherDismiss);
                                                            }
                                                            fliptoons_core::card::OnHireKind::HireAnyDismissedFree => {
                                                                state.push_pending_after_flip(seat, PendingAfterFlip::RaccoonHire);
                                                            }
                                                            fliptoons_core::card::OnHireKind::PlaceInAnyDeck => {
                                                                state.push_pending_after_flip(seat, PendingAfterFlip::PigPlacement(CardInstance::new(cid, inst_id)));
                                                            }
                                                            fliptoons_core::card::OnHireKind::None => {}
                                                        }
                                                        if let Some(trig) = snake_pending_dismiss_trig[seat].take() {
                                                            state.push_pending_after_flip(seat, trig);
                                                        }
                                                    }
                                                    if cid == CardId::SNAKE && !gc.face_down {
                                                        snake_pending_stack_slot[seat] = Some(slot_idx);
                                                    }
                                                } else {
                                                    if let Some(trig) = snake_pending_dismiss_trig[seat].take() {
                                                        if !state.is_final_flip {
                                                            state.push_pending_after_flip(seat, trig);
                                                        }
                                                    }
                                                    snake_pending_stack_slot[seat] = if cid == CardId::SNAKE && !gc.face_down {
                                                        Some(slot_idx)
                                                    } else {
                                                        None
                                                    };
                                                    state.players[seat].grid.stacks[slot_idx].push(gc);
                                                    let _ = remove_from_deck_by_card(
                                                        &mut state, seat, inst_id, cid,
                                                    );
                                                    deck_counts[seat] =
                                                        deck_counts[seat].saturating_sub(1);
                                                    sync_deck_len_preserving_cards(
                                                        &mut state,
                                                        seat,
                                                        deck_counts[seat],
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "cardStacked" => {
                        if let Some(a) = a {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                if let Some(card_v) =
                                    a.get("toonCard").or_else(|| a.get("toonCard1"))
                                {
                                    if let Some((inst_id, cid)) =
                                        resolve_card_id(card_v, &mut id_cache)
                                    {
                                        let loc = card_v
                                            .get("location")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("");
                                        if let Some(bga_slot) = parse_display_slot(loc) {
                                            if let Some(target_slot) = bga_slot_to_idx(bga_slot) {
                                                let existing = state.players[seat]
                                                    .grid
                                                    .remove_by_instance_id(inst_id);
                                                let gc = existing
                                                    .map(|(_, _, c)| c)
                                                    .unwrap_or_else(|| GridCard::new(cid, inst_id));
                                                state.players[seat].grid.stacks[target_slot]
                                                    .push(gc);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "cardFlipped" => {
                        if let Some(a) = a {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                if let Some(card_v) =
                                    a.get("toonCard1").or_else(|| a.get("toonCard"))
                                {
                                    if let Some((inst_id, _)) =
                                        resolve_card_id(card_v, &mut id_cache)
                                    {
                                        if let Some((s_idx, d_idx)) =
                                            state.players[seat].grid.find_by_instance_id(inst_id)
                                        {
                                            if let Some(gc) =
                                                state.players[seat].grid.stacks[s_idx].get_mut(d_idx)
                                            {
                                                gc.face_down = card_v
                                                    .get("flipped")
                                                    .map(|v| parse_bool(Some(v)))
                                                    .unwrap_or(!gc.face_down);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "cardReturned" => {
                        if let Some(a) = a {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                if let Some(card_v) =
                                    a.get("toonCard1").or_else(|| a.get("toonCard"))
                                {
                                    if let Some((inst_id, cid)) =
                                        resolve_card_id(card_v, &mut id_cache)
                                    {
                                        let removed = state.players[seat]
                                            .grid
                                            .remove_by_instance_id(inst_id);
                                        let inst = removed
                                            .map(|(_, _, gc)| gc.to_instance())
                                            .unwrap_or_else(|| CardInstance::new(cid, inst_id));
                                        state.players[seat].deck.push_bottom(inst);
                                        deck_counts[seat] += 1;
                                        sync_deck_len_preserving_cards(
                                            &mut state,
                                            seat,
                                            deck_counts[seat],
                                        );
                                    }
                                }
                            }
                        }
                    }
                    "toonCardMoved" => {
                        if let Some(a) = a {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                if let Some(card_v) = a.get("toonCard") {
                                    if let Some((inst_id, cid)) =
                                        resolve_card_id(card_v, &mut id_cache)
                                    {
                                        // Check if this was a Raccoon hire from a dismissed pile.
                                        if matches!(state.subphase, SubPhase::RaccoonHire { .. }) {
                                            let mut found: Option<(u8, usize)> = None;
                                            for o in 0..num_players as usize {
                                                if let Some(idx) = state.players[o]
                                                    .dismissed
                                                    .as_slice()
                                                    .iter()
                                                    .position(|c| {
                                                        (inst_id != 0 && c.instance_id == inst_id)
                                                            || c.card == cid
                                                    })
                                                {
                                                    found = Some((o as u8, idx));
                                                    break;
                                                }
                                            }
                                            if let Some((owner, idx)) = found {
                                                let act = Action::RaccoonChoose(Some((owner, idx)));
                                                fidelity.total_observed_actions += 1;
                                                if state.is_action_legal(registry, act).is_ok() {
                                                    fidelity.exact_legal_matches += 1;
                                                    let n_can =
                                                        count_canonical_legal(&state, registry);
                                                    if n_can >= 2 {
                                                        turn_decisions.push(make_decision(
                                                            &state, seat, act,
                                                        ));
                                                    } else {
                                                        fidelity.trivial_skipped += 1;
                                                    }
                                                    let _ = apply_action_preserving_toon_deck(
                                                        &mut state, registry, act,
                                                    );
                                                    deck_counts[seat] += 1;
                                                    sync_deck_len_preserving_cards(
                                                        &mut state,
                                                        seat,
                                                        deck_counts[seat],
                                                    );
                                                    continue;
                                                } else {
                                                    record_skip(
                                                        &mut fidelity,
                                                        "raccoon_choose_illegal",
                                                    );
                                                }
                                            }
                                        }
                                        state.players[seat]
                                            .deck
                                            .push_bottom(CardInstance::new(cid, inst_id));
                                        remove_from_toon_deck(&mut state, inst_id, cid);
                                    }
                                }
                                deck_counts[seat] += 1;
                                sync_deck_len_preserving_cards(&mut state, seat, deck_counts[seat]);
                            }
                        }
                    }
                    "pigAddedToDeck" => {
                        if let Some(a) = a {
                            let pid = a.get("playerId").and_then(val_u64);
                            if matches!(state.subphase, SubPhase::PigPlacement { .. }) {
                                let acting_seat = state.active_player as usize;
                                let dest = pid
                                    .and_then(|p| pid_to_seat.get(&p).copied())
                                    .map(|s| s as u8);
                                let act = Action::PigPlaceInDeck(dest);
                                fidelity.total_observed_actions += 1;
                                if state.is_action_legal(registry, act).is_ok() {
                                    fidelity.exact_legal_matches += 1;
                                    let n_can = count_canonical_legal(&state, registry);
                                    if n_can >= 2 {
                                        turn_decisions.push(make_decision(
                                            &state,
                                            acting_seat,
                                            act,
                                        ));
                                    } else {
                                        fidelity.trivial_skipped += 1;
                                    }
                                    let _ = apply_action_preserving_toon_deck(
                                        &mut state, registry, act,
                                    );
                                    if let Some(d) = dest {
                                        deck_counts[d as usize] += 1;
                                        sync_deck_len_preserving_cards(
                                            &mut state,
                                            d as usize,
                                            deck_counts[d as usize],
                                        );
                                    }
                                } else {
                                    record_skip(&mut fidelity, "pig_place_illegal");
                                }
                            } else if let Some(p) = pid {
                                if let Some(&seat) = pid_to_seat.get(&p) {
                                    state.players[seat]
                                        .deck
                                        .push_bottom(CardInstance::new(CardId::PIG, 0));
                                    deck_counts[seat] += 1;
                                    sync_deck_len_preserving_cards(
                                        &mut state,
                                        seat,
                                        deck_counts[seat],
                                    );
                                }
                            }
                        }
                    }
                    "fameChecked" => {
                        if let Some(a) = a {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                bga_checked_fame[seat] = a.get("fame").and_then(val_i16);
                                round_fame_count += 1;
                                if round_fame_count == num_players as usize && !state.is_final_flip
                                {
                                    for s in 0..num_players as usize {
                                        if let Some(trig) = snake_pending_dismiss_trig[s].take() {
                                            if !state.is_final_flip {
                                                state.push_pending_after_flip(s, trig);
                                            }
                                        }
                                        state.players[s].spendable_fame = snake_peacock_fame[s];
                                        state.players[s].total_actions = 2 + snake_peacock_actions[s];
                                    }
                                    state.resolve_check_fame(registry);
                                    let n = num_players as usize;
                                    let fame_mismatch = (0..n).any(|s| {
                                        bga_checked_fame[s]
                                            .map(|bf| bf != state.players[s].fame)
                                            .unwrap_or(false)
                                    });
                                    if fame_mismatch {
                                        let mut min_fame = i16::MAX;
                                        let mut min_count = 0usize;
                                        let mut min_seat = 0usize;
                                        let mut max_fame = i16::MIN;
                                        let mut max_count = 0usize;
                                        let mut max_seat = 0u8;
                                        for s in 0..n {
                                            if let Some(bf) = bga_checked_fame[s] {
                                                state.players[s].fame = bf;
                                            }
                                            let f = state.players[s].fame;
                                            state.players[s].spendable_fame = f + snake_peacock_fame[s];
                                            if f < min_fame {
                                                min_fame = f;
                                                min_count = 1;
                                                min_seat = s;
                                            } else if f == min_fame {
                                                min_count += 1;
                                            }
                                            if f > max_fame {
                                                max_fame = f;
                                                max_count = 1;
                                                max_seat = s as u8;
                                            } else if f == max_fame {
                                                max_count += 1;
                                            }
                                        }
                                        if min_count == 1 {
                                            let fireflies = state.players[min_seat]
                                                .grid
                                                .count_face_up_card(CardId::FIREFLY) as i16;
                                            if fireflies > 0 {
                                                state.players[min_seat].spendable_fame += 2 * fireflies;
                                            }
                                        }
                                        if max_fame >= 30 {
                                            state.final_flip_triggered = true;
                                            state.critics_choice = if max_count == 1 {
                                                Some(max_seat)
                                            } else {
                                                None
                                            };
                                        } else {
                                            state.final_flip_triggered = false;
                                            state.critics_choice = None;
                                        }
                                    }
                                    if state.phase == Phase::Market {
                                        market_turn_seat = Some(state.active_player as usize);
                                    }
                                }
                            }
                        }
                    }
                    "finalFlipActivated" => {
                        state.final_flip_triggered = true;
                    }
                    "criticsChoiceChanged" => {
                        if let Some(a) = a {
                            let bga_seat = a
                                .get("playerId")
                                .and_then(val_u64)
                                .and_then(|pid| pid_to_seat.get(&pid).copied())
                                .map(|s| s as u8);
                            state.critics_choice = bga_seat;
                        }
                    }
                    "toonCardHired" => {
                        if let Some(a) = a {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            let is_undo = parse_bool(a.get("isUndo"));
                            let source = a.get("source").and_then(|v| v.as_str()).unwrap_or("");
                            let Some(&seat) = pid_to_seat.get(&pid) else {
                                continue;
                            };
                            let Some(card_v) = a.get("toonCard") else {
                                continue;
                            };
                            let Some((inst_id, cid)) = resolve_card_id(card_v, &mut id_cache)
                            else {
                                fidelity.total_observed_actions += 1;
                                record_skip(&mut fidelity, "unresolved_hired_card");
                                continue;
                            };

                            if is_undo {
                                let _ = turn_decisions.pop();
                                state.active_player = seat as u8;
                                if apply_action_preserving_toon_deck(
                                    &mut state,
                                    registry,
                                    Action::UndoLast,
                                )
                                .is_ok()
                                {
                                    let _ = undo_snapshots.pop();
                                    deck_counts[seat] = deck_counts[seat].saturating_sub(1);
                                    sync_deck_len_preserving_cards(&mut state, seat, deck_counts[seat]);
                                } else if let Some((prev_state, prev_counts)) = undo_snapshots.pop() {
                                    state = prev_state;
                                    deck_counts = prev_counts;
                                }
                                continue;
                            }

                            if source == "RACCOON" {
                                let mut found: Option<(u8, usize)> = None;
                                for o in 0..num_players as usize {
                                    if let Some(idx) = state.players[o]
                                        .dismissed
                                        .as_slice()
                                        .iter()
                                        .position(|c| {
                                            (inst_id != 0 && c.instance_id == inst_id)
                                                || c.card == cid
                                        })
                                    {
                                        found = Some((o as u8, idx));
                                        break;
                                    }
                                }
                                fidelity.total_observed_actions += 1;
                                if let Some((owner, idx)) = found {
                                    state.active_player = seat as u8;
                                    state.subphase = SubPhase::RaccoonHire { seat: seat as u8 };
                                    let act = Action::RaccoonChoose(Some((owner, idx)));
                                    if state.is_action_legal(registry, act).is_ok() {
                                        fidelity.exact_legal_matches += 1;
                                        let n_can = count_canonical_legal(&state, registry);
                                        if n_can >= 2 {
                                            turn_decisions.push(make_decision(
                                                &state, seat, act,
                                            ));
                                        } else {
                                            fidelity.trivial_skipped += 1;
                                        }
                                        let _ = apply_action_preserving_toon_deck(
                                            &mut state, registry, act,
                                        );
                                        deck_counts[seat] += 1;
                                        sync_deck_len_preserving_cards(
                                            &mut state,
                                            seat,
                                            deck_counts[seat],
                                        );
                                    } else {
                                        record_skip(&mut fidelity, "raccoon_hire_illegal");
                                    }
                                } else {
                                    record_skip(&mut fidelity, "raccoon_target_not_found");
                                }
                                continue;
                            }

                            let slot = state
                                .market
                                .iter()
                                .position(|m| {
                                    m.map(|c| inst_id != 0 && c.instance_id == inst_id)
                                        .unwrap_or(false)
                                })
                                .or_else(|| {
                                    state
                                        .market
                                        .iter()
                                        .position(|m| m.map(|c| c.card == cid).unwrap_or(false))
                                });

                            if source == "CROW" {
                                fidelity.total_observed_actions += 1;
                                state.active_player = seat as u8;
                                if !matches!(state.subphase, SubPhase::CrowHire { .. }) {
                                    state.subphase = SubPhase::CrowHire {
                                        seat: seat as u8,
                                        during_after_flip: in_after_flip
                                            || state.phase == Phase::AfterFlip,
                                    };
                                }
                                if let Some(s) = slot {
                                    let act = Action::CrowChoose(Some(s));
                                    if state.is_action_legal(registry, act).is_ok() {
                                        fidelity.exact_legal_matches += 1;
                                        let n_can = count_canonical_legal(&state, registry);
                                        if n_can >= 2 {
                                            turn_decisions.push(make_decision(
                                                &state, seat, act,
                                            ));
                                        } else {
                                            fidelity.trivial_skipped += 1;
                                        }
                                        let hired = state.market[s]
                                            .unwrap_or_else(|| CardInstance::new(cid, inst_id));
                                        state.market[s] = None;
                                        state.players[seat].deck.push_bottom(hired);
                                        deck_counts[seat] += 1;
                                        sync_deck_len_preserving_cards(
                                            &mut state,
                                            seat,
                                            deck_counts[seat],
                                        );
                                        if let SubPhase::CrowHire {
                                            during_after_flip: true,
                                            ..
                                        } = state.subphase
                                        {
                                            let _ = state.pop_pending_after_flip(seat);
                                            state.phase = Phase::Market;
                                            state.subphase = SubPhase::MarketAction;
                                            let fp = state.first_player;
                                            state.active_player = fp;
                                            let fp_p = &mut state.players[fp as usize];
                                            fp_p.actions_remaining = fp_p.total_actions;
                                            fp_p.actions_performed = 0;
                                            market_turn_seat = Some(fp as usize);
                                        } else {
                                            state.subphase = SubPhase::MarketAction;
                                        }
                                    } else {
                                        record_skip(&mut fidelity, "crow_hire_illegal");
                                    }
                                } else {
                                    record_skip(&mut fidelity, "crow_card_not_in_market");
                                }
                            } else {
                                // Standard MarketAction hire.
                                if state.phase == Phase::AfterFlip
                                    || (state.phase == Phase::Market
                                        && (state.active_player as usize != seat
                                            || state.subphase != SubPhase::MarketAction))
                                {
                                    advance_market_passes_until(
                                        &mut state,
                                        Some(seat),
                                        &mut turn_decisions,
                                        &mut committed_decisions,
                                        &mut fidelity,
                                    );
                                }
                                state.active_player = seat as u8;
                                market_turn_seat = Some(seat);
                                fidelity.total_observed_actions += 1;
                                if let Some(s) = slot {
                                    let act = Action::HireMarketSlot(s);
                                    if state.is_action_legal(registry, act).is_ok() {
                                        fidelity.exact_legal_matches += 1;
                                        let n_can = count_canonical_legal(&state, registry);
                                        if n_can >= 2 {
                                            turn_decisions.push(make_decision(
                                                &state, seat, act,
                                            ));
                                        } else {
                                            fidelity.trivial_skipped += 1;
                                        }
                                        undo_snapshots.push((state, deck_counts));
                                        let prev_active = state.active_player;
                                        let _ = apply_action_preserving_toon_deck(
                                            &mut state, registry, act,
                                        );
                                        deck_counts[seat] += 1;
                                        sync_deck_len_preserving_cards(
                                            &mut state,
                                            seat,
                                            deck_counts[seat],
                                        );
                                        if state.active_player != prev_active {
                                            flush_turn_decisions(
                                                &mut turn_decisions,
                                                &mut committed_decisions,
                                            );
                                            market_turn_seat = Some(state.active_player as usize);
                                        }
                                    } else {
                                        record_skip(&mut fidelity, "market_hire_illegal");
                                        // Still sync market/deck so downstream state doesn't drift.
                                        let hired = state.market[s]
                                            .take()
                                            .unwrap_or_else(|| CardInstance::new(cid, inst_id));
                                        state.players[seat].deck.push_bottom(hired);
                                        deck_counts[seat] += 1;
                                        sync_deck_len_preserving_cards(
                                            &mut state,
                                            seat,
                                            deck_counts[seat],
                                        );
                                    }
                                } else {
                                    record_skip(&mut fidelity, "market_hire_card_not_found");
                                    state.players[seat]
                                        .deck
                                        .push_bottom(CardInstance::new(cid, inst_id));
                                    deck_counts[seat] += 1;
                                    sync_deck_len_preserving_cards(
                                        &mut state,
                                        seat,
                                        deck_counts[seat],
                                    );
                                }
                            }
                        }
                    }
                    "toonCardDismissed" => {
                        if let Some(a) = a {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            let is_undo = parse_bool(a.get("isUndo"));
                            let source = a.get("source").and_then(|v| v.as_str()).unwrap_or("");
                            let Some(&seat) = pid_to_seat.get(&pid) else {
                                continue;
                            };
                            let Some(card_v) = a.get("toonCard") else {
                                continue;
                            };
                            let Some((inst_id, cid)) = resolve_card_id(card_v, &mut id_cache)
                            else {
                                fidelity.total_observed_actions += 1;
                                record_skip(&mut fidelity, "unresolved_dismissed_card");
                                continue;
                            };

                            if is_undo {
                                let _ = turn_decisions.pop();
                                state.active_player = seat as u8;
                                if apply_action_preserving_toon_deck(
                                    &mut state,
                                    registry,
                                    Action::UndoLast,
                                )
                                .is_ok()
                                {
                                    let _ = undo_snapshots.pop();
                                } else if let Some((prev_state, prev_counts)) = undo_snapshots.pop() {
                                    state = prev_state;
                                    deck_counts = prev_counts;
                                }
                                continue;
                            }

                            if source == "MONGOOSE" || source == "SNAKE" {
                                let _ = remove_from_deck_by_card(&mut state, seat, inst_id, cid);
                                deck_counts[seat] = deck_counts[seat].saturating_sub(1);
                                sync_deck_len_preserving_cards(&mut state, seat, deck_counts[seat]);
                                if cid == CardId::PIG && !state.is_final_flip {
                                    let trig = PendingAfterFlip::PigPlacement(CardInstance::new(cid, inst_id));
                                    if source == "SNAKE" && snake_pending_stack_slot[seat].is_some() {
                                        snake_pending_dismiss_trig[seat] = Some(trig);
                                    } else {
                                        state.push_pending_after_flip(seat, trig);
                                    }
                                } else {
                                    state.players[seat]
                                        .dismissed
                                        .push(CardInstance::new(cid, inst_id));
                                    if cid == CardId::CROW && !state.is_final_flip {
                                        if source == "SNAKE" && snake_pending_stack_slot[seat].is_some() {
                                            snake_pending_dismiss_trig[seat] = Some(PendingAfterFlip::CrowHire);
                                        } else {
                                            state.push_pending_after_flip(seat, PendingAfterFlip::CrowHire);
                                        }
                                    }
                                }
                            } else if matches!(
                                source,
                                "PANTHER" | "BUTTERFLY" | "SKUNK"
                            ) {
                                if source == "SKUNK" && !matches!(state.subphase, SubPhase::SkunkDismiss { seat: s } if s as usize == seat) {
                                    if state.phase == Phase::AfterFlip
                                        || (state.phase == Phase::Market
                                            && (state.active_player as usize != seat
                                                || state.subphase != SubPhase::MarketAction))
                                    {
                                        advance_market_passes_until(
                                            &mut state,
                                            Some(seat),
                                            &mut turn_decisions,
                                            &mut committed_decisions,
                                            &mut fidelity,
                                        );
                                    }
                                    if state.phase == Phase::Market
                                        && state.active_player as usize == seat
                                        && state.subphase == SubPhase::MarketAction
                                    {
                                        state.subphase = SubPhase::SkunkDismiss { seat: seat as u8 };
                                        market_turn_seat = Some(seat);
                                    }
                                }
                                fidelity.total_observed_actions += 1;
                                state.active_player = seat as u8;
                                let found = state.players[seat]
                                    .grid
                                    .find_by_instance_id(inst_id)
                                    .or_else(|| find_face_up_card_in_grid(&state, seat, cid));
                                if let Some((s_idx, d_idx)) = found {
                                    let act = Action::TargetGridCard(Some((s_idx, d_idx)));
                                    if state.is_action_legal(registry, act).is_ok() {
                                        fidelity.exact_legal_matches += 1;
                                        let n_can = count_canonical_legal(&state, registry);
                                        if n_can >= 2 {
                                            turn_decisions.push(make_decision(
                                                &state, seat, act,
                                            ));
                                        } else {
                                            fidelity.trivial_skipped += 1;
                                        }
                                        let _ = apply_action_preserving_toon_deck(
                                            &mut state, registry, act,
                                        );
                                    } else {
                                        record_skip(&mut fidelity, "special_dismiss_illegal");
                                        if let Some((_, _, gc)) =
                                            state.players[seat].grid.remove_by_instance_id(inst_id)
                                        {
                                            state.players[seat].dismissed.push(gc.to_instance());
                                        }
                                    }
                                } else {
                                    record_skip(&mut fidelity, "special_dismiss_card_not_in_grid");
                                }
                            } else if source == "MARKET ACTION" {
                                if state.phase == Phase::AfterFlip
                                    || (state.phase == Phase::Market
                                        && (state.active_player as usize != seat
                                            || state.subphase != SubPhase::MarketAction))
                                {
                                    advance_market_passes_until(
                                        &mut state,
                                        Some(seat),
                                        &mut turn_decisions,
                                        &mut committed_decisions,
                                        &mut fidelity,
                                    );
                                }
                                state.active_player = seat as u8;
                                market_turn_seat = Some(seat);
                                fidelity.total_observed_actions += 1;
                                let found = state.players[seat]
                                    .grid
                                    .find_by_instance_id(inst_id)
                                    .or_else(|| find_face_up_card_in_grid(&state, seat, cid));
                                if let Some((s_idx, d_idx)) = found {
                                    let act = Action::DismissGridCard {
                                        slot_idx: s_idx,
                                        depth: d_idx,
                                    };
                                    if state.is_action_legal(registry, act).is_ok() {
                                        fidelity.exact_legal_matches += 1;
                                        let n_can = count_canonical_legal(&state, registry);
                                        if n_can >= 2 {
                                            turn_decisions.push(make_decision(
                                                &state, seat, act,
                                            ));
                                        } else {
                                            fidelity.trivial_skipped += 1;
                                        }
                                        undo_snapshots.push((state, deck_counts));
                                        let prev_active = state.active_player;
                                        let _ = apply_action_preserving_toon_deck(
                                            &mut state, registry, act,
                                        );
                                        if state.active_player != prev_active {
                                            undo_snapshots.clear();
                                            flush_turn_decisions(
                                                &mut turn_decisions,
                                                &mut committed_decisions,
                                            );
                                            market_turn_seat = Some(state.active_player as usize);
                                        }
                                    } else {
                                        record_skip(&mut fidelity, "market_dismiss_illegal");
                                        if let Some((_, _, gc)) =
                                            state.players[seat].grid.remove_by_instance_id(inst_id)
                                        {
                                            state.players[seat].dismissed.push(gc.to_instance());
                                        }
                                    }
                                } else {
                                    record_skip(&mut fidelity, "market_dismiss_card_not_in_grid");
                                }
                            } else {
                                // Automatic end-of-turn / AfterMarket dismiss (Vulture, Groundhog, Donkey, etc.).
                                // In BGA, Vulture fires at the end of THAT player's Market turn before the next
                                // player acts, so only close `seat`'s own turn instead of ending Market for all players.
                                if state.phase == Phase::Market && state.active_player as usize == seat {
                                    if state.subphase != SubPhase::MarketAction {
                                        finish_optional_subphase(
                                            &mut state,
                                            &mut turn_decisions,
                                            &mut fidelity,
                                        );
                                    }
                                    if state.phase == Phase::Market
                                        && state.active_player as usize == seat
                                        && state.subphase == SubPhase::MarketAction
                                        && state
                                            .is_action_legal(registry, Action::PassMarketTurn)
                                            .is_ok()
                                    {
                                        let n_can = count_canonical_legal(&state, registry);
                                        fidelity.total_observed_actions += 1;
                                        fidelity.exact_legal_matches += 1;
                                        if n_can >= 2 {
                                            turn_decisions.push(make_decision(
                                                &state,
                                                seat,
                                                Action::PassMarketTurn,
                                            ));
                                        } else {
                                            fidelity.trivial_skipped += 1;
                                        }
                                        flush_turn_decisions(
                                            &mut turn_decisions,
                                            &mut committed_decisions,
                                        );
                                        undo_snapshots.clear();
                                        let _ = apply_action_preserving_toon_deck(
                                            &mut state,
                                            registry,
                                            Action::PassMarketTurn,
                                        );
                                        market_turn_seat = if state.phase == Phase::Market {
                                            Some(state.active_player as usize)
                                        } else {
                                            None
                                        };
                                    }
                                }
                                if let Some((_, _, gc)) =
                                    state.players[seat].grid.remove_by_instance_id(inst_id)
                                {
                                    if gc.card == CardId::PIG {
                                        state.active_player = seat as u8;
                                        state.subphase = SubPhase::PigPlacement {
                                            seat: seat as u8,
                                            card: gc.to_instance(),
                                        };
                                    } else {
                                        state.players[seat].dismissed.push(gc.to_instance());
                                        if gc.card == CardId::CROW && state.market_count() > 0 {
                                            state.active_player = seat as u8;
                                            state.subphase = SubPhase::CrowHire {
                                                seat: seat as u8,
                                                during_after_flip: false,
                                            };
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "marketCardsDiscarded" => {
                        let mcd_source = a
                            .and_then(|m| m.get("source"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        if mcd_source == "HORSE" && matches!(state.subphase, SubPhase::HorseMarketCycle { .. }) {
                            let mut disc_ids: Vec<(u16, CardId)> = Vec::new();
                            if let Some(cards) = a
                                .and_then(|m| m.get("cardsDiscarded"))
                                .and_then(|v| v.as_array())
                            {
                                for c in cards {
                                    if let Some(pair) = resolve_card_id(c, &mut id_cache) {
                                        disc_ids.push(pair);
                                    }
                                }
                            }
                            let m = state.market_slot_count();
                            let mut disc_mask: u8 = 0;
                            for (inst_id, cid) in &disc_ids {
                                let mut matched = false;
                                for slot in 0..m {
                                    if (disc_mask & (1 << slot)) == 0 {
                                        if let Some(mc) = state.market[slot] {
                                            if *inst_id != 0 && mc.instance_id == *inst_id {
                                                disc_mask |= 1 << slot;
                                                matched = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if !matched {
                                    for slot in 0..m {
                                        if (disc_mask & (1 << slot)) == 0 {
                                            if let Some(mc) = state.market[slot] {
                                                if mc.card == *cid {
                                                    disc_mask |= 1 << slot;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            for slot in 0..m {
                                if !matches!(state.subphase, SubPhase::HorseMarketCycle { .. }) {
                                    break;
                                }
                                let want_disc = (disc_mask & (1 << slot)) != 0;
                                let _ = apply_action_preserving_toon_deck(
                                    &mut state,
                                    registry,
                                    Action::HorseDiscardSlot(want_disc),
                                );
                            }
                            continue;
                        }
                        if let Some(cards) = a
                            .and_then(|m| m.get("cardsDiscarded"))
                            .and_then(|v| v.as_array())
                        {
                            for c in cards {
                                if let Some((inst_id, cid)) = resolve_card_id(c, &mut id_cache) {
                                    let mut cleared = false;
                                    for slot in &mut state.market {
                                        if slot
                                            .map(|x| inst_id != 0 && x.instance_id == inst_id)
                                            .unwrap_or(false)
                                        {
                                            *slot = None;
                                            cleared = true;
                                            break;
                                        }
                                    }
                                    if !cleared {
                                        for slot in &mut state.market {
                                            if slot.map(|x| x.card == cid).unwrap_or(false) {
                                                *slot = None;
                                                break;
                                            }
                                        }
                                    }
                                    state.market_discard_count += 1;
                                }
                            }
                        }
                    }
                    "marketRefilled" => {
                        if let Some(cards) =
                            a.and_then(|m| m.get("newCards")).and_then(|v| v.as_array())
                        {
                            for c in cards {
                                if let Some((inst_id, cid)) = resolve_card_id(c, &mut id_cache) {
                                    let slot = c.get("locationArg").and_then(val_usize).unwrap_or(0);
                                    if slot < state.market_slot_count() {
                                        state.market[slot] = Some(CardInstance::new(cid, inst_id));
                                        remove_from_toon_deck(&mut state, inst_id, cid);
                                    }
                                }
                            }
                        }
                    }
                    "marketRearranged" => {
                        if let Some(cards) = a
                            .and_then(|m| m.get("updatedCards"))
                            .and_then(|v| v.as_array())
                        {
                            let mut bga_slots: [Option<CardInstance>; MAX_MARKET_SLOTS] =
                                [None; MAX_MARKET_SLOTS];
                            for c in cards {
                                if let Some((inst_id, cid)) = resolve_card_id(c, &mut id_cache) {
                                    let slot = c.get("locationArg").and_then(val_usize).unwrap_or(0);
                                    if slot < state.market_slot_count() {
                                        bga_slots[slot] = Some(CardInstance::new(cid, inst_id));
                                    }
                                }
                            }
                            state.market = bga_slots;
                        }
                    }
                    "cardsCollected" => {
                        if state.phase == Phase::Market {
                            advance_market_passes_until(
                                &mut state,
                                None,
                                &mut turn_decisions,
                                &mut committed_decisions,
                                &mut fidelity,
                            );
                        }
                        flush_turn_decisions(&mut turn_decisions, &mut committed_decisions);
                        seen_any_flip_card_this_round = false;
                        if let Some(a) = a {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                let mut collected = 0usize;
                                for stack in &mut state.players[seat].grid.stacks {
                                    for gc in stack.as_slice() {
                                        state.players[seat].deck.push_bottom(gc.to_instance());
                                        collected += 1;
                                    }
                                    stack.clear();
                                }
                                deck_counts[seat] += collected;
                                sync_deck_len_preserving_cards(&mut state, seat, deck_counts[seat]);
                            }
                        }
                    }
                    "fameReset" => {
                        if let Some(a) = a {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                state.players[seat].fame = 0;
                                state.players[seat].spendable_fame = 0;
                            }
                        }
                    }
                    "firstPlayerChanged" => {
                        if let Some(a) = a {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                state.first_player = seat as u8;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    flush_turn_decisions(&mut turn_decisions, &mut committed_decisions);

    let unmapped_skipped: usize = fidelity.skipped_reasons.values().sum();
    let summary = TableSummary {
        file: path.display().to_string(),
        table_id,
        season,
        num_players,
        table_mean_elo,
        evaluated: true,
        skip_reason: None,
        reconstructed_decisions: committed_decisions.len(),
        exact_legal_matches: fidelity.exact_legal_matches,
        trivial_skipped: fidelity.trivial_skipped,
        unmapped_skipped,
    };
    Ok((summary, committed_decisions, fidelity))
}

fn find_face_up_card_in_grid(
    state: &GameState,
    seat: usize,
    cid: CardId,
) -> Option<(usize, usize)> {
    for (s_idx, stack) in state.players[seat].grid.stacks.iter().enumerate() {
        for (d_idx, gc) in stack.as_slice().iter().enumerate() {
            if !gc.face_down && gc.card == cid {
                return Some((s_idx, d_idx));
            }
        }
    }
    None
}

/// Evaluates a single bot's canonicalized probability distribution `Vec<(Action, f64)>` sorted
/// descending by probability (summing to 1.0 over distinct canonical legal actions).
#[allow(dead_code)]
pub(crate) fn evaluate_bot_policy(
    bot: &BotSpec,
    state: &GameState,
    registry: &CardRegistry,
    seed: u64,
) -> Vec<(Action, f64)> {
    evaluate_bot_policy_and_value(bot, state, registry, seed).0
}

/// Evaluates both policy distribution and acting-seat value prediction `v_dec[0]` (when available).
pub(crate) fn evaluate_bot_policy_and_value(
    bot: &BotSpec,
    state: &GameState,
    registry: &CardRegistry,
    seed: u64,
) -> (Vec<(Action, f64)>, Option<f64>) {
    let legal = state.legal_actions(registry, false);
    let mut canonical_actions: Vec<Action> = Vec::new();
    for a in legal {
        if !canonical_actions
            .iter()
            .any(|&u| actions_canonically_equal(state, registry, u, a))
        {
            canonical_actions.push(a);
        }
    }
    if canonical_actions.is_empty() {
        return (Vec::new(), None);
    }
    if canonical_actions.len() == 1 {
        let val = match bot {
            BotSpec::Nn { net, .. }
            | BotSpec::V3Search { net, .. }
            | BotSpec::Expectimax { net, .. } => Some(nn_step_probs_and_value(net, state, registry, None).2),
            BotSpec::NnV4 {
                net,
                structural_only,
                ..
            } => Some(nn_v4_step_probs_and_value(net, *structural_only, state, registry, None).2),
            _ => None,
        };
        return (vec![(canonical_actions[0], 1.0)], val);
    }

    match bot {
        BotSpec::Random => {
            let p = 1.0 / (canonical_actions.len() as f64);
            (canonical_actions.into_iter().map(|a| (a, p)).collect(), None)
        }
        BotSpec::Nn { net, .. } => {
            let (dist, val) = nn_policy_and_value(net, state, registry, &canonical_actions);
            (dist, Some(val))
        }
        BotSpec::NnV4 {
            net,
            structural_only,
            ..
        } => {
            let (dist, val) =
                nn_v4_policy_and_value(net, *structural_only, state, registry, &canonical_actions);
            (dist, Some(val))
        }
        BotSpec::V3Search { net, cfg, .. } => {
            let sanitized = sanitize_state_for_eval(state, seed);
            let advice = advise_search_v3(&sanitized, registry, net, cfg, seed);
            let (prior, val) = nn_policy_and_value(net, state, registry, &canonical_actions);
            let dist = combine_search_candidates_to_policy(
                state,
                registry,
                &canonical_actions,
                &advice.candidates,
                &prior,
                SEARCH_POLICY_TAU,
            );
            (dist, Some(val))
        }
        BotSpec::Expectimax { net, cfg, .. } => {
            let sanitized = sanitize_state_for_eval(state, seed);
            let advice = advise_search(&sanitized, registry, net, cfg, seed, None);
            let (prior, val) = nn_policy_and_value(net, state, registry, &canonical_actions);
            let dist = combine_search_candidates_to_policy(
                state,
                registry,
                &canonical_actions,
                &advice.candidates,
                &prior,
                SEARCH_POLICY_TAU,
            );
            (dist, Some(val))
        }
        BotSpec::McEv(cfg) => {
            let sanitized = sanitize_state_for_eval(state, seed);
            let is_final = is_final_market_turn(&sanitized);
            let mut scored: Vec<(Action, f64)> = Vec::new();
            if is_final {
                let sol = solve_final_flip(&sanitized, registry, cfg.final_flip_rollouts, seed);
                for c in &sol.candidates {
                    if let Some(&first) = c.actions.first() {
                        if let Some(entry) = scored
                            .iter_mut()
                            .find(|(a, _)| actions_canonically_equal(state, registry, *a, first))
                        {
                            if c.win_prob > entry.1 {
                                entry.1 = c.win_prob;
                            }
                        } else {
                            scored.push((first, c.win_prob));
                        }
                    }
                }
            } else {
                let (cands, _) =
                    enumerate_market_turn_candidates(&sanitized, registry, cfg.max_candidates);
                for c in &cands {
                    if let Some(&first) = c.actions.first() {
                        let sc = (c.final_decks[sanitized.active_player as usize].len() as f64)
                            * -0.05;
                        if !scored
                            .iter()
                            .any(|(a, _)| actions_canonically_equal(state, registry, *a, first))
                        {
                            scored.push((first, sc));
                        }
                    }
                }
            }
            if scored.is_empty() {
                let p = 1.0 / (canonical_actions.len() as f64);
                return (canonical_actions.into_iter().map(|a| (a, p)).collect(), None);
            }
            let uniform_prior: Vec<(Action, f64)> = canonical_actions
                .iter()
                .map(|&a| (a, 1.0 / (canonical_actions.len() as f64)))
                .collect();
            (
                scores_to_policy(
                    state,
                    registry,
                    &canonical_actions,
                    &scored,
                    &uniform_prior,
                    0.05,
                ),
                None,
            )
        }
    }
}

fn masked_softmax(logits: &[f32; NUM_ACTIONS], mask: &[bool; NUM_ACTIONS]) -> [f64; NUM_ACTIONS] {
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..NUM_ACTIONS {
        if mask[i] && logits[i] > max_l {
            max_l = logits[i];
        }
    }
    let mut probs = [0.0f64; NUM_ACTIONS];
    if !max_l.is_finite() {
        return probs;
    }
    let mut sum = 0.0f64;
    for i in 0..NUM_ACTIONS {
        if mask[i] {
            let p = ((logits[i] - max_l) as f64).exp();
            probs[i] = p;
            sum += p;
        }
    }
    if sum > 0.0 && sum.is_finite() {
        for i in 0..NUM_ACTIONS {
            probs[i] /= sum;
        }
    }
    probs
}

fn nn_step_probs_and_value(
    net: &PolicyValueNet,
    state: &GameState,
    registry: &CardRegistry,
    raccoon_pile: Option<u8>,
) -> ([f64; NUM_ACTIONS], [bool; NUM_ACTIONS], f64) {
    let mut mask = [false; NUM_ACTIONS];
    fill_action_mask_with_raccoon(state, registry, raccoon_pile, &mut mask);
    let mut x_seat = [[0.0f32; F_SEAT]; MAX_PLAYERS];
    let mut x_global = [0.0f32; F_GLOBAL];
    let mut seat_mask = [false; MAX_PLAYERS];
    encode_observation_with_raccoon(
        state,
        registry,
        raccoon_pile,
        &mut x_seat,
        &mut x_global,
        &mut seat_mask,
    );
    let subphase = rl_subphase_of(state, raccoon_pile);
    let mut logits = [0.0f32; NUM_ACTIONS];
    let mut v_vec = [0.0f32; MAX_PLAYERS];
    net.forward_one(&x_seat, &x_global, &seat_mask, subphase, &mut logits, &mut v_vec);
    (masked_softmax(&logits, &mask), mask, v_vec[0] as f64)
}

fn nn_policy_and_value(
    net: &PolicyValueNet,
    state: &GameState,
    registry: &CardRegistry,
    canonical_actions: &[Action],
) -> (Vec<(Action, f64)>, f64) {
    let mut dist: Vec<(Action, f64)> = canonical_actions.iter().map(|&a| (a, 0.0)).collect();
    let v_pred;

    if rl_subphase_of(state, None) == RlSubphase::RaccoonPile {
        let (pile_probs, pile_mask, v0) = nn_step_probs_and_value(net, state, registry, None);
        v_pred = v0;
        for a_id in 0..NUM_ACTIONS {
            if !pile_mask[a_id] {
                continue;
            }
            let p_pile = pile_probs[a_id];
            if a_id == ACT_PASS {
                add_prob(&mut dist, state, registry, Action::RaccoonChoose(None), p_pile);
            } else if a_id >= ACT_RACCOON_PILE_START && a_id < ACT_RACCOON_PILE_START + MAX_PLAYERS
            {
                let rel_seat = a_id - ACT_RACCOON_PILE_START;
                let abs_pile = (((state.active_player as usize) + rel_seat)
                    % (state.num_players as usize)) as u8;
                let (card_probs, card_mask, _) =
                    nn_step_probs_and_value(net, state, registry, Some(abs_pile));
                for c_id in 0..NUM_ACTIONS {
                    if !card_mask[c_id] {
                        continue;
                    }
                    if let Ok(act) =
                        decode_canonical_action(state, registry, Some(abs_pile), c_id)
                    {
                        add_prob(&mut dist, state, registry, act, p_pile * card_probs[c_id]);
                    }
                }
            }
        }
    } else {
        let (probs, mask, v0) = nn_step_probs_and_value(net, state, registry, None);
        v_pred = v0;
        for a_id in 0..NUM_ACTIONS {
            if !mask[a_id] {
                continue;
            }
            if let Ok(act) = decode_canonical_action(state, registry, None, a_id) {
                add_prob(&mut dist, state, registry, act, probs[a_id]);
            }
        }
    }

    normalize_and_sort_dist(&mut dist);
    (dist, v_pred)
}

fn masked_softmax_v4(
    logits: &[f32; NUM_ACTIONS_V4],
    mask: &[bool; NUM_ACTIONS_V4],
) -> [f64; NUM_ACTIONS_V4] {
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..NUM_ACTIONS_V4 {
        if mask[i] && logits[i] > max_l {
            max_l = logits[i];
        }
    }
    let mut probs = [0.0f64; NUM_ACTIONS_V4];
    if !max_l.is_finite() {
        return probs;
    }
    let mut sum = 0.0f64;
    for i in 0..NUM_ACTIONS_V4 {
        if mask[i] {
            let p = ((logits[i] - max_l) as f64).exp();
            probs[i] = p;
            sum += p;
        }
    }
    if sum > 0.0 && sum.is_finite() {
        for i in 0..NUM_ACTIONS_V4 {
            probs[i] /= sum;
        }
    }
    probs
}

fn nn_v4_step_probs_and_value(
    net: &PolicyValueNetV4,
    structural_only: bool,
    state: &GameState,
    registry: &CardRegistry,
    raccoon_pile: Option<u8>,
) -> ([f64; NUM_ACTIONS_V4], [bool; NUM_ACTIONS_V4], f64) {
    let mut mask = [false; NUM_ACTIONS_V4];
    fill_legal_action_mask_v4(state, raccoon_pile, registry, &mut mask);
    let mut obs = ObsV4::zeroed();
    encode_observation_v4_with_raccoon_into(
        state,
        state.active_player as usize,
        raccoon_pile,
        registry,
        structural_only,
        &mut obs,
    );
    let mut scratch = NnScratchV4::new(1);
    let (logits, v_dec) = net.forward(&obs, &mut scratch);
    (masked_softmax_v4(&logits, &mask), mask, v_dec[0] as f64)
}

fn nn_v4_policy_and_value(
    net: &PolicyValueNetV4,
    structural_only: bool,
    state: &GameState,
    registry: &CardRegistry,
    canonical_actions: &[Action],
) -> (Vec<(Action, f64)>, f64) {
    let mut dist: Vec<(Action, f64)> = canonical_actions.iter().map(|&a| (a, 0.0)).collect();
    let persp = state.active_player as usize;
    let v_pred;

    if rl_subphase_of(state, None) == RlSubphase::RaccoonPile {
        let (pile_probs, pile_mask, v0) =
            nn_v4_step_probs_and_value(net, structural_only, state, registry, None);
        v_pred = v0;
        for a_id in 0..NUM_ACTIONS_V4 {
            if !pile_mask[a_id] {
                continue;
            }
            let p_pile = pile_probs[a_id];
            if a_id == ACT_PASS_V4 {
                add_prob(&mut dist, state, registry, Action::RaccoonChoose(None), p_pile);
            } else if a_id >= ACT_RACCOON_PILE_START_V4
                && a_id < ACT_RACCOON_PILE_START_V4 + MAX_PLAYERS
            {
                let rel_seat = a_id - ACT_RACCOON_PILE_START_V4;
                let abs_pile = ((persp + rel_seat) % (state.num_players as usize)) as u8;
                let (card_probs, card_mask, _) = nn_v4_step_probs_and_value(
                    net,
                    structural_only,
                    state,
                    registry,
                    Some(abs_pile),
                );
                for c_id in 0..NUM_ACTIONS_V4 {
                    if !card_mask[c_id] {
                        continue;
                    }
                    if let Some(act) = index_to_action_v4_with_raccoon(
                        state,
                        c_id,
                        persp,
                        Some(abs_pile),
                        registry,
                    ) {
                        add_prob(&mut dist, state, registry, act, p_pile * card_probs[c_id]);
                    }
                }
            }
        }
    } else {
        let (probs, mask, v0) =
            nn_v4_step_probs_and_value(net, structural_only, state, registry, None);
        v_pred = v0;
        for a_id in 0..NUM_ACTIONS_V4 {
            if !mask[a_id] {
                continue;
            }
            if let Some(act) =
                index_to_action_v4_with_raccoon(state, a_id, persp, None, registry)
            {
                add_prob(&mut dist, state, registry, act, probs[a_id]);
            }
        }
    }

    normalize_and_sort_dist(&mut dist);
    (dist, v_pred)
}

fn add_prob(
    dist: &mut [(Action, f64)],
    state: &GameState,
    registry: &CardRegistry,
    act: Action,
    prob: f64,
) {
    if let Some((_, p)) = dist
        .iter_mut()
        .find(|(a, _)| actions_canonically_equal(state, registry, *a, act))
    {
        *p += prob;
    }
}

fn combine_search_candidates_to_policy(
    state: &GameState,
    registry: &CardRegistry,
    canonical_actions: &[Action],
    candidates: &[fliptoons_core::search::SearchCandidateAdvice],
    prior: &[(Action, f64)],
    tau: f64,
) -> Vec<(Action, f64)> {
    let mut best_first_scores: Vec<(Action, f64)> = Vec::new();
    for c in candidates {
        let Some(&first) = c.actions.first() else {
            continue;
        };
        let sc = if c.score.is_finite() {
            c.score
        } else {
            c.win_prob
        };
        if let Some((_, existing)) = best_first_scores
            .iter_mut()
            .find(|(a, _)| actions_canonically_equal(state, registry, *a, first))
        {
            if sc > *existing {
                *existing = sc;
            }
        } else {
            best_first_scores.push((first, sc));
        }
    }
    if best_first_scores.is_empty() {
        return prior.to_vec();
    }
    scores_to_policy(state, registry, canonical_actions, &best_first_scores, prior, tau)
}

fn scores_to_policy(
    state: &GameState,
    registry: &CardRegistry,
    canonical_actions: &[Action],
    scored: &[(Action, f64)],
    prior: &[(Action, f64)],
    tau: f64,
) -> Vec<(Action, f64)> {
    let min_sc = scored
        .iter()
        .map(|(_, s)| *s)
        .fold(f64::INFINITY, f64::min);
    let max_sc = scored
        .iter()
        .map(|(_, s)| *s)
        .fold(f64::NEG_INFINITY, f64::max);
    let inv_tau = 1.0 / tau.max(1e-4);

    let mut dist: Vec<(Action, f64)> = Vec::with_capacity(canonical_actions.len());
    for &a in canonical_actions {
        let p_prior = prior
            .iter()
            .find(|(pa, _)| actions_canonically_equal(state, registry, *pa, a))
            .map(|(_, p)| *p)
            .unwrap_or(PROB_FLOOR)
            .max(PROB_FLOOR);
        let logit = if let Some((_, sc)) = scored
            .iter()
            .find(|(sa, _)| actions_canonically_equal(state, registry, *sa, a))
        {
            (*sc - max_sc) * inv_tau
        } else {
            // Unenumerated tail action gets penalized below the lowest evaluated candidate,
            // weighted gently by its NN prior.
            (min_sc - max_sc - 0.10) * inv_tau + 0.5 * p_prior.ln()
        };
        dist.push((a, logit.exp()));
    }
    normalize_and_sort_dist(&mut dist);
    dist
}

fn normalize_and_sort_dist(dist: &mut [(Action, f64)]) {
    let sum: f64 = dist.iter().map(|(_, p)| *p).sum();
    if sum > 0.0 && sum.is_finite() {
        for (_, p) in dist.iter_mut() {
            *p /= sum;
        }
    } else if !dist.is_empty() {
        let u = 1.0 / (dist.len() as f64);
        for (_, p) in dist.iter_mut() {
            *p = u;
        }
    }
    dist.sort_by(|a, b| b.1.total_cmp(&a.1));
}

fn format_action(state: &GameState, registry: &CardRegistry, act: Action) -> String {
    match act {
        Action::HireMarketSlot(s) => {
            let name = state
                .market
                .get(s)
                .and_then(|m| *m)
                .map(|c| registry.get(c.card).name)
                .unwrap_or("?");
            let price = if s < state.market_slot_count() { state.market_price(s) } else { 0 };
            format!("Hire({name}@{price}c,s{s})")
        }
        Action::DismissGridCard { slot_idx, depth } => {
            let g = &state.players[state.active_player as usize].grid;
            let name = g.stacks[slot_idx]
                .get(depth)
                .map(|c| registry.get(c.card).name)
                .unwrap_or("?");
            let cost = g.dismiss_cost(registry, slot_idx, depth).unwrap_or(0);
            format!("Dismiss({name}@{cost}c)")
        }
        Action::PassMarketTurn => "Pass".to_string(),
        Action::UndoLast => "Undo".to_string(),
        Action::CrowChoose(Some(s)) => {
            let name = state
                .market
                .get(s)
                .and_then(|m| *m)
                .map(|c| registry.get(c.card).name)
                .unwrap_or("?");
            format!("CrowHire({name},s{s})")
        }
        Action::CrowChoose(None) => "CrowSkip".to_string(),
        Action::TargetGridCard(Some((slot_idx, depth))) => {
            let g = &state.players[state.active_player as usize].grid;
            let name = g.stacks[slot_idx]
                .get(depth)
                .map(|c| registry.get(c.card).name)
                .unwrap_or("?");
            format!("TargetDismiss({name})")
        }
        Action::TargetGridCard(None) => "TargetSkip".to_string(),
        Action::RaccoonChoose(Some((owner, idx))) => {
            let name = state.players[owner as usize]
                .dismissed
                .as_slice()
                .get(idx)
                .map(|c| registry.get(c.card).name)
                .unwrap_or("?");
            format!("RaccoonHire({name},p{owner})")
        }
        Action::RaccoonChoose(None) => "RaccoonSkip".to_string(),
        Action::HorseDiscardSlot(b) => format!("HorseDiscard({b})"),
        Action::PigPlaceInDeck(Some(s)) => format!("PigDeck(p{s})"),
        Action::PigPlaceInDeck(None) => "PigToonDeck".to_string(),
    }
}

fn format_market_summary(state: &GameState, registry: &CardRegistry) -> String {
    let mut parts = Vec::new();
    for (s, m) in state.market.iter().enumerate() {
        if let Some(c) = m {
            parts.push(format!("{}({})", registry.get(c.card).name, state.market_price(s)));
        }
    }
    parts.join(", ")
}

pub(crate) fn classify_blindspot_cluster(
    state: &GameState,
    registry: &CardRegistry,
    human_action: Action,
    bot_top_action: Action,
) -> &'static str {
    if matches!(human_action, Action::PassMarketTurn) {
        return "Pass";
    }
    if let Action::HireMarketSlot(4) = human_action {
        if let Some(c) = state.market[4] {
            if c.card == CardId::SWORDFISH {
                return "Hire@15c (SWORDFISH)";
            }
            if c.card == CardId::VULTURE {
                return "Hire@15c (VULTURE)";
            }
        }
        return "Hire@15c (Other)";
    }
    match (human_action, bot_top_action) {
        (Action::DismissGridCard { .. }, Action::HireMarketSlot(_)) => {
            if state.round >= 6 || state.final_flip_triggered {
                "Late Dismiss vs Hire"
            } else {
                "Early/Mid Dismiss vs Hire"
            }
        }
        (
            Action::DismissGridCard {
                slot_idx: hs,
                depth: hd,
            },
            Action::DismissGridCard {
                slot_idx: bs,
                depth: bd,
            },
        ) => {
            let g = &state.players[state.active_player as usize].grid;
            let h_cost = g.dismiss_cost(registry, hs, hd).unwrap_or(5);
            let b_cost = g.dismiss_cost(registry, bs, bd).unwrap_or(5);
            if h_cost >= 5 && b_cost <= 3 {
                "Dismiss@5c vs Dismiss@3c"
            } else {
                "Dismiss vs Dismiss (Other)"
            }
        }
        (Action::HireMarketSlot(_), Action::DismissGridCard { .. }) => "Hire vs Dismiss",
        (Action::HireMarketSlot(_), Action::HireMarketSlot(_)) => "Hire vs Hire (Slot)",
        (
            Action::CrowChoose(_)
            | Action::RaccoonChoose(_)
            | Action::TargetGridCard(_)
            | Action::PigPlaceInDeck(_)
            | Action::HorseDiscardSlot(_),
            _,
        ) => "Special (Crow/Raccoon/Panther/Pig)",
        _ => "Other",
    }
}

pub(crate) fn eval_counterfactual_decision(
    state: &GameState,
    registry: &CardRegistry,
    seat: usize,
    human_action: Action,
    bot_top_action: Action,
    rollouts: u32,
    cf_seed: u64,
    cf_net: &CfPolicyNet,
) -> CounterfactualEval {
    if rollouts == 0 {
        return CounterfactualEval {
            rollouts: 0,
            human_cf_wr: 0.0,
            bot_cf_wr: 0.0,
            delta_wr: 0.0,
            ci95: 0.0,
        };
    }
    let n = state.num_players as usize;
    let cf_bot_cfg = NnBotConfig {
        temperature: 0.0,
        final_flip_solver: false,
        final_flip_rollouts: 0,
    };
    let mut cf_bots: Vec<Box<dyn Bot>> = (0..n)
        .map(|_| match cf_net {
            CfPolicyNet::V23(net) => {
                Box::new(NnBot::new(Arc::clone(net), cf_bot_cfg, "cf-nn".to_string()))
                    as Box<dyn Bot>
            }
            CfPolicyNet::V4 {
                net,
                structural_only,
            } => Box::new(NnV4Bot::new(
                Arc::clone(net),
                cf_bot_cfg,
                *structural_only,
                "cf-nnv4".to_string(),
            )) as Box<dyn Bot>,
        })
        .collect();

    let mut human_wins = 0.0f64;
    let mut bot_wins = 0.0f64;
    let mut deltas: Vec<f64> = Vec::with_capacity(rollouts as usize);

    for k in 0..rollouts {
        let w_seed = splitmix64(cf_seed ^ ((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let m_seed = splitmix64(w_seed ^ 0xA5A5_5A5A_F0F0_0F0F);
        let f_seed = splitmix64(w_seed ^ 0x5A5A_A5A5_0F0F_F0F0);

        let mut base = *state;
        base.toon_deck.shuffle_by_crn_key(w_seed, 0);
        for s in 0..n {
            let s_seed = splitmix64(w_seed ^ ((s as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
            base.players[s].deck.shuffle_by_crn_key(s_seed, 0);
        }
        base.rng = SplitRng::new(m_seed, f_seed);

        let make_bot_rngs = || -> Vec<Xoshiro256PlusPlus> {
            (0..n)
                .map(|s| {
                    let bseed = splitmix64(w_seed ^ ((s as u64) << 8) ^ 0x3C6E_F372_FE94_F82B);
                    Xoshiro256PlusPlus::seed_from_u64(bseed)
                })
                .collect()
        };

        let mut h_win = 0.0f64;
        let mut s_human = base;
        if s_human.apply_action(registry, human_action).is_ok() {
            let mut rngs_h = make_bot_rngs();
            let mut refs: Vec<&mut dyn Bot> = Vec::with_capacity(n);
            for b in cf_bots.iter_mut() {
                refs.push(b.as_mut());
            }
            let out_h = play_game(&mut s_human, registry, &mut refs, &mut rngs_h);
            if out_h.winner as usize == seat {
                h_win = 1.0;
            }
        }

        let mut b_win = 0.0f64;
        let mut s_bot = base;
        if s_bot.apply_action(registry, bot_top_action).is_ok() {
            let mut rngs_b = make_bot_rngs();
            let mut refs: Vec<&mut dyn Bot> = Vec::with_capacity(n);
            for b in cf_bots.iter_mut() {
                refs.push(b.as_mut());
            }
            let out_b = play_game(&mut s_bot, registry, &mut refs, &mut rngs_b);
            if out_b.winner as usize == seat {
                b_win = 1.0;
            }
        }

        human_wins += h_win;
        bot_wins += b_win;
        deltas.push(h_win - b_win);
    }

    let k_f = rollouts as f64;
    let human_cf_wr = human_wins / k_f;
    let bot_cf_wr = bot_wins / k_f;
    let delta_wr = human_cf_wr - bot_cf_wr;
    let ci95 = if rollouts >= 2 {
        let var: f64 = deltas
            .iter()
            .map(|&d| {
                let diff = d - delta_wr;
                diff * diff
            })
            .sum::<f64>()
            / ((rollouts - 1) as f64);
        1.96 * (var / k_f).sqrt()
    } else {
        0.0
    };

    CounterfactualEval {
        rollouts,
        human_cf_wr,
        bot_cf_wr,
        delta_wr,
        ci95,
    }
}

fn summarize_cf_group(cluster: &str, items: &[&CounterfactualEval]) -> ClusterCfSummary {
    if items.is_empty() {
        return ClusterCfSummary {
            cluster: cluster.to_string(),
            ..Default::default()
        };
    }
    let m = items.len();
    let m_f = m as f64;
    let total_rollouts: u64 = items.iter().map(|c| c.rollouts as u64).sum();
    let mean_human_cf_wr = items.iter().map(|c| c.human_cf_wr).sum::<f64>() / m_f;
    let mean_bot_cf_wr = items.iter().map(|c| c.bot_cf_wr).sum::<f64>() / m_f;
    let mean_delta_wr = items.iter().map(|c| c.delta_wr).sum::<f64>() / m_f;
    let ci95 = if m >= 2 {
        let var: f64 = items
            .iter()
            .map(|c| {
                let diff = c.delta_wr - mean_delta_wr;
                diff * diff
            })
            .sum::<f64>()
            / ((m - 1) as f64);
        1.96 * (var / m_f).sqrt()
    } else {
        items[0].ci95
    };
    let mut genuine_blind_spots = 0usize;
    let mut human_mistakes = 0usize;
    let mut ties = 0usize;
    for c in items {
        if c.delta_wr > 1e-9 {
            genuine_blind_spots += 1;
        } else if c.delta_wr < -1e-9 {
            human_mistakes += 1;
        } else {
            ties += 1;
        }
    }
    ClusterCfSummary {
        cluster: cluster.to_string(),
        count: m,
        total_rollouts,
        mean_human_cf_wr,
        mean_bot_cf_wr,
        mean_delta_wr,
        ci95,
        genuine_blind_spots,
        human_mistakes,
        ties,
    }
}

struct DisagreementRecord {
    dec_idx: usize,
    bot_top_action: Action,
    spot: BlindSpot,
}

pub(crate) fn evaluate_bot_on_decisions(
    bot: &BotSpec,
    decisions: &[ReconstructedDecision],
    registry: &CardRegistry,
    top_blindspots: usize,
    base_seed: u64,
    threads: usize,
    cf_cfg: Option<&CfConfig>,
) -> BotEvaluationReport {
    let n_threads = threads.max(1).min(decisions.len().max(1));

    // Evaluate policy distributions and value predictions in parallel (deterministic per-index seeds).
    let mut per_dec_dists: Vec<Vec<(Action, f64)>> = vec![Vec::new(); decisions.len()];
    let mut per_dec_vals: Vec<Option<f64>> = vec![None; decisions.len()];
    if n_threads <= 1 {
        for (idx, dec) in decisions.iter().enumerate() {
            let seed = splitmix64(base_seed ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let (dist, val) = evaluate_bot_policy_and_value(bot, &dec.state, registry, seed);
            per_dec_dists[idx] = dist;
            per_dec_vals[idx] = val;
        }
    } else {
        let mut worker_out: Vec<Vec<(usize, Vec<(Action, f64)>, Option<f64>)>> =
            (0..n_threads).map(|_| Vec::new()).collect();
        std::thread::scope(|scope| {
            for (tid, slot) in worker_out.iter_mut().enumerate() {
                scope.spawn(move || {
                    for idx in (tid..decisions.len()).step_by(n_threads) {
                        let dec = &decisions[idx];
                        let seed = splitmix64(
                            base_seed ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                        );
                        let (dist, val) =
                            evaluate_bot_policy_and_value(bot, &dec.state, registry, seed);
                        slot.push((idx, dist, val));
                    }
                });
            }
        });
        for chunk in worker_out {
            for (idx, dist, val) in chunk {
                per_dec_dists[idx] = dist;
                per_dec_vals[idx] = val;
            }
        }
    }

    let mut overall = MetricAccum::default();
    let mut value_metrics = ValueMetricAccum::default();
    let mut by_elo: BTreeMap<EloBucket, MetricAccum> = BTreeMap::new();
    let mut by_players: BTreeMap<u8, MetricAccum> = BTreeMap::new();
    let mut by_round: BTreeMap<RoundBucket, MetricAccum> = BTreeMap::new();
    let mut by_action_class: BTreeMap<ActionClass, MetricAccum> = BTreeMap::new();
    let mut all_disagreements: Vec<DisagreementRecord> = Vec::new();

    for (idx, dec) in decisions.iter().enumerate() {
        let dist = &per_dec_dists[idx];
        if dist.is_empty() {
            continue;
        }

        let mut human_rank = dist.len();
        let mut human_prob = PROB_FLOOR;
        for (rank_idx, &(act, prob)) in dist.iter().enumerate() {
            if actions_canonically_equal(&dec.state, registry, act, dec.human_action) {
                human_rank = rank_idx + 1;
                human_prob = prob;
                break;
            }
        }
        let top1 = human_rank == 1;
        let top3 = human_rank <= 3;

        overall.record(top1, top3, human_prob);
        if let Some(v_pred) = per_dec_vals[idx] {
            value_metrics.record(v_pred, dec.is_winner);
        }
        by_elo
            .entry(EloBucket::from_elo(dec.acting_elo.or(dec.table_mean_elo)))
            .or_default()
            .record(top1, top3, human_prob);
        by_players
            .entry(dec.num_players)
            .or_default()
            .record(top1, top3, human_prob);
        by_round
            .entry(dec.round_bucket)
            .or_default()
            .record(top1, top3, human_prob);
        by_action_class
            .entry(dec.action_class)
            .or_default()
            .record(top1, top3, human_prob);

        if !top1 {
            let (top_act, top_prob) = dist[0];
            let pstate = &dec.state.players[dec.seat];
            let nll = -(human_prob.clamp(PROB_FLOOR, 1.0)).ln();
            let cluster =
                classify_blindspot_cluster(&dec.state, registry, dec.human_action, top_act)
                    .to_string();
            all_disagreements.push(DisagreementRecord {
                dec_idx: idx,
                bot_top_action: top_act,
                spot: BlindSpot {
                    table_id: dec.table_id.clone(),
                    round: dec.round,
                    num_players: dec.num_players,
                    player_name: dec.player_name.clone(),
                    elo: dec.acting_elo.or(dec.table_mean_elo),
                    is_winner: dec.is_winner,
                    fame: pstate.fame,
                    spendable_fame: pstate.spendable_fame,
                    actions_remaining: pstate.actions_remaining,
                    market_summary: format_market_summary(&dec.state, registry),
                    human_action: format_action(&dec.state, registry, dec.human_action),
                    bot_top_action: format_action(&dec.state, registry, top_act),
                    bot_top_prob: top_prob,
                    bot_prob: human_prob,
                    bot_rank: human_rank,
                    num_legal: dist.len(),
                    nll,
                    cluster,
                    cf: None,
                },
            });
        }
    }

    // Rank blind spots: prioritize winning high-Elo human blind spots; fall back to all if no winner info exists.
    let has_winner_spots = all_disagreements.iter().any(|r| r.spot.is_winner);
    let mut ranked_indices: Vec<usize> = (0..all_disagreements.len())
        .filter(|&i| !has_winner_spots || all_disagreements[i].spot.is_winner)
        .collect();
    ranked_indices.sort_by(|&ia, &ib| {
        let a = &all_disagreements[ia].spot;
        let b = &all_disagreements[ib].spot;
        a.bot_prob
            .total_cmp(&b.bot_prob)
            .then_with(|| b.bot_rank.cmp(&a.bot_rank))
            .then_with(|| b.elo.unwrap_or(0.0).total_cmp(&a.elo.unwrap_or(0.0)))
    });
    ranked_indices.truncate(top_blindspots);

    // Optional CRN Counterfactual Evaluation.
    let mut cf_policy_label: Option<String> = None;
    let mut cf_rollouts: u32 = 0;
    let mut cf_overall: Option<ClusterCfSummary> = None;
    let mut cf_by_cluster: Vec<ClusterCfSummary> = Vec::new();

    if let Some(cf) = cf_cfg {
        if cf.rollouts > 0 && !all_disagreements.is_empty() {
            cf_policy_label = Some(cf.policy_label.clone());
            cf_rollouts = cf.rollouts;

            let target_dis_indices: Vec<usize> = match cf.scope {
                CfScope::Top => ranked_indices.clone(),
                CfScope::All => (0..all_disagreements.len()).collect(),
            };

            let cf_threads = threads.max(1).min(target_dis_indices.len().max(1));
            let mut cf_results: Vec<(usize, CounterfactualEval)> = Vec::new();

            if cf_threads <= 1 {
                for &dis_i in &target_dis_indices {
                    let rec = &all_disagreements[dis_i];
                    let dec = &decisions[rec.dec_idx];
                    let cf_seed = splitmix64(
                        base_seed
                            ^ ((rec.dec_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95))
                            ^ 0xCF00_CAFE_BABE_1234,
                    );
                    let res = eval_counterfactual_decision(
                        &dec.state,
                        registry,
                        dec.seat,
                        dec.human_action,
                        rec.bot_top_action,
                        cf.rollouts,
                        cf_seed,
                        &cf.net,
                    );
                    cf_results.push((dis_i, res));
                }
            } else {
                let mut worker_out: Vec<Vec<(usize, CounterfactualEval)>> =
                    (0..cf_threads).map(|_| Vec::new()).collect();
                std::thread::scope(|scope| {
                    for (tid, slot) in worker_out.iter_mut().enumerate() {
                        let target_ref = &target_dis_indices;
                        let dis_ref = &all_disagreements;
                        scope.spawn(move || {
                            for pos in (tid..target_ref.len()).step_by(cf_threads) {
                                let dis_i = target_ref[pos];
                                let rec = &dis_ref[dis_i];
                                let dec = &decisions[rec.dec_idx];
                                let cf_seed = splitmix64(
                                    base_seed
                                        ^ ((rec.dec_idx as u64)
                                            .wrapping_mul(0x517C_C1B7_2722_0A95))
                                        ^ 0xCF00_CAFE_BABE_1234,
                                );
                                let res = eval_counterfactual_decision(
                                    &dec.state,
                                    registry,
                                    dec.seat,
                                    dec.human_action,
                                    rec.bot_top_action,
                                    cf.rollouts,
                                    cf_seed,
                                    &cf.net,
                                );
                                slot.push((dis_i, res));
                            }
                        });
                    }
                });
                for chunk in worker_out {
                    cf_results.extend(chunk);
                }
            }

            for (dis_i, res) in cf_results {
                all_disagreements[dis_i].spot.cf = Some(res);
            }

            let mut all_cf_refs: Vec<&CounterfactualEval> = Vec::new();
            let mut by_cluster_map: BTreeMap<String, Vec<&CounterfactualEval>> = BTreeMap::new();
            for &dis_i in &target_dis_indices {
                if let Some(ref cfe) = all_disagreements[dis_i].spot.cf {
                    all_cf_refs.push(cfe);
                    by_cluster_map
                        .entry(all_disagreements[dis_i].spot.cluster.clone())
                        .or_default()
                        .push(cfe);
                }
            }
            if !all_cf_refs.is_empty() {
                cf_overall = Some(summarize_cf_group("ALL_EVALUATED", &all_cf_refs));
                let mut clusters: Vec<ClusterCfSummary> = by_cluster_map
                    .iter()
                    .map(|(k, v)| summarize_cf_group(k, v))
                    .collect();
                clusters.sort_by(|a, b| {
                    b.count
                        .cmp(&a.count)
                        .then_with(|| b.mean_delta_wr.total_cmp(&a.mean_delta_wr))
                });
                cf_by_cluster = clusters;
            }
        }
    }

    let ranked: Vec<BlindSpot> = ranked_indices
        .into_iter()
        .map(|i| all_disagreements[i].spot.clone())
        .collect();

    BotEvaluationReport {
        label: bot.label().to_string(),
        overall,
        value_metrics,
        by_elo,
        by_players,
        by_round,
        by_action_class,
        blind_spots: ranked,
        cf_policy_label,
        cf_rollouts,
        cf_overall,
        cf_by_cluster,
    }
}

pub fn run_analyze_replays(args: &[String]) -> ExitCode {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return if args.is_empty() {
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        };
    }

    let dir_arg = args[0].as_str();
    let flag_args = &args[1..];

    let min_elo: Option<u32> = match parse_flag(flag_args, "--min-elo") {
        Some(s) => match s.parse::<u32>() {
            Ok(v) => Some(v),
            Err(_) => {
                eprintln!("Invalid --min-elo value: {s}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    let players_filter: Option<u8> = match parse_flag(flag_args, "--players").unwrap_or("all") {
        "all" => None,
        other => match other.parse::<u8>() {
            Ok(n) if (2..=8).contains(&n) => Some(n),
            _ => {
                eprintln!("Invalid --players value: {other} (expected 2|3|4|all)");
                return ExitCode::FAILURE;
            }
        },
    };
    let mode_filter = match ModeFilter::parse(parse_flag(flag_args, "--mode").unwrap_or("s2")) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let top_blindspots: usize = parse_flag(flag_args, "--top-blindspots")
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let base_seed: u64 = parse_flag(flag_args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2026_1213);
    let threads: usize = parse_flag(flag_args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);
    let cf_rollouts: u32 = parse_flag(flag_args, "--cf-rollouts")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let cf_scope = match CfScope::parse(parse_flag(flag_args, "--cf-scope").unwrap_or("top")) {
        Ok(sc) => sc,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let cf_policy_path = parse_flag(flag_args, "--cf-policy");
    let json_out = parse_flag(flag_args, "--json-out");

    let bots_raw = parse_flag(flag_args, "--bots").unwrap_or("random");
    let bot_specs_str = split_top_level_commas(bots_raw);
    let mut bots: Vec<BotSpec> = Vec::new();
    for s in &bot_specs_str {
        match parse_analyze_bot_spec(s) {
            Ok(b) => bots.push(b),
            Err(e) => {
                eprintln!("Error parsing bot spec '{s}': {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let cf_cfg: Option<CfConfig> = if cf_rollouts > 0 {
        if let Some(path) = cf_policy_path {
            let loaded = fs::read(path).map_err(|e| e.to_string()).and_then(|bytes| {
                if bytes.len() >= 4 && bytes[..4] == FTN4_MAGIC {
                    PolicyValueNetV4::from_bytes(&bytes).map(|net| CfPolicyNet::V4 {
                        net: Arc::new(net),
                        structural_only: false,
                    })
                } else {
                    PolicyValueNet::from_f16_bytes(&bytes)
                        .map(|net| CfPolicyNet::V23(Arc::new(net)))
                }
            });
            match loaded {
                Ok(net) => Some(CfConfig {
                    rollouts: cf_rollouts,
                    scope: cf_scope,
                    policy_label: path.to_string(),
                    net,
                }),
                Err(e) => {
                    eprintln!("Error loading --cf-policy '{path}': {e}");
                    return ExitCode::FAILURE;
                }
            }
        } else {
            let inferred = bots.iter().find_map(|b| match b {
                BotSpec::Nn { label, net, .. }
                | BotSpec::V3Search { label, net, .. }
                | BotSpec::Expectimax { label, net, .. } => {
                    Some((label.clone(), CfPolicyNet::V23(Arc::clone(net))))
                }
                BotSpec::NnV4 {
                    label,
                    net,
                    structural_only,
                    ..
                } => Some((
                    label.clone(),
                    CfPolicyNet::V4 {
                        net: Arc::clone(net),
                        structural_only: *structural_only,
                    },
                )),
                _ => None,
            });
            match inferred {
                Some((label, net)) => Some(CfConfig {
                    rollouts: cf_rollouts,
                    scope: cf_scope,
                    policy_label: label,
                    net,
                }),
                None => {
                    eprintln!("Error: --cf-rollouts requires --cf-policy <model.bin> or at least one NN/search bot in --bots");
                    return ExitCode::FAILURE;
                }
            }
        }
    } else {
        None
    };

    let (replay_paths, skipped_non_replay_files) = match collect_replay_paths(Path::new(dir_arg)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let registry = CardRegistry::default();
    let mut table_summaries: Vec<TableSummary> = Vec::new();
    let mut all_decisions: Vec<ReconstructedDecision> = Vec::new();
    let mut total_fidelity = ReconstructionFidelity::default();
    let mut mode_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut player_count_tables: BTreeMap<u8, usize> = BTreeMap::new();
    let mut parse_errors: Vec<String> = Vec::new();

    for path in &replay_paths {
        let raw = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                parse_errors.push(format!("{}: read error: {e}", path.display()));
                continue;
            }
        };
        let root: Value = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(e) => {
                parse_errors.push(format!("{}: json parse error: {e}", path.display()));
                continue;
            }
        };
        let Some(gd) = extract_gamedatas(&root) else {
            // Skip non-replay JSON objects cleanly.
            continue;
        };
        let season = detect_season(&root, gd);
        let table_id = extract_table_id(&root, path);
        let num_players = gd
            .get("playerorder")
            .and_then(|v| v.as_array())
            .map(|a| a.len() as u8)
            .or_else(|| {
                gd.get("players")
                    .and_then(|v| v.as_object())
                    .map(|m| m.len() as u8)
            })
            .unwrap_or(0);
        let pm = extract_player_meta(&root, gd);
        let elos: Vec<f64> = pm
            .values()
            .filter_map(|m| m.elo_before.or(m.elo_after))
            .collect();
        let mean_elo = if elos.is_empty() {
            None
        } else {
            Some(elos.iter().sum::<f64>() / (elos.len() as f64))
        };

        *mode_counts.entry(season_label(season)).or_insert(0) += 1;
        if num_players > 0 {
            *player_count_tables.entry(num_players).or_insert(0) += 1;
        }

        if !mode_filter.matches(season) {
            table_summaries.push(TableSummary {
                file: path.display().to_string(),
                table_id,
                season,
                num_players,
                table_mean_elo: mean_elo,
                evaluated: false,
                skip_reason: Some(format!("mode={} filtered by --mode {}", season_label(season), mode_filter.as_str())),
                reconstructed_decisions: 0,
                exact_legal_matches: 0,
                trivial_skipped: 0,
                unmapped_skipped: 0,
            });
            continue;
        }
        if let Some(req_p) = players_filter {
            if num_players != req_p {
                table_summaries.push(TableSummary {
                    file: path.display().to_string(),
                    table_id,
                    season,
                    num_players,
                    table_mean_elo: mean_elo,
                    evaluated: false,
                    skip_reason: Some(format!("{num_players}P filtered by --players {req_p}")),
                    reconstructed_decisions: 0,
                    exact_legal_matches: 0,
                    trivial_skipped: 0,
                    unmapped_skipped: 0,
                });
                continue;
            }
        }

        match reconstruct_decisions(&root, path, &registry) {
            Ok((summary, decisions, fid)) => {
                total_fidelity.total_observed_actions += fid.total_observed_actions;
                total_fidelity.exact_legal_matches += fid.exact_legal_matches;
                total_fidelity.trivial_skipped += fid.trivial_skipped;
                for (k, v) in fid.skipped_reasons {
                    *total_fidelity.skipped_reasons.entry(k).or_insert(0) += v;
                }
                table_summaries.push(summary);
                all_decisions.extend(decisions);
            }
            Err(e) => {
                parse_errors.push(format!("{}: {e}", path.display()));
            }
        }
    }

    // Apply --min-elo filter at decision level (using acting player's elo_before, falling back to table mean Elo).
    let pre_elo_decisions = all_decisions.len();
    let filtered_decisions: Vec<ReconstructedDecision> = if let Some(min_e) = min_elo {
        let min_f = min_e as f64;
        all_decisions
            .into_iter()
            .filter(|d| {
                d.acting_elo
                    .or(d.table_mean_elo)
                    .map(|e| e >= min_f)
                    .unwrap_or(false)
            })
            .collect()
    } else {
        all_decisions
    };
    let elo_filtered_out = pre_elo_decisions.saturating_sub(filtered_decisions.len());

    // Print Corpus & Fidelity Summary.
    let evaluated_tables = table_summaries.iter().filter(|t| t.evaluated).count();
    let skipped_tables = table_summaries.len().saturating_sub(evaluated_tables);
    let fidelity_pct = if total_fidelity.total_observed_actions > 0 {
        (total_fidelity.exact_legal_matches as f64) * 100.0
            / (total_fidelity.total_observed_actions as f64)
    } else {
        100.0
    };

    println!("=== FlipToons BGA Replay Analysis ===");
    println!(
        "Corpus: dir={} | loaded_tables={} (evaluated={}, filtered_tables={}, skipped_non_replay_files={}, parse_errors={})",
        dir_arg,
        table_summaries.len(),
        evaluated_tables,
        skipped_tables,
        skipped_non_replay_files,
        parse_errors.len()
    );
    println!(
        "Modes loaded: S2={} Combined={} S1={} | Filter: --mode {} --players {} --min-elo {}",
        mode_counts.get("S2").copied().unwrap_or(0),
        mode_counts.get("Combined").copied().unwrap_or(0),
        mode_counts.get("S1").copied().unwrap_or(0),
        mode_filter.as_str(),
        players_filter
            .map(|n| n.to_string())
            .unwrap_or_else(|| "all".to_string()),
        min_elo
            .map(|e| e.to_string())
            .unwrap_or_else(|| "none".to_string())
    );
    if !player_count_tables.is_empty() {
        let pc_str: Vec<String> = player_count_tables
            .iter()
            .map(|(p, c)| format!("{p}P={c}"))
            .collect();
        println!("Player counts loaded: {}", pc_str.join(" "));
    }
    println!(
        "Reconstruction fidelity: exact_legal={}/{} ({:.2}%) | trivial_1act_skipped={} | scored_decisions={} (elo_filtered_out={})",
        total_fidelity.exact_legal_matches,
        total_fidelity.total_observed_actions,
        fidelity_pct,
        total_fidelity.trivial_skipped,
        filtered_decisions.len(),
        elo_filtered_out
    );
    if !total_fidelity.skipped_reasons.is_empty() {
        let reasons: Vec<String> = total_fidelity
            .skipped_reasons
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!("Skipped/unmapped actions: {}", reasons.join(", "));
    }
    for err in &parse_errors {
        eprintln!("  WARN: {err}");
    }

    // Evaluate each bot.
    let mut bot_reports: Vec<BotEvaluationReport> = Vec::new();
    for bot in &bots {
        let is_ftn_single_season = matches!(
            bot,
            BotSpec::Nn { .. } | BotSpec::V3Search { .. } | BotSpec::Expectimax { .. }
        );
        let combined_cnt = filtered_decisions
            .iter()
            .filter(|d| d.state.season == Season::Combined)
            .count();
        let eval_slice: Vec<ReconstructedDecision>;
        let decisions_for_bot: &[ReconstructedDecision] =
            if is_ftn_single_season && combined_cnt > 0 {
                eprintln!(
                    "  WARN: skipping {combined_cnt} Combined S1+S2 decision(s) for FTN2/FTN3 bot '{}' (use random/mc-ev on Combined until FTN4 weights ship)",
                    bot.label()
                );
                eval_slice = filtered_decisions
                    .iter()
                    .filter(|d| d.state.season != Season::Combined)
                    .cloned()
                    .collect();
                &eval_slice
            } else {
                &filtered_decisions
            };
        let rep = evaluate_bot_on_decisions(
            bot,
            decisions_for_bot,
            &registry,
            top_blindspots,
            base_seed,
            threads,
            cf_cfg.as_ref(),
        );
        print_bot_report(&rep);
        bot_reports.push(rep);
    }

    // Optional JSON output.
    if let Some(out_path) = json_out {
        let payload = build_json_report(
            dir_arg,
            mode_filter,
            players_filter,
            min_elo,
            skipped_non_replay_files,
            &table_summaries,
            &total_fidelity,
            filtered_decisions.len(),
            elo_filtered_out,
            &bot_reports,
        );
        match serde_json::to_string_pretty(&payload) {
            Ok(text) => {
                if let Err(e) = fs::write(out_path, text) {
                    eprintln!("Error writing --json-out '{out_path}': {e}");
                    return ExitCode::FAILURE;
                }
                println!("\nWrote JSON report to {out_path}");
            }
            Err(e) => {
                eprintln!("Error serializing JSON report: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    ExitCode::SUCCESS
}

fn print_bot_report(rep: &BotEvaluationReport) {
    println!("\n--- Bot: {} ---", rep.label);
    println!(
        "  Overall: N={} | Top-1={:.2}% | Top-3={:.2}% | Mean NLL={:.4}",
        rep.overall.count,
        rep.overall.top1_rate() * 100.0,
        rep.overall.top3_rate() * 100.0,
        rep.overall.mean_nll()
    );
    if rep.value_metrics.count > 0 {
        println!(
            "  Value:   N={} | Brier={:.4} | LogLoss={:.4} | MeanV(W)={:.3} (n={}) | MeanV(L)={:.3} (n={})",
            rep.value_metrics.count,
            rep.value_metrics.mean_brier(),
            rep.value_metrics.mean_logloss(),
            rep.value_metrics.mean_win_v(),
            rep.value_metrics.win_count,
            rep.value_metrics.mean_loss_v(),
            rep.value_metrics.loss_count,
        );
    }

    println!("  By Elo bucket:");
    for b in EloBucket::ALL {
        if let Some(m) = rep.by_elo.get(&b) {
            if m.count > 0 {
                println!(
                    "    {:10} N={:4} | Top-1={:6.2}% | Top-3={:6.2}% | NLL={:.4}",
                    b.as_str(),
                    m.count,
                    m.top1_rate() * 100.0,
                    m.top3_rate() * 100.0,
                    m.mean_nll()
                );
            }
        }
    }

    println!("  By Player Count:");
    for (&p, m) in &rep.by_players {
        if m.count > 0 {
            println!(
                "    {:10} N={:4} | Top-1={:6.2}% | Top-3={:6.2}% | NLL={:.4}",
                format!("{p}P"),
                m.count,
                m.top1_rate() * 100.0,
                m.top3_rate() * 100.0,
                m.mean_nll()
            );
        }
    }

    println!("  By Round Bucket:");
    for b in RoundBucket::ALL {
        if let Some(m) = rep.by_round.get(&b) {
            if m.count > 0 {
                println!(
                    "    {:12} N={:4} | Top-1={:6.2}% | Top-3={:6.2}% | NLL={:.4}",
                    b.as_str(),
                    m.count,
                    m.top1_rate() * 100.0,
                    m.top3_rate() * 100.0,
                    m.mean_nll()
                );
            }
        }
    }

    println!("  By Action Class:");
    for c in ActionClass::ALL {
        if let Some(m) = rep.by_action_class.get(&c) {
            if m.count > 0 {
                println!(
                    "    {:16} N={:4} | Top-1={:6.2}% | Top-3={:6.2}% | NLL={:.4}",
                    c.as_str(),
                    m.count,
                    m.top1_rate() * 100.0,
                    m.top3_rate() * 100.0,
                    m.mean_nll()
                );
            }
        }
    }

    if let Some(ref ov) = rep.cf_overall {
        println!(
            "  Counterfactual Rollouts (policy={}, K={}/dec, N={} disagreements):",
            rep.cf_policy_label.as_deref().unwrap_or("?"),
            rep.cf_rollouts,
            ov.count
        );
        println!(
            "    {:34} {:>4} | {:>8} {:>8} | {:>15} | {:>5}/{:>5}/{:>3}",
            "Cluster", "N", "HumWR", "BotWR", "DeltaWR (±95%)", "Blind", "Mistk", "Tie"
        );
        println!(
            "    {:34} {:>4} | {:>7.2}% {:>7.2}% | {:>+6.2}% ± {:>5.2}% | {:>5}/{:>5}/{:>3}",
            "ALL_EVALUATED",
            ov.count,
            ov.mean_human_cf_wr * 100.0,
            ov.mean_bot_cf_wr * 100.0,
            ov.mean_delta_wr * 100.0,
            ov.ci95 * 100.0,
            ov.genuine_blind_spots,
            ov.human_mistakes,
            ov.ties
        );
        for c in &rep.cf_by_cluster {
            println!(
                "    {:34} {:>4} | {:>7.2}% {:>7.2}% | {:>+6.2}% ± {:>5.2}% | {:>5}/{:>5}/{:>3}",
                c.cluster,
                c.count,
                c.mean_human_cf_wr * 100.0,
                c.mean_bot_cf_wr * 100.0,
                c.mean_delta_wr * 100.0,
                c.ci95 * 100.0,
                c.genuine_blind_spots,
                c.human_mistakes,
                c.ties
            );
        }
    }

    if !rep.blind_spots.is_empty() {
        println!("  Top-{} Blind Spots:", rep.blind_spots.len());
        for (i, bs) in rep.blind_spots.iter().enumerate() {
            let elo_str = bs
                .elo
                .map(|e| format!("{e:.0}"))
                .unwrap_or_else(|| "?".to_string());
            let win_tag = if bs.is_winner { "W" } else { "-" };
            let cf_str = match &bs.cf {
                Some(cf) => format!(
                    " | CF(K={}): hum={:.1}% bot={:.1}% d={:+.1}%±{:.1}%",
                    cf.rollouts,
                    cf.human_cf_wr * 100.0,
                    cf.bot_cf_wr * 100.0,
                    cf.delta_wr * 100.0,
                    cf.ci95 * 100.0
                ),
                None => String::new(),
            };
            println!(
                "    #{:02} [{}] table={} {}P R{} elo={}({}) fame={}/{}c act={} | human={} vs bot={}({:.1}%) | bot_p={:.2}% rank={}/{}{} | mkt=[{}]",
                i + 1,
                bs.cluster,
                bs.table_id,
                bs.num_players,
                bs.round,
                elo_str,
                win_tag,
                bs.fame,
                bs.spendable_fame,
                bs.actions_remaining,
                bs.human_action,
                bs.bot_top_action,
                bs.bot_top_prob * 100.0,
                bs.bot_prob * 100.0,
                bs.bot_rank,
                bs.num_legal,
                cf_str,
                bs.market_summary
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_json_report(
    dir: &str,
    mode_filter: ModeFilter,
    players_filter: Option<u8>,
    min_elo: Option<u32>,
    skipped_non_replay_files: usize,
    tables: &[TableSummary],
    fidelity: &ReconstructionFidelity,
    scored_decisions: usize,
    elo_filtered_out: usize,
    bots: &[BotEvaluationReport],
) -> Value {
    let tables_json: Vec<Value> = tables
        .iter()
        .map(|t| {
            json!({
                "file": t.file,
                "table_id": t.table_id,
                "season": season_label(t.season),
                "num_players": t.num_players,
                "table_mean_elo": t.table_mean_elo,
                "evaluated": t.evaluated,
                "skip_reason": t.skip_reason,
                "reconstructed_decisions": t.reconstructed_decisions,
                "exact_legal_matches": t.exact_legal_matches,
                "trivial_skipped": t.trivial_skipped,
                "unmapped_skipped": t.unmapped_skipped,
            })
        })
        .collect();

    let bots_json: Vec<Value> = bots
        .iter()
        .map(|b| {
            let mut elo_map = serde_json::Map::new();
            for (k, v) in &b.by_elo {
                elo_map.insert(k.as_str().to_string(), v.to_json());
            }
            let mut players_map = serde_json::Map::new();
            for (k, v) in &b.by_players {
                players_map.insert(format!("{k}P"), v.to_json());
            }
            let mut round_map = serde_json::Map::new();
            for (k, v) in &b.by_round {
                round_map.insert(k.as_str().to_string(), v.to_json());
            }
            let mut action_map = serde_json::Map::new();
            for (k, v) in &b.by_action_class {
                action_map.insert(k.as_str().to_string(), v.to_json());
            }
            let spots: Vec<Value> = b
                .blind_spots
                .iter()
                .map(|bs| {
                    json!({
                        "table_id": bs.table_id,
                        "round": bs.round,
                        "num_players": bs.num_players,
                        "player_name": bs.player_name,
                        "elo": bs.elo,
                        "is_winner": bs.is_winner,
                        "fame": bs.fame,
                        "spendable_fame": bs.spendable_fame,
                        "actions_remaining": bs.actions_remaining,
                        "market_summary": bs.market_summary,
                        "human_action": bs.human_action,
                        "bot_top_action": bs.bot_top_action,
                        "bot_top_prob": bs.bot_top_prob,
                        "bot_prob": bs.bot_prob,
                        "bot_rank": bs.bot_rank,
                        "num_legal": bs.num_legal,
                        "nll": bs.nll,
                        "cluster": bs.cluster,
                        "cf": bs.cf.as_ref().map(|c| json!({
                            "rollouts": c.rollouts,
                            "human_cf_wr": c.human_cf_wr,
                            "bot_cf_wr": c.bot_cf_wr,
                            "delta_wr": c.delta_wr,
                            "ci95": c.ci95,
                        })),
                    })
                })
                .collect();
            let cluster_to_json = |c: &ClusterCfSummary| -> Value {
                json!({
                    "cluster": c.cluster,
                    "n": c.count,
                    "total_rollouts": c.total_rollouts,
                    "human_cf_wr": c.mean_human_cf_wr,
                    "bot_cf_wr": c.mean_bot_cf_wr,
                    "delta_wr": c.mean_delta_wr,
                    "ci95": c.ci95,
                    "genuine_blind_spots": c.genuine_blind_spots,
                    "human_mistakes": c.human_mistakes,
                    "ties": c.ties,
                })
            };
            json!({
                "label": b.label,
                "overall": b.overall.to_json(),
                "value_metrics": b.value_metrics.to_json(),
                "by_elo": elo_map,
                "by_players": players_map,
                "by_round": round_map,
                "by_action_class": action_map,
                "cf_policy": b.cf_policy_label,
                "cf_rollouts": b.cf_rollouts,
                "cf_overall": b.cf_overall.as_ref().map(&cluster_to_json),
                "cf_by_cluster": b.cf_by_cluster.iter().map(&cluster_to_json).collect::<Vec<_>>(),
                "blind_spots": spots,
            })
        })
        .collect();

    json!({
        "dir": dir,
        "filters": {
            "mode": mode_filter.as_str(),
            "players": players_filter,
            "min_elo": min_elo,
        },
        "skipped_non_replay_files": skipped_non_replay_files,
        "tables": tables_json,
        "fidelity": {
            "total_observed_actions": fidelity.total_observed_actions,
            "exact_legal_matches": fidelity.exact_legal_matches,
            "exact_legal_rate": if fidelity.total_observed_actions > 0 {
                (fidelity.exact_legal_matches as f64) / (fidelity.total_observed_actions as f64)
            } else {
                1.0
            },
            "trivial_skipped": fidelity.trivial_skipped,
            "skipped_reasons": fidelity.skipped_reasons,
            "scored_decisions": scored_decisions,
            "elo_filtered_out": elo_filtered_out,
        },
        "bots": bots_json,
    })
}

fn print_usage() {
    eprintln!(
        "Usage:\n  fliptoons-cli analyze-replays <dir> [--min-elo <u32>] [--players 2|3|4|all] [--mode s2|combined|all] [--bots <comma-separated BotSpecs>] [--top-blindspots <N>] [--cf-rollouts <K>] [--cf-policy <model.bin>] [--cf-scope top|all] [--threads <T>] [--seed <u64>] [--json-out <path>]"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_s2_replay_bundle(is_combining: bool, p1_elo: f64, p2_elo: f64) -> Value {
        json!({
            "schemaVersion": 2,
            "bundleType": "replay_full_dump",
            "meta": {
                "tableId": if is_combining { "961484110" } else { "962000001" },
                "isCombiningGames": is_combining,
                "playerCount": 2
            },
            "tableMeta": {
                "tableId": if is_combining { "961484110" } else { "962000001" },
                "gameMode": "arena",
                "combineGames": if is_combining { "Fliptoons + Fliptoons: Season 2" } else { "No" },
                "players": [
                    {
                        "playerId": "1001",
                        "name": "AlicePro",
                        "rank": 1,
                        "eloBefore": p1_elo,
                        "eloAfter": p1_elo + 12.0,
                        "eloDelta": 12.0
                    },
                    {
                        "playerId": "1002",
                        "name": "BobCasual",
                        "rank": 2,
                        "eloBefore": p2_elo,
                        "eloAfter": p2_elo - 12.0,
                        "eloDelta": -12.0
                    }
                ]
            },
            "gamedatas": {
                "baseGame": "fliptoons2",
                "isCombiningGames": is_combining,
                "playerorder": ["1001", "1002"],
                "display": [
                    { "id": "501", "typeArg": 106, "name": "SALAMANDER", "location": "market", "locationArg": 0 },
                    { "id": "502", "typeArg": 108, "name": "RAT", "location": "market", "locationArg": 1 },
                    { "id": "503", "typeArg": 109, "name": "GOLDFISH", "location": "market", "locationArg": 2 },
                    { "id": "504", "typeArg": 111, "name": "HEN", "location": "market", "locationArg": 3 },
                    { "id": "505", "typeArg": 127, "name": "SHARK", "location": "market", "locationArg": 4 }
                ],
                "players": {
                    "1001": { "name": "AlicePro", "playerNo": 1, "firstPlayer": true, "deck": 6, "display": [], "dismiss": [] },
                    "1002": { "name": "BobCasual", "playerNo": 2, "firstPlayer": false, "deck": 6, "display": [], "dismiss": [] }
                }
            },
            "g_gamelogs": [
                {
                    "move_id": 1,
                    "data": [
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "101", "typeArg": 101, "name": "LADYBUG", "location": "display-1001-0", "locationArg": 1, "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "102", "typeArg": 102, "name": "MOSQUITO", "location": "display-1001-1", "locationArg": 1, "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "103", "typeArg": 102, "name": "MOSQUITO", "location": "display-1001-2", "locationArg": 1, "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "104", "typeArg": 103, "name": "GRASSHOPPER", "location": "display-1001-3", "locationArg": 1, "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "105", "typeArg": 104, "name": "SPIDER", "location": "display-1001-4", "locationArg": 1, "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "106", "typeArg": 127, "name": "SHARK", "location": "display-1001-5", "locationArg": 1, "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "201", "typeArg": 101, "name": "LADYBUG", "location": "display-1002-0", "locationArg": 1, "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "202", "typeArg": 102, "name": "MOSQUITO", "location": "display-1002-1", "locationArg": 1, "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "203", "typeArg": 102, "name": "MOSQUITO", "location": "display-1002-2", "locationArg": 1, "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "204", "typeArg": 103, "name": "GRASSHOPPER", "location": "display-1002-3", "locationArg": 1, "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "205", "typeArg": 104, "name": "SPIDER", "location": "display-1002-4", "locationArg": 1, "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "206", "typeArg": 127, "name": "SHARK", "location": "display-1002-5", "locationArg": 1, "flipped": false } } },
                        { "type": "fameChecked", "args": { "playerId": "1001", "fame": 6 } },
                        { "type": "fameChecked", "args": { "playerId": "1002", "fame": 6 } }
                    ]
                },
                {
                    "move_id": 2,
                    "data": [
                        // Alice tries hiring RAT (4c), undoes it, then hires SALAMANDER (3c) and dismisses MOSQUITO (3c)
                        { "type": "toonCardHired", "args": { "playerId": "1001", "isUndo": false, "source": "MARKET ACTION", "toonCard": { "id": "502", "typeArg": 108, "name": "RAT" } } },
                        { "type": "toonCardHired", "args": { "playerId": "1001", "isUndo": true, "source": "MARKET ACTION", "toonCard": { "id": "502", "typeArg": 108, "name": "RAT", "locationArg": 1 } } },
                        { "type": "toonCardHired", "args": { "playerId": "1001", "isUndo": false, "source": "MARKET ACTION", "toonCard": { "id": "501", "typeArg": 106, "name": "SALAMANDER" } } },
                        { "type": "toonCardDismissed", "args": { "playerId": "1001", "isUndo": false, "source": "MARKET ACTION", "toonCard": { "id": "102", "typeArg": 102, "name": "MOSQUITO" } } }
                    ]
                },
                {
                    "move_id": 3,
                    "data": [
                        { "type": "marketRefilled", "args": { "newCards": [ { "id": "506", "typeArg": 110, "name": "MOLE", "location": "market", "locationArg": 0 } ] } },
                        { "type": "marketRearranged", "args": { "updatedCards": [
                            { "id": "502", "typeArg": 108, "name": "RAT", "locationArg": 0 },
                            { "id": "503", "typeArg": 109, "name": "GOLDFISH", "locationArg": 1 },
                            { "id": "506", "typeArg": 110, "name": "MOLE", "locationArg": 2 },
                            { "id": "504", "typeArg": 111, "name": "HEN", "locationArg": 3 },
                            { "id": "505", "typeArg": 127, "name": "SHARK", "locationArg": 4 }
                        ] } },
                        // Bob hires RAT (3c) and implicitly passes his 2nd action (still has 3c left to dismiss Mosquito)
                        { "type": "toonCardHired", "args": { "playerId": "1002", "isUndo": false, "source": "MARKET ACTION", "toonCard": { "id": "502", "typeArg": 108, "name": "RAT" } } },
                        { "type": "cardsCollected", "args": { "playerId": "1001" } },
                        { "type": "cardsCollected", "args": { "playerId": "1002" } },
                        { "type": "fameReset", "args": { "playerId": "1001" } },
                        { "type": "fameReset", "args": { "playerId": "1002" } },
                        { "type": "firstPlayerChanged", "args": { "playerId": "1002" } },
                        { "type": "scoreUpdated", "args": { "playerId": "1001", "score": 1 } }
                    ]
                }
            ]
        })
    }

    #[test]
    fn split_top_level_commas_preserves_nested_bot_params() {
        let s = "nn:a.bin,v3search[puct(w=16,s=48),fw=16,m0=8.0,tp=0.005]:b.bin,random";
        let parts = split_top_level_commas(s);
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0], "nn:a.bin");
        assert_eq!(
            parts[1],
            "v3search[puct(w=16,s=48),fw=16,m0=8.0,tp=0.005]:b.bin"
        );
        assert_eq!(parts[2], "random");
    }

    #[test]
    fn parse_inline_v3_params_parses_puct_and_scalars() {
        let cfg = parse_inline_v3_params("puct(w=16,s=48),fw=16,m0=8.0,tp=0.005").unwrap();
        assert_eq!(cfg.deep_algo, DeepAlgo::Puct);
        assert_eq!(cfg.puct_worlds, 16);
        assert_eq!(cfg.puct_sims, 48);
        assert_eq!(cfg.fast_worlds, 16);
        assert!((cfg.m0_crn - 8.0).abs() < 1e-9);
        assert!((cfg.tau_phase - 0.005).abs() < 1e-9);
    }

    #[test]
    fn skips_manifest_and_catalog_filenames() {
        assert!(is_skipped_non_replay_filename(Path::new("manifest.json")));
        assert!(is_skipped_non_replay_filename(Path::new(
            "s1_cards_extracted_961484110.json"
        )));
        assert!(is_skipped_non_replay_filename(Path::new(
            "global_card_catalog.json"
        )));
        assert!(!is_skipped_non_replay_filename(Path::new(
            "fliptoons_replay_full_961484110.json"
        )));
    }

    #[test]
    fn reconstructs_synthetic_g_gamelogs_with_undo_and_implicit_pass() {
        let registry = CardRegistry::default();
        let bundle = synthetic_s2_replay_bundle(false, 1650.0, 1450.0);
        let (summary, decisions, fidelity) =
            reconstruct_decisions(&bundle, Path::new("synthetic_962000001.json"), &registry)
                .expect("reconstruction should succeed");

        assert_eq!(summary.table_id, "962000001");
        assert_eq!(summary.season, Season::Season2);
        assert_eq!(summary.num_players, 2);
        assert!((summary.table_mean_elo.unwrap() - 1550.0).abs() < 1e-6);

        // Fidelity: 4 committed actions + 1 undone hire was popped cleanly -> 100% legal match!
        assert_eq!(fidelity.exact_legal_matches, fidelity.total_observed_actions);
        assert!(fidelity.skipped_reasons.is_empty());

        // Committed non-trivial decisions:
        // 1. Alice Hire SALAMANDER (slot 0)
        // 2. Alice Dismiss MOSQUITO
        // 3. Bob Hire RAT (slot 0 after marketRearranged)
        // 4. Bob Implicit PassMarketTurn
        assert_eq!(decisions.len(), 4);
        assert_eq!(decisions[0].player_name, "AlicePro");
        assert!(decisions[0].is_winner);
        assert_eq!(decisions[0].human_action, Action::HireMarketSlot(0));
        assert_eq!(decisions[0].action_class, ActionClass::Hire);

        assert_eq!(decisions[1].player_name, "AlicePro");
        assert!(matches!(
            decisions[1].human_action,
            Action::DismissGridCard { .. }
        ));
        assert_eq!(decisions[1].action_class, ActionClass::Dismiss);

        assert_eq!(decisions[2].player_name, "BobCasual");
        assert!(!decisions[2].is_winner);
        assert_eq!(decisions[2].human_action, Action::HireMarketSlot(0));

        assert_eq!(decisions[3].player_name, "BobCasual");
        assert_eq!(decisions[3].human_action, Action::PassMarketTurn);
        assert_eq!(decisions[3].action_class, ActionClass::Pass);
    }

    #[test]
    fn scores_decisions_with_nn_and_random_and_ranks_blindspots() {
        let registry = CardRegistry::default();
        let bundle = synthetic_s2_replay_bundle(false, 1680.0, 1320.0);
        let (_, decisions, _) =
            reconstruct_decisions(&bundle, Path::new("synthetic_score.json"), &registry).unwrap();

        let net = Arc::new(PolicyValueNet::new_deterministic(42));
        let nn_bot = BotSpec::Nn {
            label: "nn:deterministic".to_string(),
            net: Arc::clone(&net),
            cfg: NnBotConfig::default(),
        };
        let v3_bot = BotSpec::V3Search {
            label: "v3search[fast]:deterministic".to_string(),
            net: Arc::clone(&net),
            cfg: SearchV3Config::fast_only(4),
            telemetry: Arc::new(Mutex::new(SearchTelemetry::default())),
        };

        let nn_rep = evaluate_bot_on_decisions(&nn_bot, &decisions, &registry, 10, 123, 1, None);
        assert_eq!(nn_rep.overall.count, 4);
        assert!(nn_rep.overall.mean_nll().is_finite() && nn_rep.overall.mean_nll() >= 0.0);
        assert_eq!(
            nn_rep
                .by_elo
                .get(&EloBucket::AtLeast1600)
                .map(|m| m.count)
                .unwrap_or(0),
            2
        );
        assert_eq!(
            nn_rep
                .by_elo
                .get(&EloBucket::Under1400)
                .map(|m| m.count)
                .unwrap_or(0),
            2
        );
        assert_eq!(nn_rep.by_players.get(&2).map(|m| m.count).unwrap_or(0), 4);
        assert_eq!(
            nn_rep
                .by_round
                .get(&RoundBucket::R1To3)
                .map(|m| m.count)
                .unwrap_or(0),
            4
        );

        let v3_rep = evaluate_bot_on_decisions(&v3_bot, &decisions, &registry, 10, 123, 1, None);
        assert_eq!(v3_rep.overall.count, 4);
        assert!(v3_rep.overall.mean_nll().is_finite());

        let rnd_rep = evaluate_bot_on_decisions(&BotSpec::Random, &decisions, &registry, 10, 123, 1, None);
        assert_eq!(rnd_rep.overall.count, 4);
        assert!(rnd_rep.overall.mean_nll() > 0.0);
    }

    #[test]
    fn mode_and_elo_filters_work_end_to_end_on_temp_dir() {
        let tmp = std::env::temp_dir().join(format!(
            "fliptoons_analyze_replays_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        fs::write(tmp.join("manifest.json"), r#"{"totalGames": 2}"#).unwrap();
        fs::write(tmp.join("s1_cards_extracted_961484110.json"), r#"{"cards": []}"#).unwrap();
        fs::write(
            tmp.join("fliptoons_replay_s2.json"),
            serde_json::to_string(&synthetic_s2_replay_bundle(false, 1650.0, 1380.0)).unwrap(),
        )
        .unwrap();
        fs::write(
            tmp.join("fliptoons_replay_combined.json"),
            serde_json::to_string(&synthetic_s2_replay_bundle(true, 1700.0, 1690.0)).unwrap(),
        )
        .unwrap();

        let out_json = tmp.join("report.json");
        let args = vec![
            tmp.to_string_lossy().to_string(),
            "--mode".to_string(),
            "s2".to_string(),
            "--min-elo".to_string(),
            "1500".to_string(),
            "--players".to_string(),
            "2".to_string(),
            "--bots".to_string(),
            "random".to_string(),
            "--top-blindspots".to_string(),
            "5".to_string(),
            "--json-out".to_string(),
            out_json.to_string_lossy().to_string(),
        ];

        let code = run_analyze_replays(&args);
        assert_eq!(code, ExitCode::SUCCESS);

        let report: Value =
            serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
        assert_eq!(report["skipped_non_replay_files"].as_u64(), Some(2));
        assert_eq!(report["tables"].as_array().unwrap().len(), 2);
        // Combined table skipped under --mode s2; only Alice's 2 decisions (>=1500 Elo) scored.
        assert_eq!(report["fidelity"]["scored_decisions"].as_u64(), Some(2));
        assert_eq!(report["fidelity"]["elo_filtered_out"].as_u64(), Some(2));
        assert_eq!(report["bots"][0]["overall"]["n"].as_u64(), Some(2));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn back_reconstructs_premature_r1_gamedatas_display_snapshot() {
        let registry = CardRegistry::default();
        // gamedatas.display already has GROUNDHOG(506) which is actually drawn in m6 marketRefilled,
        // while p1 hires MOLE(599) in m4 before m6 marketRefilled.
        let bundle = json!({
            "schemaVersion": 2,
            "meta": { "tableId": "900000001", "isCombiningGames": false, "playerCount": 2 },
            "gamedatas": {
                "baseGame": "fliptoons2",
                "isCombiningGames": false,
                "playerorder": ["1001", "1002"],
                "display": [
                    { "id": "506", "typeArg": 107, "name": "GROUNDHOG", "location": "market", "locationArg": 0 },
                    { "id": "502", "typeArg": 111, "name": "HEN", "location": "market", "locationArg": 1 },
                    { "id": "503", "typeArg": 121, "name": "FOX", "location": "market", "locationArg": 2 },
                    { "id": "504", "typeArg": 124, "name": "GORILLA", "location": "market", "locationArg": 3 },
                    { "id": "505", "typeArg": 126, "name": "ZEBRA", "location": "market", "locationArg": 4 }
                ],
                "players": {
                    "1001": { "name": "P1", "playerNo": 1, "firstPlayer": true, "deck": 6, "display": [], "dismiss": [] },
                    "1002": { "name": "P2", "playerNo": 2, "firstPlayer": false, "deck": 6, "display": [], "dismiss": [] }
                }
            },
            "g_gamelogs": [
                {
                    "move_id": 1,
                    "data": [
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "101", "typeArg": 101, "name": "LADYBUG", "location": "display-1001-0", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "102", "typeArg": 102, "name": "MOSQUITO", "location": "display-1001-1", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "103", "typeArg": 102, "name": "MOSQUITO", "location": "display-1001-2", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "104", "typeArg": 103, "name": "GRASSHOPPER", "location": "display-1001-3", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "105", "typeArg": 104, "name": "SPIDER", "location": "display-1001-4", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "106", "typeArg": 105, "name": "FIREFLY", "location": "display-1001-5", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "201", "typeArg": 101, "name": "LADYBUG", "location": "display-1002-0", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "202", "typeArg": 102, "name": "MOSQUITO", "location": "display-1002-1", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "203", "typeArg": 102, "name": "MOSQUITO", "location": "display-1002-2", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "204", "typeArg": 103, "name": "GRASSHOPPER", "location": "display-1002-3", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "205", "typeArg": 104, "name": "SPIDER", "location": "display-1002-4", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "206", "typeArg": 105, "name": "FIREFLY", "location": "display-1002-5", "flipped": false } } },
                        { "type": "fameChecked", "args": { "playerId": "1001", "fame": 6 } },
                        { "type": "fameChecked", "args": { "playerId": "1002", "fame": 6 } }
                    ]
                },
                {
                    "move_id": 4,
                    "data": [
                        { "type": "toonCardHired", "args": { "playerId": "1001", "isUndo": false, "source": "MARKET ACTION", "toonCard": { "id": "599", "typeArg": 110, "name": "MOLE" } } }
                    ]
                },
                {
                    "move_id": 6,
                    "data": [
                        { "type": "marketRefilled", "args": { "newCards": [ { "id": "506", "typeArg": 107, "name": "GROUNDHOG", "location": "market", "locationArg": 0 } ] } },
                        { "type": "marketRearranged", "args": { "updatedCards": [
                            { "id": "506", "typeArg": 107, "name": "GROUNDHOG", "locationArg": 0 },
                            { "id": "502", "typeArg": 111, "name": "HEN", "locationArg": 1 },
                            { "id": "503", "typeArg": 121, "name": "FOX", "locationArg": 2 },
                            { "id": "504", "typeArg": 124, "name": "GORILLA", "locationArg": 3 },
                            { "id": "505", "typeArg": 126, "name": "ZEBRA", "locationArg": 4 }
                        ] } },
                        { "type": "toonCardHired", "args": { "playerId": "1002", "isUndo": false, "source": "MARKET ACTION", "toonCard": { "id": "502", "typeArg": 111, "name": "HEN" } } }
                    ]
                }
            ]
        });

        let (_, decisions, fidelity) =
            reconstruct_decisions(&bundle, Path::new("premature_mkt.json"), &registry).unwrap();
        assert_eq!(fidelity.exact_legal_matches, fidelity.total_observed_actions);
        assert!(fidelity.skipped_reasons.is_empty());
        assert!(decisions.iter().any(|d| d.seat == 0 && d.human_action == Action::HireMarketSlot(0)));
        assert!(decisions.iter().any(|d| d.seat == 1 && d.human_action == Action::HireMarketSlot(1)));
    }

    #[test]
    fn vulture_end_of_turn_dismiss_and_fame_checked_sync_keep_second_player_market_legal() {
        // Uses default CardRegistry (where VULTURE base_fame is None/0) to verify BOTH:
        // 1) fameChecked authoritative fame sync (+ Firefly lowest-fame bonus),
        // 2) VULTURE end-of-turn dismiss only closes P1's turn, leaving Phase::Market open for P2.
        let registry = CardRegistry::default();
        let bundle = json!({
            "schemaVersion": 2,
            "meta": { "tableId": "900000002", "isCombiningGames": false, "playerCount": 2 },
            "gamedatas": {
                "baseGame": "fliptoons2",
                "isCombiningGames": false,
                "playerorder": ["1001", "1002"],
                "display": [
                    { "id": "501", "typeArg": 106, "name": "SALAMANDER", "location": "market", "locationArg": 0 },
                    { "id": "502", "typeArg": 108, "name": "RAT", "location": "market", "locationArg": 1 },
                    { "id": "503", "typeArg": 109, "name": "GOLDFISH", "location": "market", "locationArg": 2 },
                    { "id": "504", "typeArg": 111, "name": "HEN", "location": "market", "locationArg": 3 },
                    { "id": "505", "typeArg": 127, "name": "SHARK", "location": "market", "locationArg": 4 }
                ],
                "players": {
                    "1001": { "name": "P1", "playerNo": 1, "firstPlayer": true, "deck": 6, "display": [], "dismiss": [] },
                    "1002": { "name": "P2", "playerNo": 2, "firstPlayer": false, "deck": 6, "display": [], "dismiss": [] }
                }
            },
            "g_gamelogs": [
                {
                    "move_id": 1,
                    "data": [
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "101", "typeArg": 101, "name": "LADYBUG", "location": "display-1001-0", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "102", "typeArg": 102, "name": "MOSQUITO", "location": "display-1001-1", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "103", "typeArg": 103, "name": "GRASSHOPPER", "location": "display-1001-2", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "104", "typeArg": 104, "name": "SPIDER", "location": "display-1001-3", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "105", "typeArg": 105, "name": "FIREFLY", "location": "display-1001-4", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "106", "typeArg": 125, "name": "VULTURE", "location": "display-1001-5", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "201", "typeArg": 101, "name": "LADYBUG", "location": "display-1002-0", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "202", "typeArg": 102, "name": "MOSQUITO", "location": "display-1002-1", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "203", "typeArg": 103, "name": "GRASSHOPPER", "location": "display-1002-2", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "204", "typeArg": 104, "name": "SPIDER", "location": "display-1002-3", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "205", "typeArg": 105, "name": "FIREFLY", "location": "display-1002-4", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "206", "typeArg": 102, "name": "MOSQUITO", "location": "display-1002-5", "flipped": false } } },
                        // P1 has VULTURE (+6 on BGA -> 12), P2 has 7 (+2 Firefly -> 9 spendable)
                        { "type": "fameChecked", "args": { "playerId": "1001", "fame": 12 } },
                        { "type": "fameChecked", "args": { "playerId": "1002", "fame": 7 } }
                    ]
                },
                {
                    "move_id": 2,
                    "data": [
                        // P1 spends 10c (only legal if fameChecked synced P1 to 12) then Vulture auto-dismisses
                        { "type": "toonCardHired", "args": { "playerId": "1001", "isUndo": false, "source": "MARKET ACTION", "toonCard": { "id": "504", "typeArg": 111, "name": "HEN" } } },
                        { "type": "toonCardDismissed", "args": { "playerId": "1001", "isUndo": false, "source": "VULTURE", "toonCard": { "id": "102", "typeArg": 102, "name": "MOSQUITO" } } },
                        { "type": "marketRefilled", "args": { "newCards": [ { "id": "506", "typeArg": 110, "name": "MOLE", "location": "market", "locationArg": 3 } ] } },
                        { "type": "marketRearranged", "args": { "updatedCards": [
                            { "id": "501", "typeArg": 106, "name": "SALAMANDER", "locationArg": 0 },
                            { "id": "502", "typeArg": 108, "name": "RAT", "locationArg": 1 },
                            { "id": "503", "typeArg": 109, "name": "GOLDFISH", "locationArg": 2 },
                            { "id": "506", "typeArg": 110, "name": "MOLE", "locationArg": 3 },
                            { "id": "505", "typeArg": 127, "name": "SHARK", "locationArg": 4 }
                        ] } },
                        // P2 must still be in Phase::Market and have 7 + 2 (Firefly) = 9c spendable (4c + 5c)
                        { "type": "toonCardHired", "args": { "playerId": "1002", "isUndo": false, "source": "MARKET ACTION", "toonCard": { "id": "502", "typeArg": 108, "name": "RAT" } } },
                        { "type": "toonCardDismissed", "args": { "playerId": "1002", "isUndo": false, "source": "MARKET ACTION", "toonCard": { "id": "206", "typeArg": 102, "name": "MOSQUITO" } } }
                    ]
                }
            ]
        });

        let (_, decisions, fidelity) =
            reconstruct_decisions(&bundle, Path::new("vulture_fame.json"), &registry).unwrap();
        assert_eq!(fidelity.exact_legal_matches, fidelity.total_observed_actions);
        assert!(fidelity.skipped_reasons.is_empty());
        assert!(decisions.iter().any(|d| d.seat == 0 && d.human_action == Action::HireMarketSlot(3)));
        assert!(decisions.iter().any(|d| d.seat == 1 && matches!(d.human_action, Action::DismissGridCard { .. })));
    }

    #[test]
    fn undo_after_panther_hire_and_starfish_unflip_are_reconstructed_legally() {
        let registry = CardRegistry::default();
        let bundle = json!({
            "schemaVersion": 2,
            "meta": { "tableId": "900000003", "isCombiningGames": false, "playerCount": 2 },
            "gamedatas": {
                "baseGame": "fliptoons2",
                "isCombiningGames": false,
                "playerorder": ["1001", "1002"],
                "display": [
                    { "id": "501", "typeArg": 114, "name": "PANTHER", "location": "market", "locationArg": 0 },
                    { "id": "502", "typeArg": 108, "name": "RAT", "location": "market", "locationArg": 1 },
                    { "id": "503", "typeArg": 109, "name": "GOLDFISH", "location": "market", "locationArg": 2 },
                    { "id": "504", "typeArg": 111, "name": "HEN", "location": "market", "locationArg": 3 },
                    { "id": "505", "typeArg": 127, "name": "SHARK", "location": "market", "locationArg": 4 }
                ],
                "players": {
                    "1001": { "name": "P1", "playerNo": 1, "firstPlayer": true, "deck": 6, "display": [], "dismiss": [] },
                    "1002": { "name": "P2", "playerNo": 2, "firstPlayer": false, "deck": 6, "display": [], "dismiss": [] }
                }
            },
            "g_gamelogs": [
                {
                    "move_id": 1,
                    "data": [
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "101", "typeArg": 101, "name": "LADYBUG", "location": "display-1001-0", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "102", "typeArg": 102, "name": "MOSQUITO", "location": "display-1001-1", "flipped": false } } },
                        // Flip MOSQUITO(102) face-down, then Starfish flips it back face-up (flipped=false)
                        { "type": "cardFlipped", "args": { "playerId": "1001", "toonCard1": { "id": "102", "typeArg": 102, "name": "MOSQUITO", "flipped": true } } },
                        { "type": "cardFlipped", "args": { "playerId": "1001", "toonCard1": { "id": "102", "typeArg": 102, "name": "MOSQUITO", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "103", "typeArg": 103, "name": "GRASSHOPPER", "location": "display-1001-2", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "104", "typeArg": 104, "name": "SPIDER", "location": "display-1001-3", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "105", "typeArg": 105, "name": "FIREFLY", "location": "display-1001-4", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1001", "toonCard": { "id": "106", "typeArg": 127, "name": "SHARK", "location": "display-1001-5", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "201", "typeArg": 101, "name": "LADYBUG", "location": "display-1002-0", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "202", "typeArg": 102, "name": "MOSQUITO", "location": "display-1002-1", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "203", "typeArg": 103, "name": "GRASSHOPPER", "location": "display-1002-2", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "204", "typeArg": 104, "name": "SPIDER", "location": "display-1002-3", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "205", "typeArg": 105, "name": "FIREFLY", "location": "display-1002-4", "flipped": false } } },
                        { "type": "cardRevealed", "args": { "playerId": "1002", "toonCard": { "id": "206", "typeArg": 127, "name": "SHARK", "location": "display-1002-5", "flipped": false } } },
                        { "type": "fameChecked", "args": { "playerId": "1001", "fame": 10 } },
                        { "type": "fameChecked", "args": { "playerId": "1002", "fame": 10 } }
                    ]
                },
                {
                    "move_id": 2,
                    "data": [
                        // Hire PANTHER (triggers PantherDismiss & clears core undo_stack), then undo it, then dismiss unflipped MOSQUITO(102)
                        { "type": "toonCardHired", "args": { "playerId": "1001", "isUndo": false, "source": "MARKET ACTION", "toonCard": { "id": "501", "typeArg": 114, "name": "PANTHER" } } },
                        { "type": "toonCardHired", "args": { "playerId": "1001", "isUndo": true, "toonCard": { "id": "501", "typeArg": 114, "name": "PANTHER" } } },
                        { "type": "toonCardDismissed", "args": { "playerId": "1001", "isUndo": false, "source": "MARKET ACTION", "toonCard": { "id": "102", "typeArg": 102, "name": "MOSQUITO" } } }
                    ]
                }
            ]
        });

        let (_, decisions, fidelity) =
            reconstruct_decisions(&bundle, Path::new("panther_undo_unflip.json"), &registry).unwrap();
        assert_eq!(fidelity.exact_legal_matches, fidelity.total_observed_actions);
        assert!(fidelity.skipped_reasons.is_empty());
        assert!(decisions.iter().any(|d| d.seat == 0 && matches!(d.human_action, Action::DismissGridCard { .. })));
    }

    #[test]
    fn counterfactual_rollouts_populate_blindspot_and_cluster_summaries() {
        let registry = CardRegistry::default();
        let bundle = synthetic_s2_replay_bundle(false, 1680.0, 1320.0);
        let (_, decisions, _) =
            reconstruct_decisions(&bundle, Path::new("synthetic_cf.json"), &registry).unwrap();

        let net = Arc::new(PolicyValueNet::new_deterministic(7));
        let nn_bot = BotSpec::Nn {
            label: "nn:det".to_string(),
            net: Arc::clone(&net),
            cfg: NnBotConfig::default(),
        };
        let cf_cfg = CfConfig {
            rollouts: 4,
            scope: CfScope::All,
            policy_label: "nn:det".to_string(),
            net: CfPolicyNet::V23(Arc::clone(&net)),
        };
        let rep = evaluate_bot_on_decisions(&nn_bot, &decisions, &registry, 10, 99, 2, Some(&cf_cfg));
        assert_eq!(rep.cf_rollouts, 4);
        assert!(rep.cf_overall.is_some());
        let ov = rep.cf_overall.as_ref().unwrap();
        assert!(ov.count >= 1);
        assert!((0.0..=1.0).contains(&ov.mean_human_cf_wr));
        assert!((0.0..=1.0).contains(&ov.mean_bot_cf_wr));
        assert!(ov.ci95.is_finite() && ov.ci95 >= 0.0);
        assert!(!rep.cf_by_cluster.is_empty());
        for bs in &rep.blind_spots {
            let cf = bs.cf.as_ref().expect("blind spot should carry CF eval");
            assert_eq!(cf.rollouts, 4);
            assert!((cf.delta_wr - (cf.human_cf_wr - cf.bot_cf_wr)).abs() < 1e-9);
        }
    }
    #[test]
    fn ftn4_evaluates_combined_replays_with_policy_and_value_metrics() {
        let registry = CardRegistry::default();
        let bundle = synthetic_s2_replay_bundle(true, 1680.0, 1320.0);
        let (summary, decisions, _) =
            reconstruct_decisions(&bundle, Path::new("synthetic_combined_v4.json"), &registry)
                .unwrap();
        assert_eq!(summary.season, Season::Combined);
        assert!(!decisions.is_empty());

        let net = Arc::new(PolicyValueNetV4::new_deterministic(19, 0).unwrap());
        let bot = BotSpec::NnV4 {
            label: "nn:v4-test".to_string(),
            net: Arc::clone(&net),
            cfg: NnBotConfig::default(),
            structural_only: false,
        };
        let cf_cfg = CfConfig {
            rollouts: 2,
            scope: CfScope::Top,
            policy_label: "nn:v4-test".to_string(),
            net: CfPolicyNet::V4 {
                net: Arc::clone(&net),
                structural_only: false,
            },
        };
        let rep = evaluate_bot_on_decisions(&bot, &decisions, &registry, 5, 77, 1, Some(&cf_cfg));
        assert_eq!(rep.overall.count, decisions.len());
        assert!(rep.overall.mean_nll().is_finite() && rep.overall.mean_nll() >= 0.0);
        assert_eq!(rep.value_metrics.count, decisions.len());
        assert!(rep.value_metrics.mean_brier().is_finite());
        assert!(rep.value_metrics.mean_logloss().is_finite());
    }
}

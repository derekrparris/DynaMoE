uniffi::setup_scaffolding!();

pub mod jetspec;
pub use jetspec::*;
pub mod tekken;
use tekken::TekkenBackend;

use memmap2::{Mmap, MmapOptions};
use safetensors::SafeTensors;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::normalizers::{
    Lowercase, NormalizerWrapper, Replace, Sequence, Strip, StripAccents, NFD, NFKC,
};
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

#[derive(Debug, uniffi::Error)]
pub enum EngineError {
    FileError { details: String },
    MmapError { details: String },
    ParseError { details: String },
    TokenizerError { details: String },
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::FileError { details } => write!(f, "File error: {}", details),
            EngineError::MmapError { details } => write!(f, "Mmap error: {}", details),
            EngineError::ParseError { details } => write!(f, "Parse error: {}", details),
            EngineError::TokenizerError { details } => write!(f, "Tokenizer error: {}", details),
        }
    }
}

// MARK: - Tokenizer Engine

/// Which tokenizer file the object was built from.
///
/// Two backends, one object: the Hugging Face `tokenizer.json` path every
/// existing family uses, and Mistral's `tekken.json` (a tiktoken-style byte
/// BPE whose regular ids are offset by the special-token count). The engine
/// only ever calls `encode`/`decode`, so the dispatch lives here rather than
/// in a second UniFFI object the Swift side would have to branch on.
enum TokenizerBackend {
    /// The tokenizer as loaded. `encode_ordinary` uses `ordinary_backend`'s
    /// clone instead; `Tokenizer::encode` has no argument for skipping added
    /// tokens -- `add_special_tokens: false` only suppresses the
    /// post-processor's BOS/EOS -- so the mode is a property of the clone.
    HuggingFace(Tokenizer),
    HuggingFaceOrdinary(Tokenizer),
    Tekken(TekkenBackend),
}

#[derive(uniffi::Object)]
pub struct DynaMoeTokenizer {
    backend: TokenizerBackend,
    /// The ordinary-encoding form of `backend`, built once at load.
    ordinary_backend: Option<TokenizerBackend>,
}

/// A clone of `tokenizer` with NO added-token vocabulary at all.
///
/// `encode_ordinary` uses it so a user message containing `[im_start]` or
/// `[INST]` is encoded as ordinary vocabulary rather than as the special token.
///
/// `set_encode_special_tokens(true)` alone is NOT enough: in `tokenizers`
/// 0.23.2 that flag only skips tokens in `special_tokens_set`
/// (`added_vocabulary.rs`, `find_matches`), so an added token flagged
/// `special: false` still matched and emitted its own id. Measured on the
/// published checkpoints: DeepSeek V4.1's `encode_ordinary("<|tool▁calls▁begin|>")`
/// answered `[128806]` and `<|User|>` answered 128803; Nanbeige's `[tool_call]`
/// answered 166105 and `<think>` 166103 -- all `special: false` added tokens.
/// The API doc ("cannot forge a turn boundary or a tool call") was false for
/// this arm.
///
/// Clearing the whole added vocabulary is the only way to get "no added token
/// is recognised": every added token then encodes through the model's own
/// vocabulary, which is what "ordinary" means. The clone is used for nothing
/// else, so nothing loses the added tokens it needs.
fn ordinary_hf_tokenizer(mut tokenizer: Tokenizer) -> Tokenizer {
    tokenizer.set_encode_special_tokens(true);
    tokenizer.with_added_vocabulary(tokenizers::AddedVocabulary::new());
    tokenizer
}

#[uniffi::export]
impl DynaMoeTokenizer {
    #[uniffi::constructor]
    pub fn new(tokenizer_path: String) -> Result<Arc<Self>, EngineError> {
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| EngineError::TokenizerError { details: e.to_string() })?;
        Ok(Arc::new(Self {
            backend: TokenizerBackend::HuggingFace(tokenizer.clone()),
            ordinary_backend: Some(TokenizerBackend::HuggingFaceOrdinary(
                ordinary_hf_tokenizer(tokenizer),
            )),
        }))
    }

    /// Builds the tokenizer from a Mistral `tekken.json`.
    ///
    /// A separate constructor rather than a sniff inside `new`: `tokenizer.json`
    /// and `tekken.json` are different formats with different id spaces, and a
    /// caller that hands this constructor a `tokenizer.json` should get a
    /// refusal naming the file rather than a half-loaded tokenizer.
    #[uniffi::constructor]
    pub fn new_tekken(tekken_path: String) -> Result<Arc<Self>, EngineError> {
        let backend = TekkenBackend::from_file(&tekken_path)?;
        Ok(Arc::new(Self {
            backend: TokenizerBackend::Tekken(backend),
            ordinary_backend: None,
        }))
    }

    /// Whether this object is a tekken tokenizer. The app asks so a model row
    /// and a loaded turn agree about which file the tokenizer came from.
    pub fn is_tekken(&self) -> bool {
        matches!(self.backend, TokenizerBackend::Tekken(_))
    }

    /// The checkpoint's beginning-of-sequence id, or nil when the tokenizer
    /// does not publish one. Tekken's is `<s>` (1 on the published file).
    ///
    /// The Hugging Face arms look the token up with `token_to_id` rather than
    /// `get_vocab(true).get(...)`: `get_vocab` clones the WHOLE vocabulary into
    /// a fresh `HashMap` on every call (150k+ entries on the published files),
    /// and these are read per turn.
    pub fn bos_token_id(&self) -> Option<u32> {
        match &self.backend {
            TokenizerBackend::HuggingFace(tokenizer)
            | TokenizerBackend::HuggingFaceOrdinary(tokenizer) => tokenizer.token_to_id("<s>"),
            TokenizerBackend::Tekken(tekken) => Some(tekken.bos_id()),
        }
    }

    /// The checkpoint's end-of-sequence id, or nil when it publishes none.
    /// Tekken's is `</s>` (2 on the published file).
    pub fn eos_token_id(&self) -> Option<u32> {
        match &self.backend {
            TokenizerBackend::HuggingFace(tokenizer)
            | TokenizerBackend::HuggingFaceOrdinary(tokenizer) => tokenizer.token_to_id("</s>"),
            TokenizerBackend::Tekken(tekken) => Some(tekken.eos_id()),
        }
    }

    /// The id of a named special token, or nil when the vocabulary has no such
    /// token. The NemoChonk launch path resolves the family's prompt and image
    /// markers by name (`CompletionEngine.nemoChonkMarkerMismatch`) and refuses
    /// a tokenizer that drops or renumbers one, rather than hardcoding ids and
    /// silently running ordinary tokens for a marker.
    pub fn special_token_id(&self, name: String) -> Option<u32> {
        match &self.backend {
            TokenizerBackend::HuggingFace(tokenizer)
            | TokenizerBackend::HuggingFaceOrdinary(tokenizer) => tokenizer.token_to_id(&name),
            TokenizerBackend::Tekken(tekken) => tekken.special_id(&name),
        }
    }

    pub fn encode(&self, text: String) -> Result<Vec<u32>, EngineError> {
        match &self.backend {
            TokenizerBackend::HuggingFace(tokenizer)
            | TokenizerBackend::HuggingFaceOrdinary(tokenizer) => {
                let encoding = tokenizer.encode(text, false)
                    .map_err(|e| EngineError::TokenizerError { details: e.to_string() })?;
                Ok(encoding.get_ids().to_vec())
            }
            TokenizerBackend::Tekken(tekken) => tekken.encode(&text),
        }
    }

    /// Encodes text with NO special-token recognition. A user's message
    /// content goes through this, so a message that literally contains
    /// `[INST]` or `[TOOL_CALLS]` cannot forge a turn boundary or a tool call.
    ///
    /// Both backends really do it: Tekken skips its special-token scan, and the
    /// Hugging Face backend runs a clone built at load whose added-token
    /// vocabulary is EMPTY, so no added token -- special or not -- can match
    /// and emit its own id. (`set_encode_special_tokens(true)` alone only skips
    /// the tokens flagged `special`, and a checkpoint's added vocabulary also
    /// carries `special: false` markers: DeepSeek V4.1's `<|tool▁calls▁begin|>`
    /// and Nanbeige's `[tool_call]` both still emitted their ids.) The ordinary
    /// copy is the same tokenizer in every other respect.
    pub fn encode_ordinary(&self, text: String) -> Result<Vec<u32>, EngineError> {
        // The ordinary clone is the one that answers for a Hugging Face
        // tokenizer (its added vocabulary is empty). The match is exhaustive
        // rather than an `unreachable!`: a future backend that puts something
        // else in `ordinary_backend` should fall through to the backend's own
        // ordinary form, not abort the process.
        if let Some(TokenizerBackend::HuggingFaceOrdinary(tokenizer)) = &self.ordinary_backend {
            let encoding = tokenizer.encode(text, false)
                .map_err(|e| EngineError::TokenizerError { details: e.to_string() })?;
            return Ok(encoding.get_ids().to_vec());
        }
        match &self.backend {
            TokenizerBackend::HuggingFace(tokenizer)
            | TokenizerBackend::HuggingFaceOrdinary(tokenizer) => {
                let encoding = tokenizer.encode(text, false)
                    .map_err(|e| EngineError::TokenizerError { details: e.to_string() })?;
                Ok(encoding.get_ids().to_vec())
            }
            TokenizerBackend::Tekken(tekken) => {
                let mut out = Vec::new();
                tekken.encode_ordinary(&text, &mut out)?;
                Ok(out)
            }
        }
    }

    pub fn decode(&self, ids: Vec<u32>) -> Result<String, EngineError> {
        match &self.backend {
            TokenizerBackend::HuggingFace(tokenizer)
            | TokenizerBackend::HuggingFaceOrdinary(tokenizer) => {
                let text = tokenizer.decode(&ids, false)
                    .map_err(|e| EngineError::TokenizerError { details: e.to_string() })?;
                Ok(text)
            }
            TokenizerBackend::Tekken(tekken) => tekken.decode(&ids),
        }
    }

    /// Builds DeepSeek-V4.1's Engram compressed token map: every token id mapped
    /// onto a smaller id space where tokens that normalize alike collapse, so
    /// " The", "the" and "THE" hash the same n-gram.
    ///
    /// This is the checkpoint's `build_compressed_token_map`
    /// (`inference/engram.py`) and it lives in Rust rather than in Swift because
    /// the function runs the `tokenizers` crate's own normalizer chain.
    /// Reimplementing NFKC / NFD / StripAccents / Lowercase over Foundation would
    /// drift on the Unicode edge cases and silently rehash every n-gram.
    ///
    /// `expected_compressed_vocab_size` is the checkpoint's
    /// `engram_compressed_vocab_size`. The reference asserts the map collapses to
    /// exactly that, and so does this: every hash multiplier is derived from that
    /// size, so a mismatch reads the wrong memory rows without failing. Passing 0
    /// skips the comparison, which only the probe uses.
    pub fn build_engram_token_map(
        &self,
        expected_compressed_vocab_size: u32,
        pad_token_id: u32,
    ) -> Result<EngramTokenMap, EngineError> {
        // Engram is a DeepSeek-V4.1 feature and that checkpoint ships a
        // `tokenizer.json`; a tekken tokenizer has no `id_to_token` table to
        // walk, and answering with a map built from the wrong id space would
        // silently rehash every n-gram.
        let tokenizer = match &self.backend {
            TokenizerBackend::HuggingFace(tokenizer)
            | TokenizerBackend::HuggingFaceOrdinary(tokenizer) => tokenizer,
            TokenizerBackend::Tekken(_) => {
                return Err(EngineError::TokenizerError {
                    details: "build_engram_token_map needs a Hugging Face tokenizer.json; this tokenizer is tekken".to_string(),
                })
            }
        };
        let normalizer = engram_normalizer();
        let vocab_size = tokenizer.get_vocab_size(true);
        // A new compressed id is handed out in first-seen order as the vocabulary is
        // walked, which is what makes the map reproducible.
        let mut key_to_new: HashMap<String, u32> = HashMap::new();
        let mut lookup = vec![0u32; vocab_size];
        for token_id in 0..vocab_size as u32 {
            let text = tokenizer.decode(&[token_id], false)
                .map_err(|e| EngineError::TokenizerError { details: e.to_string() })?;
            let key = if text.contains('\u{fffd}') {
                // A partial UTF-8 byte token: nothing to normalize, so key it by its
                // raw form.
                tokenizer.id_to_token(token_id).unwrap_or(text)
            } else {
                let normalized = normalize_str(&normalizer, &text);
                if normalized.is_empty() { text } else { normalized }
            };
            let next = key_to_new.len() as u32;
            let compressed = *key_to_new.entry(key).or_insert(next);
            lookup[token_id as usize] = compressed;
        }

        let compressed_vocab_size = key_to_new.len() as u32;
        if expected_compressed_vocab_size != 0
            && compressed_vocab_size != expected_compressed_vocab_size
        {
            return Err(EngineError::TokenizerError {
                details: format!(
                    "Engram compressed vocabulary is {} tokens but the checkpoint declares engram_compressed_vocab_size={}",
                    compressed_vocab_size, expected_compressed_vocab_size
                ),
            });
        }
        let pad_id = *lookup.get(pad_token_id as usize).ok_or_else(|| EngineError::TokenizerError {
            details: format!(
                "Engram pad token {} is outside the tokenizer vocabulary {}",
                pad_token_id, vocab_size
            ),
        })?;

        Ok(EngramTokenMap { lookup, compressed_vocab_size, pad_id })
    }
}

/// The Engram token-map normalizer chain, in the checkpoint's order:
/// NFKC, NFD, StripAccents, Lowercase, collapse runs of whitespace to one space,
/// protect a lone space with a private-use sentinel, Strip, then restore it.
///
/// The sentinel is why a token that is exactly one space survives `Strip` instead
/// of collapsing to the empty string and merging with unrelated tokens.
fn engram_normalizer() -> NormalizerWrapper {
    use tokenizers::normalizers::replace::ReplacePattern;

    const SENTINEL: &str = "\u{e000}";
    let replace = |pattern: &str, content: &str| {
        NormalizerWrapper::Replace(
            Replace::new(ReplacePattern::Regex(pattern.to_owned()), content)
                .expect("engram normalizer pattern is a literal regex")
        )
    };
    NormalizerWrapper::Sequence(Sequence::new(vec![
        NormalizerWrapper::NFKC(NFKC),
        NormalizerWrapper::NFD(NFD),
        NormalizerWrapper::StripAccents(StripAccents),
        NormalizerWrapper::Lowercase(Lowercase),
        replace(r"[ \t\r\n]+", " "),
        replace(r"^ $", SENTINEL),
        NormalizerWrapper::StripNormalizer(Strip::new(true, true)),
        replace(SENTINEL, " "),
    ]))
}

/// `Normalizer` has no string entry point of its own; the Python binding wraps the
/// same two calls.
fn normalize_str(normalizer: &NormalizerWrapper, text: &str) -> String {
    let mut normalized = NormalizedString::from(text);
    match normalizer.normalize(&mut normalized) {
        Ok(()) => normalized.get().to_string(),
        Err(_) => text.to_string(),
    }
}

// MARK: - Model Engine Records & Objects

#[derive(uniffi::Record, Clone, Debug)]
pub struct ShardMetadata {
    pub index: u32,
    pub filename: String,
    pub base_address: u64,
    pub length: u64,
}

#[derive(uniffi::Record, Clone, Debug)]
pub struct NgramRowDescriptor {
    pub shard_index: u32,
    pub row_offset_bytes: u64,
    pub row_length_bytes: u64,
}

/// DeepSeek-V4.1's Engram compressed token map, as built from the tokenizer.
///
/// `lookup[i]` is the compressed id of token `i`, `compressed_vocab_size` is the
/// number of distinct keys, and `pad_id` is the compressed id of the checkpoint's
/// `engram_pad_id` (n-gram slots with no history hash as that, matching training).
#[derive(uniffi::Record, Clone, Debug)]
pub struct EngramTokenMap {
    pub lookup: Vec<u32>,
    pub compressed_vocab_size: u32,
    pub pad_id: u32,
}

#[derive(uniffi::Record, Clone, Debug)]
pub struct TensorMetadata {
    pub name: String,
    pub shape_display: String,
    pub dtype: String,
    pub size_mb: f64,
    pub shard_index: u32,
    pub offset_start: u64,
    pub offset_end: u64,
    pub category: String,
    pub layer_index: Option<u32>,
    pub expert_id: Option<u32>,
}

#[derive(uniffi::Record, Clone, Debug)]
pub struct LayerSummary {
    pub layer_index: u32,
    pub total_tensors: u32,
    pub routed_expert_count: u32,
    pub total_size_mb: f64,
}

#[derive(uniffi::Record, Clone, Debug)]
pub struct ModelSummary {
    pub size_gb: f64,
    pub tensor_count: u32,
    pub layer_count: u32,
    pub max_expert_id: u32,
    pub shards: Vec<ShardMetadata>,
    pub tensors: Vec<TensorMetadata>,
    pub layers: Vec<LayerSummary>,
}

#[derive(Deserialize, Debug)]
struct WeightIndex {
    #[serde(default)]
    #[allow(dead_code)]
    pub metadata: Option<serde_json::Value>,
    pub weight_map: BTreeMap<String, String>,
}

pub struct ShardHandle {
    pub filename: String,
    pub mmap: Mmap,
}

fn try_read_index_from_file(path: &Path) -> Option<(WeightIndex, PathBuf)> {
    if !path.is_file() {
        return None;
    }
    let content = std::fs::read_to_string(path).ok()?;
    let index: WeightIndex = serde_json::from_str(&content).ok()?;
    if index.weight_map.is_empty() {
        return None;
    }

    let parent = path.parent().unwrap_or(Path::new(""));

    // Case 1: Hugging Face cache 'blobs' directory (e.g. models--org--repo/blobs/<hash>)
    // The named shard symlinks live in models--org--repo/snapshots/<commit_id>/
    if parent.file_name().and_then(|s| s.to_str()) == Some("blobs") {
        if let Some(hub_dir) = parent.parent() {
            let snapshots_dir = hub_dir.join("snapshots");
            if snapshots_dir.is_dir() {
                if let Ok(entries) = std::fs::read_dir(&snapshots_dir) {
                    for entry in entries.flatten() {
                        let snapshot_path = entry.path();
                        if snapshot_path.is_dir() {
                            if let Some(first_shard) = index.weight_map.values().next() {
                                if snapshot_path.join(first_shard).exists() {
                                    return Some((index, snapshot_path));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Case 2: Parent directly contains the shards
    if let Some(first_shard) = index.weight_map.values().next() {
        if parent.join(first_shard).exists() {
            return Some((index, parent.to_path_buf()));
        }
    }

    Some((index, parent.to_path_buf()))
}

fn resolve_model_index(target_path: &Path) -> Option<(WeightIndex, PathBuf)> {
    // 1. Direct file check
    if target_path.is_file() {
        if let Some(res) = try_read_index_from_file(target_path) {
            return Some(res);
        }
    }

    let search_dir = if target_path.is_dir() {
        target_path
    } else {
        target_path.parent().unwrap_or(Path::new(""))
    };

    // 2. Direct model.safetensors.index.json, then Mistral's consolidated
    //    spelling. The consolidated name is checked BY NAME rather than left to
    //    the *.json scan below: that scan reads every JSON file in the directory
    //    and parses each one, and `tekken.json` is 1.3M lines -- a 60 MB parse
    //    that fails serde after reading the whole file. Naming the file keeps a
    //    Mistral snapshot to one index read.
    for candidate in ["model.safetensors.index.json", "consolidated.safetensors.index.json"] {
        let direct_index = search_dir.join(candidate);
        if let Some(res) = try_read_index_from_file(&direct_index) {
            return Some(res);
        }
    }

    // 3. Hugging Face hub root containing snapshots/
    let snapshots_dir = search_dir.join("snapshots");
    if snapshots_dir.is_dir() {
        if let Ok(entries) = std::fs::read_dir(&snapshots_dir) {
            for entry in entries.flatten() {
                let snapshot_path = entry.path();
                if snapshot_path.is_dir() {
                    // Both spellings, in the loader's own order: a Mistral
                    // snapshot reached through a HUB ROOT path has only the
                    // consolidated index, and step 3 used to miss it (the
                    // direct lookup in step 2 never runs for a hub root).
                    for candidate in
                        ["model.safetensors.index.json", "consolidated.safetensors.index.json"]
                    {
                        let snapshot_index = snapshot_path.join(candidate);
                        if let Some(res) = try_read_index_from_file(&snapshot_index) {
                            return Some(res);
                        }
                    }
                }
            }
        }
    }

    // 4. Any *.json files in search_dir that parse as WeightIndex
    if let Ok(entries) = std::fs::read_dir(search_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("json") {
                if let Some(res) = try_read_index_from_file(&p) {
                    return Some(res);
                }
            }
        }
    }

    None
}

fn parse_layer_and_expert(name: &str) -> (String, Option<u32>, Option<u32>) {
    // If tensor belongs to Multi-Token Prediction (MTP) auxiliary head or visual encoder, do not treat as backbone layer
    if name.starts_with("mtp.") || name.starts_with("visual.") {
        let cat = if name.starts_with("mtp.") { "Multi-Token Prediction" } else { "Vision" };
        return (cat.to_string(), None, None);
    }

    // Mistral 5's consolidated checkpoints spell the same two sidecars
    // differently: `mtp_layers.N.*` / `mtp_linear.*` / `mtp_norm*` for the MTP
    // head, and `vision_encoder.*` / `vision_language_adapter.*` /
    // `patch_merger.*` / `pre_mm_projector_norm.*` for the Pixtral tower. None
    // of them is a backbone layer, and counting them as one inflated the
    // layer count by 30 (the tower's own 30 blocks) and put the MTP head's
    // experts into the backbone's expert map.
    if name.starts_with("mtp_") {
        return ("Multi-Token Prediction".to_string(), None, None);
    }
    if name.starts_with("vision_encoder.")
        || name.starts_with("vision_language_adapter.")
        || name.starts_with("patch_merger.")
        || name.starts_with("pre_mm_projector_norm.")
    {
        return ("Vision".to_string(), None, None);
    }

    // Gemma 4 multimodal wrapper: vision/audio towers and the embedding projector
    // live alongside the language model and would otherwise pollute backbone layers.
    if name.contains("vision_tower") || name.contains("embed_vision") {
        return ("Vision".to_string(), None, None);
    }
    if name.contains("audio_tower") || name.contains("embed_audio") {
        return ("Audio".to_string(), None, None);
    }

    let mut layer_idx = None;
    let mut expert_idx = None;

    if let Some(pos) = name.find("layers.") {
        let rest = &name[pos + 7..];
        if let Some(end_pos) = rest.find('.') {
            if let Ok(idx) = rest[..end_pos].parse::<u32>() {
                layer_idx = Some(idx);
            }
        }
    }

    if let Some(pos) = name.find("experts.") {
        let rest = &name[pos + 8..];
        if let Some(end_pos) = rest.find('.') {
            if let Ok(idx) = rest[..end_pos].parse::<u32>() {
                expert_idx = Some(idx);
            }
        }
    }

    let category = if name.contains(".engram.") {
        "Engram (n-gram memory)".to_string()
    } else if name.contains("attn.compressor.") {
        "CSA2 Compressor".to_string()
    } else if name.contains("attn.indexer.") {
        "CSA2 Indexer".to_string()
    } else if name.contains("attn.wq_a") || name.contains("attn.wq_b") || name.contains("attn.wkv")
        || name.contains("attn.wo_a") || name.contains("attn.wo_b") || name.contains("attn.kv_norm")
        || name.contains("attn.attn_sink") {
        "Multi-Head Latent Attention (MLA)".to_string()
    } else if name.contains("hc_attn_") || name.contains("hc_ffn_") {
        "Hyper-Connection Residual".to_string()
    } else if name.starts_with("embed.") {
        "Embedding".to_string()
    } else if name.starts_with("head.") {
        "LM Head".to_string()
    } else if name.contains("ffn.gate") {
        "MoE Router".to_string()
    } else if name.contains("embed_tokens") || name.contains("wte") || name.contains("word_embeddings") {
        "Embedding".to_string()
    } else if name.contains("ngram_embedding") || name.contains(".ple.") || name.contains("ple_embedding") {
        "N-Gram Predictive Local Embedding".to_string()
    } else if name.contains("lm_head") {
        "LM Head".to_string()
    } else if name.contains("gated_residual") || name.contains("residual_gate") || name.contains("hyper_connection") {
        "Hyper-Connection Residual".to_string()
    } else if name.contains("linear_attn") {
        "Linear Attention (GDN)".to_string()
    } else if name.contains("A_log") || name.contains("dt_bias") || (name.contains("conv1d") && name.contains("attention")) || (name.contains("b_proj") && name.contains("attention")) || (name.contains("f_proj") && name.contains("attention")) {
        "Linear Attention (KDA)".to_string()
    } else if name.contains("q_a_proj") || name.contains("q_b_proj") || name.contains("kv_a_proj") || name.contains("kv_b_proj") {
        "Multi-Head Latent Attention (MLA)".to_string()
    } else if name.contains("self_attn") || name.contains("attention") || name.contains("qsa") || name.contains("sparse_attn") {
        "Self-Attention (QSA)".to_string()
    } else if name.contains("shared_expert_gate") {
        "Shared Expert Gate".to_string()
    } else if name.contains(".router.") || name.ends_with(".router") {
        "MoE Router".to_string()
    } else if name.contains("layer_scalar") {
        "Layer Scalar".to_string()
    } else if (name.contains("mlp.gate.") || name.ends_with("mlp.gate")) && !name.contains("switch_mlp") && !name.contains("shared") && !name.contains("proj") {
        "MoE Router".to_string()
    } else if name.contains("shared_expert") || name.contains("shared_experts") {
        "Shared Expert".to_string()
    } else if expert_idx.is_some() || name.contains("experts") || name.contains("switch_mlp") {
        if let Some(exp) = expert_idx {
            format!("Routed Expert #{}", exp)
        } else {
            "Routed Expert".to_string()
        }
    } else if name.contains("layernorm") || name.contains("norm") {
        "LayerNorm".to_string()
    } else if name.contains("mlp") {
        "Dense MLP".to_string()
    } else {
        "Other".to_string()
    };

    (category, layer_idx, expert_idx)
}

#[derive(Deserialize, Debug)]
struct FlashMoEWeightsJson {
    #[serde(default)]
    pub tensors: BTreeMap<String, FlashMoETensorEntry>,
}

#[derive(Deserialize, Debug)]
struct FlashMoETensorEntry {
    pub offset: u64,
    pub size: u64,
    pub shape: Vec<u64>,
    pub dtype: String,
}

#[derive(Deserialize, Debug)]
struct FlashMoELayoutJson {
    pub expert_size: u64,
    pub num_layers: u32,
    pub num_experts: u32,
    pub components: Vec<FlashMoEComponentEntry>,
}

#[derive(Deserialize, Debug)]
struct FlashMoEComponentEntry {
    pub name: String,
    pub offset: u64,
    pub size: u64,
    pub dtype: String,
    pub shape: Vec<u64>,
}

fn try_load_flash_moe(search_path: &Path) -> Option<(Vec<ShardHandle>, Vec<TensorMetadata>)> {
    let base_dir = if search_path.is_file() {
        search_path.parent().unwrap_or(Path::new(""))
    } else {
        search_path
    };

    let mut candidate_dirs = vec![base_dir.to_path_buf()];
    let snapshots_dir = base_dir.join("snapshots");
    if snapshots_dir.is_dir() {
        if let Ok(entries) = std::fs::read_dir(&snapshots_dir) {
            for entry in entries.flatten() {
                if entry.path().is_dir() {
                    candidate_dirs.push(entry.path());
                }
            }
        }
    }

    for dir in candidate_dirs {
        let weights_json_path = dir.join("model_weights.json");
        let weights_bin_path = dir.join("model_weights.bin");
        let packed_experts_dir = dir.join("packed_experts");
        let layout_json_path = packed_experts_dir.join("layout.json");

        if weights_json_path.is_file() && weights_bin_path.is_file() && layout_json_path.is_file() {
            let weights_json_data = std::fs::read_to_string(&weights_json_path).ok()?;
            let weights_json: FlashMoEWeightsJson = serde_json::from_str(&weights_json_data).ok()?;

            let mut shard_handles = Vec::new();

            // Shard 0: model_weights.bin
            let file0 = File::open(&weights_bin_path).ok()?;
            let mmap0 = unsafe { MmapOptions::new().map(&file0) };
            if mmap0.is_err() {
                eprintln!(
                    "⚠️ [FlashMoE] Failed to mmap {} ({} bytes): {:?}. Falling back to raw safetensors load — expert streaming and packed offsets will be unavailable.",
                    weights_bin_path.display(),
                    file0.metadata().map(|m| m.len()).unwrap_or(0),
                    mmap0.as_ref().err()
                );
            }
            let mmap0 = mmap0.ok()?;
            shard_handles.push(ShardHandle {
                filename: "model_weights.bin".to_string(),
                mmap: mmap0,
            });

            let mut tensor_list = Vec::new();

            // 1. Non-expert tensors from model_weights.json (Shard 0)
            for (name, entry) in weights_json.tensors {
                let (category, layer_index, expert_id) = parse_layer_and_expert(&name);
                let size_mb = entry.size as f64 / (1024.0 * 1024.0);
                tensor_list.push(TensorMetadata {
                    name,
                    shape_display: format!("{:?}", entry.shape),
                    dtype: entry.dtype,
                    size_mb,
                    shard_index: 0,
                    offset_start: entry.offset,
                    offset_end: entry.offset + entry.size,
                    category,
                    layer_index,
                    expert_id,
                });
            }

            // 2. Packed experts from packed_experts/
            if layout_json_path.is_file() {
                if let Ok(layout_data) = std::fs::read_to_string(&layout_json_path) {
                    if let Ok(layout) = serde_json::from_str::<FlashMoELayoutJson>(&layout_data) {
                        if layout.expert_size == 0 || layout.components.is_empty() {
                            return None;
                        }
                        for l in 0..layout.num_layers {
                            let layer_bin_name = format!("layer_{:02}.bin", l);
                            let layer_bin_path = packed_experts_dir.join(&layer_bin_name);
                            if let Ok(file_l) = File::open(&layer_bin_path) {
                                if let Ok(meta) = file_l.metadata() {
                                    if meta.len() == 0 {
                                        continue;
                                    }
                                }
                                if let Ok(mmap_l) = unsafe { MmapOptions::new().map(&file_l) } {
                                    if mmap_l.len() == 0 {
                                        continue;
                                    }
                                    let shard_idx = shard_handles.len() as u32;
                                    shard_handles.push(ShardHandle {
                                        filename: format!("packed_experts/{}", layer_bin_name),
                                        mmap: mmap_l,
                                    });

                                    for e in 0..layout.num_experts {
                                        let expert_base = (e as u64) * layout.expert_size;
                                        for comp in &layout.components {
                                            let tensor_name = format!("model.layers.{}.mlp.experts.{}.{}", l, e, comp.name);
                                            let offset_start = expert_base + comp.offset;
                                            let offset_end = offset_start + comp.size;
                                            let size_mb = comp.size as f64 / (1024.0 * 1024.0);

                                            tensor_list.push(TensorMetadata {
                                                name: tensor_name,
                                                shape_display: format!("{:?}", comp.shape),
                                                dtype: comp.dtype.clone(),
                                                size_mb,
                                                shard_index: shard_idx,
                                                offset_start,
                                                offset_end,
                                                category: format!("Routed Expert #{}", e),
                                                layer_index: Some(l),
                                                expert_id: Some(e),
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if tensor_list.len() <= 2000 {
                tensor_list.sort_by(|a, b| a.name.cmp(&b.name));
            }
            return Some((shard_handles, tensor_list));
        }
    }

    None
}

/// The dense (non-MoE) repack manifest: one entry per logical tensor, each a
/// byte range in `dense_weights.bin`. A quantized tensor is three entries (the
/// packed weight, its per-group scales and its per-group biases), named
/// `<name>`, `<name>.scale` and `<name>.bias`, because the Swift side resolves a
/// projection's companions by name substring and its quantized path requires
/// BOTH (a Q8 weight without a bias sibling silently takes the FP8 branch).
#[derive(Deserialize, Debug)]
struct DenseRepackJson {
    #[serde(default)]
    pub quantization: String,
    #[serde(default)]
    pub group_size: u32,
    /// Length of the blob these offsets were written against.
    ///
    /// Bounds alone cannot say the manifest and the blob are the SAME pair: a Q4
    /// blob and a Q8 blob of the same tensors both contain every one of each
    /// other's offsets, so a stale manifest over a freshly written blob would
    /// load at the wrong stride while still reporting its own quantization.
    /// Absent in manifests written before the field existed, which are then
    /// validated exactly as they were.
    #[serde(default)]
    pub blob_size: Option<u64>,
    #[serde(default)]
    pub tensors: Vec<DenseRepackTensorEntry>,
}

#[derive(Deserialize, Debug)]
struct DenseRepackTensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub offset: u64,
    pub size: u64,
}

/// Whether a manifest `dtype` is an AFFINE-PACKED weight (as opposed to a tensor
/// the repack copied verbatim). Mirrors `DenseRepacker.isPackedWeightDtype` on
/// the Swift side: the two decide "is this a repack" between them, so they must
/// agree on which rows are packed.
fn is_packed_weight_dtype(dtype: &str) -> bool {
    dtype.contains("Q4") || dtype.contains("Q8")
}

/// Loads a dense repack (`dense_weights.json` + `dense_weights.bin`) beside the
/// snapshot, if one is present.
///
/// Failure is always a fallback to the safetensors index rather than an error: a
/// truncated or half-written repack must never be traded for a model that
/// "loads" and then reads offsets the file does not have. Between choosing the
/// two, the checks are completeness (every entry inside the file), the format
/// (group size 64, which is baked into the kernels, and a known quantization)
/// and at least one tensor.
fn try_load_dense_repack(search_path: &Path) -> Option<(Vec<ShardHandle>, Vec<TensorMetadata>)> {
    let base_dir = if search_path.is_file() {
        search_path.parent().unwrap_or(Path::new(""))
    } else {
        search_path
    };

    let mut candidate_dirs = vec![base_dir.to_path_buf()];
    let snapshots_dir = base_dir.join("snapshots");
    if snapshots_dir.is_dir() {
        if let Ok(entries) = std::fs::read_dir(&snapshots_dir) {
            for entry in entries.flatten() {
                if entry.path().is_dir() {
                    candidate_dirs.push(entry.path());
                }
            }
        }
    }

    'dir: for dir in candidate_dirs {
        let manifest_path = dir.join("dense_weights.json");
        let weights_path = dir.join("dense_weights.bin");
        if !manifest_path.is_file() || !weights_path.is_file() {
            continue;
        }
        // Every per-directory failure continues rather than returning: a broken
        // manifest in one candidate must not stop a valid repack in the next, which
        // is the whole reason this function walks more than one directory.
        let manifest = match std::fs::read_to_string(&manifest_path) {
            Ok(text) => text,
            Err(error) => {
                eprintln!(
                    "⚠️ [DenseRepack] skipping {}: cannot read the manifest ({})",
                    manifest_path.display(),
                    error
                );
                continue;
            }
        };
        let manifest: DenseRepackJson = match serde_json::from_str(&manifest) {
            Ok(parsed) => parsed,
            Err(error) => {
                eprintln!(
                    "⚠️ [DenseRepack] skipping {}: the manifest does not parse ({})",
                    manifest_path.display(),
                    error
                );
                continue;
            }
        };
        if manifest.tensors.is_empty() {
            eprintln!(
                "⚠️ [DenseRepack] skipping {}: the manifest lists no tensors",
                manifest_path.display()
            );
            continue;
        }
        // The kernels hardcode group size 64; a manifest that says otherwise
        // describes a layout this engine would read wrong.
        if manifest.group_size != 0 && manifest.group_size != 64 {
            eprintln!(
                "⚠️ [DenseRepack] refusing {}: group_size {} is not 64",
                manifest_path.display(),
                manifest.group_size
            );
            continue;
        }
        if !manifest.quantization.is_empty()
            && !matches!(manifest.quantization.as_str(), "bf16" | "q8" | "q4")
        {
            eprintln!(
                "⚠️ [DenseRepack] refusing {}: unknown quantization {:?}",
                manifest_path.display(),
                manifest.quantization
            );
            continue;
        }
        // A packed tensor is unusable without BOTH companions: the Swift quantized
        // path needs the scale and the bias, and a weight that reaches it without
        // them is either read as E4M3 (wrong bytes) or skipped (stale output). The
        // repacker always writes the trio, so an entry missing one came from a
        // truncated or hand-edited manifest.
        //
        // Keyed on the ENTRY's dtype rather than on the manifest's `quantization`
        // value, so a manifest whose label disagrees with its rows is still held
        // to the rule (the label is what the Swift side reads for the model row).
        {
            let names: std::collections::HashSet<&str> =
                manifest.tensors.iter().map(|entry| entry.name.as_str()).collect();
            if let Some(orphan) = manifest.tensors.iter().find(|entry| {
                is_packed_weight_dtype(&entry.dtype)
                    && (!names.contains(format!("{}.scale", entry.name).as_str())
                        || !names.contains(format!("{}.bias", entry.name).as_str()))
            }) {
                eprintln!(
                    "⚠️ [DenseRepack] refusing {}: {} is packed {} with no scale/bias companion",
                    manifest_path.display(),
                    orphan.name,
                    orphan.dtype
                );
                continue 'dir;
            }
        }

        let file = match File::open(&weights_path) {
            Ok(handle) => handle,
            Err(error) => {
                eprintln!(
                    "⚠️ [DenseRepack] skipping {}: cannot open the blob ({})",
                    weights_path.display(),
                    error
                );
                continue;
            }
        };
        let file_len = match file.metadata() {
            Ok(metadata) => metadata.len(),
            Err(error) => {
                eprintln!(
                    "⚠️ [DenseRepack] skipping {}: cannot stat the blob ({})",
                    weights_path.display(),
                    error
                );
                continue;
            }
        };
        // The manifest records the blob it was written against, so a mismatch is
        // a manifest describing a DIFFERENT blob: refuse rather than read every
        // offset at a stride it was not computed for.
        if let Some(recorded) = manifest.blob_size {
            if recorded != file_len {
                eprintln!(
                    "⚠️ [DenseRepack] refusing {}: it describes a {} byte blob but {} bytes are on disk",
                    manifest_path.display(),
                    recorded,
                    file_len
                );
                continue 'dir;
            }
        }
        for entry in &manifest.tensors {
            // Checked, because `offset + size` wraps in a release build and a
            // wrapped range would pass the completeness test.
            match entry.offset.checked_add(entry.size) {
                Some(end) if end <= file_len => {}
                Some(end) => {
                    eprintln!(
                        "⚠️ [DenseRepack] refusing {}: {} runs to {} past the {} byte blob",
                        manifest_path.display(),
                        entry.name,
                        end,
                        file_len
                    );
                    continue 'dir;
                }
                None => {
                    eprintln!(
                        "⚠️ [DenseRepack] refusing {}: {} has an overflowing byte range",
                        manifest_path.display(),
                        entry.name
                    );
                    continue 'dir;
                }
            }
            // A packed tensor is read with VECTOR loads whose natural alignment
            // is 4 bytes for the packed row and 16 for the input, and a row
            // begins at `offset + row * inDim`. The repacker aligns every entry
            // to 16 bytes and only packs a row width that divides into the
            // kernels' 16-byte chunks, so a manifest that violates either was
            // not written by this engine's repacker (or was hand-edited) and
            // would read garbage rather than the checkpoint's bytes.
            if is_packed_weight_dtype(&entry.dtype) {
                if entry.offset % 16 != 0 {
                    eprintln!(
                        "⚠️ [DenseRepack] refusing {}: {} starts at {}, which is not 16-byte aligned",
                        manifest_path.display(),
                        entry.name,
                        entry.offset
                    );
                    continue 'dir;
                }
                match entry.shape.as_slice() {
                    [_, width] if *width > 0 && *width % 16 == 0 => {}
                    _ => {
                        eprintln!(
                            "⚠️ [DenseRepack] refusing {}: {} has shape {:?}, whose row width the kernels cannot read as 16-byte chunks",
                            manifest_path.display(),
                            entry.name,
                            entry.shape
                        );
                        continue 'dir;
                    }
                }
            }
        }
        // `continue` rather than `?`: a blob this process cannot map says nothing
        // about the next candidate directory, and returning here would abandon the
        // whole search for the sake of one unusable repack. The caller falls back
        // to the safetensors index, which is the honest answer for a blob that
        // cannot be mapped.
        let mmap = match unsafe { MmapOptions::new().map(&file) } {
            Ok(mapped) => mapped,
            Err(error) => {
                eprintln!(
                    "⚠️ [DenseRepack] skipping {}: cannot map the blob ({})",
                    weights_path.display(),
                    error
                );
                continue;
            }
        };

        let mut tensor_list = Vec::with_capacity(manifest.tensors.len());
        for entry in manifest.tensors {
            let (category, layer_index, expert_id) = parse_layer_and_expert(&entry.name);
            tensor_list.push(TensorMetadata {
                name: entry.name,
                shape_display: format!("{:?}", entry.shape),
                dtype: entry.dtype,
                size_mb: entry.size as f64 / (1024.0 * 1024.0),
                shard_index: 0,
                offset_start: entry.offset,
                // Saturating rather than `+`: the range was already proved to fit
                // in the file above, so this can only be the same value, but a
                // release build traps on overflow and a manifest is project input.
                offset_end: entry.offset.saturating_add(entry.size),
                category,
                layer_index,
                expert_id,
            });
        }
        tensor_list.sort_by(|a, b| a.name.cmp(&b.name));
        let shards = vec![ShardHandle {
            filename: "dense_weights.bin".to_string(),
            mmap,
        }];
        return Some((shards, tensor_list));
    }

    None
}

#[derive(uniffi::Object)]
pub struct DynaMoeEngine {
    shards: Vec<ShardHandle>,
    custom_tensors: Option<Vec<TensorMetadata>>,
}

#[uniffi::export]
impl DynaMoeEngine {
    #[uniffi::constructor]
    pub fn new(file_path: String) -> Result<Arc<Self>, EngineError> {
        let path = PathBuf::from(&file_path);
        let resolved_target = std::fs::canonicalize(&path).unwrap_or(path.clone());

        // 0. Try FlashMoE Q4 Model Format
        if let Some((shards, tensors)) = try_load_flash_moe(&path).or_else(|| try_load_flash_moe(&resolved_target)) {
            return Ok(Arc::new(Self {
                shards,
                custom_tensors: Some(tensors),
            }));
        }

        // 0b. Try the DENSE repack (`dense_weights.bin` + `.json`). Same idea for
        // a model with no routed experts, whose weights would otherwise be read
        // at BF16 for every token.
        if let Some((shards, tensors)) = try_load_dense_repack(&path).or_else(|| try_load_dense_repack(&resolved_target)) {
            return Ok(Arc::new(Self {
                shards,
                custom_tensors: Some(tensors),
            }));
        }

        let mut shard_handles = Vec::new();

        // 1. Try to resolve multi-shard model via WeightIndex
        if let Some((index, base_dir)) = resolve_model_index(&path).or_else(|| resolve_model_index(&resolved_target)) {
            let mut unique_shards: Vec<String> = index.weight_map.values().cloned().collect();
            unique_shards.sort();
            unique_shards.dedup();

            for shard_name in unique_shards {
                let raw_shard_path = base_dir.join(&shard_name);
                let resolved_path = std::fs::canonicalize(&raw_shard_path).unwrap_or(raw_shard_path);

                let file = File::open(&resolved_path).map_err(|e| EngineError::FileError {
                    details: format!("Missing shard file '{}' at path {:?}: {}", shard_name, resolved_path, e),
                })?;

                let mmap = unsafe { MmapOptions::new().map(&file) }.map_err(|e| EngineError::MmapError {
                    details: format!("Failed to mmap shard '{}': {}", shard_name, e),
                })?;

                shard_handles.push(ShardHandle {
                    filename: shard_name,
                    mmap,
                });
            }
        } else if path.is_dir() {
            // 2. Directory without index: collect all *.safetensors files
            let mut safetensors_files = Vec::new();
            if let Ok(entries) = std::fs::read_dir(&path) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                        safetensors_files.push(p);
                    }
                }
            }
            safetensors_files.sort();

            if safetensors_files.is_empty() {
                return Err(EngineError::FileError {
                    details: format!("No .safetensors or index.json files found in directory {:?}", path),
                });
            }

            for p in safetensors_files {
                let filename = p.file_name().and_then(|s| s.to_str()).unwrap_or("shard.safetensors").to_string();
                let resolved_path = std::fs::canonicalize(&p).unwrap_or(p.clone());
                let file = File::open(&resolved_path).map_err(|e| EngineError::FileError {
                    details: format!("Failed to open file {:?}: {}", resolved_path, e),
                })?;
                let mmap = unsafe { MmapOptions::new().map(&file) }.map_err(|e| EngineError::MmapError {
                    details: format!("Failed to mmap file {:?}: {}", resolved_path, e),
                })?;
                shard_handles.push(ShardHandle { filename, mmap });
            }
        } else {
            // 3. Single file fallback
            let resolved_path = std::fs::canonicalize(&path).unwrap_or(path.clone());
            let file = File::open(&resolved_path).map_err(|e| EngineError::FileError { 
                details: format!("Failed to open file {:?}: {}", resolved_path, e) 
            })?;
            let mmap = unsafe { MmapOptions::new().map(&file) }.map_err(|e| EngineError::MmapError { details: e.to_string() })?;
            let filename = path.file_name().and_then(|s| s.to_str()).unwrap_or("model.safetensors").to_string();

            shard_handles.push(ShardHandle { filename, mmap });
        }

        if shard_handles.is_empty() {
            return Err(EngineError::FileError {
                details: format!("No valid model weights or shards could be loaded from {:?}", path),
            });
        }

        Ok(Arc::new(Self { shards: shard_handles, custom_tensors: None }))
    }

    pub fn get_summary(&self) -> Result<ModelSummary, EngineError> {
        let mut total_bytes: u64 = 0;
        let mut shard_metadatas = Vec::new();
        let mut tensor_list = Vec::new();
        let mut layer_map: BTreeMap<u32, (u32, BTreeMap<u32, bool>, f64)> = BTreeMap::new();
        let mut max_expert_id = 0u32;

        for (shard_idx, shard) in self.shards.iter().enumerate() {
            let shard_len = shard.mmap.len() as u64;
            total_bytes += shard_len;

            shard_metadatas.push(ShardMetadata {
                index: shard_idx as u32,
                filename: shard.filename.clone(),
                base_address: shard.mmap.as_ptr() as u64,
                length: shard_len,
            });
        }

        if let Some(ref custom) = self.custom_tensors {
            tensor_list = custom.clone();
            for t in &tensor_list {
                if let Some(exp) = t.expert_id {
                    if exp + 1 > max_expert_id {
                        max_expert_id = exp + 1;
                    }
                }
                if let Some(l_idx) = t.layer_index {
                    let entry = layer_map.entry(l_idx).or_insert((0, BTreeMap::new(), 0.0));
                    entry.0 += 1;
                    if let Some(exp) = t.expert_id {
                        entry.1.insert(exp, true);
                    }
                    entry.2 += t.size_mb;
                }
            }
        } else {
            for (shard_idx, shard) in self.shards.iter().enumerate() {
                // Guard validation before parsing SafeTensors
                let shard_bytes = &shard.mmap[..];
                if shard_bytes.len() < 8 {
                    return Err(EngineError::ParseError {
                        details: format!("Shard '{}' is too small ({} bytes) to be a valid SafeTensors file.", shard.filename, shard_bytes.len()),
                    });
                }
                if shard_bytes.starts_with(b"version https://git-lfs") {
                    return Err(EngineError::FileError {
                        details: format!("Shard '{}' is a Git LFS pointer text file, not actual model weights. Run 'git lfs pull' to fetch the real tensor binaries.", shard.filename),
                    });
                }
                if shard_bytes.starts_with(b"{") || shard_bytes.starts_with(b"{\n") {
                    return Err(EngineError::ParseError {
                        details: format!("Shard '{}' is a JSON text file, not a binary .safetensors weight file.", shard.filename),
                    });
                }

                let tensors = SafeTensors::deserialize(&shard.mmap).map_err(|e| EngineError::ParseError {
                    details: format!("Failed to parse shard '{}' ({:.2} MB): {:?}", shard.filename, shard_bytes.len() as f64 / (1024.0 * 1024.0), e),
                })?;

                for name in tensors.names() {
                    if let Ok(tensor) = tensors.tensor(name) {
                        let data_ptr = tensor.data().as_ptr() as usize;
                        let base_ptr = shard.mmap.as_ptr() as usize;
                        
                        let offset_start = (data_ptr - base_ptr) as u64;
                        let offset_end = offset_start + tensor.data().len() as u64;
                        let size_mb = tensor.data().len() as f64 / (1024.0 * 1024.0);

                        let (category, layer_index, expert_id) = parse_layer_and_expert(name);

                        let shape = tensor.shape();
                        // Stacked 3D expert tensor: e.g. switch_mlp with shape [num_experts, dim0, dim1]
                        if shape.len() == 3 && shape[0] > 1 && (name.contains("switch_mlp") || name.contains("experts")) && expert_id.is_none() {
                            let num_experts = shape[0];
                            let per_expert_bytes = (tensor.data().len() / num_experts) as u64;
                            let per_expert_size_mb = size_mb / (num_experts as f64);
                            let sub_shape_display = format!("{:?}", &shape[1..]);

                            if let Some(l_idx) = layer_index {
                                let entry = layer_map.entry(l_idx).or_insert((0, BTreeMap::new(), 0.0));
                                for exp_id in 0..num_experts {
                                    entry.1.insert(exp_id as u32, true);
                                }
                                entry.0 += num_experts as u32;
                                entry.2 += size_mb;
                            }

                            if max_expert_id < num_experts as u32 {
                                max_expert_id = num_experts as u32;
                            }

                            for exp_id in 0..num_experts {
                                let exp_name = if name.contains("switch_mlp") {
                                    name.replace("switch_mlp", &format!("experts.{}", exp_id))
                                } else {
                                    name.replace("experts.", &format!("experts.{}.", exp_id))
                                };
                                let exp_offset_start = offset_start + (exp_id as u64) * per_expert_bytes;
                                let exp_offset_end = exp_offset_start + per_expert_bytes;

                                tensor_list.push(TensorMetadata {
                                    name: exp_name,
                                    shape_display: sub_shape_display.clone(),
                                    dtype: format!("{:?}", tensor.dtype()),
                                    size_mb: per_expert_size_mb,
                                    shard_index: shard_idx as u32,
                                    offset_start: exp_offset_start,
                                    offset_end: exp_offset_end,
                                    category: format!("Routed Expert #{}", exp_id),
                                    layer_index,
                                    expert_id: Some(exp_id as u32),
                                });
                            }
                        } else {
                            if let Some(exp) = expert_id {
                                if exp + 1 > max_expert_id {
                                    max_expert_id = exp + 1;
                                }
                            }

                            if let Some(l_idx) = layer_index {
                                let entry = layer_map.entry(l_idx).or_insert((0, BTreeMap::new(), 0.0));
                                entry.0 += 1;
                                if let Some(exp) = expert_id {
                                    entry.1.insert(exp, true);
                                }
                                entry.2 += size_mb;
                            }

                            tensor_list.push(TensorMetadata {
                                name: name.to_string(),
                                shape_display: format!("{:?}", tensor.shape()),
                                dtype: format!("{:?}", tensor.dtype()),
                                size_mb,
                                shard_index: shard_idx as u32,
                                offset_start,
                                offset_end,
                                category,
                                layer_index,
                                expert_id,
                            });
                        }
                    }
                }
            }
        }

        if tensor_list.len() <= 2000 {
            tensor_list.sort_by(|a, b| a.name.cmp(&b.name));
        }

        let layer_summaries: Vec<LayerSummary> = layer_map
            .into_iter()
            .map(|(layer_index, (total_tensors, experts, total_size_mb))| LayerSummary {
                layer_index,
                total_tensors,
                routed_expert_count: experts.len() as u32,
                total_size_mb,
            })
            .collect();

        let size_gb = total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

        Ok(ModelSummary {
            size_gb,
            tensor_count: tensor_list.len() as u32,
            layer_count: layer_summaries.len() as u32,
            max_expert_id,
            shards: shard_metadatas,
            tensors: tensor_list,
            layers: layer_summaries,
        })
    }

    /// Resolves sparse N-Gram Predictive Local Embedding (PLE) row offset and length without loading table into RAM
    pub fn get_ngram_row_descriptor(&self, ngram_hash: u32, hidden_dim: u32, bytes_per_elem: u32) -> Result<Option<NgramRowDescriptor>, EngineError> {
        let row_bytes = (hidden_dim as u64) * (bytes_per_elem as u64);
        for (shard_idx, shard) in self.shards.iter().enumerate() {
            let shard_bytes = &shard.mmap[..];
            if shard_bytes.len() < 8 { continue; }
            let header_len = u64::from_le_bytes(shard_bytes[0..8].try_into().unwrap_or([0; 8])) as usize;
            if shard_bytes.len() < 8 + header_len { continue; }

            if let Ok(st) = SafeTensors::deserialize(shard_bytes) {
                for (name, tensor) in st.tensors() {
                    if name.contains("ngram_embedding") || name.contains(".ple.") || name.contains("ple_embedding") {
                        let total_rows = if tensor.shape().is_empty() { 1 } else { tensor.shape()[0] };
                        let row_idx = (ngram_hash as usize) % total_rows;
                        let data_ptr = tensor.data().as_ptr() as usize;
                        let base_ptr = shard.mmap.as_ptr() as usize;
                        let tensor_data_offset = (data_ptr - base_ptr) as u64;
                        let row_offset = tensor_data_offset + (row_idx as u64) * row_bytes;

                        // Issue zero-copy kernel prefetch hint for NVMe
                        #[cfg(unix)]
                        unsafe {
                            let ptr = shard.mmap.as_ptr().add(row_offset as usize);
                            libc::posix_madvise(ptr as *mut libc::c_void, row_bytes as usize, libc::POSIX_MADV_WILLNEED);
                        }

                        return Ok(Some(NgramRowDescriptor {
                            shard_index: shard_idx as u32,
                            row_offset_bytes: row_offset,
                            row_length_bytes: row_bytes,
                        }));
                    }
                }
            }
        }
        Ok(None)
    }

    /// Asynchronously advises kernel page cache for prefetching (willneed) or proactive eviction (dontneed)
    pub fn advise_shard_range(&self, shard_index: u32, offset: u64, length: u64, advice: String) -> Result<(), EngineError> {
        if let Some(shard) = self.shards.get(shard_index as usize) {
            let start = offset as usize;
            let len = length as usize;
            if start + len <= shard.mmap.len() {
                let ptr = unsafe { shard.mmap.as_ptr().add(start) };
                #[cfg(unix)]
                unsafe {
                    let adv = match advice.as_str() {
                        "willneed" => libc::POSIX_MADV_WILLNEED,
                        "dontneed" => libc::POSIX_MADV_DONTNEED,
                        "sequential" => libc::POSIX_MADV_SEQUENTIAL,
                        _ => libc::POSIX_MADV_NORMAL,
                    };
                    libc::posix_madvise(ptr as *mut libc::c_void, len, adv);
                }
            }
        }
        Ok(())
    }
}

// MARK: - JetSpec UniFFI Export Functions

#[uniffi::export]
pub fn build_jetspec_candidate_tree(
    root_token_id: u32,
    draft_tokens: Vec<u32>,
    draft_scores: Vec<f32>,
    depth: u32,
    branching_factor: u32,
    max_nodes: u32,
) -> JetSpecTreeMask {
    let tree = DraftTreeTopology::from_candidate_tokens(
        root_token_id,
        &draft_tokens,
        &draft_scores,
        depth,
        branching_factor,
        max_nodes,
    );
    tree.generate_tree_mask()
}

#[uniffi::export]
pub fn verify_jetspec_tree_greedy(
    tree_tokens: Vec<u32>,
    parent_indices: Vec<u32>,
    target_logits: Vec<f32>,
    vocab_size: u32,
) -> JetSpecAcceptedResult {
    let mut tree = DraftTreeTopology::new();
    for (i, (&tok, &parent)) in tree_tokens.iter().zip(parent_indices.iter()).enumerate() {
        let node = DraftCandidateNode {
            node_id: i as u32,
            parent_id: parent,
            token_id: tok,
            depth: 0,
            branch_idx: 0,
            score: 1.0,
        };
        tree.nodes.push(node);
        if i > 0 {
            tree.children_map.entry(parent).or_default().push(i as u32);
        }
    }
    JetSpecAcceptanceOracle::verify_greedy(&tree, &target_logits, vocab_size as usize)
}

#[uniffi::export]
pub fn verify_jetspec_tree_sampling(
    tree_tokens: Vec<u32>,
    parent_indices: Vec<u32>,
    draft_probs: Vec<f32>,
    target_logits: Vec<f32>,
    vocab_size: u32,
    temperature: f32,
    rng_seed: u64,
) -> JetSpecAcceptedResult {
    let mut tree = DraftTreeTopology::new();
    for (i, (&tok, &parent)) in tree_tokens.iter().zip(parent_indices.iter()).enumerate() {
        let node = DraftCandidateNode {
            node_id: i as u32,
            parent_id: parent,
            token_id: tok,
            depth: 0,
            branch_idx: 0,
            score: 1.0,
        };
        tree.nodes.push(node);
        if i > 0 {
            tree.children_map.entry(parent).or_default().push(i as u32);
        }
    }
    JetSpecAcceptanceOracle::verify_speculative_sampling(
        &tree,
        &draft_probs,
        &target_logits,
        vocab_size as usize,
        temperature,
        rng_seed,
    )
}

#[uniffi::export]
pub fn prune_jetspec_tree_moe(
    tree_tokens: Vec<u32>,
    parent_indices: Vec<u32>,
    draft_scores: Vec<f32>,
    candidate_experts_flat: Vec<u32>,
    experts_per_node: u32,
    max_unique_experts: u32,
) -> JetSpecTreeMask {
    let mut tree = DraftTreeTopology::new();
    for (i, (&tok, &parent)) in tree_tokens.iter().zip(parent_indices.iter()).enumerate() {
        let score = if i < draft_scores.len() { draft_scores[i] } else { 1.0 };
        let node = DraftCandidateNode {
            node_id: i as u32,
            parent_id: parent,
            token_id: tok,
            depth: 0,
            branch_idx: 0,
            score,
        };
        tree.nodes.push(node);
        if i > 0 {
            tree.children_map.entry(parent).or_default().push(i as u32);
        }
    }

    let n = tree_tokens.len();
    let k = experts_per_node as usize;
    let mut candidate_experts = Vec::with_capacity(n);
    for i in 0..n {
        let start = i * k;
        let end = (start + k).min(candidate_experts_flat.len());
        if start < candidate_experts_flat.len() {
            candidate_experts.push(candidate_experts_flat[start..end].to_vec());
        } else {
            candidate_experts.push(Vec::new());
        }
    }

    let pruned_tree = tree.prune_for_expert_budget(&candidate_experts, max_unique_experts as usize);
    pruned_tree.generate_tree_mask()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_index_from_blobs_and_snapshots() {
        let temp_dir = std::env::temp_dir().join(format!("dynamoe_test_{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let hub_dir = temp_dir.join("models--test--moe");
        let blobs_dir = hub_dir.join("blobs");
        let snapshots_dir = hub_dir.join("snapshots").join("commit123");
        std::fs::create_dir_all(&blobs_dir).unwrap();
        std::fs::create_dir_all(&snapshots_dir).unwrap();

        // Create dummy shard in snapshots
        let shard_file = snapshots_dir.join("model-00001-of-00002.safetensors");
        std::fs::write(&shard_file, b"test dummy data").unwrap();

        // Create blob containing index JSON
        let index_json = r#"{
            "metadata": {"format": "pt"},
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors"
            }
        }"#;
        let blob_hash_file = blobs_dir.join("99d9582580e39ac09f358abf2d146aa8fd1a6fc2");
        std::fs::write(&blob_hash_file, index_json).unwrap();

        // Test resolving index directly from blob path (reproducing the exact macOS symlink resolution scenario)
        let resolved = resolve_model_index(&blob_hash_file);
        assert!(resolved.is_some(), "Should resolve index from blobs path");
        let (index, base_dir) = resolved.unwrap();
        assert_eq!(index.weight_map.len(), 1);
        assert_eq!(base_dir, snapshots_dir);

        // Clean up
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_real_qwen_path() {
        let blob_path = PathBuf::from("/Users/derekparris/.cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B-FP8/blobs/99d9582580e39ac09f358abf2d146aa8fd1a6fc2");
        if blob_path.exists() {
            let res = resolve_model_index(&blob_path);
            println!("RESOLVED BLOB RESULT: {:?}", res.as_ref().map(|r| &r.1));
            assert!(res.is_some());
            let (_, base_dir) = res.unwrap();
            println!("BASE DIR: {:?}", base_dir);
            assert!(base_dir.to_string_lossy().contains("snapshots"));

            let engine = DynaMoeEngine::new(blob_path.to_string_lossy().to_string());
            assert!(engine.is_ok(), "Failed to create DynaMoeEngine: {:?}", engine.err());
            let engine = engine.unwrap();
            let summary = engine.get_summary();
            assert!(summary.is_ok(), "Failed to get summary: {:?}", summary.err());
            let summary = summary.unwrap();
            println!("SUCCESS! Loaded {} shards, {} tensors, {:.2} GB", summary.shards.len(), summary.tensor_count, summary.size_gb);
            let router_tensors: Vec<_> = summary.tensors.iter().filter(|t| t.name.ends_with("gate.weight") || t.name.contains("router") || t.category == "MoE Router").take(10).collect();
            for t in router_tensors {
                println!("ROUTER TENSOR: name={}, shape={}, dtype={}, shard={}, offset={}", t.name, t.shape_display, t.dtype, t.shard_index, t.offset_start);
            }
        }
    }

    #[test]
    fn test_real_ornith_path() {
        let snapshot_dir = PathBuf::from("/Users/derekparris/.cache/huggingface/hub/models--ornith-ai--Ornith-1.5-35B-A3B-FP8/snapshots/0e048080ccd0ccf4296bfea5638036c196dccc0c");
        let index_file = snapshot_dir.join("model.safetensors.index.json");
        if index_file.exists() {
            let engine = DynaMoeEngine::new(index_file.to_string_lossy().to_string());
            assert!(engine.is_ok(), "Failed to create DynaMoeEngine for Ornith: {:?}", engine.err());
            let engine = engine.unwrap();
            let summary = engine.get_summary();
            assert!(summary.is_ok(), "Failed to get summary for Ornith: {:?}", summary.err());
            let summary = summary.unwrap();
            println!("ORNITH SUCCESS! Loaded {} shards, {} tensors, {:.2} GB, {} layers, max expert ID {}", 
                     summary.shards.len(), summary.tensor_count, summary.size_gb, summary.layer_count, summary.max_expert_id);
            println!("=== LAYER 0 NON-EXPERT TENSORS ===");
            for t in summary.tensors.iter().filter(|t| t.layer_index == Some(0) && !t.name.contains("experts.")) {
                println!("  L0 (non-expert): name={}, shape={}, dtype={}, shard={}, offset={}", t.name, t.shape_display, t.dtype, t.shard_index, t.offset_start);
            }
            println!("=== LAYER 3 TENSORS ===");
            for t in summary.tensors.iter().filter(|t| t.layer_index == Some(3) && !t.name.contains("experts.")) {
                println!("  L3 (non-expert): name={}, shape={}, dtype={}, shard={}, offset={}", t.name, t.shape_display, t.dtype, t.shard_index, t.offset_start);
            }
            assert!(summary.shards.len() >= 16);
        }
    }

    #[test]
    fn test_real_flashmoe_q4_path() {
        let snapshot_dir = PathBuf::from("/Users/derekparris/.cache/huggingface/hub/models--alexintosh--Qwen3.5-35B-A3B-Q4-FlashMoE/snapshots/954605e54d19dca04d607421114b301ae9c2e061");
        if snapshot_dir.exists() {
            let engine = DynaMoeEngine::new(snapshot_dir.to_string_lossy().to_string());
            assert!(engine.is_ok(), "Failed to create DynaMoeEngine for FlashMoE: {:?}", engine.err());
            let engine = engine.unwrap();
            let summary = engine.get_summary();
            assert!(summary.is_ok(), "Failed to get summary for FlashMoE: {:?}", summary.err());
            let summary = summary.unwrap();
            println!("FLASHMOE SUCCESS! Loaded {} shards, {} tensors, {:.2} GB, {} layers, max expert ID {}", 
                     summary.shards.len(), summary.tensor_count, summary.size_gb, summary.layer_count, summary.max_expert_id);
            assert_eq!(summary.shards.len(), 41); // Shard 0 (model_weights.bin) + Shards 1..40 (layer_00.bin..layer_39.bin)
            assert_eq!(summary.layer_count, 40);
            assert_eq!(summary.max_expert_id, 256);
        }
    }


    #[test]
    fn test_ornith_tokenizer() {
        let tok_path = "/Users/derekparris/.cache/huggingface/hub/models--ornith-ai--Ornith-1.5-35B-A3B-FP8/snapshots/0e048080ccd0ccf4296bfea5638036c196dccc0c/tokenizer.json";
        if std::path::Path::new(tok_path).exists() {
            let tok = DynaMoeTokenizer::new(tok_path.to_string()).unwrap();
            let prompt = "<|im_start|>user\nHello, what is 2+2?<|im_end|>\n<|im_start|>assistant\n";
            let ids = tok.encode(prompt.to_string()).unwrap();
            println!("ENCODED IDS ({} tokens): {:?}", ids.len(), ids);
            for id in &ids {
                let piece = tok.decode(vec![*id]).unwrap_or_default();
                println!("  Token ID {}: {:?}", id, piece);
            }

            let garbled = "ブログ村|RFСТА,eg_INETdisplayTextalisesanitizeereumブログ村";
            let g_ids = tok.encode(garbled.to_string()).unwrap();
            println!("GARBLED 1 IDS: {:?}", g_ids);

            let garbled2 = "ereum{lng是何含义izedName----</icts";
            let g2_ids = tok.encode(garbled2.to_string()).unwrap();
            println!("GARBLED 2 IDS: {:?}", g2_ids);
        }
    }

    /// The Hugging Face arms of `bos_token_id`, `eos_token_id` and
    /// `special_token_id` look the token up with `token_to_id` instead of
    /// cloning the whole vocabulary through `get_vocab(true)` on every call.
    /// The added vocabulary wins over the model's own lookup, and the ordinary
    /// clone still recognizes neither added token.
    #[test]
    fn test_hf_special_token_ids_are_looked_up_directly() {
        let path = std::env::temp_dir().join(format!(
            "dynamoe_hf_tokenizer_{}.json",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let json = r#"{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [
            {"id": 2, "content": "<s>", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "</s>", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": true},
            {"id": 4, "content": "[THINK]", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": false}
          ],
          "normalizer": null,
          "pre_tokenizer": {"type": "Whitespace"},
          "post_processor": null,
          "decoder": null,
          "model": {
            "type": "WordLevel",
            "vocab": {"hello": 0, "world": 1},
            "unk_token": "hello"
          }
        }"#;
        std::fs::write(&path, json).unwrap();
        let tok = DynaMoeTokenizer::new(path.to_string_lossy().to_string()).unwrap();
        assert_eq!(tok.bos_token_id(), Some(2));
        assert_eq!(tok.eos_token_id(), Some(3));
        assert_eq!(tok.special_token_id("[THINK]".to_string()), Some(4));
        // A token in the model's own vocabulary is still found.
        assert_eq!(tok.special_token_id("world".to_string()), Some(1));
        assert_eq!(tok.special_token_id("[missing]".to_string()), None);
        // The ordinary clone recognizes neither added token.
        assert_ne!(tok.encode_ordinary("[THINK]".to_string()).unwrap(), vec![4]);
        let _ = std::fs::remove_file(&path);
    }

    #[inline]
    fn bf16_to_f32(u: u16) -> f32 {
        f32::from_bits((u as u32) << 16)
    }

    #[inline]
    fn unpack_e4m3_rs(u: u8) -> f32 {
        let sign = (u >> 7) & 0x01;
        let exp = (u >> 3) & 0x0F;
        let mant = u & 0x07;
        let val = if exp == 0 {
            (mant as f32 / 8.0) * 0.015625
        } else {
            (1.0 + (mant as f32 / 8.0)) * 2.0f32.powi(exp as i32 - 7)
        };
        if sign != 0 { -val } else { val }
    }

    fn rmsnorm_rs(in_vec: &[f32], weight_mmap: &[u8], weight_offset: usize, out_vec: &mut [f32], eps: f32) {
        let dim = in_vec.len();
        let w_u16 = unsafe {
            std::slice::from_raw_parts(weight_mmap.as_ptr().add(weight_offset) as *const u16, dim)
        };
        let mut sum_sq = 0.0f32;
        for i in 0..dim {
            sum_sq += in_vec[i] * in_vec[i];
        }
        let inv_rms = 1.0 / ((sum_sq / dim as f32) + eps).sqrt();
        for i in 0..dim {
            let w = bf16_to_f32(w_u16[i]);
            out_vec[i] = in_vec[i] * inv_rms * w;
        }
    }

    fn gemv_bf16_rs(shard_mmap: &[u8], offset: usize, in_vec: &[f32], out_vec: &mut [f32], in_dim: usize, out_dim: usize) {
        let total_words = in_dim * out_dim;
        let w_u16 = unsafe {
            std::slice::from_raw_parts(shard_mmap.as_ptr().add(offset) as *const u16, total_words)
        };
        for row in 0..out_dim {
            let row_start = row * in_dim;
            let mut dot = 0.0f32;
            for col in 0..in_dim {
                dot += bf16_to_f32(w_u16[row_start + col]) * in_vec[col];
            }
            out_vec[row] = dot;
        }
    }

    fn gemv_fp8_rs(w_mmap: &[u8], w_offset: usize, s_mmap: &[u8], s_offset: usize, in_vec: &[f32], out_vec: &mut [f32], in_dim: usize, out_dim: usize) {
        let total_bytes = in_dim * out_dim;
        let w_bytes = &w_mmap[w_offset..w_offset + total_bytes];
        let s_u16 = unsafe {
            std::slice::from_raw_parts(s_mmap.as_ptr().add(s_offset) as *const u16, out_dim)
        };
        for row in 0..out_dim {
            let row_start = row * in_dim;
            let scale = bf16_to_f32(s_u16[row]);
            let mut dot = 0.0f32;
            for col in 0..in_dim {
                let raw_byte = w_bytes[row_start + col];
                dot += unpack_e4m3_rs(raw_byte) * in_vec[col];
            }
            out_vec[row] = dot * scale;
        }
    }

    #[test]
    fn test_cpu_layer0_forward() {
        let snapshot_dir = PathBuf::from("/Users/derekparris/.cache/huggingface/hub/models--ornith-ai--Ornith-1.5-35B-A3B-FP8/snapshots/0e048080ccd0ccf4296bfea5638036c196dccc0c");
        let index_file = snapshot_dir.join("model.safetensors.index.json");
        if !index_file.exists() { return; }

        let engine = DynaMoeEngine::new(index_file.to_string_lossy().to_string()).unwrap();
        let summary = engine.get_summary().unwrap();

        // 1. Embedding lookup for token 248045 (<|im_start|>)
        let embed_tensor = summary.tensors.iter().find(|t| t.name == "model.language_model.embed_tokens.weight").unwrap();
        let embed_mmap = &engine.shards[embed_tensor.shard_index as usize].mmap;
        let target_token_id: usize = 248045;
        let hidden_dim: usize = 2048;

        let mut h_0 = vec![0.0f32; hidden_dim];
        let embed_u16 = unsafe {
            std::slice::from_raw_parts(embed_mmap.as_ptr().add(embed_tensor.offset_start as usize) as *const u16, 248320 * hidden_dim)
        };
        for d in 0..hidden_dim {
            h_0[d] = bf16_to_f32(embed_u16[target_token_id * hidden_dim + d]);
        }
        println!("h_0 first 8 dims: {:?}", &h_0[0..8]);

        // 2. Layer 0 Input Layernorm
        let norm1 = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.input_layernorm.weight").unwrap();
        let norm1_mmap = &engine.shards[norm1.shard_index as usize].mmap;
        let mut x_norm1 = vec![0.0f32; hidden_dim];
        rmsnorm_rs(&h_0, norm1_mmap, norm1.offset_start as usize, &mut x_norm1, 1e-6);
        println!("x_norm1 first 8 dims: {:?}", &x_norm1[0..8]);

        // 3. Layer 0 in_proj_qkv (8192 x 2048)
        let in_qkv = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.linear_attn.in_proj_qkv.weight").unwrap();
        let in_qkv_mmap = &engine.shards[in_qkv.shard_index as usize].mmap;
        let mut qkv = vec![0.0f32; 8192];
        gemv_bf16_rs(in_qkv_mmap, in_qkv.offset_start as usize, &x_norm1, &mut qkv, hidden_dim, 8192);
        println!("qkv first 8 dims (Q): {:?}", &qkv[0..8]);
        println!("qkv middle 8 dims (K): {:?}", &qkv[2048..2056]);
        println!("qkv value 8 dims (V): {:?}", &qkv[4096..4104]);

        // 4. conv1d
        let conv_t = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.linear_attn.conv1d.weight").unwrap();
        let conv_mmap = &engine.shards[conv_t.shard_index as usize].mmap;
        let conv_u16 = unsafe {
            std::slice::from_raw_parts(conv_mmap.as_ptr().add(conv_t.offset_start as usize) as *const u16, 8192 * 4)
        };
        for c in 0..4 {
            let w0 = bf16_to_f32(conv_u16[c * 4 + 0]);
            let w1 = bf16_to_f32(conv_u16[c * 4 + 1]);
            let w2 = bf16_to_f32(conv_u16[c * 4 + 2]);
            let w3 = bf16_to_f32(conv_u16[c * 4 + 3]);
            println!("conv channel {}: [w0={}, w1={}, w2={}, w3={}]", c, w0, w1, w2, w3);
        }
        let mut conv_out = vec![0.0f32; 8192];
        for c in 0..8192 {
            let w3 = bf16_to_f32(conv_u16[c * 4 + 3]);
            let s3 = qkv[c];
            let conv_val = w3 * s3; // first token, previous state is 0
            let silu_val = conv_val / (1.0 + (-conv_val).exp());
            conv_out[c] = silu_val;
        }
        println!("conv_out first 8 dims: {:?}", &conv_out[0..8]);

        // 5. in_proj_z (4096 x 2048)
        let in_z = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.linear_attn.in_proj_z.weight").unwrap();
        let in_z_mmap = &engine.shards[in_z.shard_index as usize].mmap;
        let mut z = vec![0.0f32; 4096];
        gemv_bf16_rs(in_z_mmap, in_z.offset_start as usize, &x_norm1, &mut z, hidden_dim, 4096);
        println!("z first 8 dims: {:?}", &z[0..8]);

        // 6. in_proj_a (32 x 2048) & in_proj_b (32 x 2048)
        let in_a = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.linear_attn.in_proj_a.weight").unwrap();
        let in_a_mmap = &engine.shards[in_a.shard_index as usize].mmap;
        let mut a_vec = vec![0.0f32; 32];
        gemv_bf16_rs(in_a_mmap, in_a.offset_start as usize, &x_norm1, &mut a_vec, hidden_dim, 32);

        let in_b = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.linear_attn.in_proj_b.weight").unwrap();
        let in_b_mmap = &engine.shards[in_b.shard_index as usize].mmap;
        let mut b_vec = vec![0.0f32; 32];
        gemv_bf16_rs(in_b_mmap, in_b.offset_start as usize, &x_norm1, &mut b_vec, hidden_dim, 32);

        println!("a_vec: {:?}", a_vec);
        println!("b_vec: {:?}", b_vec);

        // 7. L2-norm on Q (16 heads x 128) and K (16 heads x 128)
        let num_heads: usize = 16;
        let head_dim: usize = 128;
        for h in 0..num_heads {
            // Q head
            let q_base = h * head_dim;
            let mut q_sum_sq = 0.0f32;
            for i in 0..head_dim {
                let v = conv_out[q_base + i];
                q_sum_sq += v * v;
            }
            let inv_q = 1.0 / (q_sum_sq + 1e-6).sqrt();
            for i in 0..head_dim {
                conv_out[q_base + i] *= inv_q;
            }

            // K head
            let k_base = 2048 + (h * head_dim);
            let mut k_sum_sq = 0.0f32;
            for i in 0..head_dim {
                let v = conv_out[k_base + i];
                k_sum_sq += v * v;
            }
            let inv_k = 1.0 / (k_sum_sq + 1e-6).sqrt();
            for i in 0..head_dim {
                conv_out[k_base + i] *= inv_k;
            }
        }

        // 8. Linear Recurrence Step
        let a_log_t = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.linear_attn.A_log").unwrap();
        let a_log_mmap = &engine.shards[a_log_t.shard_index as usize].mmap;
        let a_log_u16 = unsafe {
            std::slice::from_raw_parts(a_log_mmap.as_ptr().add(a_log_t.offset_start as usize) as *const u16, 32)
        };

        let dt_bias_t = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.linear_attn.dt_bias").unwrap();
        let dt_bias_mmap = &engine.shards[dt_bias_t.shard_index as usize].mmap;
        let dt_bias_u16 = unsafe {
            std::slice::from_raw_parts(dt_bias_mmap.as_ptr().add(dt_bias_t.offset_start as usize) as *const u16, 32)
        };

        let lin_norm_t = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.linear_attn.norm.weight").unwrap();
        let lin_norm_mmap = &engine.shards[lin_norm_t.shard_index as usize].mmap;
        let lin_norm_u16 = unsafe {
            std::slice::from_raw_parts(lin_norm_mmap.as_ptr().add(lin_norm_t.offset_start as usize) as *const u16, 128)
        };

        let mut attn_ctx = vec![0.0f32; 4096];
        let mut state_matrices = vec![0.0f32; 32 * 128 * 128]; // [32, 128, 128]

        for h in 0..32 {
            let key_head_idx = h / 2;
            let q_base = key_head_idx * head_dim;
            let k_base = 2048 + (key_head_idx * head_dim);
            let v_base = 4096 + (h * head_dim);
            let z_base = h * head_dim;
            let out_base = h * head_dim;
            let state_base = h * head_dim * head_dim;

            let a_log_val = bf16_to_f32(a_log_u16[h]);
            let dt_bias_val = bf16_to_f32(dt_bias_u16[h]);
            let a_val = a_vec[h];
            let b_val = b_vec[h];

            let x = a_val + dt_bias_val;
            let dt = if x > 20.0 { x } else if x < -20.0 { x.exp() } else { (1.0 + x.exp()).ln() };
            let alpha = (-a_log_val.exp() * dt).exp();
            let beta = 1.0 / (1.0 + (-b_val).exp());

            // Sk = S_prev * k
            let mut sk = [0.0f32; 128];
            for i in 0..head_dim {
                let mut sum = 0.0f32;
                for j in 0..head_dim {
                    sum += state_matrices[state_base + (i * head_dim) + j] * conv_out[k_base + j];
                }
                sk[i] = sum;
            }

            let mut y = [0.0f32; 128];
            let mut sum_sq = 0.0f32;
            for i in 0..head_dim {
                let vi = conv_out[v_base + i];
                let ui = vi - (alpha * sk[i]);
                let beta_ui = beta * ui;

                let mut yi = 0.0f32;
                for j in 0..head_dim {
                    let s_idx = state_base + (i * head_dim) + j;
                    let s_old = state_matrices[s_idx];
                    let kj = conv_out[k_base + j];
                    let s_new = (alpha * s_old) + (beta_ui * kj);
                    state_matrices[s_idx] = s_new;
                    yi += s_new * conv_out[q_base + j];
                }
                y[i] = yi;
                sum_sq += yi * yi;
            }

            let inv_rms = 1.0 / ((sum_sq / head_dim as f32) + 1e-6).sqrt();
            for i in 0..head_dim {
                let norm_w = bf16_to_f32(lin_norm_u16[i]);
                let y_norm = y[i] * inv_rms * norm_w;
                let z_val = z[z_base + i];
                let silu_z = z_val / (1.0 + (-z_val).exp());
                attn_ctx[out_base + i] = y_norm * silu_z;
            }
        }
        println!("attn_ctx first 8 dims: {:?}", &attn_ctx[0..8]);

        // 9. out_proj (2048 x 4096)
        let out_proj_t = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.linear_attn.out_proj.weight").unwrap();
        let out_proj_mmap = &engine.shards[out_proj_t.shard_index as usize].mmap;
        let mut attn_out = vec![0.0f32; hidden_dim];
        gemv_bf16_rs(out_proj_mmap, out_proj_t.offset_start as usize, &attn_ctx, &mut attn_out, 4096, hidden_dim);
        println!("attn_out first 8 dims: {:?}", &attn_out[0..8]);

        // 10. Residual 1 (h_mid = h_0 + attn_out)
        let mut h_mid = vec![0.0f32; hidden_dim];
        for d in 0..hidden_dim {
            h_mid[d] = h_0[d] + attn_out[d];
        }
        println!("h_mid first 8 dims: {:?}", &h_mid[0..8]);

        // 11. post_attention_layernorm
        let norm2 = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.post_attention_layernorm.weight").unwrap();
        let norm2_mmap = &engine.shards[norm2.shard_index as usize].mmap;
        let mut x_norm2 = vec![0.0f32; hidden_dim];
        rmsnorm_rs(&h_mid, norm2_mmap, norm2.offset_start as usize, &mut x_norm2, 1e-6);
        println!("x_norm2 first 8 dims: {:?}", &x_norm2[0..8]);

        // 12. Router (256 x 2048)
        let router_t = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.mlp.gate.weight").unwrap();
        let router_mmap = &engine.shards[router_t.shard_index as usize].mmap;
        let mut router_logits = vec![0.0f32; 256];
        gemv_bf16_rs(router_mmap, router_t.offset_start as usize, &x_norm2, &mut router_logits, hidden_dim, 256);

        // Top 8
        let mut router_pairs: Vec<(usize, f32)> = router_logits.iter().cloned().enumerate().collect();
        router_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let top8: Vec<(usize, f32)> = router_pairs.into_iter().take(8).collect();
        println!("Top 8 router experts: {:?}", top8);

        // Softmax on top 8
        let max_l = top8[0].1;
        let exp_sum: f32 = top8.iter().map(|(_, l)| (l - max_l).exp()).sum();
        let top8_weights: Vec<(usize, f32)> = top8.iter().map(|(id, l)| (*id, (l - max_l).exp() / exp_sum)).collect();
        println!("Top 8 normalized weights: {:?}", top8_weights);

        // 13. Shared expert gate
        let shared_gate_t = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.mlp.shared_expert_gate.weight").unwrap();
        let shared_gate_mmap = &engine.shards[shared_gate_t.shard_index as usize].mmap;
        let shared_gate_u16 = unsafe {
            std::slice::from_raw_parts(shared_gate_mmap.as_ptr().add(shared_gate_t.offset_start as usize) as *const u16, hidden_dim)
        };
        let mut sg_dot = 0.0f32;
        for d in 0..hidden_dim {
            sg_dot += bf16_to_f32(shared_gate_u16[d]) * x_norm2[d];
        }
        let shared_w = 1.0 / (1.0 + (-sg_dot).exp());
        println!("Shared expert weight: {}", shared_w);

        // 14. MLP Accumulation
        let mut h_mlp = vec![0.0f32; hidden_dim];
        let inter_dim: usize = 512;

        // Shared expert
        let sg_w = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight").unwrap();
        let sg_s = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight_scale").unwrap();
        let su_w = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.mlp.shared_expert.up_proj.weight").unwrap();
        let su_s = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.mlp.shared_expert.up_proj.weight_scale").unwrap();
        let sd_w = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.mlp.shared_expert.down_proj.weight").unwrap();
        let sd_s = summary.tensors.iter().find(|t| t.name == "model.language_model.layers.0.mlp.shared_expert.down_proj.weight_scale").unwrap();

        let mut gate_vec = vec![0.0f32; inter_dim];
        let mut up_vec = vec![0.0f32; inter_dim];
        let mut inter_vec = vec![0.0f32; inter_dim];
        let mut down_vec = vec![0.0f32; hidden_dim];

        gemv_fp8_rs(&engine.shards[sg_w.shard_index as usize].mmap, sg_w.offset_start as usize,
                    &engine.shards[sg_s.shard_index as usize].mmap, sg_s.offset_start as usize,
                    &x_norm2, &mut gate_vec, hidden_dim, inter_dim);
        gemv_fp8_rs(&engine.shards[su_w.shard_index as usize].mmap, su_w.offset_start as usize,
                    &engine.shards[su_s.shard_index as usize].mmap, su_s.offset_start as usize,
                    &x_norm2, &mut up_vec, hidden_dim, inter_dim);

        for i in 0..inter_dim {
            let g = gate_vec[i];
            let silu_g = g / (1.0 + (-g).exp());
            inter_vec[i] = silu_g * up_vec[i];
        }

        gemv_fp8_rs(&engine.shards[sd_w.shard_index as usize].mmap, sd_w.offset_start as usize,
                    &engine.shards[sd_s.shard_index as usize].mmap, sd_s.offset_start as usize,
                    &inter_vec, &mut down_vec, inter_dim, hidden_dim);

        for d in 0..hidden_dim {
            h_mlp[d] += down_vec[d] * shared_w;
        }

        // Top 8 routed experts
        for (exp_id, p_k) in top8_weights {
            let eg_w_name = format!("model.language_model.layers.0.mlp.experts.{}.gate_proj.weight", exp_id);
            let eg_s_name = format!("model.language_model.layers.0.mlp.experts.{}.gate_proj.weight_scale", exp_id);
            let eu_w_name = format!("model.language_model.layers.0.mlp.experts.{}.up_proj.weight", exp_id);
            let eu_s_name = format!("model.language_model.layers.0.mlp.experts.{}.up_proj.weight_scale", exp_id);
            let ed_w_name = format!("model.language_model.layers.0.mlp.experts.{}.down_proj.weight", exp_id);
            let ed_s_name = format!("model.language_model.layers.0.mlp.experts.{}.down_proj.weight_scale", exp_id);

            let (eg_w, eg_s, eu_w, eu_s, ed_w, ed_s) = (
                summary.tensors.iter().find(|t| t.name == eg_w_name),
                summary.tensors.iter().find(|t| t.name == eg_s_name),
                summary.tensors.iter().find(|t| t.name == eu_w_name),
                summary.tensors.iter().find(|t| t.name == eu_s_name),
                summary.tensors.iter().find(|t| t.name == ed_w_name),
                summary.tensors.iter().find(|t| t.name == ed_s_name),
            );

            if let (Some(eg_w), Some(eg_s), Some(eu_w), Some(eu_s), Some(ed_w), Some(ed_s)) = (eg_w, eg_s, eu_w, eu_s, ed_w, ed_s) {
                gemv_fp8_rs(&engine.shards[eg_w.shard_index as usize].mmap, eg_w.offset_start as usize,
                            &engine.shards[eg_s.shard_index as usize].mmap, eg_s.offset_start as usize,
                            &x_norm2, &mut gate_vec, hidden_dim, inter_dim);
                gemv_fp8_rs(&engine.shards[eu_w.shard_index as usize].mmap, eu_w.offset_start as usize,
                            &engine.shards[eu_s.shard_index as usize].mmap, eu_s.offset_start as usize,
                            &x_norm2, &mut up_vec, hidden_dim, inter_dim);

                for i in 0..inter_dim {
                    let g = gate_vec[i];
                    let silu_g = g / (1.0 + (-g).exp());
                    inter_vec[i] = silu_g * up_vec[i];
                }

                gemv_fp8_rs(&engine.shards[ed_w.shard_index as usize].mmap, ed_w.offset_start as usize,
                            &engine.shards[ed_s.shard_index as usize].mmap, ed_s.offset_start as usize,
                            &inter_vec, &mut down_vec, inter_dim, hidden_dim);

                for d in 0..hidden_dim {
                    h_mlp[d] += down_vec[d] * p_k;
                }
            }
        }

        println!("h_mlp first 8 dims: {:?}", &h_mlp[0..8]);

        // 15. Residual 2 (h_next = h_mid + h_mlp)
        let mut h_next = vec![0.0f32; hidden_dim];
        for d in 0..hidden_dim {
            h_next[d] = h_mid[d] + h_mlp[d];
        }
        println!("h_next (Layer 0 output) first 8 dims: {:?}", &h_next[0..8]);
    }

    #[test]
    fn test_cpu_full_forward() {
        let snapshot_dir = PathBuf::from("/Users/derekparris/.cache/huggingface/hub/models--ornith-ai--Ornith-1.5-35B-A3B-FP8/snapshots/0e048080ccd0ccf4296bfea5638036c196dccc0c");
        let index_file = snapshot_dir.join("model.safetensors.index.json");
        if !index_file.exists() { return; }

        let engine = DynaMoeEngine::new(index_file.to_string_lossy().to_string()).unwrap();
        let summary = engine.get_summary().unwrap();

        let tok_path = snapshot_dir.join("tokenizer.json");
        let tokenizer = DynaMoeTokenizer::new(tok_path.to_string_lossy().to_string()).unwrap();

        let hidden_dim = 2048usize;
        let vocab_size = 248320usize;
        let num_layers = 40usize;

        // RoPE tables for 256 dim (rotary dim = 64)
        let rotary_dim = 64usize;
        let head_dim_full = 256usize;
        let rope_theta = 1000000.0f32;
        let mut cos_table = vec![0.0f32; rotary_dim / 2];
        let mut sin_table = vec![0.0f32; rotary_dim / 2];
        let pos = 0usize; // step 0
        for i in 0..(rotary_dim / 2) {
            let freq = 1.0 / (rope_theta.powf((2 * i) as f32 / rotary_dim as f32));
            let angle = (pos as f32) * freq;
            cos_table[i] = angle.cos();
            sin_table[i] = angle.sin();
        }

        let embed_tensor = summary.tensors.iter().find(|t| t.name == "model.language_model.embed_tokens.weight").unwrap();
        let embed_mmap = &engine.shards[embed_tensor.shard_index as usize].mmap;
        let embed_u16 = unsafe {
            std::slice::from_raw_parts(embed_mmap.as_ptr().add(embed_tensor.offset_start as usize) as *const u16, vocab_size * hidden_dim)
        };

        let target_token_id: usize = 248045; // <|im_start|>
        let mut h = vec![0.0f32; hidden_dim];
        for d in 0..hidden_dim {
            h[d] = bf16_to_f32(embed_u16[target_token_id * hidden_dim + d]);
        }

        // KV cache & conv / linear state
        let mut conv_states = vec![0.0f32; 30 * 8192 * 4];
        let mut linear_states = vec![0.0f32; 30 * 32 * 128 * 128];
        let mut kv_k_cache = vec![0.0f32; 10 * 2048 * 2 * 256];
        let mut kv_v_cache = vec![0.0f32; 10 * 2048 * 2 * 256];

        let mut lin_layer_count = 0usize;
        let mut full_layer_count = 0usize;

        for l in 0..num_layers {
            let is_full = (l % 4 == 3);

            // 1. Input layernorm
            let norm1_name = format!("model.language_model.layers.{}.input_layernorm.weight", l);
            let norm1 = summary.tensors.iter().find(|t| t.name == norm1_name).unwrap();
            let mut x_norm1 = vec![0.0f32; hidden_dim];
            rmsnorm_rs(&h, &engine.shards[norm1.shard_index as usize].mmap, norm1.offset_start as usize, &mut x_norm1, 1e-6);

            let mut attn_out = vec![0.0f32; hidden_dim];

            if is_full {
                let full_idx = full_layer_count;
                full_layer_count += 1;

                // Full Attention (GQA)
                let q_w = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.self_attn.q_proj.weight", l)).unwrap();
                let q_s = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.self_attn.q_proj.weight_scale", l)).unwrap();
                let k_w = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.self_attn.k_proj.weight", l)).unwrap();
                let k_s = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.self_attn.k_proj.weight_scale", l)).unwrap();
                let v_w = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.self_attn.v_proj.weight", l)).unwrap();
                let v_s = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.self_attn.v_proj.weight_scale", l)).unwrap();
                let q_norm = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.self_attn.q_norm.weight", l)).unwrap();
                let k_norm = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.self_attn.k_norm.weight", l)).unwrap();
                let o_w = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.self_attn.o_proj.weight", l)).unwrap();
                let o_s = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.self_attn.o_proj.weight_scale", l)).unwrap();

                let mut q_raw = vec![0.0f32; 8192];
                let mut k_raw = vec![0.0f32; 512];
                let mut v_raw = vec![0.0f32; 512];

                gemv_fp8_rs(&engine.shards[q_w.shard_index as usize].mmap, q_w.offset_start as usize,
                            &engine.shards[q_s.shard_index as usize].mmap, q_s.offset_start as usize,
                            &x_norm1, &mut q_raw, hidden_dim, 8192);
                gemv_fp8_rs(&engine.shards[k_w.shard_index as usize].mmap, k_w.offset_start as usize,
                            &engine.shards[k_s.shard_index as usize].mmap, k_s.offset_start as usize,
                            &x_norm1, &mut k_raw, hidden_dim, 512);
                gemv_fp8_rs(&engine.shards[v_w.shard_index as usize].mmap, v_w.offset_start as usize,
                            &engine.shards[v_s.shard_index as usize].mmap, v_s.offset_start as usize,
                            &x_norm1, &mut v_raw, hidden_dim, 512);

                // q_norm and k_norm
                let qn_u16 = unsafe {
                    std::slice::from_raw_parts(engine.shards[q_norm.shard_index as usize].mmap.as_ptr().add(q_norm.offset_start as usize) as *const u16, 256)
                };
                let kn_u16 = unsafe {
                    std::slice::from_raw_parts(engine.shards[k_norm.shard_index as usize].mmap.as_ptr().add(k_norm.offset_start as usize) as *const u16, 256)
                };

                let mut q_vec = vec![0.0f32; 16 * 256];
                let mut gate_vec = vec![0.0f32; 16 * 256];

                for h_idx in 0..16 {
                    let h_start = h_idx * 512;
                    let mut sum_sq = 0.0f32;
                    for d in 0..256 {
                        let q_val = q_raw[h_start + d];
                        sum_sq += q_val * q_val;
                    }
                    let inv_rms = 1.0 / ((sum_sq / 256.0) + 1e-6).sqrt();
                    for d in 0..256 {
                        q_vec[h_idx * 256 + d] = q_raw[h_start + d] * inv_rms * (1.0 + bf16_to_f32(qn_u16[d]));
                        gate_vec[h_idx * 256 + d] = q_raw[h_start + 256 + d];
                    }

                    // RoPE on Q (rotary dim 64)
                    for i in 0..(rotary_dim / 2) {
                        let q0 = q_vec[h_idx * 256 + i];
                        let q1 = q_vec[h_idx * 256 + i + 32];
                        let cos = cos_table[i];
                        let sin = sin_table[i];
                        q_vec[h_idx * 256 + i] = q0 * cos - q1 * sin;
                        q_vec[h_idx * 256 + i + 32] = q0 * sin + q1 * cos;
                    }
                }

                let mut k_vec = vec![0.0f32; 2 * 256];
                for kv_h in 0..2 {
                    let mut sum_sq = 0.0f32;
                    for d in 0..256 {
                        let k_val = k_raw[kv_h * 256 + d];
                        sum_sq += k_val * k_val;
                    }
                    let inv_rms = 1.0 / ((sum_sq / 256.0) + 1e-6).sqrt();
                    for d in 0..256 {
                        k_vec[kv_h * 256 + d] = k_raw[kv_h * 256 + d] * inv_rms * (1.0 + bf16_to_f32(kn_u16[d]));
                    }
                    // RoPE on K
                    for i in 0..(rotary_dim / 2) {
                        let k0 = k_vec[kv_h * 256 + i];
                        let k1 = k_vec[kv_h * 256 + i + 32];
                        let cos = cos_table[i];
                        let sin = sin_table[i];
                        k_vec[kv_h * 256 + i] = k0 * cos - k1 * sin;
                        k_vec[kv_h * 256 + i + 32] = k0 * sin + k1 * cos;
                    }
                }

                // Store in KV cache (pos = 0)
                let kv_base = full_idx * 2048 * 2 * 256;
                for i in 0..(2 * 256) {
                    kv_k_cache[kv_base + i] = k_vec[i];
                    kv_v_cache[kv_base + i] = v_raw[i];
                }

                // Step 0 GQA (single token attending to itself)
                let mut ctx = vec![0.0f32; 16 * 256];
                let scale = 1.0 / (256.0f32).sqrt();

                for h_idx in 0..16 {
                    let kv_h = h_idx / 8; // 16 heads / 2 kv heads = 8
                    let mut dot = 0.0f32;
                    for d in 0..256 {
                        dot += q_vec[h_idx * 256 + d] * k_vec[kv_h * 256 + d];
                    }
                    // softmax of single element is 1.0
                    for d in 0..256 {
                        let v_val = v_raw[kv_h * 256 + d];
                        let g = gate_vec[h_idx * 256 + d];
                        let silu_g = 1.0 / (1.0 + (-g).exp());
                        ctx[h_idx * 256 + d] = v_val * silu_g;
                    }
                }

                // o_proj (2048 x 4096)
                gemv_fp8_rs(&engine.shards[o_w.shard_index as usize].mmap, o_w.offset_start as usize,
                            &engine.shards[o_s.shard_index as usize].mmap, o_s.offset_start as usize,
                            &ctx, &mut attn_out, 4096, hidden_dim);
            } else {
                let lin_idx = lin_layer_count;
                lin_layer_count += 1;

                // Linear Attention
                let in_qkv = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.linear_attn.in_proj_qkv.weight", l)).unwrap();
                let conv_t = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.linear_attn.conv1d.weight", l)).unwrap();
                let in_z = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.linear_attn.in_proj_z.weight", l)).unwrap();
                let in_a = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.linear_attn.in_proj_a.weight", l)).unwrap();
                let in_b = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.linear_attn.in_proj_b.weight", l)).unwrap();
                let a_log_t = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.linear_attn.A_log", l)).unwrap();
                let dt_bias_t = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.linear_attn.dt_bias", l)).unwrap();
                let lin_norm_t = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.linear_attn.norm.weight", l)).unwrap();
                let out_proj_t = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.linear_attn.out_proj.weight", l)).unwrap();

                let mut qkv = vec![0.0f32; 8192];
                gemv_bf16_rs(&engine.shards[in_qkv.shard_index as usize].mmap, in_qkv.offset_start as usize, &x_norm1, &mut qkv, hidden_dim, 8192);

                // conv1d
                let conv_u16 = unsafe {
                    std::slice::from_raw_parts(engine.shards[conv_t.shard_index as usize].mmap.as_ptr().add(conv_t.offset_start as usize) as *const u16, 8192 * 4)
                };
                let mut conv_out = vec![0.0f32; 8192];
                for c in 0..8192 {
                    let w3 = bf16_to_f32(conv_u16[c * 4 + 3]);
                    let conv_val = w3 * qkv[c];
                    conv_out[c] = conv_val / (1.0 + (-conv_val).exp());
                }

                // L2-norm
                for h in 0..16 {
                    let q_base = h * 128;
                    let mut q_sum_sq = 0.0f32;
                    for i in 0..128 { q_sum_sq += conv_out[q_base + i] * conv_out[q_base + i]; }
                    let inv_q = 1.0 / (q_sum_sq + 1e-6).sqrt();
                    for i in 0..128 { conv_out[q_base + i] *= inv_q; }

                    let k_base = 2048 + (h * 128);
                    let mut k_sum_sq = 0.0f32;
                    for i in 0..128 { k_sum_sq += conv_out[k_base + i] * conv_out[k_base + i]; }
                    let inv_k = 1.0 / (k_sum_sq + 1e-6).sqrt();
                    for i in 0..128 { conv_out[k_base + i] *= inv_k; }
                }

                let mut z = vec![0.0f32; 4096];
                gemv_bf16_rs(&engine.shards[in_z.shard_index as usize].mmap, in_z.offset_start as usize, &x_norm1, &mut z, hidden_dim, 4096);

                let mut a_vec = vec![0.0f32; 32];
                gemv_bf16_rs(&engine.shards[in_a.shard_index as usize].mmap, in_a.offset_start as usize, &x_norm1, &mut a_vec, hidden_dim, 32);

                let mut b_vec = vec![0.0f32; 32];
                gemv_bf16_rs(&engine.shards[in_b.shard_index as usize].mmap, in_b.offset_start as usize, &x_norm1, &mut b_vec, hidden_dim, 32);

                let a_log_u16 = unsafe {
                    std::slice::from_raw_parts(engine.shards[a_log_t.shard_index as usize].mmap.as_ptr().add(a_log_t.offset_start as usize) as *const u16, 32)
                };
                let dt_bias_u16 = unsafe {
                    std::slice::from_raw_parts(engine.shards[dt_bias_t.shard_index as usize].mmap.as_ptr().add(dt_bias_t.offset_start as usize) as *const u16, 32)
                };
                let lin_norm_u16 = unsafe {
                    std::slice::from_raw_parts(engine.shards[lin_norm_t.shard_index as usize].mmap.as_ptr().add(lin_norm_t.offset_start as usize) as *const u16, 128)
                };

                let mut attn_ctx = vec![0.0f32; 4096];
                let lin_state_base = lin_idx * (32 * 128 * 128);

                for h_idx in 0..32 {
                    let key_h = h_idx / 2;
                    let q_base = key_h * 128;
                    let k_base = 2048 + (key_h * 128);
                    let v_base = 4096 + (h_idx * 128);
                    let z_base = h_idx * 128;
                    let out_base = h_idx * 128;
                    let state_base = lin_state_base + h_idx * 128 * 128;

                    let a_log_val = bf16_to_f32(a_log_u16[h_idx]);
                    let dt_bias_val = bf16_to_f32(dt_bias_u16[h_idx]);
                    let a_val = a_vec[h_idx];
                    let b_val = b_vec[h_idx];

                    let x = a_val + dt_bias_val;
                    let dt = if x > 20.0 { x } else if x < -20.0 { x.exp() } else { (1.0 + x.exp()).ln() };
                    let alpha = (-a_log_val.exp() * dt).exp();
                    let beta = 1.0 / (1.0 + (-b_val).exp());

                    let mut sk = [0.0f32; 128];
                    for i in 0..128 {
                        let mut sum = 0.0f32;
                        for j in 0..128 {
                            sum += linear_states[state_base + (i * 128) + j] * conv_out[k_base + j];
                        }
                        sk[i] = sum;
                    }

                    let mut y = [0.0f32; 128];
                    let mut sum_sq = 0.0f32;
                    for i in 0..128 {
                        let vi = conv_out[v_base + i];
                        let ui = vi - (alpha * sk[i]);
                        let beta_ui = beta * ui;

                        let mut yi = 0.0f32;
                        for j in 0..128 {
                            let s_idx = state_base + (i * 128) + j;
                            let s_old = linear_states[s_idx];
                            let kj = conv_out[k_base + j];
                            let s_new = (alpha * s_old) + (beta_ui * kj);
                            linear_states[s_idx] = s_new;
                            yi += s_new * conv_out[q_base + j];
                        }
                        y[i] = yi;
                        sum_sq += yi * yi;
                    }

                    let inv_rms = 1.0 / ((sum_sq / 128.0) + 1e-6).sqrt();
                    for i in 0..128 {
                        let norm_w = bf16_to_f32(lin_norm_u16[i]);
                        let y_norm = y[i] * inv_rms * norm_w;
                        let z_val = z[z_base + i];
                        let silu_z = z_val / (1.0 + (-z_val).exp());
                        attn_ctx[out_base + i] = y_norm * silu_z;
                    }
                }

                gemv_bf16_rs(&engine.shards[out_proj_t.shard_index as usize].mmap, out_proj_t.offset_start as usize, &attn_ctx, &mut attn_out, 4096, hidden_dim);
            }

            // Residual 1
            let mut h_mid = vec![0.0f32; hidden_dim];
            for d in 0..hidden_dim {
                h_mid[d] = h[d] + attn_out[d];
            }

            // Post attention norm
            let norm2 = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.post_attention_layernorm.weight", l)).unwrap();
            let mut x_norm2 = vec![0.0f32; hidden_dim];
            rmsnorm_rs(&h_mid, &engine.shards[norm2.shard_index as usize].mmap, norm2.offset_start as usize, &mut x_norm2, 1e-6);

            // Router
            let router_t = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.mlp.gate.weight", l)).unwrap();
            let mut router_logits = vec![0.0f32; 256];
            gemv_bf16_rs(&engine.shards[router_t.shard_index as usize].mmap, router_t.offset_start as usize, &x_norm2, &mut router_logits, hidden_dim, 256);

            let mut router_pairs: Vec<(usize, f32)> = router_logits.iter().cloned().enumerate().collect();
            router_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let top8: Vec<(usize, f32)> = router_pairs.into_iter().take(8).collect();
            let max_l = top8[0].1;
            let exp_sum: f32 = top8.iter().map(|(_, l)| (l - max_l).exp()).sum();
            let top8_weights: Vec<(usize, f32)> = top8.iter().map(|(id, l)| (*id, (l - max_l).exp() / exp_sum)).collect();

            // Shared expert gate
            let shared_gate_t = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.mlp.shared_expert_gate.weight", l)).unwrap();
            let shared_gate_u16 = unsafe {
                std::slice::from_raw_parts(engine.shards[shared_gate_t.shard_index as usize].mmap.as_ptr().add(shared_gate_t.offset_start as usize) as *const u16, hidden_dim)
            };
            let mut sg_dot = 0.0f32;
            for d in 0..hidden_dim {
                sg_dot += bf16_to_f32(shared_gate_u16[d]) * x_norm2[d];
            }
            let shared_w = 1.0 / (1.0 + (-sg_dot).exp());

            // MLP
            let mut h_mlp = vec![0.0f32; hidden_dim];
            let inter_dim = 512usize;

            // Shared expert
            let sg_w = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.mlp.shared_expert.gate_proj.weight", l)).unwrap();
            let sg_s = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.mlp.shared_expert.gate_proj.weight_scale", l)).unwrap();
            let su_w = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.mlp.shared_expert.up_proj.weight", l)).unwrap();
            let su_s = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.mlp.shared_expert.up_proj.weight_scale", l)).unwrap();
            let sd_w = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.mlp.shared_expert.down_proj.weight", l)).unwrap();
            let sd_s = summary.tensors.iter().find(|t| t.name == format!("model.language_model.layers.{}.mlp.shared_expert.down_proj.weight_scale", l)).unwrap();

            let mut gate_vec = vec![0.0f32; inter_dim];
            let mut up_vec = vec![0.0f32; inter_dim];
            let mut inter_vec = vec![0.0f32; inter_dim];
            let mut down_vec = vec![0.0f32; hidden_dim];

            gemv_fp8_rs(&engine.shards[sg_w.shard_index as usize].mmap, sg_w.offset_start as usize,
                        &engine.shards[sg_s.shard_index as usize].mmap, sg_s.offset_start as usize,
                        &x_norm2, &mut gate_vec, hidden_dim, inter_dim);
            gemv_fp8_rs(&engine.shards[su_w.shard_index as usize].mmap, su_w.offset_start as usize,
                        &engine.shards[su_s.shard_index as usize].mmap, su_s.offset_start as usize,
                        &x_norm2, &mut up_vec, hidden_dim, inter_dim);

            for i in 0..inter_dim {
                let g = gate_vec[i];
                inter_vec[i] = (g / (1.0 + (-g).exp())) * up_vec[i];
            }

            gemv_fp8_rs(&engine.shards[sd_w.shard_index as usize].mmap, sd_w.offset_start as usize,
                        &engine.shards[sd_s.shard_index as usize].mmap, sd_s.offset_start as usize,
                        &inter_vec, &mut down_vec, inter_dim, hidden_dim);

            for d in 0..hidden_dim {
                h_mlp[d] += down_vec[d] * shared_w;
            }

            // Top 8 routed experts
            for (exp_id, p_k) in top8_weights {
                let eg_w_name = format!("model.language_model.layers.{}.mlp.experts.{}.gate_proj.weight", l, exp_id);
                let eg_s_name = format!("model.language_model.layers.{}.mlp.experts.{}.gate_proj.weight_scale", l, exp_id);
                let eu_w_name = format!("model.language_model.layers.{}.mlp.experts.{}.up_proj.weight", l, exp_id);
                let eu_s_name = format!("model.language_model.layers.{}.mlp.experts.{}.up_proj.weight_scale", l, exp_id);
                let ed_w_name = format!("model.language_model.layers.{}.mlp.experts.{}.down_proj.weight", l, exp_id);
                let ed_s_name = format!("model.language_model.layers.{}.mlp.experts.{}.down_proj.weight_scale", l, exp_id);

                let (eg_w, eg_s, eu_w, eu_s, ed_w, ed_s) = (
                    summary.tensors.iter().find(|t| t.name == eg_w_name),
                    summary.tensors.iter().find(|t| t.name == eg_s_name),
                    summary.tensors.iter().find(|t| t.name == eu_w_name),
                    summary.tensors.iter().find(|t| t.name == eu_s_name),
                    summary.tensors.iter().find(|t| t.name == ed_w_name),
                    summary.tensors.iter().find(|t| t.name == ed_s_name),
                );

                if let (Some(eg_w), Some(eg_s), Some(eu_w), Some(eu_s), Some(ed_w), Some(ed_s)) = (eg_w, eg_s, eu_w, eu_s, ed_w, ed_s) {
                    gemv_fp8_rs(&engine.shards[eg_w.shard_index as usize].mmap, eg_w.offset_start as usize,
                                &engine.shards[eg_s.shard_index as usize].mmap, eg_s.offset_start as usize,
                                &x_norm2, &mut gate_vec, hidden_dim, inter_dim);
                    gemv_fp8_rs(&engine.shards[eu_w.shard_index as usize].mmap, eu_w.offset_start as usize,
                                &engine.shards[eu_s.shard_index as usize].mmap, eu_s.offset_start as usize,
                                &x_norm2, &mut up_vec, hidden_dim, inter_dim);

                    for i in 0..inter_dim {
                        let g = gate_vec[i];
                        inter_vec[i] = (g / (1.0 + (-g).exp())) * up_vec[i];
                    }

                    gemv_fp8_rs(&engine.shards[ed_w.shard_index as usize].mmap, ed_w.offset_start as usize,
                                &engine.shards[ed_s.shard_index as usize].mmap, ed_s.offset_start as usize,
                                &inter_vec, &mut down_vec, inter_dim, hidden_dim);

                    for d in 0..hidden_dim {
                        h_mlp[d] += down_vec[d] * p_k;
                    }
                }
            }

            // Residual 2
            for d in 0..hidden_dim {
                h[d] = h_mid[d] + h_mlp[d];
            }

            if l % 5 == 0 || l == 39 {
                println!("Layer {} output h[0..4]: {:?}", l, &h[0..4]);
            }
        }

        // Final RMSNorm
        let final_norm = summary.tensors.iter().find(|t| t.name == "model.language_model.norm.weight").unwrap();
        let mut x_final = vec![0.0f32; hidden_dim];
        rmsnorm_rs(&h, &engine.shards[final_norm.shard_index as usize].mmap, final_norm.offset_start as usize, &mut x_final, 1e-6);
        println!("x_final first 8 dims: {:?}", &x_final[0..8]);

        // LM Head
        let lm_head = summary.tensors.iter().find(|t| t.name == "lm_head.weight").unwrap();
        let mut logits = vec![0.0f32; vocab_size];
        gemv_bf16_rs(&engine.shards[lm_head.shard_index as usize].mmap, lm_head.offset_start as usize, &x_final, &mut logits, hidden_dim, vocab_size);

        let mut logit_pairs: Vec<(usize, f32)> = logits.iter().cloned().enumerate().collect();
        logit_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        println!("=== TOP 10 PREDICTED TOKENS (from prompt <|im_start|>) ===");
        for (tok_id, val) in logit_pairs.into_iter().take(10) {
            let piece = tokenizer.decode(vec![tok_id as u32]).unwrap_or_default();
            println!("  Token {}: logit={:.3}, text={:?}", tok_id, val, piece);
        }
    }

    #[test]
    fn test_real_mlx_4bit_path() {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/Users/derekparris".to_string());
        let snapshot_dir = std::path::PathBuf::from(home)
            .join(".cache/huggingface/hub/models--ornith-ai--Ornith-1.5-35B-A3B-MLX-4bit/snapshots/19504d912fa8fc7622bf6b1de3db5d5d890b1f02");

        if !snapshot_dir.exists() {
            println!("Skipping test_real_mlx_4bit_path because snapshot directory is not present.");
            return;
        }

        let engine = DynaMoeEngine::new(snapshot_dir.to_string_lossy().to_string()).expect("Failed to initialize engine for MLX 4-bit");
        let summary = engine.get_summary().expect("Failed to get summary");

        println!("Loaded MLX 4-bit Model Summary: size={:.2} GB, total_tensors={}, layers={}", summary.size_gb, summary.tensor_count, summary.layers.len());
        assert_eq!(summary.layers.len(), 40, "Expected 40 layers in MLX model");

        // Verify that every layer has 256 routed experts unbundled
        for l in &summary.layers {
            assert_eq!(l.routed_expert_count, 256, "Layer {} should have 256 routed experts", l.layer_index);
        }

        // Verify that router gate and shared expert gate are correctly identified
        let router_0 = summary.tensors.iter().find(|t| t.name == "language_model.model.layers.0.mlp.gate.weight").unwrap();
        assert_eq!(router_0.category, "MoE Router");

        let shared_gate_0 = summary.tensors.iter().find(|t| t.name == "language_model.model.layers.0.mlp.shared_expert_gate.weight").unwrap();
        assert_eq!(shared_gate_0.category, "Shared Expert Gate");

        let exp0_gate_w = summary.tensors.iter().find(|t| t.name == "language_model.model.layers.0.mlp.experts.0.gate_proj.weight").unwrap();
        assert_eq!(exp0_gate_w.category, "Routed Expert #0");
        assert_eq!(exp0_gate_w.shape_display, "[512, 256]");
        assert_eq!(exp0_gate_w.expert_id, Some(0));

        let exp255_down_w = summary.tensors.iter().find(|t| t.name == "language_model.model.layers.0.mlp.experts.255.down_proj.weight").unwrap();
        assert_eq!(exp255_down_w.category, "Routed Expert #255");
        assert_eq!(exp255_down_w.shape_display, "[2048, 64]");
        assert_eq!(exp255_down_w.expert_id, Some(255));
    }

    #[test]
    fn test_qwen38_flash_next_tensor_parsing() {
        // Test parsing 512 experts, GDN, QSA, Gated Residual, and N-gram PLE tensors
        let (cat_gdn, layer_gdn, _) = parse_layer_and_expert("model.layers.0.linear_attn.in_proj_qkv.weight");
        assert_eq!(cat_gdn, "Linear Attention (GDN)");
        assert_eq!(layer_gdn, Some(0));

        let (cat_qsa, layer_qsa, _) = parse_layer_and_expert("model.layers.3.self_attn.q_proj.weight");
        assert_eq!(cat_qsa, "Self-Attention (QSA)");
        assert_eq!(layer_qsa, Some(3));

        let (cat_gr, layer_gr, _) = parse_layer_and_expert("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight");
        assert_eq!(cat_gr, "Hyper-Connection Residual");
        assert_eq!(layer_gr, Some(0));

        let (cat_exp511, layer_exp, exp_id) = parse_layer_and_expert("model.layers.12.mlp.experts.511.down_proj.weight");
        assert_eq!(cat_exp511, "Routed Expert #511");
        assert_eq!(layer_exp, Some(12));
        assert_eq!(exp_id, Some(511));

        let (cat_ple, _, _) = parse_layer_and_expert("model.ple.ple_embedding.ngram_embedding.weight");
        assert_eq!(cat_ple, "N-Gram Predictive Local Embedding");

        let (cat_mtp, _, _) = parse_layer_and_expert("mtp.layers.0.mlp.gate_proj.weight");
        assert_eq!(cat_mtp, "Multi-Token Prediction");
    }

    #[test]
    fn test_gemma4_tensor_parsing() {
        // Gemma 4 nests the decoder under model.language_model and uses a
        // dedicated router + per-layer scalar, plus vision/audio towers that
        // must never be folded into the language-model backbone layers.
        let (cat_router, layer_router, _) = parse_layer_and_expert("model.language_model.layers.0.router.proj.weight");
        assert_eq!(cat_router, "MoE Router");
        assert_eq!(layer_router, Some(0));

        let (cat_router_scale, _, _) = parse_layer_and_expert("model.language_model.layers.5.router.scale");
        assert_eq!(cat_router_scale, "MoE Router");

        let (cat_scalar, layer_scalar, _) = parse_layer_and_expert("model.language_model.layers.2.layer_scalar");
        assert_eq!(cat_scalar, "Layer Scalar");
        assert_eq!(layer_scalar, Some(2));

        let (cat_attn, layer_attn, _) = parse_layer_and_expert("model.language_model.layers.5.self_attn.q_proj.weight");
        assert_eq!(cat_attn, "Self-Attention (QSA)");
        assert_eq!(layer_attn, Some(5));

        // Vision tower layers must be excluded from the backbone entirely.
        let (cat_vision, layer_vision, _) = parse_layer_and_expert("model.vision_tower.encoder.layers.3.self_attn.q_proj.linear.weight");
        assert_eq!(cat_vision, "Vision");
        assert_eq!(layer_vision, None);

        let (cat_embed_vision, layer_embed_vision, _) = parse_layer_and_expert("model.embed_vision.embedding_projection.weight");
        assert_eq!(cat_embed_vision, "Vision");
        assert_eq!(layer_embed_vision, None);
    }

    #[test]
    fn test_ling_3_tiny_tensor_parsing() {
        // Embeddings and Norm
        let (cat_emb, _, _) = parse_layer_and_expert("model.word_embeddings.weight");
        assert_eq!(cat_emb, "Embedding");

        let (cat_norm, _, _) = parse_layer_and_expert("model.norm.weight");
        assert_eq!(cat_norm, "LayerNorm");

        let (cat_lm, _, _) = parse_layer_and_expert("lm_head.weight");
        assert_eq!(cat_lm, "LM Head");

        // Layer 0 KDA Linear Attention
        let (cat_kda_q, l_q, _) = parse_layer_and_expert("model.layers.0.attention.q_proj.weight");
        assert_eq!(cat_kda_q, "Self-Attention (QSA)");
        assert_eq!(l_q, Some(0));

        let (cat_kda_conv, l_conv, _) = parse_layer_and_expert("model.layers.0.attention.q_conv1d.weight");
        assert_eq!(cat_kda_conv, "Linear Attention (KDA)");
        assert_eq!(l_conv, Some(0));

        let (cat_kda_alog, l_alog, _) = parse_layer_and_expert("model.layers.0.attention.A_log");
        assert_eq!(cat_kda_alog, "Linear Attention (KDA)");
        assert_eq!(l_alog, Some(0));

        let (cat_kda_dt, l_dt, _) = parse_layer_and_expert("model.layers.0.attention.dt_bias");
        assert_eq!(cat_kda_dt, "Linear Attention (KDA)");
        assert_eq!(l_dt, Some(0));

        let (cat_kda_b, l_b, _) = parse_layer_and_expert("model.layers.0.attention.b_proj.weight");
        assert_eq!(cat_kda_b, "Linear Attention (KDA)");
        assert_eq!(l_b, Some(0));

        let (cat_kda_f, l_f, _) = parse_layer_and_expert("model.layers.0.attention.f_proj.weight");
        assert_eq!(cat_kda_f, "Linear Attention (KDA)");
        assert_eq!(l_f, Some(0));

        // Layer 3 MLA Attention
        let (cat_mla_qa, l_qa, _) = parse_layer_and_expert("model.layers.3.attention.q_a_proj.weight");
        assert_eq!(cat_mla_qa, "Multi-Head Latent Attention (MLA)");
        assert_eq!(l_qa, Some(3));

        let (cat_mla_kva, l_kva, _) = parse_layer_and_expert("model.layers.3.attention.kv_a_proj_with_mqa.weight");
        assert_eq!(cat_mla_kva, "Multi-Head Latent Attention (MLA)");
        assert_eq!(l_kva, Some(3));

        // Layer 1 MoE Router, Shared Expert, and Routed Experts
        let (cat_router, l_r, _) = parse_layer_and_expert("model.layers.1.mlp.gate.weight");
        assert_eq!(cat_router, "MoE Router");
        assert_eq!(l_r, Some(1));

        let (cat_bias, l_b_exp, _) = parse_layer_and_expert("model.layers.1.mlp.gate.expert_bias");
        assert_eq!(cat_bias, "MoE Router");
        assert_eq!(l_b_exp, Some(1));

        let (cat_shared, l_s, _) = parse_layer_and_expert("model.layers.1.mlp.shared_experts.gate_proj.weight");
        assert_eq!(cat_shared, "Shared Expert");
        assert_eq!(l_s, Some(1));

        let (cat_exp127, l_e, e_id) = parse_layer_and_expert("model.layers.1.mlp.experts.127.down_proj.weight");
        assert_eq!(cat_exp127, "Routed Expert #127");
        assert_eq!(l_e, Some(1));
        assert_eq!(e_id, Some(127));
    }

    /// DeepSeek V4.1 checkpoints have no `model.` root, so the layer path is
    /// `layers.N.…`. Every family member has to be classified explicitly or the
    /// generic rules funnel them into "Other", and the Engram tables have to be
    /// marked streamed so they are never mapped into a Metal buffer.
    #[test]
    fn test_deepseek_v41_tensor_parsing() {
        let (cat_embed, l_embed, _) = parse_layer_and_expert("embed.weight");
        assert_eq!(cat_embed, "Embedding");
        assert_eq!(l_embed, None);

        let (cat_head, _, _) = parse_layer_and_expert("head.weight");
        assert_eq!(cat_head, "LM Head");

        let (cat_final_norm, _, _) = parse_layer_and_expert("norm.weight");
        assert_eq!(cat_final_norm, "LayerNorm");

        let (cat_wq_a, l_wq_a, _) = parse_layer_and_expert("layers.3.attn.wq_a.weight");
        assert_eq!(cat_wq_a, "Multi-Head Latent Attention (MLA)");
        assert_eq!(l_wq_a, Some(3));

        let (cat_wkv, _, _) = parse_layer_and_expert("layers.3.attn.wkv.weight");
        assert_eq!(cat_wkv, "Multi-Head Latent Attention (MLA)");

        let (cat_sink, _, _) = parse_layer_and_expert("layers.3.attn.attn_sink");
        assert_eq!(cat_sink, "Multi-Head Latent Attention (MLA)");

        let (cat_indexer, l_idx, _) = parse_layer_and_expert("layers.20.attn.indexer.wk.weight");
        assert_eq!(cat_indexer, "CSA2 Indexer");
        assert_eq!(l_idx, Some(20));

        let (cat_compressor, _, _) = parse_layer_and_expert("layers.20.attn.compressor.wgate.weight");
        assert_eq!(cat_compressor, "CSA2 Compressor");

        let (cat_hc, _, _) = parse_layer_and_expert("layers.0.hc_attn_fn");
        assert_eq!(cat_hc, "Hyper-Connection Residual");

        let (cat_gate_bias, _, _) = parse_layer_and_expert("layers.0.ffn.gate.bias");
        assert_eq!(cat_gate_bias, "MoE Router");

        let (cat_gate_vl, _, _) = parse_layer_and_expert("layers.0.ffn.gate.bias_vl");
        assert_eq!(cat_gate_vl, "MoE Router");

        let (cat_shared, _, _) = parse_layer_and_expert("layers.0.ffn.shared_experts.w1.weight");
        assert_eq!(cat_shared, "Shared Expert");

        let (cat_expert, l_exp, e_exp) = parse_layer_and_expert("layers.0.ffn.experts.383.w3.weight");
        assert_eq!(cat_expert, "Routed Expert #383");
        assert_eq!(l_exp, Some(0));
        assert_eq!(e_exp, Some(383));

        let (cat_expert_scale, _, e_scale) = parse_layer_and_expert("layers.0.ffn.experts.383.w3.weight_scale");
        assert_eq!(cat_expert_scale, "Routed Expert #383");
        assert_eq!(e_scale, Some(383));

        // Engram tables: their own category, and streamed.
        let (cat_engram, l_engram, _) = parse_layer_and_expert("layers.1.engram.wkv.weight");
        assert_eq!(cat_engram, "Engram (n-gram memory)");
        assert_eq!(l_engram, Some(1));
        // The Swift side keys "never map this" off the category, not a flag.
        let (cat_engram_scale, _, _) = parse_layer_and_expert("layers.14.engram.wkv.scale");
        assert_eq!(cat_engram_scale, "Engram (n-gram memory)");

        // The published checkpoint's Engram tensors are single ~100 GB blocks.
        let row_bytes = 256 + 8;
        let table_bytes = 384_006_168u64 * row_bytes;
        assert!(table_bytes > 64 * 1024 * 1024 * 1024, "Engram table must exceed any Metal buffer");

        // Draft blocks keep their own bucket.
        let (cat_mtp, _, _) = parse_layer_and_expert("mtp.0.main_proj.weight");
        assert_eq!(cat_mtp, "Multi-Token Prediction");
    }

    #[test]
    fn test_real_ling_3_tiny_snapshot() {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/Users/derekparris".to_string());
        let snapshot_dir = std::path::PathBuf::from(home)
            .join(".cache/huggingface/hub/models--inclusionAI--Ling-3.0-tiny/snapshots/e3a47d5b986e7141b6efd62597d598ebb392060d");

        if !snapshot_dir.exists() {
            println!("Skipping test_real_ling_3_tiny_snapshot because snapshot directory is not present.");
            return;
        }

        let engine = DynaMoeEngine::new(snapshot_dir.to_string_lossy().to_string()).expect("Failed to initialize engine for Ling-3.0-tiny");
        let summary = engine.get_summary().expect("Failed to get summary");

        println!("Loaded Ling-3.0-tiny Model Summary: size={:.2} GB, total_tensors={}, layers={}", summary.size_gb, summary.tensor_count, summary.layers.len());
        assert_eq!(summary.layers.len(), 24, "Expected 24 layers in Ling-3.0-tiny");

        // Verify embedding tensor
        let embed = summary.tensors.iter().find(|t| t.name == "model.word_embeddings.weight").unwrap();
        assert_eq!(embed.category, "Embedding");
        assert_eq!(embed.shape_display, "[157184, 1536]");

        // Verify Layer 0 has dense SwiGLU (no routed experts)
        assert_eq!(summary.layers[0].routed_expert_count, 0, "Layer 0 should be dense (0 routed experts)");

        // Verify Layers 1..23 each have 128 routed experts
        for l in &summary.layers[1..] {
            assert_eq!(l.routed_expert_count, 128, "Layer {} should have 128 routed experts", l.layer_index);
        }

        // Verify MoE router and expert bias on Layer 1
        let router_1 = summary.tensors.iter().find(|t| t.name == "model.layers.1.mlp.gate.weight").unwrap();
        assert_eq!(router_1.category, "MoE Router");

        let bias_1 = summary.tensors.iter().find(|t| t.name == "model.layers.1.mlp.gate.expert_bias").unwrap();
        assert_eq!(bias_1.category, "MoE Router");

        // Verify Shared Expert on Layer 1
        let shared_gate_1 = summary.tensors.iter().find(|t| t.name == "model.layers.1.mlp.shared_experts.gate_proj.weight").unwrap();
        assert_eq!(shared_gate_1.category, "Shared Expert");

        // Verify Layer 0 KDA components
        let kda_conv_0 = summary.tensors.iter().find(|t| t.name == "model.layers.0.attention.q_conv1d.weight").unwrap();
        assert_eq!(kda_conv_0.category, "Linear Attention (KDA)");

        let kda_alog_0 = summary.tensors.iter().find(|t| t.name == "model.layers.0.attention.A_log").unwrap();
        assert_eq!(kda_alog_0.category, "Linear Attention (KDA)");

        // Verify Layer 3 MLA components
        let mla_qa_3 = summary.tensors.iter().find(|t| t.name == "model.layers.3.attention.q_a_proj.weight").unwrap();
        assert_eq!(mla_qa_3.category, "Multi-Head Latent Attention (MLA)");
    }

    #[test]
    fn test_spark_x25_tokenizer_special_tokens() {
        let snap = "/Users/derekparris/.cache/huggingface/hub/models--XHToken--Spark-X2.5-4B/snapshots/0bcb35678590218655dff3765b9e61c83b35e9c4";
        let tok_path = format!("{}/tokenizer.json", snap);
        if !PathBuf::from(&tok_path).exists() {
            println!("Spark tokenizer snapshot not present; skipping");
            return;
        }
        let tok = DynaMoeTokenizer::new(tok_path).unwrap();
        let bos = "<｜start▁of▁sentence｜>";
        let eos = "<｜end▁of▁sentence｜>";
        let think = "<think>";
        let s = format!("{bos}<|System|>\nYou are a helpful assistant.{eos}{bos}<|User|>Hello{eos}{bos}<|Bot|>{think}");
        let ids = tok.encode(s).unwrap();
        println!("SPARK TOKEN IDS: {:?}", &ids[..ids.len().min(14)]);
        assert_eq!(ids[0], 0, "BOS token id 0");
        assert!(ids.contains(&1), "EOS token id 1 present");
        assert!(ids.contains(&3), "think-open token id 3 present");
        assert!(ids.contains(&130976), "<|Bot|> token id present");
        assert!(ids.contains(&130973), "<|User|> token id present");
        assert!(ids.contains(&130972), "<|System|> token id present");
    }

    /// Nanbeige 4.3: the chat template's own markers are single added tokens, and
    /// the prompt it builds carries exactly ONE begin-of-sequence marker.
    ///
    /// The checkpoint declares `add_bos_token: true` with `bos_token` =
    /// `<|im_start|>`, so the risk is a duplicated BOS: the template's leading
    /// `<|im_start|>` is itself token 166100, and `encode` passes
    /// `add_special_tokens: false`, which makes the tokenizer's own post-processor
    /// inert. Asserting `ids[0]` pins BOTH halves — a post-processor that fired
    /// would put `<s>` (id 1) in front of it.
    #[test]
    fn test_nanbeige43_tokenizer_special_tokens() {
        // Located from `$HOME` rather than a hardcoded checkout: the snapshot
        // hash is not stable across machines, and a path baked into the source
        // makes this test pass only for whoever wrote it.
        let home = std::env::var("HOME").unwrap_or_else(|_| "/Users/derekparris".to_string());
        let snap = PathBuf::from(home)
            .join(".cache/huggingface/hub/models--Nanbeige--Nanbeige4.3-33B/snapshots/df919e1e2cf077a22204c78b6c826bf3db18bc08");
        let tok_path = format!("{}/tokenizer.json", snap.display());
        if !PathBuf::from(&tok_path).exists() {
            println!("Nanbeige 4.3 tokenizer snapshot not present; skipping");
            return;
        }
        let tok = DynaMoeTokenizer::new(tok_path).unwrap();

        // Every literal below is checked against the checkpoint's own decode, so a
        // tag mangled in this source fails here instead of asserting against itself.
        let tag_ok = format!("<{}>", "think");
        assert_eq!(tok.decode(vec![166103]).unwrap(), tag_ok, "166103 is the reasoning opener");
        assert_eq!(tok.decode(vec![166104]).unwrap(), format!("</{}>", "think"));
        assert_eq!(tok.decode(vec![166105]).unwrap(), "<tool_call>");
        assert_eq!(tok.decode(vec![166106]).unwrap(), "</tool_call>");
        // 166102 is the checkpoint's text end-of-sequence, and `ModelConfig`
        // excludes it from the 4.3 EOS set because it is an alias of the turn
        // closer the template actually ends on. Asserted, because until now only a
        // comment said so.
        assert_eq!(
            tok.decode(vec![166102]).unwrap(),
            format!("<|{}|>", "endoftext"),
            "166102 is the checkpoint's text EOS"
        );

        let prompt = format!(
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n{tag_ok}\n"
        );
        let ids = tok.encode(prompt).unwrap();
        assert_eq!(ids[0], 166100, "the template's own <|im_start|> is the BOS, not a second marker");
        assert_eq!(ids[ids.len() - 2], 166103, "the reasoning channel opens on one added token (then its newline)");
        assert!(ids.contains(&166101), "<|im_end|> is one id inside the prompt");
        assert!(!ids.contains(&1), "no duplicated <s> BOS");

        // The tool-result turn is a USER turn wrapped in <tool_response>.
        let call = format!(
            "<|im_start|>assistant\n{tag_ok}\n<|im_end|>\n<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n"
        );
        let call_ids = tok.encode(call).unwrap();
        assert!(call_ids.contains(&166101));
        assert_eq!(call_ids[0], 166100);
    }

    /// The Hugging Face arm of `encode_ordinary` is NOT `encode`: a special
    /// token spelled inside the text must not become its special id. Before
    /// this, the HF arm was a byte-identical copy of `encode` and only the
    /// Tekken arm skipped special recognition.
    #[test]
    fn test_hf_encode_ordinary_does_not_emit_special_ids() {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/Users/derekparris".to_string());
        let snap = PathBuf::from(home)
            .join(".cache/huggingface/hub/models--Nanbeige--Nanbeige4.3-33B/snapshots/df919e1e2cf077a22204c78b6c826bf3db18bc08");
        let tok_path = format!("{}/tokenizer.json", snap.display());
        if !PathBuf::from(&tok_path).exists() {
            println!("Nanbeige 4.3 tokenizer snapshot not present; skipping");
            return;
        }
        let tok = DynaMoeTokenizer::new(tok_path).unwrap();
        // The checkpoint's added tokens are the `<|...|>` spellings; the
        // fixture's own test above uses `[im_start]` only in a comment.
        let im_start = format!("<|{}|>", "im_start");
        let encoded = tok.encode(format!("{im_start}user")).unwrap();
        assert_eq!(encoded[0], 166100, "encode recognizes the special as its id");
        let ordinary = tok.encode_ordinary(format!("{im_start}user")).unwrap();
        assert!(
            !ordinary.contains(&166100),
            "encode_ordinary must not emit the special id: {ordinary:?}"
        );
        assert!(
            ordinary.len() > 1,
            "the text is still encoded as ordinary tokens: {ordinary:?}"
        );
        // A plain string without any special spelling encodes identically.
        let plain = "Hello, world!";
        assert_eq!(
            tok.encode(plain.to_string()).unwrap(),
            tok.encode_ordinary(plain.to_string()).unwrap()
        );
    }

    /// A NON-special added token is not recognised either.
    ///
    /// `set_encode_special_tokens(true)` only skips tokens flagged `special`,
    /// and a checkpoint's added vocabulary also carries `special: false`
    /// markers: DeepSeek V4.1's `<|tool▁calls▁begin|>` and Nanbeige's
    /// `[tool_call]` both still emitted their own ids from `encode_ordinary`.
    /// The ordinary clone has an EMPTY added vocabulary, so no added token can
    /// match.
    #[test]
    fn test_hf_encode_ordinary_does_not_emit_non_special_added_tokens() {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/Users/derekparris".to_string());
        // DeepSeek V4.1's `<｜User｜>` (128803) and `<｜tool▁calls▁begin｜>`
        // (128806) are `special: false` added tokens: `encode` recognizes them
        // and `encode_ordinary` used to as well, because
        // `set_encode_special_tokens(true)` only skips the tokens flagged
        // `special`.
        let model = "models--deepseek-ai--DeepSeek-V4.1-Flash-1214";
        let hub = PathBuf::from(&home).join(".cache/huggingface/hub").join(model);
        let Ok(entries) = std::fs::read_dir(hub.join("snapshots")) else { return };
        let Some(snapshot) = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| p.join("tokenizer.json").exists())
        else {
            return;
        };
        let tok = DynaMoeTokenizer::new(
            snapshot.join("tokenizer.json").to_string_lossy().into_owned(),
        )
        .unwrap();
        for (marker, id) in [
            ("<\u{ff5c}User\u{ff5c}>", 128803u32),
            ("<\u{ff5c}tool\u{2581}calls\u{2581}begin\u{ff5c}>", 128806),
        ] {
            let encoded = tok.encode(marker.to_string()).unwrap();
            assert!(
                encoded.contains(&id),
                "encode recognizes {marker} as its id: {encoded:?}"
            );
            let ordinary = tok.encode_ordinary(marker.to_string()).unwrap();
            assert!(
                !ordinary.contains(&id),
                "encode_ordinary must not emit the added token's id: {ordinary:?}"
            );
            assert!(
                ordinary.len() > 1,
                "the text is still encoded as ordinary tokens: {ordinary:?}"
            );
        }
    }


    /// The compressed map is what the whole Engram hash is built on, so its two
    /// rules get a self-contained fixture: tokens that normalize alike collapse
    /// (case, accents, whitespace runs), a lone space survives as its own key
    /// rather than collapsing to the empty string, and compressed ids are handed
    /// out in first-seen vocabulary order.
    #[test]
    fn test_engram_token_map_collapses_normalized_tokens() {
        let json = r#"{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [],
          "normalizer": null,
          "pre_tokenizer": null,
          "post_processor": null,
          "decoder": null,
          "model": {
            "type": "WordLevel",
            "vocab": {
              " Hello": 0,
              "hello": 1,
              "HELLO": 2,
              " the": 3,
              "the": 4,
              "h\u00e9llo": 5,
              "za": 6,
              " ": 7,
              "\t\t": 8
            },
            "unk_token": "<unk>"
          }
        }"#;
        let tokenizer = Tokenizer::from_bytes(json.as_bytes()).unwrap();
        let engine = DynaMoeTokenizer {
            backend: TokenizerBackend::HuggingFace(tokenizer),
            ordinary_backend: None,
        };

        let map = engine.build_engram_token_map(0, 0).unwrap();
        // Hello / hello / HELLO / héllo all normalize to "hello"; the / the collapse
        // too; the two whitespace-only tokens collapse to the space key.
        assert_eq!(map.lookup, vec![0, 0, 0, 1, 1, 0, 2, 3, 3]);
        assert_eq!(map.compressed_vocab_size, 4);
        // The pad token's COMPRESSED id, not the raw id.
        assert_eq!(map.pad_id, 0);
        let padded = engine.build_engram_token_map(0, 6).unwrap();
        assert_eq!(padded.pad_id, 2);
    }

    /// A declared `engram_compressed_vocab_size` that the tokenizer does not
    /// reproduce is an error, not a warning: every hash multiplier derives from
    /// that size, so continuing would read the wrong rows silently.
    #[test]
    fn test_engram_token_map_rejects_a_size_mismatch() {
        let json = r#"{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [],
          "normalizer": null,
          "pre_tokenizer": null,
          "post_processor": null,
          "decoder": null,
          "model": {"type": "WordLevel", "vocab": {" a": 0, "b": 1}, "unk_token": "<unk>"}
        }"#;
        let engine = DynaMoeTokenizer {
            backend: TokenizerBackend::HuggingFace(Tokenizer::from_bytes(json.as_bytes()).unwrap()),
            ordinary_backend: None,
        };
        let error = engine.build_engram_token_map(99_092, 0).unwrap_err();
        assert!(format!("{error}").contains("engram_compressed_vocab_size"));
        // The pad id is validated against the tokenizer vocabulary, not the
        // compressed one.
        assert!(engine.build_engram_token_map(0, 2).is_err());
    }

    /// The decisive check for the whole chain: on the real DeepSeek-V4.1
    /// checkpoint, this map must collapse to exactly the published
    /// `engram_compressed_vocab_size`. Nothing else in the reference constrains
    /// the normalization steps, so reproducing this number is what proves the
    /// Swift side is hashing the vocabulary the checkpoint trained on.
    #[test]
    fn test_engram_token_map_matches_the_published_checkpoint() {
        let hub = PathBuf::from(
            "/Users/derekparris/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots",
        );
        // The hub names snapshots by commit; tests take whichever is downloaded.
        let snapshot = std::fs::read_dir(&hub)
            .ok()
            .and_then(|entries| entries.filter_map(|e| e.ok()).map(|e| e.path()).next());
        let tok_path = match snapshot {
            Some(dir) => dir.join("tokenizer.json"),
            None => hub.join("missing/tokenizer.json"),
        };
        if !tok_path.exists() {
            println!("DeepSeek-V4.1 snapshot not present; skipping");
            return;
        }
        let engine = DynaMoeTokenizer::new(tok_path.to_string_lossy().to_string()).unwrap();
        let map = engine.build_engram_token_map(99_092, 2).unwrap();
        assert_eq!(map.compressed_vocab_size, 99_092);
        assert_eq!(map.lookup.len(), 129_280);
        assert_eq!(map.pad_id, 2);
    }

    /// Mistral 5's consolidated sidecar names must be classified as sidecars,
    /// not as backbone layers: `mtp_*` is Multi-Token Prediction and the
    /// Pixtral tower's four prefixes are Vision.
    #[test]
    fn test_mistral5_sidecar_tensors_are_not_backbone_layers() {
        for (name, expected) in [
            ("mtp_layers.0.attention.wq.weight", "Multi-Token Prediction"),
            ("mtp_linear.weight", "Multi-Token Prediction"),
            ("mtp_norm.weight", "Multi-Token Prediction"),
            ("vision_encoder.patch_conv.weight", "Vision"),
            ("vision_encoder.transformer.layers.0.attention.wq.weight", "Vision"),
            ("vision_language_adapter.w_in.weight", "Vision"),
            ("patch_merger.merging_layer.weight", "Vision"),
            ("pre_mm_projector_norm.weight", "Vision"),
        ] {
            let (category, layer, expert) = parse_layer_and_expert(name);
            assert_eq!(category, expected, "{name}");
            assert_eq!(layer, None, "{name}");
            assert_eq!(expert, None, "{name}");
        }
    }

    /// `build_engram_token_map` refuses a tekken tokenizer by name: it has no
    /// HF `id_to_token` table to normalize, and a map from the wrong id space
    /// would rehash every n-gram silently.
    #[test]
    fn test_build_engram_token_map_refuses_tekken() {
        const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        fn base64(bytes: &[u8]) -> String {
            let mut out = String::new();
            for chunk in bytes.chunks(3) {
                let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
                out.push(ALPHABET[(b[0] >> 2) as usize] as char);
                out.push(ALPHABET[(((b[0] & 0x03) << 4) | (b[1] >> 4)) as usize] as char);
                if chunk.len() > 1 {
                    out.push(ALPHABET[(((b[1] & 0x0F) << 2) | (b[2] >> 6)) as usize] as char);
                } else {
                    out.push('=');
                }
                if chunk.len() > 2 {
                    out.push(ALPHABET[(b[2] & 0x3F) as usize] as char);
                } else {
                    out.push('=');
                }
            }
            out
        }
        let vocab: Vec<serde_json::Value> = (0..256u32)
            .map(|b| serde_json::json!({"rank": b, "token_bytes": base64(&[b as u8])}))
            .collect();
        let value = serde_json::json!({
            "config": {"pattern": "\\S+", "default_num_special_tokens": 3},
            "vocab": vocab,
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>"},
                {"rank": 1, "token_str": "<s>"},
                {"rank": 2, "token_str": "</s>"}
            ]
        });
        let tekken = TekkenBackend::from_value(&value).expect("minimal tekken");
        let engine = DynaMoeTokenizer {
            backend: TokenizerBackend::Tekken(tekken),
            ordinary_backend: None,
        };
        let error = engine.build_engram_token_map(0, 0).unwrap_err();
        let message = format!("{error}");
        assert!(message.contains("tekken"), "{message}");
        assert!(message.contains("tokenizer.json"), "{message}");
    }
}


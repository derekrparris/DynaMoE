//! Mistral's Tekken tokenizer (v15), as shipped in `tekken.json`.
//!
//! Tekken is a byte-level BPE with a tiktoken-style pre-tokenizer regex and a
//! vocabulary whose regular ids are OFFSET by the special-token count: rank 0
//! of the regular table is id 1000, not id 0. That offset is the single
//! easiest thing to get wrong here, and getting it wrong produces a token
//! stream that is off by exactly 1000 everywhere -- text that looks like
//! garbage rather than an error, which is why `encode`/`decode` are pinned
//! against mistral-common's own output in the tests below.
//!
//! The pre-tokenizer pattern uses a lookahead (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`),
//! which the `regex` crate cannot express, so the split runs on `fancy-regex`.
//! Everything else is plain byte-pair merging over the rank table.
//!
//! Special tokens are matched in the INPUT text, the way a Hugging Face
//! tokenizer's added-token vocabulary matches them: `[INST]` in a prompt
//! string becomes its own id rather than five regular tokens. mistral-common
//! inserts specials explicitly instead, but DynaMoE's whole prompt pipeline
//! (chat, server, agent) hands the engine a rendered STRING and tokenizes it,
//! so the string form has to round-trip.

use crate::EngineError;
use std::collections::HashMap;

/// The largest special-token block this parser will allocate for.
///
/// The published file declares 1,000. The cap exists because
/// `default_num_special_tokens` is a number in a downloaded file that sizes a
/// `Vec<String>` before anything else validates it: 1,000,000,000 is a ~24 GB
/// allocation and a process abort rather than an error.
pub const MAX_SPECIAL_TOKENS: u32 = 1_000_000;

/// The pre-tokenizer split, one piece at a time.
pub struct TekkenBackend {
    /// Regular token bytes by rank (index == rank).
    id_to_bytes: Vec<Vec<u8>>,
    /// Regular token bytes -> rank.
    ranks: HashMap<Vec<u8>, u32>,
    /// Special token strings by id (index == id).
    specials: Vec<String>,
    /// Every special token string -> id, including the `<SPECIAL_n>` placeholders.
    special_ids: HashMap<String, u32>,
    /// The pre-tokenizer pattern.
    pattern: fancy_regex::Regex,
    /// The pre-tokenizer pattern with the digit-run arms replaced by one
    /// greedy `\p{N}+`, or None when the file's pattern does not carry the
    /// known slow arms.
    ///
    /// `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))` is a lookahead `fancy-regex`
    /// evaluates by backtracking: for a run of L digits it tries the lookahead
    /// at every position, each attempt walking the rest of the run, which is
    /// O(L^2) -- 50,000 digits measured 2.6 s in release. No other arm of the
    /// pattern can match a digit (`\p{N}` is excluded from every negated
    /// class), so a maximal digit run is consumed by the digit arms alone and
    /// can be matched in one greedy step and split by the rule afterwards.
    digit_run_pattern: Option<fancy_regex::Regex>,
    /// One alternation over every scannable special name, longest first.
    ///
    /// `encode` used to run `rest.find(name)` for all ~30 specials on EVERY
    /// iteration, which is quadratic in the number of markers: ~1.5 s for
    /// 2,000 markers in 164 KB. One regex pass is linear. Alternation is
    /// leftmost-first, so sorting the names longest-first reproduces the old
    /// rule exactly (leftmost match, longest at that position).
    scan_regex: Option<fancy_regex::Regex>,
    /// Special-token count; regular ids are offset by this.
    n_special: u32,
    bos_id: u32,
    eos_id: u32,
}

impl TekkenBackend {
    pub fn from_file(path: &str) -> Result<Self, EngineError> {
        let text = std::fs::read_to_string(path).map_err(|e| EngineError::TokenizerError {
            details: format!("cannot read tekken file '{}': {}", path, e),
        })?;
        let root: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
            EngineError::TokenizerError {
                details: format!("tekken file '{}' is not JSON: {}", path, e),
            }
        })?;
        Self::from_value(&root)
    }

    pub fn from_value(root: &serde_json::Value) -> Result<Self, EngineError> {
        let err = |msg: String| EngineError::TokenizerError { details: msg };

        let config = root
            .get("config")
            .ok_or_else(|| err("tekken.json has no 'config'".to_string()))?;
        let pattern_str = config
            .get("pattern")
            .and_then(|v| v.as_str())
            .ok_or_else(|| err("tekken.json config has no 'pattern'".to_string()))?;
        // Every scalar below is a number in a downloaded file, so each one is
        // converted with `try_from`: an `as u32` truncates, and a file that
        // says 2^32 + 1000 would otherwise load with a 1000-token special
        // block. `default_num_special_tokens` also sizes a `Vec<String>` --
        // one billion is a ~24 GB allocation and an abort, not an error --
        // so it is bounded to what a special-token block can plausibly be.
        let n_special_u64 = config
            .get("default_num_special_tokens")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| err("tekken.json config has no 'default_num_special_tokens'".to_string()))?;
        let n_special = u32::try_from(n_special_u64).map_err(|_| {
            err(format!(
                "tekken.json default_num_special_tokens {} does not fit a u32",
                n_special_u64
            ))
        })?;
        if n_special == 0 || n_special > MAX_SPECIAL_TOKENS {
            return Err(err(format!(
                "tekken.json default_num_special_tokens {} is outside 1..={}",
                n_special, MAX_SPECIAL_TOKENS
            )));
        }

        let vocab = root
            .get("vocab")
            .and_then(|v| v.as_array())
            .ok_or_else(|| err("tekken.json has no 'vocab'".to_string()))?;
        if vocab.is_empty() {
            return Err(err("tekken.json 'vocab' is empty".to_string()));
        }
        let mut id_to_bytes: Vec<Vec<u8>> = Vec::with_capacity(vocab.len());
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab.len() * 2);
        for (index, entry) in vocab.iter().enumerate() {
            let rank_u64 = entry
                .get("rank")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| err(format!("tekken vocab entry {} has no 'rank'", index)))?;
            let rank = u32::try_from(rank_u64).map_err(|_| {
                err(format!(
                    "tekken vocab entry {} declares rank {}, which does not fit a u32",
                    index, rank_u64
                ))
            })?;
            if rank as usize != index {
                return Err(err(format!(
                    "tekken vocab entry {} declares rank {}; ranks must be dense and in order",
                    index, rank
                )));
            }
            let encoded = entry
                .get("token_bytes")
                .and_then(|v| v.as_str())
                .ok_or_else(|| err(format!("tekken vocab entry {} has no 'token_bytes'", index)))?;
            let bytes = decode_base64(encoded).map_err(|e| {
                err(format!("tekken vocab entry {} has bad base64: {}", index, e))
            })?;
            if index < 256 && bytes != vec![index as u8] {
                return Err(err(format!(
                    "tekken vocab entry {} must be the single byte {:#04x}, got {:?}",
                    index, index, bytes
                )));
            }
            if ranks.insert(bytes.clone(), rank).is_some() {
                return Err(err(format!(
                    "tekken vocab entry {} duplicates an earlier byte sequence",
                    index
                )));
            }
            id_to_bytes.push(bytes);
        }

        // The 256 single-byte entries are the FALLBACK every merge-less piece
        // ends at: `encode_piece` pushes `bytes[start] as u32 + n_special` for a
        // byte no rank covers. A vocab with fewer than 256 entries therefore
        // encodes `"A"` to an id past `vocab_size` -- a 1-entry vocab loaded
        // clean and emitted out-of-vocabulary ids. Fail closed.
        if id_to_bytes.len() < 256 {
            return Err(err(format!(
                "tekken.json 'vocab' has {} entries; the 256 single-byte entries are required",
                id_to_bytes.len()
            )));
        }
        let vocab_len = u32::try_from(vocab.len()).map_err(|_| {
            err(format!("tekken.json 'vocab' has {} entries, which does not fit a u32", vocab.len()))
        })?;
        let total_vocab = n_special.checked_add(vocab_len).ok_or_else(|| {
            err(format!(
                "tekken.json vocab size {} + {} special tokens overflows a u32",
                vocab_len, n_special
            ))
        })?;
        if total_vocab == 0 {
            return Err(err("tekken.json has an empty vocabulary".to_string()));
        }

        let special_entries = root
            .get("special_tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| err("tekken.json has no 'special_tokens'".to_string()))?;
        let mut specials: Vec<String> = vec![String::new(); n_special as usize];
        let mut special_ids: HashMap<String, u32> = HashMap::new();
        let mut filled = 0usize;
        for entry in special_entries {
            let rank_u64 = entry
                .get("rank")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| err("tekken special token has no 'rank'".to_string()))?;
            let rank = u32::try_from(rank_u64).map_err(|_| {
                err(format!(
                    "tekken special token rank {} does not fit a u32",
                    rank_u64
                ))
            })?;
            let token = entry
                .get("token_str")
                .and_then(|v| v.as_str())
                .ok_or_else(|| err("tekken special token has no 'token_str'".to_string()))?;
            // An EMPTY special name is not a marker: `scan_specials` would
            // keep it, and `rest.find("")` is always `Some(0)` with length 0,
            // so `encode` would never advance.
            if token.is_empty() {
                return Err(err(format!(
                    "tekken special token at rank {} has an empty 'token_str'",
                    rank
                )));
            }
            if rank >= n_special {
                return Err(err(format!(
                    "tekken special token '{}' has rank {} outside the {}-token special block",
                    token, rank, n_special
                )));
            }
            if special_ids.contains_key(token) {
                return Err(err(format!(
                    "tekken special token '{}' is defined more than once (rank {})",
                    token, rank
                )));
            }
            if !specials[rank as usize].is_empty() {
                return Err(err(format!(
                    "tekken special token rank {} is defined more than once ('{}' and '{}')",
                    rank, specials[rank as usize], token
                )));
            }
            specials[rank as usize] = token.to_string();
            special_ids.insert(token.to_string(), rank);
            filled += 1;
        }
        if filled != n_special as usize {
            return Err(err(format!(
                "tekken.json declares {} special tokens but defines {}",
                n_special, filled
            )));
        }

        // Every special name is scanned, the `<SPECIAL_n>` placeholders
        // included: `decode` emits a placeholder's own name for its id, so
        // excluding them broke the round trip the tokenizer promises
        // (`encode(decode([20])) != [20]`). One alternation over all of them is
        // still a single linear regex pass; the old "quadratic" cost was from
        // running `find` per name per iteration, which this replaced.
        let mut scan_specials: Vec<(String, u32)> = special_ids
            .iter()
            .map(|(name, id)| (name.clone(), *id))
            .collect();
        // Longest first so `[/INST]` wins over a shorter special that is a
        // prefix of it, and ties break by id so the order is deterministic.
        scan_specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        let pattern = fancy_regex::Regex::new(pattern_str).map_err(|e| {
            err(format!("tekken pre-tokenizer pattern is invalid: {}", e))
        })?;

        // The digit-run fast path: only when the file's pattern carries the
        // exact slow arms, so a different pattern keeps its own semantics.
        let slow_digit_arms = "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}";
        let digit_run_pattern = if pattern_str.contains(slow_digit_arms) {
            let fast = pattern_str.replace(slow_digit_arms, "\\p{N}+");
            Some(fancy_regex::Regex::new(&fast).map_err(|e| {
                err(format!("tekken fast pre-tokenizer pattern is invalid: {}", e))
            })?)
        } else {
            None
        };

        let scan_regex = if scan_specials.is_empty() {
            None
        } else {
            let alternation = scan_specials
                .iter()
                .map(|(name, _)| escape_regex_literal(name))
                .collect::<Vec<_>>()
                .join("|");
            Some(fancy_regex::Regex::new(&alternation).map_err(|e| {
                err(format!("tekken special-token scan pattern is invalid: {}", e))
            })?)
        };

        // `bos_id`/`eos_id` are REQUIRED rather than defaulted: a file that
        // renames or drops `<s>`/`</s>` must be refused by name, not silently
        // run with a hardcoded 1/2 that would stop on whatever token those ids
        // happen to be (the Swift side reads these as the turn's stop ids).
        let bos_id = *special_ids.get("<s>").ok_or_else(|| {
            err("tekken.json has no '<s>' special token".to_string())
        })?;
        let eos_id = *special_ids.get("</s>").ok_or_else(|| {
            err("tekken.json has no '</s>' special token".to_string())
        })?;

        Ok(Self {
            id_to_bytes,
            ranks,
            specials,
            special_ids,
            pattern,
            digit_run_pattern,
            scan_regex,
            n_special,
            bos_id,
            eos_id,
        })
    }

    pub fn n_special(&self) -> u32 {
        self.n_special
    }

    pub fn vocab_size(&self) -> u32 {
        // `n_special + vocab.len()` is validated at load (below), so this
        // cannot overflow; saturating keeps a future caller from trapping.
        self.n_special.saturating_add(u32::try_from(self.id_to_bytes.len()).unwrap_or(u32::MAX))
    }

    pub fn bos_id(&self) -> u32 {
        self.bos_id
    }

    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.special_ids.get(name).copied()
    }

    pub fn special_name(&self, id: u32) -> Option<&str> {
        if id < self.n_special {
            Some(self.specials[id as usize].as_str())
        } else {
            None
        }
    }

    pub fn is_special(&self, id: u32) -> bool {
        id < self.n_special
    }

    /// Encodes text with special-token recognition, the way a Hugging Face
    /// tokenizer's added-token vocabulary behaves.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        let mut out: Vec<u32> = Vec::new();
        let Some(regex) = &self.scan_regex else {
            self.encode_ordinary(text, &mut out)?;
            return Ok(out);
        };
        let mut cursor = 0usize;
        for matched in regex.find_iter(text) {
            let m = matched.map_err(|e| EngineError::TokenizerError {
                details: format!("tekken special-token scan failed: {}", e),
            })?;
            if m.start() > cursor {
                self.encode_ordinary(&text[cursor..m.start()], &mut out)?;
            }
            let name = m.as_str();
            let id = self.special_ids.get(name).copied().ok_or_else(|| {
                EngineError::TokenizerError {
                    details: format!("tekken scan matched an unknown special '{}'", name),
                }
            })?;
            out.push(id);
            cursor = m.end();
        }
        if cursor < text.len() {
            self.encode_ordinary(&text[cursor..], &mut out)?;
        }
        Ok(out)
    }

    /// Encodes text with NO special-token recognition: every character is
    /// regular vocabulary. This is what a user's message content must use, so
    /// a message that literally contains `[INST]` cannot forge a turn boundary.
    pub fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) -> Result<(), EngineError> {
        let mut cursor = 0usize;
        let fast = self.digit_run_pattern.as_ref();
        let pattern = fast.unwrap_or(&self.pattern);
        for matched in pattern.find_iter(text) {
            let m = matched.map_err(|e| EngineError::TokenizerError {
                details: format!("tekken pre-tokenizer failed: {}", e),
            })?;
            if m.start() > cursor {
                // A gap the pattern did not cover. tiktoken would have
                // asserted; encoding the gap as its own piece is the same
                // answer for every pattern that covers its input, and a
                // defined one for a pattern that does not.
                self.encode_piece(&text.as_bytes()[cursor..m.start()], out);
            }
            if fast.is_some() && is_digit_run(m.as_str()) {
                // The fast pattern matched the whole run in one step; split it
                // the way the two digit arms did: groups of three from the
                // RIGHT, the leftmost group being `L % 3` (or 3) digits.
                let bytes = m.as_str().as_bytes();
                let boundaries = digit_run_boundaries(m.as_str());
                let mut start = 0usize;
                for end in boundaries {
                    self.encode_piece(&bytes[start..end], out);
                    start = end;
                }
            } else {
                self.encode_piece(m.as_str().as_bytes(), out);
            }
            cursor = m.end();
        }
        if cursor < text.len() {
            self.encode_piece(&text.as_bytes()[cursor..], out);
        }
        Ok(())
    }

    /// One pre-tokenized piece through the byte-pair merge.
    ///
    /// Each byte starts as its own part; the lowest-ranked adjacent merge wins,
    /// repeatedly, which is tiktoken's `_byte_pair_merge`. The rule is
    /// unchanged -- the same merge order, the same tie-break (lowest rank, then
    /// lowest position) -- but the implementation is a heap over a linked list
    /// rather than a full rescan plus a `Vec::remove` per merge.
    ///
    /// The rescan was O(L^2) per piece and the `remove` an O(L) memmove on top
    /// of it: a contiguous CJK or Thai run is ONE piece, and it measured ~450 ms
    /// for 4,000 characters and ~7 s for 16,000. This is O(L log L).
    fn encode_piece(&self, bytes: &[u8], out: &mut Vec<u32>) {
        let n = bytes.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            let rank = self.ranks.get(bytes).copied().unwrap_or(bytes[0] as u32);
            out.push(rank + self.n_special);
            return;
        }
        // A part is identified by its start index. `end[i]` is where the part
        // starting at `i` ends, `next[i]` the start of its right neighbour (`n`
        // when there is none), `prev[i]` its left neighbour (`usize::MAX` when
        // there is none).
        let mut end: Vec<usize> = (1..=n).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut alive: Vec<bool> = vec![true; n];
        // (rank, start of the left part). `Reverse` so the smallest pops first:
        // lowest rank, then lowest position -- the old tie-break.
        let mut heap: std::collections::BinaryHeap<
            std::cmp::Reverse<(u32, usize)>,
        > = std::collections::BinaryHeap::new();
        for i in 0..n {
            let j = next[i];
            if j < n {
                if let Some(&rank) = self.ranks.get(&bytes[i..end[j]]) {
                    heap.push(std::cmp::Reverse((rank, i)));
                }
            }
        }
        while let Some(std::cmp::Reverse((rank, i))) = heap.pop() {
            if !alive[i] {
                continue;
            }
            let j = next[i];
            if j >= n || !alive[j] || end[i] != j {
                continue;
            }
            // The pair may have changed since this entry was pushed.
            if self.ranks.get(&bytes[i..end[j]]) != Some(&rank) {
                continue;
            }
            // Merge part j into part i.
            end[i] = end[j];
            next[i] = next[j];
            alive[j] = false;
            if next[j] < n {
                prev[next[j]] = i;
            }
            if prev[i] != usize::MAX {
                let p = prev[i];
                if let Some(&r) = self.ranks.get(&bytes[p..end[i]]) {
                    heap.push(std::cmp::Reverse((r, p)));
                }
            }
            if next[i] < n {
                if let Some(&r) = self.ranks.get(&bytes[i..end[next[i]]]) {
                    heap.push(std::cmp::Reverse((r, i)));
                }
            }
        }
        let mut i = 0usize;
        loop {
            let rank = self
                .ranks
                .get(&bytes[i..end[i]])
                .copied()
                .unwrap_or(bytes[i] as u32);
            out.push(rank + self.n_special);
            if next[i] >= n {
                break;
            }
            i = next[i];
        }
    }

    /// Decodes ids to text. Special tokens are KEPT: `[THINK]`/`[/THINK]` and
    /// `[TOOL_CALLS]` are how the model marks its own output, and a decoder
    /// that dropped them would hide the very markers the reply splitter and
    /// the tool dialect read. The turn loop drops a trailing EOS before it
    /// decodes, so `</s>` never reaches the text.
    pub fn decode(&self, ids: &[u32]) -> Result<String, EngineError> {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id < self.n_special {
                bytes.extend_from_slice(self.specials[id as usize].as_bytes());
            } else {
                let rank = (id - self.n_special) as usize;
                match self.id_to_bytes.get(rank) {
                    Some(token) => bytes.extend_from_slice(token),
                    None => {
                        return Err(EngineError::TokenizerError {
                            details: format!(
                                "token id {} is outside the vocabulary ({} tokens)",
                                id,
                                self.vocab_size()
                            ),
                        })
                    }
                }
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Whether `text` is a maximal run of `\p{N}` characters, using the SAME
/// Unicode class the pre-tokenizer pattern matches with.
///
/// `char::is_numeric` is Rust's Unicode version of the number categories, which
/// disagrees with the `regex` crate's `\p{N}` table on 13 code points today
/// (U+11DE0..=U+11DE9 and U+16FF4..=U+16FF6: newer Unicode, so std calls them
/// numeric while the pattern does not). Asking the pattern's own class through
/// `fancy-regex` for non-ASCII text keeps the fast path's digit arms exactly
/// the set the slow arms matched.
fn is_digit_run(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    if text.is_ascii() {
        return text.bytes().all(|byte| byte.is_ascii_digit());
    }
    use std::sync::OnceLock;
    static DIGIT_CLASS: OnceLock<fancy_regex::Regex> = OnceLock::new();
    let pattern = DIGIT_CLASS.get_or_init(|| {
        fancy_regex::Regex::new(r"^\p{N}+$").expect("the digit class compiles")
    });
    pattern.is_match(text).unwrap_or(false)
}

/// The byte boundaries the two digit arms split a run of `L` digits at:
/// groups of three from the RIGHT, the leftmost group `L % 3` digits (or 3
/// when `L % 3 == 0`).
///
/// `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))` matches 1-3 digits when the rest
/// of the run is a multiple of three, and `\p{N}{1,2}` matches 1-2 when it is
/// not -- which is exactly this split.
fn digit_run_boundaries(text: &str) -> Vec<usize> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let len = chars.len();
    if len == 0 {
        return Vec::new();
    }
    let first = match len % 3 {
        0 => 3,
        other => other,
    };
    let mut boundaries = Vec::new();
    let mut index = first;
    boundaries.push(chars[first - 1].0 + chars[first - 1].1.len_utf8());
    while index < len {
        index += 3;
        boundaries.push(chars[index - 1].0 + chars[index - 1].1.len_utf8());
    }
    boundaries
}

/// Escapes a literal for a regex alternation.
///
/// The special-token names are downloaded strings (`[INST]`, `<s>`, `</s>`), so
/// every regex metacharacter in them has to be quoted or the scan pattern is a
/// different language than the names it is built from.
fn escape_regex_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    for ch in text.chars() {
        if matches!(
            ch,
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '|' | '[' | ']' | '{' | '}' | '^' | '$'
        ) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

/// A minimal standard-alphabet base64 decoder, so the crate needs no new
/// dependency for the one place it reads base64.
///
/// STRICT, because `token_bytes` is a downloaded string that decides a token's
/// bytes: the old form stopped at the first `=` and accepted whatever followed
/// (trailing garbage, a second padding run), and accepted an empty string as
/// the empty byte sequence -- so a malformed entry loaded clean and encoded to
/// a token whose bytes are not what the file says.
fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buffer: u32 = 0;
    let mut bits = 0u32;
    let mut padding = 0usize;
    let mut seen_padding = false;
    // The length check is over the SIGNIFICANT characters (whitespace is
    // skipped above and must not count toward the multiple-of-4 rule).
    let mut significant = 0usize;
    for byte in input.bytes() {
        if byte == b'\n' || byte == b'\r' || byte == b' ' || byte == b'\t' {
            continue;
        }
        significant += 1;
        if byte == b'=' {
            seen_padding = true;
            padding += 1;
            continue;
        }
        if seen_padding {
            return Err(format!(
                "unexpected base64 byte {:#04x} after the padding",
                byte
            ));
        }
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            other => return Err(format!("unexpected base64 byte {:#04x}", other)),
        } as u32;
        buffer = (buffer << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buffer >> bits) & 0xFF) as u8);
        }
    }
    if padding > 2 {
        return Err(format!("base64 has {} padding characters", padding));
    }
    if significant == 0 {
        return Err("base64 is empty".to_string());
    }
    // The significant characters must be a whole number of 4-character
    // groups; whitespace between them is ignored, as it is above.
    if (significant % 4) != 0 {
        return Err(format!(
            "base64 length {} is not a multiple of 4",
            significant
        ));
    }
    if bits >= 6 {
        return Err("base64 has a trailing partial group".to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The published tekken.json, when this machine has it. The numeric
    /// expectations below were produced by mistral-common 1.13.1 against the
    /// same file, so they pin the offset, the pre-tokenizer and the merge
    /// order at once.
    fn published() -> Option<TekkenBackend> {
        // The snapshot is found by its `tekken.json`, not by a hardcoded
        // revision hash: the hash pinned ONE download, so a re-download under a
        // new revision silently skipped every published test. And a file that
        // is PRESENT but fails to parse is a failure, not a skip: `.ok()`
        // turned a broken parser into "the machine has no checkpoint".
        let home = std::env::var("HOME").ok()?;
        let snapshots = format!(
            "{}/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots",
            home
        );
        let entries = match std::fs::read_dir(&snapshots) {
            Ok(entries) => entries,
            Err(_) => {
                eprintln!(
                    "NemoChonk tekken snapshot absent; skipping published tokenizer tests"
                );
                return None;
            }
        };
        for entry in entries.flatten() {
            let path = entry.path().join("tekken.json");
            if path.exists() {
                return Some(
                    TekkenBackend::from_file(&path.to_string_lossy())
                        .expect("the published tekken.json must parse"),
                );
            }
        }
        eprintln!("NemoChonk tekken snapshot absent; skipping published tokenizer tests");
        None
    }

    #[test]
    fn test_base64_roundtrip() {
        assert_eq!(decode_base64("AA==").unwrap(), vec![0u8]);
        assert_eq!(decode_base64("AQ==").unwrap(), vec![1u8]);
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello".to_vec());
        // Whitespace between the characters is skipped and does NOT count
        // toward the multiple-of-4 length rule.
        assert_eq!(decode_base64("SGVs\nbG8=").unwrap(), b"Hello".to_vec());
        assert_eq!(decode_base64(" SGVsbG8= \n").unwrap(), b"Hello".to_vec());
        // An empty or whitespace-only string is not a base64 token.
        assert!(decode_base64("").is_err());
        assert!(decode_base64("  \n").is_err());
        // Strict: trailing garbage after the padding, a second padding run, a
        // non-multiple-of-4 length and a trailing partial group are refused.
        assert!(decode_base64("SGVsbG8=AAAA").is_err());
        assert!(decode_base64("SGVsbG8===").is_err());
        assert!(decode_base64("SGVsbG8").is_err());
        assert!(decode_base64("SGVsbG8=x").is_err());
    }

    /// Every special, including the 972 `<SPECIAL_n>` placeholders the
    /// published file defines, round-trips through decode -> encode. The scan
    /// used to exclude `<SPECIAL_n>`, so `encode(decode([20]))` was not `[20]`.
    #[test]
    fn test_placeholder_specials_round_trip() {
        let Some(tok) = published() else { return };
        for id in [20u32, 28, 500, 999] {
            let text = tok.decode(&[id]).unwrap();
            assert_eq!(tok.encode(&text).unwrap(), vec![id], "id {id} -> {text:?}");
        }
        let text = tok.decode(&[20, 28, 32, 34]).unwrap();
        assert_eq!(tok.encode(&text).unwrap(), vec![20, 28, 32, 34]);
    }

    /// `is_digit_run` must use the SAME `\p{N}` class the pre-tokenizer
    /// pattern matches with. Rust's `char::is_numeric` is a newer Unicode
    /// version and disagrees on 13 code points (U+11DE0..=U+11DE9 and
    /// U+16FF4..=U+16FF6); treating those as digits let the fast path split
    /// text the slow arms never treated as digits.
    #[test]
    fn test_digit_run_matches_the_patterns_unicode_class() {
        for cp in [
            0x11DE0u32, 0x11DE1, 0x11DE2, 0x11DE3, 0x11DE4, 0x11DE5, 0x11DE6,
            0x11DE7, 0x11DE8, 0x11DE9, 0x16FF4, 0x16FF5, 0x16FF6,
        ] {
            let c = char::from_u32(cp).unwrap();
            assert!(c.is_numeric(), "std calls U+{cp:04X} numeric");
            assert!(!is_digit_run(&c.to_string()), "U+{cp:04X}");
        }
        assert!(is_digit_run("123"));
        assert!(is_digit_run("\u{0660}\u{0661}")); // Arabic-Indic digits
        assert!(!is_digit_run("12a"));
        assert!(!is_digit_run(""));
    }

    /// The 256 single-byte entries are required: `encode_piece` falls back to
    /// `bytes[start] + n_special` for a byte no rank covers, so a shorter vocab
    /// emitted out-of-vocabulary ids.
    #[test]
    fn test_a_vocab_shorter_than_256_entries_is_refused() {
        let mut value = minimal_value();
        let vocab = value["vocab"].as_array_mut().unwrap();
        vocab.truncate(1);
        assert!(TekkenBackend::from_value(&value).is_err());
        let mut value = minimal_value();
        value["vocab"].as_array_mut().unwrap().truncate(255);
        assert!(TekkenBackend::from_value(&value).is_err());
    }

    #[test]
    fn test_published_tekken_matches_mistral_common() {
        let Some(tok) = published() else { return };
        assert_eq!(tok.n_special(), 1000);
        assert_eq!(tok.vocab_size(), 262144);
        assert_eq!(tok.bos_id(), 1);
        assert_eq!(tok.eos_id(), 2);
        assert_eq!(tok.special_id("[INST]"), Some(3));
        assert_eq!(tok.special_id("[/INST]"), Some(4));
        assert_eq!(tok.special_id("[THINK]"), Some(34));
        assert_eq!(tok.special_id("[/THINK]"), Some(35));
        assert_eq!(tok.special_id("[MODEL_SETTINGS]"), Some(36));
        assert_eq!(tok.special_id("[/MODEL_SETTINGS]"), Some(37));
        assert_eq!(tok.special_id("[TOOL_CALLS]"), Some(9));
        assert_eq!(tok.special_id("[ARGS]"), Some(32));

        // mistral-common: tokenizer.encode("Hello, world!", bos=False, eos=False)
        let mut ids = Vec::new();
        tok.encode_ordinary("Hello, world!", &mut ids).unwrap();
        assert_eq!(ids, vec![21424, 1044, 7451, 1033]);

        // mistral-common: encode("[INST] hi [/INST]") with specials recognized.
        // The space before `[/INST]` is a token of its own (1032): the pattern's
        // `\s+(?!\S)` arm matches it, and the special scan only splits at the
        // marker itself.
        assert_eq!(tok.encode("[INST] hi [/INST]").unwrap(), vec![3, 8892, 1032, 4]);

        // A spread of mistral-common's own encodings, so the pre-tokenizer's
        // digit grouping, whitespace arms and unicode classes are pinned.
        for (text, expected) in [
            ("Hello", vec![21424]),
            ("The quick brown fox jumps over the lazy dog.", vec![2599, 15327, 47938, 142486, 148678, 2584, 1327, 58479, 17234, 1046]),
            ("1234567", vec![1049, 16557, 28299]),
            ("  multiple   spaces\n\nnewlines\t\ttabs", vec![1032, 10225, 1256, 32052, 1266, 3460, 18938, 1009, 1009, 92463]),
            ("a\nb", vec![1097, 1010, 1098]),
            ("x=1+2*3", vec![1120, 1061, 1049, 1043, 1050, 1042, 1051]),
            ("don't", vec![24576, 3218]),
            ("12345678901234567890", vec![1690, 20500, 26331, 22389, 16557, 28299, 22756]),
        ] {
            let mut ids = Vec::new();
            tok.encode_ordinary(text, &mut ids).unwrap();
            assert_eq!(ids, expected, "encoding {:?}", text);
        }

        // The full v15 template prefix mistral-common renders for a bare user
        // turn: <s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hello[/INST]
        let rendered = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hello[/INST]";
        assert_eq!(
            tok.encode(rendered).unwrap(),
            vec![1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 4]
        );

        // Decoding keeps specials, so the rendered prompt round-trips.
        let ids = tok.encode(rendered).unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), rendered);
    }

    /// A minimal valid tekken file for the parser's validation tests: three
    /// specials (`<unk>`, `<s>`, `</s>`) and the 256 single-byte vocab entries
    /// `from_value` requires.
    fn minimal_value() -> serde_json::Value {
        const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        fn base64(bytes: &[u8]) -> String {
            let mut out = String::new();
            for chunk in bytes.chunks(3) {
                let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
                out.push(ALPHABET[(b[0] >> 2) as usize] as char);
                out.push(ALPHABET[(((b[0] & 0x03) << 4) | (b[1] >> 4)) as usize] as char);
                out.push(if chunk.len() > 1 {
                    ALPHABET[(((b[1] & 0x0F) << 2) | (b[2] >> 6)) as usize] as char
                } else {
                    '='
                });
                out.push(if chunk.len() > 2 {
                    ALPHABET[(b[2] & 0x3F) as usize] as char
                } else {
                    '='
                });
            }
            out
        }
        let vocab: Vec<serde_json::Value> = (0..256u32)
            .map(|b| {
                serde_json::json!({
                    "rank": b,
                    "token_bytes": base64(&[b as u8]),
                })
            })
            .collect();
        serde_json::json!({
            "config": {
                "pattern": "\\S+",
                "default_num_special_tokens": 3
            },
            "vocab": vocab,
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>"},
                {"rank": 1, "token_str": "<s>"},
                {"rank": 2, "token_str": "</s>"}
            ]
        })
    }

    #[test]
    fn test_minimal_fixture_loads() {
        let value = minimal_value();
        let tok = TekkenBackend::from_value(&value).expect("the minimal fixture loads");
        assert_eq!(tok.n_special(), 3);
        assert_eq!(tok.bos_id(), 1);
        assert_eq!(tok.eos_id(), 2);
        assert_eq!(tok.vocab_size(), 259);
    }

    #[test]
    fn test_an_empty_special_name_is_refused() {
        let mut value = minimal_value();
        value["special_tokens"][0]["token_str"] = serde_json::json!("");
        assert!(TekkenBackend::from_value(&value).is_err());
    }

    #[test]
    fn test_a_duplicate_special_name_is_refused() {
        let mut value = minimal_value();
        value["special_tokens"][2]["token_str"] = serde_json::json!("<s>");
        assert!(TekkenBackend::from_value(&value).is_err());
    }

    #[test]
    fn test_an_oversized_special_block_is_refused() {
        let mut value = minimal_value();
        value["config"]["default_num_special_tokens"] =
            serde_json::json!(u64::from(u32::MAX) + 1);
        assert!(TekkenBackend::from_value(&value).is_err());
        value["config"]["default_num_special_tokens"] = serde_json::json!(1_000_000_000u64);
        assert!(TekkenBackend::from_value(&value).is_err());
    }

    #[test]
    fn test_a_missing_bos_or_eos_is_refused() {
        let mut no_eos = minimal_value();
        no_eos["special_tokens"][2]["token_str"] = serde_json::json!("<end>");
        assert!(TekkenBackend::from_value(&no_eos).is_err());
        let mut no_bos = minimal_value();
        no_bos["special_tokens"][1]["token_str"] = serde_json::json!("<start>");
        assert!(TekkenBackend::from_value(&no_bos).is_err());
    }

    /// The heap merge is the rescan merge: same ids, byte for byte.
    ///
    /// The reference is the O(L^2) form the encoder used to run (full rescan,
    /// `Vec::remove` per merge). A piece long enough to matter -- a contiguous
    /// CJK run is ONE piece -- is checked against it, so a heap that popped a
    /// stale entry or broke a tie the other way would show up here.
    #[test]
    fn test_the_heap_merge_matches_the_rescan_merge() {
        let Some(tok) = published() else { return };
        fn naive(tok: &TekkenBackend, bytes: &[u8]) -> Vec<u32> {
            let mut parts: Vec<(usize, usize)> = (0..bytes.len()).map(|i| (i, i + 1)).collect();
            loop {
                let mut best_rank = u32::MAX;
                let mut best_index = usize::MAX;
                for i in 0..parts.len().saturating_sub(1) {
                    let merged = &bytes[parts[i].0..parts[i + 1].1];
                    if let Some(&rank) = tok.ranks.get(merged) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_index = i;
                        }
                    }
                }
                if best_index == usize::MAX {
                    break;
                }
                parts[best_index] = (parts[best_index].0, parts[best_index + 1].1);
                parts.remove(best_index + 1);
            }
            parts
                .iter()
                .map(|&(start, end)| {
                    tok.ranks
                        .get(&bytes[start..end])
                        .copied()
                        .unwrap_or(bytes[start] as u32)
                        + tok.n_special
                })
                .collect()
        }
        let texts: Vec<String> = vec![
            "Hello, world!".to_string(),
            "The quick brown fox jumps over the lazy dog.".to_string(),
            "12345678901234567890".to_string(),
            "\u{4f60}\u{597d}\u{4e16}\u{754c}".repeat(40),
            "\u{0e2a}\u{0e27}\u{0e31}\u{0e2a}\u{0e14}\u{0e35}".repeat(40),
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string(),
            "x=1+2*3".to_string(),
            "don't".to_string(),
        ];
        for text in &texts {
            let mut heap_ids = Vec::new();
            tok.encode_ordinary(text, &mut heap_ids).unwrap();
            let mut naive_ids = Vec::new();
            for matched in tok.pattern.find_iter(text) {
                let m = matched.unwrap();
                naive_ids.extend(naive(&tok, m.as_str().as_bytes()));
            }
            assert_eq!(heap_ids, naive_ids, "encoding {:?}", &text[..text.len().min(40)]);
        }
    }

    /// The digit-run fast path is the two digit arms: the same pieces, in the
    /// same order, for every run length and every neighbour.
    #[test]
    fn test_the_digit_run_split_matches_the_slow_arms() {
        let Some(tok) = published() else { return };
        assert!(tok.digit_run_pattern.is_some(), "the published pattern has the slow arms");
        let mut texts: Vec<String> = Vec::new();
        for len in 1..=40usize {
            texts.push("7".repeat(len));
            texts.push(format!("a{}b", "7".repeat(len)));
            texts.push(format!("{} {}", "7".repeat(len), "8".repeat(len)));
            texts.push(format!("x={}", "1234567890".repeat(len)));
        }
        for text in &texts {
            let mut fast_ids = Vec::new();
            tok.encode_ordinary(text, &mut fast_ids).unwrap();
            // The slow path: the file's own pattern, arm for arm.
            let mut slow_ids = Vec::new();
            for matched in tok.pattern.find_iter(text) {
                let m = matched.unwrap();
                tok.encode_piece(m.as_str().as_bytes(), &mut slow_ids);
            }
            assert_eq!(fast_ids, slow_ids, "encoding {:?}", text);
        }
    }

    /// The special-token scan is ONE regex pass, not a `find` per special per
    /// iteration: 2,000 markers in 164 KB used to take ~1.5 s.
    #[test]
    fn test_the_special_scan_is_linear() {
        let Some(tok) = published() else { return };
        let text = "[INST] hi [/INST]".repeat(2_000);
        let started = std::time::Instant::now();
        let ids = tok.encode(&text).unwrap();
        let elapsed = started.elapsed();
        assert_eq!(ids.len(), 2_000 * 4, "one id per special plus the text");
        assert!(
            elapsed < std::time::Duration::from_millis(500),
            "the special scan took {:?} for 2,000 markers",
            elapsed
        );
    }

    /// The digit-run lookahead is the pattern's own backtracking arm.
    ///
    /// `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))` is a lookahead the regex crate
    /// cannot express, so the split runs on `fancy-regex`; 50,000 digits
    /// measured 2.6 s in release. The split is memoized per distinct run length
    /// so a long run is split ONCE and the rest of the run is a slice of that
    /// answer.
    #[test]
    fn test_a_long_digit_run_is_split_once() {
        let Some(tok) = published() else { return };
        let text = "7".repeat(50_000);
        let started = std::time::Instant::now();
        let mut ids = Vec::new();
        tok.encode_ordinary(&text, &mut ids).unwrap();
        let elapsed = started.elapsed();
        assert!(!ids.is_empty());
        assert!(
            elapsed < std::time::Duration::from_millis(500),
            "50,000 digits took {:?}",
            elapsed
        );
    }

    #[test]
    fn test_ordinary_encode_does_not_forge_specials() {
        let Some(tok) = published() else { return };
        let mut ids = Vec::new();
        tok.encode_ordinary("[INST]", &mut ids).unwrap();
        assert!(!ids.contains(&3), "ordinary encoding must not emit the [INST] id");
        assert!(ids.iter().all(|&id| id >= tok.n_special()));
    }
}

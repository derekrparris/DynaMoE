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

/// The pre-tokenizer split, one piece at a time.
pub struct TekkenBackend {
    /// Regular token bytes by rank (index == rank).
    id_to_bytes: Vec<Vec<u8>>,
    /// Regular token bytes -> rank.
    ranks: HashMap<Vec<u8>, u32>,
    /// Special token strings by id (index == id).
    specials: Vec<String>,
    /// Every special token string -> id, including the `<SPECIAL_n>` fillers.
    special_ids: HashMap<String, u32>,
    /// The specials worth scanning for in text, longest first. The
    /// `<SPECIAL_n>` fillers are excluded: they are placeholders that no
    /// prompt contains, and scanning 1,000 of them per character would make
    /// every encode quadratic for nothing.
    scan_specials: Vec<(String, u32)>,
    /// The pre-tokenizer pattern.
    pattern: fancy_regex::Regex,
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
        let n_special = config
            .get("default_num_special_tokens")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| err("tekken.json config has no 'default_num_special_tokens'".to_string()))?
            as u32;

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
            let rank = entry
                .get("rank")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| err(format!("tekken vocab entry {} has no 'rank'", index)))?
                as u32;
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

        let special_entries = root
            .get("special_tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| err("tekken.json has no 'special_tokens'".to_string()))?;
        let mut specials: Vec<String> = vec![String::new(); n_special as usize];
        let mut special_ids: HashMap<String, u32> = HashMap::new();
        let mut filled = 0usize;
        for entry in special_entries {
            let rank = entry
                .get("rank")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| err("tekken special token has no 'rank'".to_string()))?
                as u32;
            let token = entry
                .get("token_str")
                .and_then(|v| v.as_str())
                .ok_or_else(|| err("tekken special token has no 'token_str'".to_string()))?;
            if rank >= n_special {
                return Err(err(format!(
                    "tekken special token '{}' has rank {} outside the {}-token special block",
                    token, rank, n_special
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
        // The filler names are how mistral-common spells an undefined slot, so
        // a file that leaves one blank is still described by the same rule.
        for (rank, slot) in specials.iter_mut().enumerate() {
            if slot.is_empty() {
                *slot = format!("<SPECIAL_{}>", rank);
                special_ids.insert(slot.clone(), rank as u32);
            }
        }

        let mut scan_specials: Vec<(String, u32)> = special_ids
            .iter()
            .filter(|(name, _)| !name.starts_with("<SPECIAL_"))
            .map(|(name, id)| (name.clone(), *id))
            .collect();
        // Longest first so `[/INST]` wins over a shorter special that is a
        // prefix of it, and ties break by id so the order is deterministic.
        scan_specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        let pattern = fancy_regex::Regex::new(pattern_str).map_err(|e| {
            err(format!("tekken pre-tokenizer pattern is invalid: {}", e))
        })?;

        let bos_id = *special_ids.get("<s>").unwrap_or(&1);
        let eos_id = *special_ids.get("</s>").unwrap_or(&2);

        Ok(Self {
            id_to_bytes,
            ranks,
            specials,
            special_ids,
            scan_specials,
            pattern,
            n_special,
            bos_id,
            eos_id,
        })
    }

    pub fn n_special(&self) -> u32 {
        self.n_special
    }

    pub fn vocab_size(&self) -> u32 {
        self.n_special + self.id_to_bytes.len() as u32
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
        let mut rest = text;
        while !rest.is_empty() {
            let mut best: Option<(usize, usize, u32)> = None;
            for (name, id) in &self.scan_specials {
                if let Some(pos) = rest.find(name.as_str()) {
                    let candidate = (pos, name.len(), *id);
                    let better = match best {
                        None => true,
                        Some(b) => candidate.0 < b.0 || (candidate.0 == b.0 && candidate.1 > b.1),
                    };
                    if better {
                        best = Some(candidate);
                    }
                }
            }
            match best {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_ordinary(&rest[..pos], &mut out)?;
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_ordinary(rest, &mut out)?;
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Encodes text with NO special-token recognition: every character is
    /// regular vocabulary. This is what a user's message content must use, so
    /// a message that literally contains `[INST]` cannot forge a turn boundary.
    pub fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) -> Result<(), EngineError> {
        let mut cursor = 0usize;
        for matched in self.pattern.find_iter(text) {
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
            self.encode_piece(m.as_str().as_bytes(), out);
            cursor = m.end();
        }
        if cursor < text.len() {
            self.encode_piece(&text.as_bytes()[cursor..], out);
        }
        Ok(())
    }

    /// One pre-tokenized piece through the byte-pair merge.
    fn encode_piece(&self, bytes: &[u8], out: &mut Vec<u32>) {
        if bytes.is_empty() {
            return;
        }
        // Each byte starts as its own part; the lowest-ranked adjacent merge
        // wins, repeatedly, which is tiktoken's `_byte_pair_merge`.
        let mut parts: Vec<(usize, usize)> = (0..bytes.len()).map(|i| (i, i + 1)).collect();
        loop {
            let mut best_rank = u32::MAX;
            let mut best_index = usize::MAX;
            for i in 0..parts.len().saturating_sub(1) {
                let merged = &bytes[parts[i].0..parts[i + 1].1];
                if let Some(&rank) = self.ranks.get(merged) {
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
        for (start, end) in parts {
            let rank = self
                .ranks
                .get(&bytes[start..end])
                .copied()
                .unwrap_or(bytes[start] as u32);
            out.push(rank + self.n_special);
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

/// A minimal standard-alphabet base64 decoder, so the crate needs no new
/// dependency for the one place it reads base64.
fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buffer: u32 = 0;
    let mut bits = 0u32;
    for byte in input.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b'\n' | b'\r' | b' ' | b'\t' => continue,
            other => return Err(format!("unexpected base64 byte {:#04x}", other)),
        } as u32;
        buffer = (buffer << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buffer >> bits) & 0xFF) as u8);
        }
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
        let path = std::env::var("HOME").ok()? + "/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/001e8a39c5a0559a4da5683056bcc5547f0a2a18/tekken.json";
        if !std::path::Path::new(&path).exists() {
            return None;
        }
        TekkenBackend::from_file(&path).ok()
    }

    #[test]
    fn test_base64_roundtrip() {
        assert_eq!(decode_base64("AA==").unwrap(), vec![0u8]);
        assert_eq!(decode_base64("AQ==").unwrap(), vec![1u8]);
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello".to_vec());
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

    #[test]
    fn test_ordinary_encode_does_not_forge_specials() {
        let Some(tok) = published() else { return };
        let mut ids = Vec::new();
        tok.encode_ordinary("[INST]", &mut ids).unwrap();
        assert!(!ids.contains(&3), "ordinary encoding must not emit the [INST] id");
        assert!(ids.iter().all(|&id| id >= tok.n_special()));
    }
}

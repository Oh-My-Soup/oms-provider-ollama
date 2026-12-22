//! Incremental NDJSON stream parser, bounded-line UTF-8 framer, inline `<think>...</think>`
//! fallback splitter, and RFC-0001 B4 tool-call correlation for `oms-provider-ollama`.
//!
//! # Key Guarantees
//! - **UTF-8 & Partial-Line Safety**: [`NdjsonLineFramer`] buffers raw bytes until `\n`
//!   (never splitting multi-byte UTF-8 emoji/CJK sequences across chunks) while enforcing
//!   a strict `max_line_bytes` ceiling preventing OOM.
//! - **Dual Thinking Support**: Streams native `message.thinking` AND inline `<think>...</think>`
//!   tags via [`ThinkTagStreamSplitter`] into both `ProviderEvent::ReasoningDelta` and optional
//!   [`ThinkingCallback`].
//! - **Flexible Tool Arguments**: Accepts both JSON object `arguments: {...}` AND stringified
//!   JSON `arguments: "{...}"` while rejecting malformed JSON or non-object arguments fail-closed.
//! - **RFC-0001 B4 Correlation**: Tracks unique `LogicalCallId`s, synthesizes deterministic
//!   unique positional `ollama-call-<index>` IDs ONLY when Ollama omits `id`, and rejects
//!   duplicate or empty explicit call IDs fail-closed BEFORE emitting `ToolCallProposed`.

use std::collections::{HashMap, HashSet};

use oms_contracts::{
    BlobRef, ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderTurnResult, ReplayAttachment, ReplayCompatibilityKey, ReplayMode, TokenUsage,
    ToolCallSpec, TurnId,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;

use crate::{
    config::{
        DEFAULT_MAX_NDJSON_LINE_BYTES, LogicalCallIdAllocator, PROVIDER_MODULE_ID, ThinkingCallback,
    },
    error::{MalformedCorrelationKind, OllamaError},
};

const THINK_OPEN_TAG: &str = "<think>";
const THINK_CLOSE_TAG: &str = "</think>";
const MAX_LEADING_WS_HOLDBACK: usize = 16;

// ============================================================================
// Bounded-Line UTF-8-Safe Incremental NDJSON Framer
// ============================================================================

/// Incremental byte-level NDJSON line framer that handles arbitrary chunk splits
/// (including 1-byte splits inside multi-byte UTF-8 emojis/CJK characters) and
/// enforces a strict `max_line_bytes` cap preventing unbounded allocation.
#[derive(Debug, Clone)]
pub struct NdjsonLineFramer {
    max_line_bytes: usize,
    buf: Vec<u8>,
}

impl Default for NdjsonLineFramer {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_NDJSON_LINE_BYTES)
    }
}

impl NdjsonLineFramer {
    pub const fn new(max_line_bytes: usize) -> Self {
        Self {
            max_line_bytes,
            buf: Vec::new(),
        }
    }

    /// Feed an arbitrary chunk of bytes and return every complete, UTF-8-validated,
    /// non-empty NDJSON line delimited by `\n`.
    pub fn push(&mut self, chunk: &[u8]) -> Result<Vec<String>, OllamaError> {
        let mut lines = Vec::new();
        let mut start = 0usize;

        while start < chunk.len() {
            if let Some(rel_nl) = chunk[start..].iter().position(|&b| b == b'\n') {
                let seg = &chunk[start..start + rel_nl];
                let line_len = self.buf.len().saturating_add(seg.len());
                if line_len > self.max_line_bytes {
                    self.buf.clear();
                    return Err(OllamaError::LineLimitExceeded {
                        max_bytes: self.max_line_bytes,
                    });
                }
                self.buf.extend_from_slice(seg);
                let raw_line = std::mem::take(&mut self.buf);
                if let Some(line) = decode_trimmed_line(raw_line)? {
                    lines.push(line);
                }
                start += rel_nl + 1;
            } else {
                let rest = &chunk[start..];
                if self.buf.len().saturating_add(rest.len()) > self.max_line_bytes {
                    self.buf.clear();
                    return Err(OllamaError::LineLimitExceeded {
                        max_bytes: self.max_line_bytes,
                    });
                }
                self.buf.extend_from_slice(rest);
                break;
            }
        }

        Ok(lines)
    }

    /// Flush any final unterminated NDJSON line at stream EOF.
    pub fn finish(&mut self) -> Result<Option<String>, OllamaError> {
        if self.buf.is_empty() {
            return Ok(None);
        }
        let raw_line = std::mem::take(&mut self.buf);
        decode_trimmed_line(raw_line)
    }
}

fn decode_trimmed_line(mut raw: Vec<u8>) -> Result<Option<String>, OllamaError> {
    if raw.last() == Some(&b'\r') {
        raw.pop();
    }
    let s = String::from_utf8(raw).map_err(|e| {
        OllamaError::MalformedResponse(format!("invalid UTF-8 in NDJSON line: {e}"))
    })?;
    if s.trim().is_empty() {
        Ok(None)
    } else {
        Ok(Some(s))
    }
}

// ============================================================================
// Streaming `<think>...</think>` Fallback Splitter
// ============================================================================

/// Output of one [`ThinkTagStreamSplitter`] step.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThinkSplitChunk {
    pub thinking_delta: String,
    pub text_delta: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SplitterState {
    DetectStart,
    InThink,
    SkipPostThinkNewlines,
    Visible,
}

/// Bounded-holdback streaming state machine separating inline `<think>...</think>`
/// reasoning markup from visible assistant prose across arbitrary chunk boundaries.
#[derive(Debug, Clone)]
pub struct ThinkTagStreamSplitter {
    state: SplitterState,
    buf: String,
}

impl Default for ThinkTagStreamSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkTagStreamSplitter {
    pub fn new() -> Self {
        Self {
            state: SplitterState::DetectStart,
            buf: String::new(),
        }
    }

    pub fn push(&mut self, chunk: &str) -> ThinkSplitChunk {
        let mut out = ThinkSplitChunk::default();
        if chunk.is_empty() {
            return out;
        }
        let mut pending = chunk;
        while !pending.is_empty() {
            match self.state {
                SplitterState::DetectStart => {
                    self.buf.push_str(pending);
                    pending = "";
                    let trimmed = self.buf.trim_start_matches([' ', '\t', '\r', '\n']);
                    let ws_len = self.buf.len() - trimmed.len();
                    if trimmed.is_empty() {
                        if ws_len > MAX_LEADING_WS_HOLDBACK {
                            out.text_delta.push_str(&self.buf);
                            self.buf.clear();
                            self.state = SplitterState::Visible;
                        }
                        break;
                    }
                    if let Some(after_open) = trimmed.strip_prefix(THINK_OPEN_TAG) {
                        let remainder = after_open.to_owned();
                        self.buf.clear();
                        self.state = SplitterState::InThink;
                        if !remainder.is_empty() {
                            self.process_in_think(&remainder, &mut out);
                        }
                        break;
                    }
                    if THINK_OPEN_TAG.starts_with(trimmed) {
                        if ws_len > MAX_LEADING_WS_HOLDBACK {
                            let prefix = trimmed.to_owned();
                            out.text_delta.push_str(&self.buf[..ws_len]);
                            self.buf.clear();
                            self.buf.push_str(&prefix);
                        }
                        break;
                    }
                    out.text_delta.push_str(&self.buf);
                    self.buf.clear();
                    self.state = SplitterState::Visible;
                }
                SplitterState::InThink => {
                    let slice = pending;
                    pending = "";
                    self.process_in_think(slice, &mut out);
                }
                SplitterState::SkipPostThinkNewlines => {
                    let stripped = pending.trim_start_matches(['\r', '\n']);
                    if stripped.is_empty() {
                        pending = "";
                    } else {
                        self.state = SplitterState::Visible;
                        pending = stripped;
                    }
                }
                SplitterState::Visible => {
                    out.text_delta.push_str(pending);
                    pending = "";
                }
            }
        }
        out
    }

    fn process_in_think(&mut self, incoming: &str, out: &mut ThinkSplitChunk) {
        self.buf.push_str(incoming);
        if let Some(close_idx) = self.buf.find(THINK_CLOSE_TAG) {
            if close_idx > 0 {
                out.thinking_delta.push_str(&self.buf[..close_idx]);
            }
            let after_close = self.buf[close_idx + THINK_CLOSE_TAG.len()..].to_owned();
            self.buf.clear();
            self.state = SplitterState::SkipPostThinkNewlines;
            let stripped = after_close.trim_start_matches(['\r', '\n']);
            if !stripped.is_empty() {
                self.state = SplitterState::Visible;
                out.text_delta.push_str(stripped);
            }
            return;
        }
        let holdback = longest_close_tag_prefix_suffix(&self.buf);
        let emit_end = self.buf.len() - holdback;
        if emit_end > 0 {
            out.thinking_delta.push_str(&self.buf[..emit_end]);
            let tail = self.buf[emit_end..].to_owned();
            self.buf.clear();
            self.buf.push_str(&tail);
        }
    }

    pub fn finish(&mut self) -> ThinkSplitChunk {
        let mut out = ThinkSplitChunk::default();
        match self.state {
            SplitterState::DetectStart => {
                if !self.buf.is_empty() {
                    out.text_delta.push_str(&self.buf);
                    self.buf.clear();
                }
            }
            SplitterState::InThink => {
                if !self.buf.is_empty() {
                    out.thinking_delta.push_str(&self.buf);
                    self.buf.clear();
                }
            }
            SplitterState::SkipPostThinkNewlines | SplitterState::Visible => {}
        }
        self.state = SplitterState::Visible;
        out
    }
}

fn longest_close_tag_prefix_suffix(s: &str) -> usize {
    let close_bytes = THINK_CLOSE_TAG.as_bytes();
    let max_k = s.len().min(close_bytes.len() - 1);
    for k in (1..=max_k).rev() {
        let split_at = s.len() - k;
        if s.is_char_boundary(split_at) && s.as_bytes()[split_at..] == close_bytes[..k] {
            return k;
        }
    }
    0
}

/// Strip a leading `<think>...</think>` block when `strip_thinking_history` is enabled.
pub fn strip_leading_think_tags(text: &str) -> String {
    let mut splitter = ThinkTagStreamSplitter::new();
    let mut visible = splitter.push(text).text_delta;
    visible.push_str(&splitter.finish().text_delta);
    visible
}

// ============================================================================
// NDJSON Wire Parsing + RFC-0001 B4 Correlation
// ============================================================================

/// Context metadata attached to parsed Ollama streaming turns.
#[derive(Debug, Clone)]
pub struct ParseContext {
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    pub now_unix_ms: u64,
    pub max_line_bytes: usize,
}

/// Correlation record persisted in `ReplayMode::CorrelationMetadata`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaCallCorrelation {
    pub logical_call_id: LogicalCallId,
    pub provider_call_id: ProviderCallId,
    pub synthesized_positional: bool,
    pub tool_name: String,
}

/// Durable payload persisted for Ollama tool-call correlations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaCorrelationPayload {
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub correlations: Vec<OllamaCallCorrelation>,
}

struct PendingToolCall {
    explicit_id: Option<String>,
    name: String,
    arguments_json: Value,
    raw_arguments_json: String,
}

/// Parse a complete Ollama `/api/chat` NDJSON body into streaming [`ProviderEvent`]s
/// and a terminal [`ProviderTurnResult`].
pub async fn parse_ollama_ndjson_bytes(
    body: &[u8],
    ctx: &ParseContext,
    call_ids: &LogicalCallIdAllocator,
    thinking_callback: Option<&ThinkingCallback>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, OllamaError> {
    parse_ollama_ndjson_chunks(
        std::iter::once(body),
        ctx,
        call_ids,
        thinking_callback,
        event_tx,
    )
    .await
}

/// Incrementally parse arbitrary byte chunks of an Ollama `/api/chat` NDJSON stream.
pub async fn parse_ollama_ndjson_chunks<'a, I>(
    chunks: I,
    ctx: &ParseContext,
    call_ids: &LogicalCallIdAllocator,
    thinking_callback: Option<&ThinkingCallback>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, OllamaError>
where
    I: IntoIterator<Item = &'a [u8]>,
{
    let mut framer = NdjsonLineFramer::new(ctx.max_line_bytes);
    let mut state = OllamaStreamState::default();

    for chunk in chunks {
        let lines = framer.push(chunk)?;
        for line in lines {
            state
                .handle_line(&line, ctx, thinking_callback, event_tx)
                .await?;
        }
    }
    if let Some(trailing) = framer.finish()? {
        state
            .handle_line(&trailing, ctx, thinking_callback, event_tx)
            .await?;
    }

    state
        .finalize(ctx, call_ids, thinking_callback, event_tx)
        .await
}

#[derive(Default)]
struct OllamaStreamState {
    acknowledged: bool,
    saw_done: bool,
    done_reason: Option<String>,
    thinking_buf: String,
    text_buf: String,
    think_splitter: ThinkTagStreamSplitter,
    pending_tool_calls: Vec<PendingToolCall>,
    usage: TokenUsage,
}

impl OllamaStreamState {
    async fn handle_line(
        &mut self,
        line: &str,
        ctx: &ParseContext,
        thinking_callback: Option<&ThinkingCallback>,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<(), OllamaError> {
        let record: Value = serde_json::from_str(line).map_err(|e| {
            OllamaError::MalformedResponse(format!("invalid JSON in Ollama NDJSON line: {e}"))
        })?;
        let Some(obj) = record.as_object() else {
            return Err(OllamaError::MalformedResponse(
                "Ollama NDJSON record must be a JSON object".to_owned(),
            ));
        };

        // Top-level Ollama error record (e.g. `{"error": "model not found"}`).
        if let Some(err_val) = obj.get("error") {
            let msg = err_val
                .as_str()
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| err_val.to_string());
            if !msg.is_empty() {
                return Err(OllamaError::ProviderStreamError { message: msg });
            }
        }

        if !self.acknowledged {
            self.acknowledged = true;
            send_event(
                event_tx,
                ProviderEvent::RequestAcknowledged {
                    response_id: None,
                    acknowledged_at_unix_ms: ctx.now_unix_ms,
                },
            )
            .await?;
        }

        if let Some(message) = obj.get("message").and_then(Value::as_object) {
            if let Some(thinking) = message.get("thinking").and_then(Value::as_str) {
                if !thinking.is_empty() {
                    self.emit_thinking(thinking, thinking_callback, event_tx)
                        .await?;
                }
            }

            if let Some(content) = message.get("content").and_then(Value::as_str) {
                if !content.is_empty() {
                    let split = self.think_splitter.push(content);
                    if !split.thinking_delta.is_empty() {
                        self.emit_thinking(&split.thinking_delta, thinking_callback, event_tx)
                            .await?;
                    }
                    if !split.text_delta.is_empty() {
                        self.text_buf.push_str(&split.text_delta);
                        send_event(
                            event_tx,
                            ProviderEvent::TextDelta {
                                delta: split.text_delta,
                            },
                        )
                        .await?;
                    }
                }
            }

            if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
                for call in calls {
                    let parsed = parse_wire_tool_call(call)?;
                    self.pending_tool_calls.push(parsed);
                }
            }
        }

        if obj.get("done").and_then(Value::as_bool) == Some(true) {
            self.saw_done = true;
            self.done_reason = obj
                .get("done_reason")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);

            // Match upstream ollama.ts:
            // `prompt_eval_cached_count` -> `cached_input_tokens`
            // `prompt_eval_count - cached` -> `input_tokens`
            // `eval_count` -> `output_tokens`
            let prompt_total = obj
                .get("prompt_eval_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let cached = obj
                .get("prompt_eval_cached_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let eval = obj.get("eval_count").and_then(Value::as_u64).unwrap_or(0);
            self.usage.cached_input_tokens = cached;
            self.usage.input_tokens = prompt_total.saturating_sub(cached);
            self.usage.output_tokens = eval;
            send_event(event_tx, ProviderEvent::UsageUpdate(self.usage)).await?;
        }

        Ok(())
    }

    async fn emit_thinking(
        &mut self,
        delta: &str,
        thinking_callback: Option<&ThinkingCallback>,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<(), OllamaError> {
        self.thinking_buf.push_str(delta);
        if let Some(cb) = thinking_callback {
            cb(delta);
        }
        send_event(
            event_tx,
            ProviderEvent::ReasoningDelta {
                delta: delta.to_owned(),
            },
        )
        .await
    }

    async fn finalize(
        mut self,
        ctx: &ParseContext,
        call_ids: &LogicalCallIdAllocator,
        thinking_callback: Option<&ThinkingCallback>,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OllamaError> {
        // Flush any held-back bytes from the inline `<think>` splitter.
        let tail = self.think_splitter.finish();
        if !tail.thinking_delta.is_empty() {
            self.emit_thinking(&tail.thinking_delta, thinking_callback, event_tx)
                .await?;
        }
        if !tail.text_delta.is_empty() {
            self.text_buf.push_str(&tail.text_delta);
            send_event(
                event_tx,
                ProviderEvent::TextDelta {
                    delta: tail.text_delta,
                },
            )
            .await?;
        }

        // Phase 1: Validate all tool calls & enforce RFC-0001 B4 BEFORE emitting ToolCallProposed!
        let mut seen_explicit_ids: HashMap<String, LogicalCallId> = HashMap::new();
        let mut all_assigned_ids: HashSet<String> = HashSet::new();
        let mut validated_calls: Vec<(ToolCallSpec, String, bool)> =
            Vec::with_capacity(self.pending_tool_calls.len());

        for (idx, pending) in self.pending_tool_calls.into_iter().enumerate() {
            let logical_call_id = call_ids.allocate()?;

            if pending.name.trim().is_empty() {
                return Err(OllamaError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::MissingToolName,
                    logical_call_ids: vec![logical_call_id],
                    native_call_id: pending.explicit_id,
                    detail: format!("Ollama tool_call at index {idx} omitted function.name"),
                });
            }

            let (provider_call_id, synthesized) = match pending.explicit_id {
                Some(raw_id) => {
                    if raw_id.trim().is_empty() {
                        return Err(OllamaError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::EmptyExplicitCallId,
                            logical_call_ids: vec![logical_call_id],
                            native_call_id: None,
                            detail: format!(
                                "Ollama tool_call `{}` at index {idx} carried an empty explicit id",
                                pending.name
                            ),
                        });
                    }
                    if let Some(&first_logical) = seen_explicit_ids.get(&raw_id) {
                        return Err(OllamaError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::DuplicateCallId,
                            logical_call_ids: vec![first_logical, logical_call_id],
                            native_call_id: Some(raw_id.clone()),
                            detail: format!(
                                "Ollama tool_calls batch contained duplicate explicit call id `{raw_id}`"
                            ),
                        });
                    }
                    seen_explicit_ids.insert(raw_id.clone(), logical_call_id);
                    all_assigned_ids.insert(raw_id.clone());
                    (ProviderCallId::new(raw_id)?, false)
                }
                None => {
                    // Ollama's native wire protocol omits call IDs: synthesize a deterministic
                    // unique positional `ollama-call-<index>` ID.
                    let mut synth_idx = idx;
                    let synth_id = loop {
                        let candidate = format!("ollama-call-{synth_idx}");
                        if all_assigned_ids.insert(candidate.clone()) {
                            break candidate;
                        }
                        synth_idx += 1;
                    };
                    (ProviderCallId::new(synth_id)?, true)
                }
            };

            let spec = ToolCallSpec {
                logical_call_id,
                provider_call_id: Some(provider_call_id),
                provider_item_id: None,
                execution_owner: ExecutionOwner::Host,
                tool_name: pending.name,
                arguments_json: pending.arguments_json,
            };
            validated_calls.push((spec, pending.raw_arguments_json, synthesized));
        }

        // Check `done_reason: "load"` with zero visible content (matches upstream ollama.ts #7465).
        let has_visible = !self.text_buf.trim().is_empty()
            || !self.thinking_buf.trim().is_empty()
            || !validated_calls.is_empty();
        if self.done_reason.as_deref() == Some("load") && !has_visible {
            return Err(OllamaError::ProviderStreamError {
                message: "Ollama loaded the model but generated nothing (done_reason: load)"
                    .to_owned(),
            });
        }

        // Phase 2: Build canonical assistant_content and emit ToolCallProposed events.
        let mut assistant_content = Vec::new();
        if !self.thinking_buf.is_empty() {
            assistant_content.push(ContentBlock::Reasoning {
                text: self.thinking_buf,
                signature: None,
            });
        }
        if !self.text_buf.is_empty() {
            assistant_content.push(ContentBlock::Text {
                text: self.text_buf,
            });
        }

        let mut tool_calls = Vec::with_capacity(validated_calls.len());
        let mut correlations = Vec::with_capacity(validated_calls.len());
        for (spec, raw_args, synthesized) in validated_calls {
            let logical_id = spec.logical_call_id;
            if let Some(ref pid) = spec.provider_call_id {
                correlations.push(OllamaCallCorrelation {
                    logical_call_id: logical_id,
                    provider_call_id: pid.clone(),
                    synthesized_positional: synthesized,
                    tool_name: spec.tool_name.clone(),
                });
            }
            assistant_content.push(ContentBlock::ToolCall(spec.clone()));
            send_event(event_tx, ProviderEvent::ToolCallProposed(spec.clone())).await?;
            send_event(
                event_tx,
                ProviderEvent::ToolCallArgumentsDelta {
                    logical_call_id: logical_id,
                    delta_json: raw_args,
                },
            )
            .await?;
            tool_calls.push(spec);
        }

        // Phase 3: Emit durable CorrelationMetadata attachment when tool calls occurred.
        let mut replay_attachments = Vec::new();
        if !correlations.is_empty() {
            let payload = OllamaCorrelationPayload {
                turn_id: ctx.turn_id,
                covered_entries: ctx.covered_entries.clone(),
                correlations,
            };
            let bytes =
                serde_json::to_vec(&payload).map_err(|e| OllamaError::Json(e.to_string()))?;
            let digest = ContentDigest::sha256_of(&bytes);
            let payload_ref = BlobRef::new(format!("blob:sha256:{}", digest.as_hex()))?;
            let attachment = ReplayAttachment {
                owner: ModuleId::new(PROVIDER_MODULE_ID)?,
                format_version: semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
                    .map_err(|e| OllamaError::MalformedResponse(e.to_string()))?,
                scope: format!("turn:{}:correlations", ctx.turn_id.as_u64()),
                covered_entries: ctx.covered_entries.clone(),
                base_projection_digest: ctx.base_projection_digest.clone(),
                compatibility_key: ctx.compatibility_key.clone(),
                payload_ref,
                replay_mode: ReplayMode::CorrelationMetadata,
            };
            send_event(
                event_tx,
                ProviderEvent::ReplayAttachmentProduced(attachment.clone()),
            )
            .await?;
            replay_attachments.push(attachment);
        }

        let finish_reason = map_done_reason(self.done_reason.as_deref(), !tool_calls.is_empty());

        let result = ProviderTurnResult {
            response_id: None,
            assistant_content,
            tool_calls,
            finish_reason,
            usage: self.usage,
            replay_attachments,
            continuation: None,
        };
        send_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
        Ok(result)
    }
}

fn parse_wire_tool_call(call: &Value) -> Result<PendingToolCall, OllamaError> {
    let Some(call_obj) = call.as_object() else {
        return Err(OllamaError::MalformedResponse(
            "Ollama tool_calls entry must be a JSON object".to_owned(),
        ));
    };

    let explicit_id = match call_obj.get("id") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(other) => {
            return Err(OllamaError::MalformedResponse(format!(
                "Ollama tool_calls[].id must be a string, got {other}"
            )));
        }
    };

    let Some(func) = call_obj.get("function").and_then(Value::as_object) else {
        return Err(OllamaError::MalformedResponse(
            "Ollama tool_calls entry missing `function` object".to_owned(),
        ));
    };

    let name = func
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();

    // Accept BOTH JSON object `arguments: {...}` AND stringified JSON `arguments: "{...}"`!
    let (arguments_json, raw_arguments_json) = match func.get("arguments") {
        None | Some(Value::Null) => (Value::Object(serde_json::Map::new()), "{}".to_owned()),
        Some(Value::Object(map)) => {
            let val = Value::Object(map.clone());
            let raw = serde_json::to_string(&val).map_err(|e| OllamaError::Json(e.to_string()))?;
            (val, raw)
        }
        Some(Value::String(raw_str)) => {
            if raw_str.trim().is_empty() {
                (Value::Object(serde_json::Map::new()), "{}".to_owned())
            } else {
                let parsed: Value = serde_json::from_str(raw_str).map_err(|e| {
                    OllamaError::MalformedResponse(format!(
                        "malformed stringified JSON in tool_call `{name}` arguments: {e}"
                    ))
                })?;
                if !parsed.is_object() {
                    return Err(OllamaError::MalformedResponse(format!(
                        "stringified tool_call `{name}` arguments must decode to a JSON object"
                    )));
                }
                (parsed, raw_str.clone())
            }
        }
        Some(other) => {
            return Err(OllamaError::MalformedResponse(format!(
                "tool_call `{name}` arguments must be a JSON object or JSON object string, got {other}"
            )));
        }
    };

    Ok(PendingToolCall {
        explicit_id,
        name,
        arguments_json,
        raw_arguments_json,
    })
}

fn map_done_reason(done_reason: Option<&str>, has_tool_calls: bool) -> ProviderFinishReason {
    match done_reason {
        Some("length") => ProviderFinishReason::Length,
        Some("tool_calls") => ProviderFinishReason::ToolCalls,
        Some("load") => ProviderFinishReason::Error,
        _ if has_tool_calls => ProviderFinishReason::ToolCalls,
        _ => ProviderFinishReason::Stop,
    }
}

async fn send_event(
    tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), OllamaError> {
    tx.send(event)
        .await
        .map_err(|_| OllamaError::StreamReceiverClosed)
}

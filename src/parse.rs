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
//! - **RFC-0001 B4 Correlation**: Tracks unique `LogicalCallId`s, leaves the native ID empty when
//!   Ollama omits `id`, and rejects duplicate or empty explicit call IDs fail-closed BEFORE
//!   emitting `ToolCallProposed`.

use std::collections::HashMap;

use oms_contracts::{
    ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderTurnResult, ReplayAttachment, ReplayCompatibilityKey, ReplayMode, TokenUsage,
    ToolCallSpec, TurnId,
};
use oms_provider_support::{
    ReplayPayloadStore, scrub_error_label, scrub_error_message, store_verified_payload,
};
pub use oms_provider_support::{ThinkSplitChunk, ThinkTagStreamSplitter, strip_leading_think_tags};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;

use crate::{
    config::{
        DEFAULT_MAX_NDJSON_LINE_BYTES, LogicalCallIdAllocator, PROVIDER_MODULE_ID, ThinkingCallback,
    },
    error::{MalformedCorrelationKind, OllamaError},
};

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

        for piece in chunk.split_inclusive(|&byte| byte == b'\n') {
            if let Some((&b'\n', segment)) = piece.split_last() {
                let line_len = self.buf.len().saturating_add(segment.len());
                if line_len > self.max_line_bytes {
                    self.buf.clear();
                    return Err(OllamaError::LineLimitExceeded {
                        max_bytes: self.max_line_bytes,
                    });
                }
                self.buf.extend_from_slice(segment);
                let raw_line = std::mem::take(&mut self.buf);
                if let Some(line) = decode_trimmed_line(raw_line)? {
                    lines.push(line);
                }
            } else {
                // Only the final piece can lack a newline.
                if self.buf.len().saturating_add(piece.len()) > self.max_line_bytes {
                    self.buf.clear();
                    return Err(OllamaError::LineLimitExceeded {
                        max_bytes: self.max_line_bytes,
                    });
                }
                self.buf.extend_from_slice(piece);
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
    let line = String::from_utf8(raw).map_err(|error| {
        OllamaError::MalformedResponse(format!("invalid UTF-8 in NDJSON line: {error}"))
    })?;
    if line.trim().is_empty() {
        Ok(None)
    } else {
        Ok(Some(line))
    }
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
    /// ID from Ollama, which most versions do not send.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_call_id: Option<ProviderCallId>,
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
    let mut parser = OllamaNdjsonParser::new(
        ctx,
        call_ids,
        thinking_callback,
        event_tx,
        None,
        oms_provider_support::TurnAckTracker::new(),
    );
    for chunk in chunks {
        parser.push(chunk).await?;
    }
    parser.finish().await
}

/// Finalized stream attempt result prior to emitting deferred terminal events (`CS-83`).
pub(crate) enum ParsedTurnOutcome {
    /// All events of the turn were already sent downstream.
    Delivered(ProviderTurnResult),
    /// The reply was empty and no observable output delta was sent (though `RequestAcknowledged`
    /// may already have been emitted on the first NDJSON record), so the request can be repeated.
    Empty(ProviderTurnResult),
}

impl ParsedTurnOutcome {
    /// Emit deferred lifecycle events (`RequestAcknowledged` if not yet sent, `UsageUpdate`,
    /// `Completed`) once the retry loop decides to accept an empty turn result.
    pub(crate) async fn commit(
        self,
        acknowledged_at_unix_ms: u64,
        event_tx: &mpsc::Sender<ProviderEvent>,
        ack_tracker: &oms_provider_support::TurnAckTracker,
    ) -> Result<ProviderTurnResult, OllamaError> {
        match self {
            Self::Delivered(result) => Ok(result),
            Self::Empty(result) => {
                if ack_tracker.claim_first() {
                    send_event(
                        event_tx,
                        ProviderEvent::RequestAcknowledged {
                            response_id: None,
                            acknowledged_at_unix_ms,
                        },
                    )
                    .await?;
                }
                send_event(event_tx, ProviderEvent::UsageUpdate(result.usage)).await?;
                send_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
                Ok(result)
            }
        }
    }
}

/// Parser of an NDJSON stream that sends the events of each line as soon as it is complete.
pub(crate) struct OllamaNdjsonParser<'a> {
    ctx: &'a ParseContext,
    call_ids: &'a LogicalCallIdAllocator,
    thinking_callback: Option<&'a ThinkingCallback>,
    event_tx: &'a mpsc::Sender<ProviderEvent>,
    replay_store: Option<&'a dyn ReplayPayloadStore>,
    ack_tracker: oms_provider_support::TurnAckTracker,
    framer: NdjsonLineFramer,
    state: OllamaStreamState,
}

impl<'a> OllamaNdjsonParser<'a> {
    pub(crate) fn new(
        ctx: &'a ParseContext,
        call_ids: &'a LogicalCallIdAllocator,
        thinking_callback: Option<&'a ThinkingCallback>,
        event_tx: &'a mpsc::Sender<ProviderEvent>,
        replay_store: Option<&'a dyn ReplayPayloadStore>,
        ack_tracker: oms_provider_support::TurnAckTracker,
    ) -> Self {
        Self {
            ctx,
            call_ids,
            thinking_callback,
            event_tx,
            replay_store,
            ack_tracker,
            framer: NdjsonLineFramer::new(ctx.max_line_bytes),
            state: OllamaStreamState::default(),
        }
    }

    /// Whether any observable assistant output delta has already been emitted downstream (`R9`, `R13`).
    pub(crate) const fn emitted_any_delta(&self) -> bool {
        self.state.emitted_any_delta
    }

    /// Read the next bytes.
    pub(crate) async fn push(&mut self, chunk: &[u8]) -> Result<(), OllamaError> {
        for line in self.framer.push(chunk)? {
            self.handle_line(&line).await?;
        }
        Ok(())
    }

    /// End the stream and return the finalized turn outcome (deferring terminal events for empty
    /// completions so the retry loop can safely retry without duplicating events).
    pub(crate) async fn finish_outcome(mut self) -> Result<ParsedTurnOutcome, OllamaError> {
        if let Some(trailing) = self.framer.finish()? {
            self.handle_line(&trailing).await?;
        }
        self.state
            .finalize(
                self.ctx,
                self.call_ids,
                self.thinking_callback,
                self.event_tx,
                self.replay_store,
                &self.ack_tracker,
            )
            .await
    }

    /// End the stream, commit any deferred terminal events, and return the turn.
    pub(crate) async fn finish(self) -> Result<ProviderTurnResult, OllamaError> {
        let now_unix_ms = self.ctx.now_unix_ms;
        let event_tx = self.event_tx;
        let ack_tracker = self.ack_tracker.clone();
        let outcome = self.finish_outcome().await?;
        outcome.commit(now_unix_ms, event_tx, &ack_tracker).await
    }

    async fn handle_line(&mut self, line: &str) -> Result<(), OllamaError> {
        self.state
            .handle_line(
                line,
                self.ctx,
                self.thinking_callback,
                self.event_tx,
                &self.ack_tracker,
            )
            .await
    }
}

#[derive(Default)]
struct OllamaStreamState {
    emitted_any_delta: bool,
    saw_done: bool,
    done_reason: Option<String>,
    thinking_buf: String,
    text_buf: String,
    think_splitter: ThinkTagStreamSplitter,
    pending_tool_calls: Vec<PendingToolCall>,
    usage: TokenUsage,
}

impl OllamaStreamState {
    async fn ensure_acknowledged(
        ctx: &ParseContext,
        event_tx: &mpsc::Sender<ProviderEvent>,
        ack_tracker: &oms_provider_support::TurnAckTracker,
    ) -> Result<(), OllamaError> {
        if ack_tracker.claim_first() {
            send_event(
                event_tx,
                ProviderEvent::RequestAcknowledged {
                    response_id: None,
                    acknowledged_at_unix_ms: ctx.now_unix_ms,
                },
            )
            .await?;
        }
        Ok(())
    }

    async fn handle_line(
        &mut self,
        line: &str,
        ctx: &ParseContext,
        thinking_callback: Option<&ThinkingCallback>,
        event_tx: &mpsc::Sender<ProviderEvent>,
        ack_tracker: &oms_provider_support::TurnAckTracker,
    ) -> Result<(), OllamaError> {
        let record: Value = serde_json::from_str(line).map_err(|error| {
            OllamaError::MalformedResponse(format!("invalid JSON in Ollama NDJSON line: {error}"))
        })?;
        let Some(obj) = record.as_object() else {
            return Err(OllamaError::MalformedResponse(
                "Ollama NDJSON record must be a JSON object".to_owned(),
            ));
        };

        // Top-level Ollama error record (e.g. `{"error": "model not found"}`).
        if let Some(err_val) = obj.get("error").filter(|error| !error.is_null()) {
            let msg = err_val.as_str().map_or_else(
                || scrub_error_message(&err_val.to_string()),
                scrub_error_message,
            );
            if !msg.is_empty() {
                return Err(OllamaError::ProviderStreamError { message: msg });
            }
        }

        // Emit RequestAcknowledged immediately on the first valid non-error record (at most once
        // across all retry attempts of a turn) so pre-delta disconnects or tool-call aborts still
        // record Acknowledged rather than DeliveryUnknown.
        Self::ensure_acknowledged(ctx, event_tx, ack_tracker).await?;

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
                        self.emitted_any_delta = true;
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

            // `prompt_eval_count` includes the cached tokens, and so does `input_tokens`.
            let prompt_total = obj
                .get("prompt_eval_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let cached = obj
                .get("prompt_eval_cached_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let eval = obj.get("eval_count").and_then(Value::as_u64).unwrap_or(0);
            self.usage.cached_input_tokens = cached.min(prompt_total);
            self.usage.input_tokens = prompt_total;
            self.usage.output_tokens = eval;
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
        self.emitted_any_delta = true;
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
        replay_store: Option<&dyn ReplayPayloadStore>,
        ack_tracker: &oms_provider_support::TurnAckTracker,
    ) -> Result<ParsedTurnOutcome, OllamaError> {
        if !self.saw_done {
            return Err(OllamaError::MalformedResponse(
                "Ollama stream ended before the `done` record, so the reply is incomplete"
                    .to_owned(),
            ));
        }

        // Flush any held-back bytes from the inline `<think>` splitter.
        let tail = self.think_splitter.finish();
        if !tail.thinking_delta.is_empty() {
            Self::ensure_acknowledged(ctx, event_tx, ack_tracker).await?;
            self.emit_thinking(&tail.thinking_delta, thinking_callback, event_tx)
                .await?;
        }
        if !tail.text_delta.is_empty() {
            Self::ensure_acknowledged(ctx, event_tx, ack_tracker).await?;
            self.text_buf.push_str(&tail.text_delta);
            self.emitted_any_delta = true;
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
        let mut validated_calls: Vec<(ToolCallSpec, String)> =
            Vec::with_capacity(self.pending_tool_calls.len());

        for (idx, pending) in std::mem::take(&mut self.pending_tool_calls)
            .into_iter()
            .enumerate()
        {
            let logical_call_id = call_ids.allocate()?;

            if pending.name.trim().is_empty() {
                return Err(OllamaError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::MissingToolName,
                    logical_call_ids: vec![logical_call_id],
                    native_call_id: pending.explicit_id,
                    detail: format!("Ollama tool_call at index {idx} omitted function.name"),
                });
            }

            let provider_call_id = if let Some(raw_id) = pending.explicit_id {
                if raw_id.trim().is_empty() {
                    return Err(OllamaError::MalformedNativeCorrelation {
                        kind: MalformedCorrelationKind::EmptyExplicitCallId,
                        logical_call_ids: vec![logical_call_id],
                        native_call_id: None,
                        detail: format!(
                            "Ollama tool_call `{}` at index {idx} carried an empty explicit id",
                            scrub_error_label(&pending.name)
                        ),
                    });
                }
                if let Some(&first_logical) = seen_explicit_ids.get(&raw_id) {
                    return Err(OllamaError::MalformedNativeCorrelation {
                        kind: MalformedCorrelationKind::DuplicateCallId,
                        logical_call_ids: vec![first_logical, logical_call_id],
                        native_call_id: Some(raw_id.clone()),
                        detail: format!(
                            "Ollama tool_calls batch contained duplicate explicit call id `{}`",
                            scrub_error_label(&raw_id)
                        ),
                    });
                }
                seen_explicit_ids.insert(raw_id.clone(), logical_call_id);
                Some(ProviderCallId::new(raw_id)?)
            } else {
                // The wire protocol has no call IDs, and results are matched by order.
                None
            };

            let spec = ToolCallSpec {
                logical_call_id,
                provider_call_id,
                provider_item_id: None,
                execution_owner: ExecutionOwner::Host,
                tool_name: pending.name,
                arguments_json: pending.arguments_json,
            };
            validated_calls.push((spec, pending.raw_arguments_json));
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

        let finish_reason =
            map_done_reason(self.done_reason.as_deref(), !validated_calls.is_empty());

        // Defer lifecycle events for completely empty completions so the pre-delta retry loop
        // can discard and retry without sending duplicate `Completed` / `UsageUpdate` events.
        if !self.emitted_any_delta
            && validated_calls.is_empty()
            && self.thinking_buf.is_empty()
            && self.text_buf.is_empty()
        {
            let result = ProviderTurnResult {
                response_id: None,
                assistant_content: Vec::new(),
                tool_calls: Vec::new(),
                finish_reason,
                usage: self.usage,
                replay_attachments: Vec::new(),
                continuation: None,
            };
            return Ok(ParsedTurnOutcome::Empty(result));
        }

        Self::ensure_acknowledged(ctx, event_tx, ack_tracker).await?;
        send_event(event_tx, ProviderEvent::UsageUpdate(self.usage)).await?;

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
        for (spec, raw_args) in validated_calls {
            let logical_id = spec.logical_call_id;
            correlations.push(OllamaCallCorrelation {
                logical_call_id: logical_id,
                provider_call_id: spec.provider_call_id.clone(),
                tool_name: spec.tool_name.clone(),
            });
            assistant_content.push(ContentBlock::ToolCall(spec.clone()));
            self.emitted_any_delta = true;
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
            let bytes = serde_json::to_vec(&payload)
                .map_err(|error| OllamaError::Json(error.to_string()))?;
            let payload_ref = store_verified_payload(replay_store, bytes)?;
            let attachment = ReplayAttachment {
                owner: ModuleId::new(PROVIDER_MODULE_ID)?,
                format_version: semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
                    .map_err(|error| OllamaError::MalformedResponse(error.to_string()))?,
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
        Ok(ParsedTurnOutcome::Delivered(result))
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
        Some(Value::String(id)) => Some(id.clone()),
        Some(other) => {
            return Err(OllamaError::MalformedResponse(format!(
                "Ollama tool_calls[].id must be a string, got {}",
                scrub_error_label(&other.to_string())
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
            let raw = serde_json::to_string(&val)
                .map_err(|error| OllamaError::Json(error.to_string()))?;
            (val, raw)
        }
        Some(Value::String(raw_str)) => {
            if raw_str.trim().is_empty() {
                (Value::Object(serde_json::Map::new()), "{}".to_owned())
            } else {
                let parsed: Value = serde_json::from_str(raw_str).map_err(|error| {
                    OllamaError::MalformedResponse(format!(
                        "malformed stringified JSON in tool_call `{}` arguments: {error}",
                        scrub_error_label(&name)
                    ))
                })?;
                if !parsed.is_object() {
                    return Err(OllamaError::MalformedResponse(format!(
                        "stringified tool_call `{}` arguments must decode to a JSON object",
                        scrub_error_label(&name)
                    )));
                }
                (parsed, raw_str.clone())
            }
        }
        Some(other) => {
            return Err(OllamaError::MalformedResponse(format!(
                "tool_call `{}` arguments must be a JSON object or JSON object string, got {}",
                scrub_error_label(&name),
                scrub_error_label(&other.to_string())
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

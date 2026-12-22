//! Native Ollama `/api/chat` JSON request encoder (RFC-0001 v5 §4.4 Slot 1, R9–R11, B4).
//!
//! Encodes a frozen [`ProviderRequestPlan`] into Ollama's native `/api/chat` payload:
//! - `model`: effective model name
//! - `messages`: `system`, `user`, `assistant` (with `thinking` & `tool_calls`), and
//!   `tool` (with `tool_name` & `content`, preserving non-empty error content invariant)
//! - `tools`: `[{ "type": "function", "function": { "name", "description", "parameters" } }]`
//!   sanitized through [`crate::schema::sanitize_schema_for_ollama`]
//! - `think`: mapped via [`crate::config::map_ollama_think`]
//! - `options`: `num_ctx`, `temperature`, `num_predict`, `top_p`, `top_k`
//! - `stream`: `true` (default).

use std::collections::HashSet;

use oms_contracts::{
    CanonicalMessage, ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, MessageRole,
    ProviderCallId, ProviderRequestPlan, ReplayCompatibilityKey, ToolDescriptor, ToolOutcome,
    ToolResultBlock,
};
use oms_provider_support::{
    extract_host_call_order, resolve_request_contributions, turn_local_position,
};
pub use oms_sdk::{ContributionResolver, InMemoryContributionResolver};
use serde_json::{Map, Value, json};

use crate::{
    config::{OllamaChatConfig, PROVIDER_MODULE_ID, map_ollama_think},
    error::OllamaError,
    parse::strip_leading_think_tags,
    schema::sanitize_schema_for_ollama,
};

/// Options controlling Ollama `/api/chat` request encoding.
#[derive(Default)]
pub struct EncodeOptions<'a> {
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new() -> Self {
        Self {
            contribution_resolver: None,
        }
    }

    pub const fn with_contribution_resolver(
        mut self,
        resolver: &'a dyn ContributionResolver,
    ) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }
}

/// Output of encoding a [`ProviderRequestPlan`] into an Ollama `/api/chat` request.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedOllamaRequest {
    pub model: String,
    pub body: Value,
    pub body_bytes: Vec<u8>,
    pub next_projection_digest: ContentDigest,
    pub covered_entries: Vec<u64>,
    pub compatibility_key: ReplayCompatibilityKey,
}

/// Resolve effective Ollama model name (`plan.model` falls back to `config.model`).
pub fn effective_model<'a>(config: &'a OllamaChatConfig, plan: &'a ProviderRequestPlan) -> &'a str {
    let trimmed = plan.model.trim();
    if trimmed.is_empty() {
        config.model.as_str()
    } else {
        trimmed
    }
}

/// Compute a deterministic projection digest covering canonical messages and tools.
pub fn compute_projection_digest(
    config: &OllamaChatConfig,
    plan: &ProviderRequestPlan,
) -> Result<ContentDigest, OllamaError> {
    let digest_input = json!({
        "provider": PROVIDER_MODULE_ID,
        "endpoint": config.endpoint_url,
        "model": effective_model(config, plan),
        "messages": plan.messages,
        "tools": plan.tools.iter().map(|tool| &tool.tool_id).collect::<Vec<_>>(),
    });
    let bytes =
        serde_json::to_vec(&digest_input).map_err(|error| OllamaError::Json(error.to_string()))?;
    Ok(ContentDigest::sha256_of(&bytes))
}

/// Encode a canonical [`ToolDescriptor`] into an Ollama `type: "function"` tool definition
/// with parameters sanitized through [`sanitize_schema_for_ollama`].
pub fn encode_ollama_tool(desc: &ToolDescriptor) -> Value {
    let raw_schema = if desc.input_schema_json.is_object() {
        &desc.input_schema_json
    } else {
        &Value::Object(Map::new())
    };
    let sanitized = sanitize_schema_for_ollama(raw_schema);
    json!({
        "type": "function",
        "function": {
            "name": desc.tool_id,
            "description": desc.description,
            "parameters": sanitized
        }
    })
}

/// Render a canonical [`ToolOutcome`] into plain text enforcing a non-empty message on failures.
pub fn encode_tool_outcome(outcome: &ToolOutcome) -> String {
    match outcome {
        ToolOutcome::Completed { output } => {
            let mut parts = Vec::new();
            for block in &output.content_blocks {
                match block {
                    ContentBlock::Text { text } if !text.is_empty() => parts.push(text.clone()),
                    ContentBlock::ArtifactRef {
                        blob_ref,
                        media_type,
                        label,
                    } => {
                        let lbl = label.as_deref().unwrap_or("artifact");
                        parts.push(format!("[{lbl}: {media_type} ({blob_ref})]"));
                    }
                    ContentBlock::Redacted { reason, .. } => {
                        parts.push(format!("[redacted: {reason}]"));
                    }
                    _ => {}
                }
            }
            let joined = parts.join("\n");
            if output.is_error && joined.trim().is_empty() {
                "Tool execution returned an error.".to_owned()
            } else {
                joined
            }
        }
        ToolOutcome::Failed {
            error_code,
            message,
            retryable,
        } => {
            if message.trim().is_empty() {
                format!("Tool failed [{error_code}] (retryable={retryable}).")
            } else {
                format!("Tool failed [{error_code}] (retryable={retryable}): {message}")
            }
        }
        ToolOutcome::Denied {
            reason,
            hard_denial,
        } => {
            if reason.trim().is_empty() {
                format!("Tool execution denied (hard_denial={hard_denial}).")
            } else {
                format!("Tool execution denied (hard_denial={hard_denial}): {reason}")
            }
        }
        ToolOutcome::Cancelled {
            reason,
            non_execution_proven,
        } => {
            if reason.trim().is_empty() {
                format!("Tool execution cancelled (non_execution_proven={non_execution_proven}).")
            } else {
                format!(
                    "Tool execution cancelled (non_execution_proven={non_execution_proven}): {reason}"
                )
            }
        }
        ToolOutcome::OutcomeUnknown {
            reason,
            last_observed_state,
        } => {
            if reason.trim().is_empty() {
                format!(
                    "Tool execution outcome unknown (last_observed_state={last_observed_state:?})."
                )
            } else {
                format!(
                    "Tool execution outcome unknown (last_observed_state={last_observed_state:?}): {reason}"
                )
            }
        }
    }
}

/// Encode a frozen [`ProviderRequestPlan`] into an Ollama `/api/chat` request.
pub fn encode_ollama_chat_request(
    config: &OllamaChatConfig,
    plan: &ProviderRequestPlan,
) -> Result<EncodedOllamaRequest, OllamaError> {
    encode_ollama_chat_request_with_options(config, plan, &EncodeOptions::default())
}

/// Encode a frozen [`ProviderRequestPlan`] into an Ollama `/api/chat` request with
/// optional frozen [`ContributionResolver`].
pub fn encode_ollama_chat_request_with_options(
    config: &OllamaChatConfig,
    plan: &ProviderRequestPlan,
    opts: &EncodeOptions<'_>,
) -> Result<EncodedOllamaRequest, OllamaError> {
    config.validate()?;
    let model = effective_model(config, plan).to_owned();
    let compatibility_key = config.compatibility_key_for_model(&model);

    let mut messages: Vec<Value> = Vec::new();
    let mut static_system_prefix_count = 0usize;

    if let Some(ref sys) = config.system_override {
        if !sys.trim().is_empty() {
            messages.push(json!({ "role": "system", "content": sys }));
            static_system_prefix_count += 1;
        }
    }
    let embedded_injection_ids: HashSet<&str> = plan
        .messages
        .iter()
        .flat_map(|message| &message.injection_receipts)
        .map(|receipt| receipt.injection_id.as_str())
        .collect();
    let contributions = resolve_request_contributions(
        plan,
        &embedded_injection_ids,
        opts.contribution_resolver,
        None,
    )?;
    for text in contributions.system {
        messages.push(json!({ "role": "system", "content": text }));
        static_system_prefix_count += 1;
    }
    // Memory has no system authority.
    messages.extend(contributions.prefix.iter().map(|text| user_message(text)));
    let turn_local_index = turn_local_position(&plan.messages);
    let mut turn_local = contributions
        .turn_local
        .iter()
        .map(|text| user_message(text));

    let mut covered_entries = Vec::with_capacity(plan.messages.len());
    let mut call_order: Vec<(LogicalCallId, Option<ProviderCallId>)> = Vec::new();
    let mut remaining = plan.messages.as_slice();

    while let Some((msg, rest)) = remaining.split_first() {
        if covered_entries.len() == turn_local_index {
            messages.extend(&mut turn_local);
        }
        covered_entries.push(msg.entry_id);
        remaining = rest;
        match msg.role {
            MessageRole::System | MessageRole::Developer => {
                let text = join_text_blocks(&msg.content);
                if !text.is_empty() {
                    messages.push(json!({ "role": "system", "content": text }));
                }
            }
            MessageRole::User => {
                let text = join_text_blocks(&msg.content);
                messages.push(json!({ "role": "user", "content": text }));
            }
            MessageRole::Assistant => {
                call_order = extract_host_call_order(msg);
                let mut text_parts: Vec<String> = Vec::new();
                let mut thinking_parts: Vec<String> = Vec::new();
                let mut tool_calls: Vec<Value> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } => {
                            let cleaned = if config.strip_thinking_history {
                                strip_leading_think_tags(text)
                            } else {
                                text.clone()
                            };
                            if !cleaned.is_empty() {
                                text_parts.push(cleaned);
                            }
                        }
                        ContentBlock::Reasoning { text, .. } => {
                            if !config.strip_thinking_history && !text.is_empty() {
                                thinking_parts.push(text.clone());
                            }
                        }
                        ContentBlock::ToolCall(spec) => {
                            if spec.execution_owner != ExecutionOwner::Host {
                                continue;
                            }
                            let args = if spec.arguments_json.is_object() {
                                spec.arguments_json.clone()
                            } else {
                                json!({})
                            };
                            let idx = tool_calls.len();
                            tool_calls.push(json!({
                                "type": "function",
                                "function": {
                                    "index": idx,
                                    "name": spec.tool_name,
                                    "arguments": args
                                }
                            }));
                        }
                        _ => {}
                    }
                }

                let mut obj = Map::new();
                obj.insert("role".to_owned(), Value::String("assistant".to_owned()));
                obj.insert("content".to_owned(), Value::String(text_parts.join("\n")));
                if !thinking_parts.is_empty() {
                    obj.insert(
                        "thinking".to_owned(),
                        Value::String(thinking_parts.join("\n")),
                    );
                }
                if !tool_calls.is_empty() {
                    obj.insert("tool_calls".to_owned(), Value::Array(tool_calls));
                }
                messages.push(Value::Object(obj));
            }
            MessageRole::Tool => {
                let mut results: Vec<&ToolResultBlock> = tool_results(msg).collect();
                while let Some((next, rest)) = remaining
                    .split_first()
                    .filter(|(next, _)| next.role == MessageRole::Tool)
                {
                    covered_entries.push(next.entry_id);
                    results.extend(tool_results(next));
                    remaining = rest;
                }
                // Ollama has no call IDs. It matches results to calls by their order.
                results.sort_by_key(|result| {
                    call_order
                        .iter()
                        .position(|(call_id, _)| *call_id == result.logical_call_id)
                        .unwrap_or(usize::MAX)
                });
                for result in results {
                    messages.push(json!({
                        "role": "tool",
                        "tool_name": result.tool_name,
                        "content": encode_tool_outcome(&result.outcome)
                    }));
                }
            }
        }
    }

    // Without a user message they come last.
    messages.extend(turn_local);

    // Match upstream ollama.ts (#7465): if a request carries no `user` message at all,
    // demote the last non-prefix `system` turn to `user` so Ollama doesn't exit with
    // empty `done_reason: "load"`.
    let has_user = messages
        .iter()
        .any(|message| message.get("role").and_then(Value::as_str) == Some("user"));
    if !has_user && messages.len() > static_system_prefix_count {
        for message in messages.iter_mut().skip(static_system_prefix_count).rev() {
            if message.get("role").and_then(Value::as_str) == Some("system") {
                if let Some(obj) = message.as_object_mut() {
                    obj.insert("role".to_owned(), Value::String("user".to_owned()));
                }
                break;
            }
        }
    }

    let mut root = Map::new();
    root.insert("model".to_owned(), Value::String(model.clone()));
    root.insert("messages".to_owned(), Value::Array(messages));

    if !plan.tools.is_empty() {
        let tools: Vec<Value> = plan.tools.iter().map(encode_ollama_tool).collect();
        root.insert("tools".to_owned(), Value::Array(tools));
    }

    if let Some(think) = map_ollama_think(config.reasoning_effort, config.boolean_thinking) {
        root.insert(
            "think".to_owned(),
            serde_json::to_value(think).map_err(|error| OllamaError::Json(error.to_string()))?,
        );
    }

    if !config.options.is_empty() {
        root.insert(
            "options".to_owned(),
            serde_json::to_value(&config.options)
                .map_err(|error| OllamaError::Json(error.to_string()))?,
        );
    }

    root.insert("stream".to_owned(), Value::Bool(config.stream));

    let body = Value::Object(root);
    let body_bytes =
        serde_json::to_vec(&body).map_err(|error| OllamaError::Json(error.to_string()))?;
    let next_projection_digest = compute_projection_digest(config, plan)?;

    Ok(EncodedOllamaRequest {
        model,
        body,
        body_bytes,
        next_projection_digest,
        covered_entries,
        compatibility_key,
    })
}

fn user_message(text: &str) -> Value {
    json!({ "role": "user", "content": text })
}

fn tool_results(message: &CanonicalMessage) -> impl Iterator<Item = &ToolResultBlock> {
    message.content.iter().filter_map(|block| match block {
        ContentBlock::ToolResult(result) => Some(result),
        _ => None,
    })
}

fn join_text_blocks(blocks: &[ContentBlock]) -> String {
    let mut parts = Vec::new();
    for block in blocks {
        match block {
            ContentBlock::Text { text } => parts.push(text.clone()),
            ContentBlock::Redacted { reason, .. } => parts.push(format!("[redacted: {reason}]")),
            _ => {}
        }
    }
    parts.join("\n")
}

//! Error definitions for `oms-provider-ollama` (RFC-0001 v5 §4.4 Slot 1, R19, B4, B5).

use std::{fmt, time::Duration};

use oms_contracts::{ContractError, LogicalCallId};
use oms_provider_support::{
    ImageEncodeError, LogicalCallIdsExhausted, StreamReceiverClosed, UnresolvedContribution,
};
use oms_sdk::SdkError;
use thiserror::Error;

/// Classification of an RFC-0001 B4 malformed native correlation failure for Ollama `tool_calls`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MalformedCorrelationKind {
    /// Two or more tool calls in the same turn carried the same explicit native call ID.
    DuplicateCallId,
    /// A tool call explicitly supplied an empty or whitespace-only native call ID.
    EmptyExplicitCallId,
    /// A tool call omitted or supplied an empty `function.name`.
    MissingToolName,
}

impl fmt::Display for MalformedCorrelationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateCallId => f.write_str("duplicate_call_id"),
            Self::EmptyExplicitCallId => f.write_str("empty_explicit_call_id"),
            Self::MissingToolName => f.write_str("missing_tool_name"),
        }
    }
}

/// Typed errors produced by `oms-provider-ollama` across configuration validation,
/// request encoding, incremental NDJSON streaming, B4 correlation, and brokered HTTP.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum OllamaError {
    /// RFC-0001 B4: Duplicate explicit call ID, empty explicit call ID, or missing tool name.
    /// Rejected fail-closed BEFORE emitting `ToolCallProposed` or `Completed`.
    #[error("MalformedNativeCorrelation ({kind}): {detail}")]
    MalformedNativeCorrelation {
        kind: MalformedCorrelationKind,
        logical_call_ids: Vec<LogicalCallId>,
        native_call_id: Option<String>,
        detail: String,
    },

    /// Invalid provider configuration or forbidden redirect policy.
    #[error("invalid Ollama provider config: {0}")]
    InvalidConfig(String),

    /// HTTP credential broker returned a non-2xx status code.
    #[error("Ollama HTTP error {status}: {body_excerpt}")]
    HttpStatus {
        status: u16,
        body_excerpt: String,
        retryable: bool,
        retry_after: Option<Duration>,
    },

    /// Ollama emitted a top-level NDJSON `{"error": "..."}` record or an invalid load stop.
    #[error("Ollama stream error: {message}")]
    ProviderStreamError { message: String },

    /// An incoming NDJSON line exceeded the configured byte ceiling (OOM guard).
    #[error("NDJSON line exceeded maximum allowed size of {max_bytes} bytes")]
    LineLimitExceeded { max_bytes: usize },

    /// Response NDJSON line, UTF-8 encoding, or tool arguments were malformed.
    #[error("malformed Ollama response: {0}")]
    MalformedResponse(String),

    /// Checked non-wrapping identifier counter overflowed `u64::MAX`.
    #[error("checked identifier overflow: {0}")]
    IdOverflow(String),

    /// A prompt contribution of the plan has no stored text.
    #[error(transparent)]
    UnresolvedContribution(#[from] UnresolvedContribution),

    /// Multimodal inline image validation, size-cap, digest, or payload lookup failed fail-closed.
    #[error("image encoding error: {0}")]
    ImageEncode(#[from] ImageEncodeError),

    /// JSON encoding or decoding failure.
    #[error("JSON codec error: {0}")]
    Json(String),

    /// Downstream `mpsc::Sender<ProviderEvent>` receiver was dropped mid-stream.
    #[error("provider event stream receiver dropped")]
    StreamReceiverClosed,

    /// Underlying `oms-contracts` validation failure.
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),

    /// Underlying `oms-sdk` / `HttpCredentialBroker` transport or capability failure.
    #[error("broker error: {0}")]
    Broker(#[from] SdkError),
}

impl OllamaError {
    /// Returns `true` if this error is an RFC-0001 B4 malformed native correlation rejection.
    pub const fn is_malformed_native_correlation(&self) -> bool {
        matches!(self, Self::MalformedNativeCorrelation { .. })
    }
}

impl From<LogicalCallIdsExhausted> for OllamaError {
    fn from(error: LogicalCallIdsExhausted) -> Self {
        Self::IdOverflow(error.to_string())
    }
}

impl From<StreamReceiverClosed> for OllamaError {
    fn from(_: StreamReceiverClosed) -> Self {
        Self::StreamReceiverClosed
    }
}

impl From<OllamaError> for SdkError {
    fn from(err: OllamaError) -> Self {
        match err {
            OllamaError::Broker(sdk_err) => sdk_err,
            OllamaError::Contract(contract_err) => Self::Contract(contract_err),
            OllamaError::InvalidConfig(msg) => Self::InvalidArgument(msg),
            OllamaError::HttpStatus {
                status,
                ref body_excerpt,
                retryable,
                retry_after,
            } => {
                let context_overflow = is_ollama_context_overflow(status, body_excerpt);
                Self::ProviderRejected {
                    status,
                    retryable,
                    retry_after,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            OllamaError::ImageEncode(img_err) => match img_err {
                ImageEncodeError::UnsupportedMediaType { .. }
                | ImageEncodeError::EmptyPayload { .. }
                | ImageEncodeError::PayloadTooLarge { .. }
                | ImageEncodeError::NotContentAddressed { .. } => {
                    Self::InvalidArgument(img_err.to_string())
                }
                ImageEncodeError::MissingPayload { .. } => Self::NotFound(img_err.to_string()),
                ImageEncodeError::DigestMismatch(_) => Self::Internal(img_err.to_string()),
            },
            OllamaError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            OllamaError::MalformedNativeCorrelation { .. }
            | OllamaError::ProviderStreamError { .. }
            | OllamaError::LineLimitExceeded { .. }
            | OllamaError::MalformedResponse(_)
            | OllamaError::IdOverflow(_)
            | OllamaError::UnresolvedContribution(_)
            | OllamaError::Json(_) => Self::Internal(err.to_string()),
        }
    }
}

pub(crate) fn is_ollama_context_overflow(status: u16, body_excerpt: &str) -> bool {
    if status != 400 {
        return false;
    }

    let lower = body_excerpt.to_ascii_lowercase();
    lower.contains("exceeds the available context size")
        || lower.contains("context length")
        || lower.contains("exceeds the context")
        || lower.contains("maximum context")
        || lower.contains("prompt is too long")
        || lower.contains("too many tokens")
}

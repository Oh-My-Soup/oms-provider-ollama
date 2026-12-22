//! `oms-provider-ollama` — Native Ollama `/api/chat` NDJSON Provider for OMS v2
//! (Slot 1, RFC-0001 v5 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).
//!
//! # Key Guarantees
//! - `#![forbid(unsafe_code)]`
//! - **Native Ollama `/api/chat` NDJSON Protocol (`config.rs`, `encode.rs`, `parse.rs`, `provider.rs`)**:
//!   Normalizes base URLs (defaulting to `http://127.0.0.1:11434`, stripping trailing `/`
//!   and `/api`, appending `/api/chat`), maps reasoning effort via [`map_ollama_think`],
//!   and sanitizes draft-2020 JSON Schemas for Ollama's Go unmarshaller via
//!   [`sanitize_schema_for_ollama`].
//! - **UTF-8-Safe Bounded NDJSON Streaming & Inline `<think>` Splitting (`parse.rs`)**:
//!   Buffers raw bytes across arbitrary chunk splits with a strict per-line byte ceiling
//!   (`max_line_bytes`), forwards `message.thinking` and inline `<think>...</think>` into
//!   `ProviderEvent::ReasoningDelta` + optional [`ThinkingCallback`], and accepts both
//!   object and stringified JSON `tool_calls[].function.arguments`.
//! - **RFC-0001 B4 & B5 Enforcement**: Leaves the native call ID empty when Ollama omits it and
//!   sends tool results in the order of their calls, rejects duplicate/empty
//!   explicit call IDs or malformed arguments fail-closed, supports optional brokered
//!   Bearer authentication via [`oms_sdk::HttpCredentialBroker`] (`SecretHandleId`),
//!   and enforces [`oms_contracts::RedirectPolicy::DenyAll`].

#![forbid(unsafe_code)]

pub mod config;
pub mod encode;
pub mod error;
pub mod parse;
pub mod provider;
pub mod schema;

pub use config::{
    AtomicEpochProvider, Clock, DEFAULT_COMPAT_CLASS, DEFAULT_ENCODING_REV,
    DEFAULT_MAX_NDJSON_LINE_BYTES, DEFAULT_OLLAMA_CLOUD_BASE_URL, DEFAULT_OLLAMA_LOCAL_BASE_URL,
    DEFAULT_TIMEOUT_MS, EpochProvider, EpochSnapshot, FixedClock, LogicalCallIdAllocator,
    OLLAMA_CHAT_API_FAMILY, OllamaChatConfig, OllamaReasoningEffort, OllamaRuntimeOptions,
    OllamaThinkValue, PROVIDER_MODULE_ID, PROVIDER_VERSION, StaticEpochProvider, SystemClock,
    ThinkingCallback, map_ollama_think, model_family, normalize_base_url,
};
pub use encode::{
    ContributionResolver, EncodeOptions, EncodedOllamaRequest, InMemoryContributionResolver,
    compute_projection_digest, effective_model, encode_ollama_chat_request,
    encode_ollama_chat_request_with_options, encode_ollama_tool, encode_tool_outcome,
};
pub use error::{MalformedCorrelationKind, OllamaError};
pub use parse::{
    NdjsonLineFramer, OllamaCallCorrelation, OllamaCorrelationPayload, ParseContext,
    ThinkSplitChunk, ThinkTagStreamSplitter, parse_ollama_ndjson_bytes, parse_ollama_ndjson_chunks,
    strip_leading_think_tags,
};
pub use provider::OllamaChatProvider;
pub use schema::sanitize_schema_for_ollama;

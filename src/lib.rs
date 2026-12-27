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
//! - **Pre-Delta Transient HTTP & Empty-Completion Retry (`provider.rs`)**:
//!   Wraps pre-delta turns in [`oms_provider_support::run_pre_delta_turn`] with a
//!   bounded [`RetryPolicy`] honoring transient HTTP statuses (`408`/`424`/`429`/`502`/`503`/
//!   `504`/`529`, plus `500` on `https://ollama.com`) and `Retry-After` strictly before any
//!   assistant delta is emitted (`R9`, `R13`), plus safe benign empty-completion retry via
//!   [`oms_provider_support::is_benign_empty_completion`]. Request timeouts (`TimedOut`) and
//!   HTTP `500` from local/self-hosted servers are not retried so model loads are never restarted.
//! - **Multimodal `ImageRef` & `ModelRequestOptions` (`encode.rs`, `config.rs`)**:
//!   Resolves canonical `ContentBlock::ImageRef` blocks in both user and tool-result messages
//!   through [`ImagePayloadResolver`] into Ollama's native `message.images` raw-base64 array
//!   within the limits of one request, newest first (falling back to `[image_ref: ...]` placeholder
//!   text when an image does not fit, when no resolver is configured, when vision is disabled on the
//!   config, or when an image has an unsupported MIME type or is empty, missing, oversized or not
//!   content-addressed, while failing closed on digest mismatches)
//!   and implements [`oms_sdk::Provider::stream_turn_with_options`] mapping
//!   `SamplingParams` (`temperature`, `top_p`, `top_k`, `max_output_tokens` -> `num_predict`,
//!   `stop_sequences` -> `stop`).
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
    OllamaThinkValue, PROVIDER_MODULE_ID, PROVIDER_VERSION, RetryPolicy, StaticEpochProvider,
    SystemClock, ThinkingCallback, map_ollama_think, model_family, normalize_base_url,
};
pub use encode::{
    ContributionResolver, EncodeOptions, EncodedImageBlock, EncodedOllamaRequest, ImageEncodeError,
    ImagePayloadLookup, ImagePayloadResolver, InMemoryContributionResolver,
    InMemoryImagePayloadResolver, OLLAMA_MAX_REQUEST_IMAGE_BASE64_BYTES, OLLAMA_MAX_REQUEST_IMAGES,
    compute_projection_digest, effective_model, encode_ollama_chat_request,
    encode_ollama_chat_request_with_options, encode_ollama_tool,
};
pub use error::{MalformedCorrelationKind, OllamaError};
pub use parse::{
    NdjsonLineFramer, OllamaCallCorrelation, OllamaCorrelationPayload, ParseContext,
    ThinkSplitChunk, ThinkTagStreamSplitter, parse_ollama_ndjson_bytes, parse_ollama_ndjson_chunks,
    strip_leading_think_tags,
};
pub use provider::{MAX_OLLAMA_SHOW_RESPONSE_BYTES, OllamaChatProvider};
pub use schema::sanitize_schema_for_ollama;

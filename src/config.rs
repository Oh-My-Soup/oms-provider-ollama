//! Configuration, URL normalization and reasoning effort mapping (`map_ollama_think`) for
//! `oms-provider-ollama` (RFC-0001 v5 §4.3, §4.4 Slot 1, R19, B5).

use std::{cell::Cell, collections::BTreeMap};

use oms_contracts::{
    ProviderAccountAffinity, RedirectPolicy, ReplayCompatibilityKey, SecretHandleId,
};
pub use oms_provider_support::{LogicalCallIdAllocator, RetryPolicy, ThinkingCallback};
pub use oms_sdk::{
    AtomicEpochProvider, Clock, EpochProvider, EpochSnapshot, FixedClock, StaticEpochProvider,
    SystemClock,
};
use serde::{Deserialize, Serialize, Serializer};
use url::{SyntaxViolation, Url};

use crate::error::OllamaError;

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const PROVIDER_MODULE_ID: &str = "oms/provider-ollama";

/// Package version of `oms-provider-ollama`.
pub const PROVIDER_VERSION: &str = "0.1.0";

/// API family tag embedded in [`ReplayCompatibilityKey`].
pub const OLLAMA_CHAT_API_FAMILY: &str = "ollama_chat";

/// Default local Ollama server base URL.
pub const DEFAULT_OLLAMA_LOCAL_BASE_URL: &str = "http://127.0.0.1:11434";

/// Official Ollama Cloud base URL.
pub const DEFAULT_OLLAMA_CLOUD_BASE_URL: &str = "https://ollama.com";

/// Default model compatibility class for [`ReplayCompatibilityKey`].
pub const DEFAULT_COMPAT_CLASS: &str = "ollama-chat-v1";

/// Default encoding revision for [`ReplayCompatibilityKey`].
pub const DEFAULT_ENCODING_REV: &str = "ollama-chat-v1";

/// Default per-request HTTP timeout in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

/// Default hard cap on a single NDJSON line length (4 MiB) preventing OOM on malformed streams.
pub const DEFAULT_MAX_NDJSON_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Normalize an Ollama base URL and append `/api/chat`:
/// - Defaults to `http://127.0.0.1:11434` when `None` or blank (pass `Some("https://ollama.com")`
///   explicitly for Ollama Cloud).
/// - Parses and validates the base URL (requiring `http`/`https`, a host, exact `://` authority
///   syntax, and no userinfo, query, fragment, or path traversal) before stripping trailing `/` and
///   trailing `/api` (or `/api/chat`) from its path and appending `/api/chat`.
/// - Leaves invalid or rejected base URLs trimmed and unmodified so [`OllamaChatConfig::validate`]
///   rejects them fail-closed instead of rewriting them into a different host or query.
pub fn normalize_base_url(base_url: Option<&str>) -> String {
    let raw = base_url.map(str::trim).filter(|url| !url.is_empty());
    let base = raw.unwrap_or(DEFAULT_OLLAMA_LOCAL_BASE_URL);
    // Leave invalid base URLs unmodified so `OllamaChatConfig::validate` rejects them fail-closed.
    let Ok(mut parsed) = parse_validated_ollama_url(base) else {
        return base.to_owned();
    };
    let mut path = parsed.path().trim_end_matches('/');
    if let Some(without_chat) = path.strip_suffix("/api/chat") {
        path = without_chat.trim_end_matches('/');
    } else if let Some(without_api) = path.strip_suffix("/api") {
        path = without_api.trim_end_matches('/');
    }
    let normalized_path = format!("{path}/api/chat");
    parsed.set_path(&normalized_path);
    parsed.into()
}

fn parse_validated_ollama_url(raw: &str) -> Result<Url, OllamaError> {
    let violation = Cell::new(None);
    let log_violation = |found: SyntaxViolation| {
        if violation.get().is_none() {
            violation.set(Some(found));
        }
    };
    // The URL is not shown, because it can contain a password or a key.
    let parsed = Url::options()
        .syntax_violation_callback(Some(&log_violation))
        .parse(raw)
        .map_err(|error| {
            OllamaError::InvalidConfig(format!("invalid Ollama endpoint_url: {error}"))
        })?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(OllamaError::InvalidConfig(format!(
            "unsupported Ollama URL scheme `{}`; expected http or https",
            parsed.scheme()
        )));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(OllamaError::InvalidConfig(
            "Ollama endpoint_url must not contain embedded userinfo".to_owned(),
        ));
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return Err(OllamaError::InvalidConfig(
            "Ollama endpoint_url is missing a host".to_owned(),
        ));
    }
    if let Some(found) = violation.get() {
        return match found {
            SyntaxViolation::EmbeddedCredentials | SyntaxViolation::UnencodedAtSign => {
                Err(OllamaError::InvalidConfig(
                    "Ollama endpoint_url must not contain embedded userinfo".to_owned(),
                ))
            }
            SyntaxViolation::ExpectedDoubleSlash => Err(OllamaError::InvalidConfig(
                "invalid Ollama endpoint_url: expected `://` followed by a host".to_owned(),
            )),
            other => Err(OllamaError::InvalidConfig(format!(
                "invalid Ollama endpoint_url: {}",
                other.description()
            ))),
        };
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(OllamaError::InvalidConfig(
            "Ollama endpoint_url must not contain query parameters or fragments".to_owned(),
        ));
    }
    if has_path_traversal(raw, parsed.path()) {
        return Err(OllamaError::InvalidConfig(
            "Ollama endpoint_url path must not contain traversal segments".to_owned(),
        ));
    }
    Ok(parsed)
}

fn has_path_traversal(raw: &str, parsed_path: &str) -> bool {
    let raw_path = raw
        .split_once("://")
        .and_then(|(_, rest)| rest.split_once('/'))
        .map_or("", |(_, path)| path);
    let lower_raw_path = raw_path.to_ascii_lowercase();
    let lower_parsed_path = parsed_path.to_ascii_lowercase();
    raw_path.split('/').any(|segment| segment == "..")
        || parsed_path.split('/').any(|segment| segment == "..")
        || lower_raw_path.contains("%2e")
        || lower_raw_path.contains("%2f")
        || lower_raw_path.contains("%5c")
        || lower_parsed_path.contains("%2e")
        || lower_parsed_path.contains("%2f")
        || lower_parsed_path.contains("%5c")
}

/// Family of `model` for the replay compatibility key: the name without its tag, such as `qwen3`
/// for `qwen3:32b`. Ollama names the size and quantization in the tag.
pub fn model_family(model: &str) -> String {
    let name = model.trim().to_ascii_lowercase();
    match name.rsplit_once(':') {
        Some((family, tag)) if !tag.contains('/') => family.to_owned(),
        _ => name,
    }
}

/// OMS reasoning effort level mapped into Ollama's top-level `"think"` parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OllamaReasoningEffort {
    Off,
    Disabled,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
    Enabled,
}

/// Wire value serialized into Ollama's top-level `"think"` field (`bool` or effort level string).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OllamaThinkValue {
    Bool(bool),
    Level(&'static str),
}

impl Serialize for OllamaThinkValue {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            Self::Bool(enabled) => serializer.serialize_bool(*enabled),
            Self::Level(level) => serializer.serialize_str(level),
        }
    }
}

/// Map OMS reasoning effort into Ollama's `"think"` wire parameter:
/// - `Off` / `Disabled` -> `false`
/// - When `boolean_thinking == true`, any enabled effort -> `true`
/// - Otherwise: `Enabled` -> `true`, `Minimal` / `Low` -> `"low"`, `Medium` -> `"medium"`,
///   `High` -> `"high"`, `XHigh` / `Max` -> `"max"`.
pub const fn map_ollama_think(
    effort: Option<OllamaReasoningEffort>,
    boolean_thinking: bool,
) -> Option<OllamaThinkValue> {
    let Some(level) = effort else {
        return None;
    };
    match level {
        OllamaReasoningEffort::Off | OllamaReasoningEffort::Disabled => {
            Some(OllamaThinkValue::Bool(false))
        }
        _ if boolean_thinking => Some(OllamaThinkValue::Bool(true)),
        OllamaReasoningEffort::Enabled => Some(OllamaThinkValue::Bool(true)),
        OllamaReasoningEffort::Minimal | OllamaReasoningEffort::Low => {
            Some(OllamaThinkValue::Level("low"))
        }
        OllamaReasoningEffort::Medium => Some(OllamaThinkValue::Level("medium")),
        OllamaReasoningEffort::High => Some(OllamaThinkValue::Level("high")),
        OllamaReasoningEffort::XHigh | OllamaReasoningEffort::Max => {
            Some(OllamaThinkValue::Level("max"))
        }
    }
}

/// Optional Ollama runtime inference options emitted under `"options": { ... }`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OllamaRuntimeOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_predict: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
}

impl OllamaRuntimeOptions {
    pub fn is_empty(&self) -> bool {
        self.num_ctx.is_none()
            && self.temperature.is_none()
            && self.num_predict.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
            && self.stop.is_empty()
    }
}

/// Configuration for [`crate::OllamaChatProvider`].
///
/// Optionally carries an opaque [`SecretHandleId`] for Ollama Cloud or authenticated
/// gateways — NEVER holds raw API keys or bearer tokens (RFC-0001 R19, B5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaChatConfig {
    /// Resolved target `/api/chat` endpoint URL (produced via [`normalize_base_url`]).
    pub endpoint_url: String,
    /// Default model identifier (used when `ProviderRequestPlan::model` is empty).
    pub model: String,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`].
    pub account_affinity: ProviderAccountAffinity,
    /// Optional opaque host-brokered secret handle for Bearer auth (None for local Ollama).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secret_handle: Option<SecretHandleId>,
    /// Compatibility class scoped into [`ReplayCompatibilityKey`], together with the model
    /// family.
    pub compat_class: String,
    /// Encoding revision scoped into [`ReplayCompatibilityKey`].
    pub encoding_rev: String,
    /// Optional system prompt prepended as a `"system"` role message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_override: Option<String>,
    /// Optional reasoning effort mapped via [`map_ollama_think`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<OllamaReasoningEffort>,
    /// Emit boolean `think: true` instead of string effort levels when reasoning is enabled.
    #[serde(default)]
    pub boolean_thinking: bool,
    /// Strip historical assistant thinking on replay (for cloud models that reject it).
    #[serde(default)]
    pub strip_thinking_history: bool,
    /// Optional runtime inference options (`num_ctx`, `temperature`, `num_predict`, etc.).
    #[serde(default)]
    pub options: OllamaRuntimeOptions,
    /// Optional explicit Ollama `keep_alive` duration (e.g. `"0"`, `"30m"`, or `"24h"`).
    ///
    /// Left unset by default so the server's `OLLAMA_KEEP_ALIVE` policy stays in effect.
    /// Must be `"0"` or a Go duration string with explicit units (`ns`/`us`/`µs`/`ms`/`s`/`m`/`h`);
    /// bare numbers without units (such as `"-1"` or `"3600"`) are rejected by [`Self::validate`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_alive: Option<String>,
    /// Optional capability override indicating whether the configured model accepts multimodal
    /// `images` payloads. When `Some(false)`, `ImageRef` blocks degrade to placeholder text even
    /// when an [`oms_provider_support::ImagePayloadResolver`] is attached so text-only models
    /// (such as `qwen3:32b`) never fail with HTTP 400 on historical images.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_vision: Option<bool>,
    /// Optional extra HTTP headers (sanitized against `host` / credential smuggling).
    #[serde(default)]
    pub custom_headers: BTreeMap<String, String>,
    /// Redirect policy passed to [`oms_sdk::HttpCredentialBroker`]. Defaults to `DenyAll`.
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Per-request HTTP timeout in milliseconds.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Maximum allowed byte length for a single NDJSON line.
    #[serde(default = "default_max_line_bytes")]
    pub max_line_bytes: usize,
    /// Whether to request NDJSON streaming (`"stream": true`).
    #[serde(default = "default_true")]
    pub stream: bool,
    /// Bounded pre-delta transient HTTP and benign empty-completion retry policy (`R9`, `R13`).
    #[serde(default)]
    pub retry_policy: RetryPolicy,
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

const fn default_max_line_bytes() -> usize {
    DEFAULT_MAX_NDJSON_LINE_BYTES
}

const fn default_true() -> bool {
    true
}

impl OllamaChatConfig {
    /// Construct a new [`OllamaChatConfig`] normalizing `base_url` via [`normalize_base_url`]
    /// with secure defaults (`RedirectPolicy::DenyAll`, `stream: true`).
    pub fn new(
        base_url: Option<&str>,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
    ) -> Self {
        Self {
            endpoint_url: normalize_base_url(base_url),
            model: model.into(),
            account_affinity,
            secret_handle: None,
            compat_class: DEFAULT_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_ENCODING_REV.to_owned(),
            system_override: None,
            reasoning_effort: None,
            boolean_thinking: false,
            strip_thinking_history: false,
            options: OllamaRuntimeOptions::default(),
            keep_alive: None,
            supports_vision: None,
            custom_headers: BTreeMap::new(),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            max_line_bytes: DEFAULT_MAX_NDJSON_LINE_BYTES,
            stream: true,
            retry_policy: RetryPolicy::default(),
        }
    }

    pub fn with_secret_handle(mut self, secret_handle: SecretHandleId) -> Self {
        self.secret_handle = Some(secret_handle);
        self
    }

    pub fn with_system_override(mut self, system: impl Into<String>) -> Self {
        self.system_override = Some(system.into());
        self
    }

    pub fn with_reasoning_effort(mut self, effort: OllamaReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    pub fn with_boolean_thinking(mut self, boolean_thinking: bool) -> Self {
        self.boolean_thinking = boolean_thinking;
        self
    }

    pub fn with_strip_thinking_history(mut self, strip: bool) -> Self {
        self.strip_thinking_history = strip;
        self
    }

    pub fn with_options(mut self, options: OllamaRuntimeOptions) -> Self {
        self.options = options;
        self
    }

    pub fn with_num_ctx(mut self, num_ctx: u32) -> Self {
        self.options.num_ctx = Some(num_ctx);
        self
    }

    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.options.temperature = Some(temperature);
        self
    }

    pub fn with_num_predict(mut self, num_predict: u32) -> Self {
        self.options.num_predict = Some(num_predict);
        self
    }

    pub fn with_top_p(mut self, top_p: f64) -> Self {
        self.options.top_p = Some(top_p);
        self
    }

    pub fn with_top_k(mut self, top_k: u32) -> Self {
        self.options.top_k = Some(top_k);
        self
    }

    pub fn with_stop_sequences(mut self, stop: Vec<String>) -> Self {
        self.options.stop = stop;
        self
    }

    /// Set an explicit Ollama `keep_alive` duration override (e.g. `"0"`, `"30m"`, or `"24h"`).
    pub fn with_keep_alive(mut self, keep_alive: impl Into<String>) -> Self {
        self.keep_alive = Some(keep_alive.into());
        self
    }

    /// Explicitly indicate whether the target model supports multimodal `images` payloads.
    pub const fn with_supports_vision(mut self, supports_vision: bool) -> Self {
        self.supports_vision = Some(supports_vision);
        self
    }

    pub fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    pub fn with_custom_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.custom_headers.insert(name.into(), value.into());
        self
    }

    pub fn with_redirect_policy(mut self, redirect_policy: RedirectPolicy) -> Self {
        self.redirect_policy = redirect_policy;
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    pub fn with_max_line_bytes(mut self, max_line_bytes: usize) -> Self {
        self.max_line_bytes = max_line_bytes;
        self
    }

    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    /// Validate structural and security invariants (RFC-0001 R19, B5).
    pub fn validate(&self) -> Result<(), OllamaError> {
        let parsed = parse_validated_ollama_url(self.endpoint_url.trim())?;
        if !parsed.path().ends_with("/api/chat") {
            return Err(OllamaError::InvalidConfig(
                "Ollama endpoint_url path must end with `/api/chat`".to_owned(),
            ));
        }
        if self.model.trim().is_empty() {
            return Err(OllamaError::InvalidConfig(
                "model must not be empty".to_owned(),
            ));
        }
        if self.timeout_ms == 0 {
            return Err(OllamaError::InvalidConfig(
                "timeout_ms must be greater than zero".to_owned(),
            ));
        }
        if self.max_line_bytes == 0 {
            return Err(OllamaError::InvalidConfig(
                "max_line_bytes must be greater than zero".to_owned(),
            ));
        }
        if let Some(ref keep_alive) = self.keep_alive {
            Self::validate_ollama_keep_alive(keep_alive)?;
        }
        match &self.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(OllamaError::InvalidConfig(
                    "Ollama provider only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Returns `true` ONLY when `endpoint_url` targets Ollama Cloud (`https://ollama.com` or a
    /// subdomain thereof). Self-hosted local, LAN, and container Ollama servers return `false`.
    pub(crate) fn is_ollama_cloud_endpoint(&self) -> bool {
        let Ok(parsed) = Url::parse(self.endpoint_url.trim()) else {
            return false;
        };
        if !parsed.scheme().eq_ignore_ascii_case("https") {
            return false;
        }
        match parsed.host() {
            Some(url::Host::Domain(host)) => {
                let lower = host.trim_end_matches('.').to_ascii_lowercase();
                lower == "ollama.com" || lower.ends_with(".ollama.com")
            }
            Some(url::Host::Ipv4(_) | url::Host::Ipv6(_)) | None => false,
        }
    }

    /// Validate an Ollama `/api/chat` `keep_alive` duration string.
    ///
    /// Accepts `"0"` (immediate unload) or one or more Go `time.ParseDuration` segments with units
    /// (`ns`, `us`, `µs`, `μs`, `ms`, `s`, `m`, `h`), including a leading `+` or `-` (e.g. `"-1m"`
    /// to keep a model loaded indefinitely), while rejecting bare unitless numbers like `"-1"` or
    /// `"3600"` that Ollama rejects with HTTP 400 `"missing unit in duration"`.
    fn validate_ollama_keep_alive(raw: &str) -> Result<(), OllamaError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(OllamaError::InvalidConfig(
                "keep_alive must not be empty".to_owned(),
            ));
        }
        if trimmed == "0" {
            return Ok(());
        }
        let mut rest = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
        if rest.is_empty() {
            return Err(OllamaError::InvalidConfig(format!(
                "invalid keep_alive `{trimmed}`: expected \"0\" or duration with unit (e.g. \"30m\", \"-1m\")"
            )));
        }
        let mut parsed_segment = false;
        while !rest.is_empty() {
            let mut saw_digit = false;
            let mut saw_dot = false;
            let mut num_end = 0usize;
            for (idx, ch) in rest.char_indices() {
                if ch.is_ascii_digit() {
                    saw_digit = true;
                    num_end = idx + ch.len_utf8();
                } else if ch == '.' && !saw_dot {
                    saw_dot = true;
                    num_end = idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            if !saw_digit {
                return Err(OllamaError::InvalidConfig(format!(
                    "invalid keep_alive `{trimmed}`: expected \"0\" or duration with unit (e.g. \"30m\", \"-1m\")"
                )));
            }
            let after_num = rest.get(num_end..).unwrap_or("");
            let unit = ["ns", "us", "µs", "μs", "ms", "s", "m", "h"]
                .into_iter()
                .find(|candidate| after_num.starts_with(candidate));
            let Some(unit) = unit else {
                return Err(OllamaError::InvalidConfig(format!(
                    "invalid keep_alive `{trimmed}`: missing or unsupported duration unit (use ns/us/ms/s/m/h, or \"0\")"
                )));
            };
            rest = after_num.get(unit.len()..).unwrap_or("");
            parsed_segment = true;
        }
        if parsed_segment {
            Ok(())
        } else {
            Err(OllamaError::InvalidConfig(format!(
                "invalid keep_alive `{trimmed}`"
            )))
        }
    }

    /// Derive the [`ReplayCompatibilityKey`] scoping durable `ReplayAttachment`s.
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        self.compatibility_key_for_model(&self.model)
    }

    /// Like [`Self::compatibility_key`], for a request to `model` instead of the configured model.
    pub fn compatibility_key_for_model(&self, model: &str) -> ReplayCompatibilityKey {
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: OLLAMA_CHAT_API_FAMILY.to_owned(),
            endpoint: self.endpoint_url.clone(),
            account_scope: self.account_affinity.clone(),
            model_compat_class: format!("{}:{}", self.compat_class, model_family(model)),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

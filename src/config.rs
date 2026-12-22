//! Configuration, URL normalization, reasoning effort mapping (`map_ollama_think`),
//! epoch fencing, clock abstraction, and checked `LogicalCallId` allocator for
//! `oms-provider-ollama` (RFC-0001 v5 §4.3, §4.4 Slot 1, R19, B5).

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, LogicalCallId, PolicyEpoch, ProviderAccountAffinity,
    RedirectPolicy, ReplayCompatibilityKey, SecretHandleId,
};
use serde::{Deserialize, Serialize, Serializer};
use url::Url;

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

/// Optional callback invoked with live thinking deltas (`message.thinking` or inline `<think>`).
pub type ThinkingCallback = Arc<dyn Fn(&str) + Send + Sync>;

/// Normalize an Ollama base URL and append `/api/chat`:
/// - Defaults to `http://127.0.0.1:11434` when `None` or blank (pass `Some("https://ollama.com")`
///   explicitly for Ollama Cloud).
/// - Strips trailing `/` and trailing `/api` (or `/api/chat`) before appending `/api/chat`.
pub fn normalize_base_url(base_url: Option<&str>) -> String {
    let raw = base_url.map(str::trim).filter(|url| !url.is_empty());
    let base = raw.unwrap_or(DEFAULT_OLLAMA_LOCAL_BASE_URL);
    let mut trimmed = base.trim_end_matches('/');
    if let Some(without_chat) = trimmed.strip_suffix("/api/chat") {
        trimmed = without_chat.trim_end_matches('/');
    } else if let Some(without_api) = trimmed.strip_suffix("/api") {
        trimmed = without_api.trim_end_matches('/');
    }
    format!("{trimmed}/api/chat")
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
}

impl OllamaRuntimeOptions {
    pub fn is_empty(&self) -> bool {
        self.num_ctx.is_none()
            && self.temperature.is_none()
            && self.num_predict.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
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
    /// Model compatibility class scoped into [`ReplayCompatibilityKey`].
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
            custom_headers: BTreeMap::new(),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            max_line_bytes: DEFAULT_MAX_NDJSON_LINE_BYTES,
            stream: true,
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
        let parsed = Url::parse(self.endpoint_url.trim()).map_err(|error| {
            OllamaError::InvalidConfig(format!(
                "invalid Ollama endpoint_url `{}`: {error}",
                self.endpoint_url
            ))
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

    /// Derive the [`ReplayCompatibilityKey`] scoping durable `ReplayAttachment`s.
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: OLLAMA_CHAT_API_FAMILY.to_owned(),
            endpoint: self.endpoint_url.clone(),
            account_scope: self.account_affinity.clone(),
            model_compat_class: self.compat_class.clone(),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

/// Snapshot of runtime fencing epochs stamped onto every [`oms_contracts::HttpBrokerRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochSnapshot {
    pub lease_epoch: LeaseEpoch,
    pub policy_epoch: PolicyEpoch,
    pub capability_epoch: CapabilityEpoch,
}

impl Default for EpochSnapshot {
    fn default() -> Self {
        Self {
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        }
    }
}

/// Live source of runtime fencing epochs forwarded to [`oms_sdk::HttpCredentialBroker`].
pub trait EpochProvider: Send + Sync {
    fn current_epochs(&self) -> EpochSnapshot;
}

/// Fixed epoch provider returning a constant [`EpochSnapshot`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StaticEpochProvider {
    snapshot: EpochSnapshot,
}

impl StaticEpochProvider {
    pub const fn new(snapshot: EpochSnapshot) -> Self {
        Self { snapshot }
    }
}

impl EpochProvider for StaticEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        self.snapshot
    }
}

/// Thread-safe mutable epoch provider for live runtime integration.
#[derive(Debug)]
#[expect(
    clippy::struct_field_names,
    reason = "field names mirror `EpochSnapshot` and appear in `Debug` output"
)]
pub struct AtomicEpochProvider {
    lease_epoch: AtomicU64,
    policy_epoch: AtomicU64,
    capability_epoch: AtomicU64,
}

impl AtomicEpochProvider {
    pub const fn new(initial: EpochSnapshot) -> Self {
        Self {
            lease_epoch: AtomicU64::new(initial.lease_epoch.as_u64()),
            policy_epoch: AtomicU64::new(initial.policy_epoch.as_u64()),
            capability_epoch: AtomicU64::new(initial.capability_epoch.as_u64()),
        }
    }

    pub fn set(&self, snapshot: EpochSnapshot) {
        self.lease_epoch
            .store(snapshot.lease_epoch.as_u64(), Ordering::Release);
        self.policy_epoch
            .store(snapshot.policy_epoch.as_u64(), Ordering::Release);
        self.capability_epoch
            .store(snapshot.capability_epoch.as_u64(), Ordering::Release);
    }
}

impl Default for AtomicEpochProvider {
    fn default() -> Self {
        Self::new(EpochSnapshot::default())
    }
}

impl EpochProvider for AtomicEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        EpochSnapshot {
            lease_epoch: LeaseEpoch::new(self.lease_epoch.load(Ordering::Acquire)),
            policy_epoch: PolicyEpoch::new(self.policy_epoch.load(Ordering::Acquire)),
            capability_epoch: CapabilityEpoch::new(self.capability_epoch.load(Ordering::Acquire)),
        }
    }
}

/// Time source abstraction used for acknowledgment timestamps.
pub trait Clock: Send + Sync {
    fn now_unix_ms(&self) -> u64;
}

/// Wall-clock [`Clock`] backed by [`SystemTime::now`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_unix_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
            })
    }
}

/// Deterministic controllable [`Clock`] for tests.
#[derive(Debug)]
pub struct FixedClock {
    now_ms: AtomicU64,
}

impl FixedClock {
    pub const fn new(initial_unix_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_unix_ms),
        }
    }

    pub fn set_unix_ms(&self, unix_ms: u64) {
        self.now_ms.store(unix_ms, Ordering::Release);
    }
}

impl Clock for FixedClock {
    fn now_unix_ms(&self) -> u64 {
        self.now_ms.load(Ordering::Acquire)
    }
}

/// Checked, monotonic, non-wrapping allocator for internal [`LogicalCallId`]s (RFC-0001 B4).
#[derive(Debug)]
pub struct LogicalCallIdAllocator {
    next_id: AtomicU64,
}

impl LogicalCallIdAllocator {
    pub const fn new(first_id: LogicalCallId) -> Self {
        Self {
            next_id: AtomicU64::new(first_id.as_u64()),
        }
    }

    pub fn allocate(&self) -> Result<LogicalCallId, OllamaError> {
        let mut current = self.next_id.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return Err(OllamaError::IdOverflow(
                    "logical_call_id counter exhausted (u64::MAX reached)".to_owned(),
                ));
            }
            let next = current.checked_add(1).unwrap_or(0);
            match self.next_id.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(LogicalCallId::new(current)),
                Err(observed) => current = observed,
            }
        }
    }
}

impl Default for LogicalCallIdAllocator {
    fn default() -> Self {
        Self::new(LogicalCallId::initial())
    }
}

//! [`OllamaChatProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! over brokered [`oms_sdk::HttpCredentialBroker`] transport with optional Bearer auth
//! and strict [`oms_contracts::RedirectPolicy::DenyAll`] (RFC-0001 v5 §4.3, §4.4 Slot 1, R19, B5).

use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions, ProjectionConstraints,
    ProviderEvent, ProviderRequestEnvelope, ProviderRequestPlan, ProviderTurnResult,
    RedirectPolicy, TurnId,
};
use oms_provider_support::{
    ImagePayloadResolver, PendingTurnCommit, PreDeltaAttemptOutcome, PreDeltaRetryError,
    ProjectionOutline, ReplayPayloadStore, ResponseBody, RetryPolicy, RetryableHttpOutcome,
    TokioRetrySleeper, TurnAckTracker, classify_http_response, estimate_plan_tokens,
    is_benign_empty_completion, is_retryable_sdk_error, parse_error_json, run_pre_delta_turn,
    scrub_error_message, scrub_raw_body_excerpt,
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
use serde::Deserialize;
use tokio::sync::{Mutex, OnceCell, mpsc};
use url::Url;

use crate::{
    config::{
        Clock, EpochProvider, EpochSnapshot, LogicalCallIdAllocator, OllamaChatConfig,
        PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock, ThinkingCallback,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedOllamaRequest, effective_model,
        encode_ollama_chat_request_with_options, plan_has_image_refs,
    },
    error::{OllamaError, is_ollama_context_overflow},
    parse::{OllamaNdjsonParser, ParseContext},
};

/// Maximum accepted `/api/show` response size.
///
/// Ollama repeats fields such as the model license and template in its show response, so this is
/// intentionally larger than a typical metadata response while remaining far below the broker's
/// general response cap.
pub const MAX_OLLAMA_SHOW_RESPONSE_BYTES: usize = 1024 * 1024;
const OLLAMA_SHOW_TIMEOUT_MS: u64 = 10_000;
const MAX_OLLAMA_CAPABILITY_CACHE_MODELS: usize = 128;

#[derive(Deserialize)]
struct OllamaShowResponse {
    capabilities: Vec<String>,
}

/// Native Ollama `/api/chat` NDJSON provider (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an optional opaque
///   [`oms_contracts::SecretHandleId`] for Ollama Cloud / authenticated gateways.
/// - NEVER holds, inspects, or logs raw API keys or bearer tokens.
/// - Enforces [`oms_contracts::RedirectPolicy::DenyAll`] (default) through the broker.
pub struct OllamaChatProvider {
    config: OllamaChatConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    image_resolver: Option<Arc<dyn ImagePayloadResolver>>,
    thinking_callback: Option<ThinkingCallback>,
    replay_store: Option<Arc<dyn ReplayPayloadStore>>,
    logical_call_ids: LogicalCallIdAllocator,
    vision_capabilities: Mutex<BTreeMap<String, Arc<OnceCell<bool>>>>,
}

impl OllamaChatProvider {
    /// Construct a validated [`OllamaChatProvider`] bound to the host [`HttpCredentialBroker`].
    pub fn new(
        config: OllamaChatConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, OllamaError> {
        config.validate()?;
        Ok(Self {
            config,
            http_broker,
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
            contribution_resolver: None,
            image_resolver: None,
            thinking_callback: None,
            replay_store: None,
            logical_call_ids: LogicalCallIdAllocator::default(),
            vision_capabilities: Mutex::new(BTreeMap::new()),
        })
    }

    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    pub fn with_contribution_resolver(mut self, resolver: Arc<dyn ContributionResolver>) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    /// Attach an [`ImagePayloadResolver`] used to resolve canonical `ContentBlock::ImageRef`
    /// blocks into Ollama's native `message.images` raw-base64 array.
    ///
    /// The configured model uses [`OllamaChatConfig::supports_vision`] when known. Unknown and
    /// per-turn override models are probed through brokered `/api/show`; only an affirmative
    /// capability result lets the resolver read image bytes. All probe failures use placeholder
    /// text.
    pub fn with_image_resolver(mut self, resolver: Arc<dyn ImagePayloadResolver>) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Configure the bounded pre-delta transient HTTP and empty-completion [`RetryPolicy`].
    pub fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.config.retry_policy = retry_policy;
        self
    }

    pub fn with_thinking_callback(mut self, callback: ThinkingCallback) -> Self {
        self.thinking_callback = Some(callback);
        self
    }

    /// Keep the payloads of replay attachments in `store`.
    pub fn with_replay_store(mut self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        self.replay_store = Some(store);
        self
    }

    pub fn with_initial_logical_call_id(mut self, first_id: LogicalCallId) -> Self {
        self.logical_call_ids = LogicalCallIdAllocator::new(first_id);
        self
    }

    pub fn config(&self) -> &OllamaChatConfig {
        &self.config
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded Ollama `/api/chat` payload.
    ///
    /// When `config.secret_handle` is `Some(handle)`, passes `credential_header = "authorization"`
    /// and `credential_prefix = "Bearer "` to the host broker and strips any caller `authorization`
    /// or `host` header.
    pub fn build_http_request(
        &self,
        encoded: &EncodedOllamaRequest,
    ) -> Result<HttpBrokerRequest, OllamaError> {
        Ok(self.build_http_request_with_epochs(encoded, self.epoch_provider.current_epochs()))
    }

    fn build_http_request_with_epochs(
        &self,
        encoded: &EncodedOllamaRequest,
        epochs: EpochSnapshot,
    ) -> HttpBrokerRequest {
        self.build_json_post_request(
            self.config.endpoint_url.clone(),
            encoded.body_bytes.clone(),
            "application/x-ndjson, application/json",
            self.config.redirect_policy.clone(),
            self.config.timeout_ms,
            epochs,
        )
    }

    fn build_json_post_request(
        &self,
        url: String,
        body: Vec<u8>,
        accept: &str,
        redirect_policy: RedirectPolicy,
        timeout_ms: u64,
        epochs: EpochSnapshot,
    ) -> HttpBrokerRequest {
        let has_secret = self.config.secret_handle.is_some();
        let mut headers = BTreeMap::new();
        for (name, val) in &self.config.custom_headers {
            let lower = name.trim().to_ascii_lowercase();
            if lower.is_empty()
                || matches!(
                    lower.as_str(),
                    "host" | "content-type" | "accept" | "content-length"
                )
                || (has_secret
                    && matches!(
                        lower.as_str(),
                        "authorization" | "proxy-authorization" | "x-api-key"
                    ))
            {
                continue;
            }
            headers.insert(lower, val.clone());
        }
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert("accept".to_owned(), accept.to_owned());

        let (secret_handle, credential_header, credential_prefix, credential_scope) =
            match &self.config.secret_handle {
                Some(handle) => (
                    Some(handle.clone()),
                    Some("authorization".to_owned()),
                    Some("Bearer ".to_owned()),
                    Some(CredentialScope {
                        provider_instance: PROVIDER_MODULE_ID.to_owned(),
                        account: self.config.account_affinity.clone(),
                    }),
                ),
                None => (None, None, None, None),
            };

        HttpBrokerRequest {
            method: "POST".to_owned(),
            url,
            headers,
            body,
            secret_handle,
            credential_header,
            credential_prefix,
            credential_scope,
            redirect_policy,
            timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        }
    }

    fn build_show_http_request(
        &self,
        model: &str,
        epochs: EpochSnapshot,
    ) -> Option<HttpBrokerRequest> {
        let mut endpoint = Url::parse(&self.config.endpoint_url).ok()?;
        let prefix = endpoint.path().strip_suffix("/api/chat")?.to_owned();
        endpoint.set_path(&format!("{prefix}/api/show"));

        let body =
            serde_json::to_vec(&serde_json::json!({ "model": model, "verbose": false })).ok()?;
        Some(self.build_json_post_request(
            endpoint.to_string(),
            body,
            "application/json",
            RedirectPolicy::DenyAll,
            self.config.timeout_ms.min(OLLAMA_SHOW_TIMEOUT_MS),
            epochs,
        ))
    }

    async fn probe_vision_capability(&self, model: &str) -> Result<bool, ()> {
        let Some(request) =
            self.build_show_http_request(model, self.epoch_provider.current_epochs())
        else {
            return Ok(false);
        };
        let response = self
            .http_broker
            .execute_http_stream(request)
            .await
            .map_err(|_| ())?;
        let status = response.status;
        if response.redirect_count != 0 {
            return Ok(false);
        }
        if status == 408 || status == 429 || (500..600).contains(&status) {
            return Err(());
        }
        if !(200..300).contains(&status) {
            return Ok(false);
        }

        let mut response = ResponseBody::new(response);
        let mut body = Vec::new();
        while let Some(chunk) = response.next_chunk().await.map_err(|_| ())? {
            if chunk.len() > MAX_OLLAMA_SHOW_RESPONSE_BYTES.saturating_sub(body.len()) {
                return Ok(false);
            }
            body.extend_from_slice(&chunk);
        }
        Ok(
            serde_json::from_slice::<OllamaShowResponse>(&body).is_ok_and(|show| {
                show.capabilities
                    .iter()
                    .any(|capability| capability.eq_ignore_ascii_case("vision"))
            }),
        )
    }

    async fn supports_vision_for_model(&self, model: &str) -> bool {
        let model = model.trim();
        if model.eq_ignore_ascii_case(self.config.model.trim()) {
            if let Some(supports_vision) = self.config.supports_vision {
                return supports_vision;
            }
        }

        let cache_key = model.to_ascii_lowercase();
        let capability = {
            let mut cached = self.vision_capabilities.lock().await;
            if let Some(capability) = cached.get(&cache_key) {
                Arc::clone(capability)
            } else {
                if cached.len() >= MAX_OLLAMA_CAPABILITY_CACHE_MODELS {
                    if let Some(evicted_key) = cached.keys().next().cloned() {
                        cached.remove(&evicted_key);
                    }
                }
                let capability = Arc::new(OnceCell::new());
                cached.insert(cache_key, Arc::clone(&capability));
                capability
            }
        };
        capability
            .get_or_try_init(|| self.probe_vision_capability(model))
            .await
            .is_ok_and(|supports_vision| *supports_vision)
    }

    /// Compute provider-specific [`ProjectionConstraints`] preserving atomic
    /// `(tool_call, tool_result)` exchange groups, leading system prefix, and KV prefix boundaries.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        ProjectionOutline::with_positional_results(&plan.messages).into_constraints(
            &[
                "preserve_atomic_tool_call_result_pairs",
                "preserve_tool_name_on_tool_results",
            ],
            estimate_plan_tokens(
                plan,
                self.config.system_override.as_deref(),
                !self.config.strip_thinking_history,
            ),
        )
    }

    /// Execute a streaming Ollama `/api/chat` turn returning strongly typed [`OllamaError`].
    ///
    /// Events are sent line by line as the response arrives. Transient pre-delta HTTP errors
    /// (`408`/`424`/`429`/`502`/`503`/`504`/`529`, plus `500` on `https://ollama.com`) and
    /// benign empty completions retry strictly before any assistant delta is emitted (`R9`, `R13`).
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OllamaError> {
        self.stream_turn_with_options_typed(plan, ModelRequestOptions::default(), event_tx)
            .await
    }

    /// Execute a streaming Ollama `/api/chat` turn with additive [`ModelRequestOptions`]
    /// returning strongly typed [`OllamaError`].
    ///
    /// Supported `SamplingParams` (`temperature`, `top_p`, `top_k`, `max_output_tokens` ->
    /// `num_predict`, `stop_sequences` -> `stop`) are mapped into Ollama's `"options"` object.
    /// `CacheRetention` and `ServiceTier` are validated without emitting server-global
    /// `keep_alive` overrides or unsupported fields.
    pub async fn stream_turn_with_options_typed(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OllamaError> {
        options.validate()?;

        let model = effective_model(&self.config, &plan).to_owned();
        let turn_supports_vision = if self.image_resolver.is_some() && plan_has_image_refs(&plan) {
            Some(self.supports_vision_for_model(&model).await)
        } else {
            None
        };
        let mut encode_opts = EncodeOptions::new().with_request_options(&options);
        if let Some(resolver) = &self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(resolver) = &self.image_resolver {
            encode_opts = encode_opts.with_image_resolver(resolver.as_ref());
        }
        if let Some(supports_vision) = turn_supports_vision {
            encode_opts = encode_opts.with_supports_vision(supports_vision);
        }

        let encoded = encode_ollama_chat_request_with_options(&self.config, &plan, &encode_opts)?;
        // A retry must not run under an authorization that is newer than the turn.
        let epochs = self.epoch_provider.current_epochs();

        run_pre_delta_turn(
            &self.config.retry_policy,
            &CancelSignal::never(),
            self.clock.as_ref(),
            &TokioRetrySleeper,
            &event_tx,
            |retry_error| match retry_error {
                PreDeltaRetryError::Cancelled => {
                    OllamaError::Broker(SdkError::Cancelled("provider turn cancelled".to_owned()))
                }
                PreDeltaRetryError::Attempt(error) => error,
            },
            OllamaError::from,
            |_attempt, ack_tracker| {
                self.execute_single_attempt(plan.turn_id, &encoded, epochs, &event_tx, ack_tracker)
            },
        )
        .await
    }

    async fn execute_single_attempt(
        &self,
        turn_id: TurnId,
        encoded: &EncodedOllamaRequest,
        epochs: EpochSnapshot,
        event_tx: &mpsc::Sender<ProviderEvent>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, OllamaError> {
        if event_tx.is_closed() {
            return PreDeltaAttemptOutcome::FatalError(OllamaError::StreamReceiverClosed);
        }

        let http_req = self.build_http_request_with_epochs(encoded, epochs);

        let stream_resp = match self.http_broker.execute_http_stream(http_req).await {
            Ok(resp) => resp,
            Err(sdk_err) => return classify_broker_error(sdk_err, false),
        };

        let status = stream_resp.status;
        if !(200..300).contains(&status) {
            let outcome =
                classify_http_response(status, &stream_resp.headers, self.clock.now_unix_ms());
            let body_excerpt =
                parse_http_error_excerpt(&ResponseBody::new(stream_resp).read_error_body().await);
            // Self-hosted Ollama (loopback, LAN, or container) returns 500 for model loader
            // crashes and internal scheduler failures; only retry 500 against Ollama Cloud.
            if status == 500 && !self.config.is_ollama_cloud_endpoint() {
                return PreDeltaAttemptOutcome::FatalError(OllamaError::HttpStatus {
                    status,
                    body_excerpt,
                    retryable: false,
                    retry_after: None,
                });
            }
            // `x-should-retry` can mark any status as retryable, but the same prompt is too long
            // again.
            let context_overflow = is_ollama_context_overflow(status, &body_excerpt);
            return match outcome {
                RetryableHttpOutcome::Retryable { retry_after, .. } if !context_overflow => {
                    PreDeltaAttemptOutcome::RetryableError {
                        error: OllamaError::HttpStatus {
                            status,
                            body_excerpt,
                            retryable: true,
                            retry_after,
                        },
                        emitted_any_delta: false,
                        retry_after,
                    }
                }
                RetryableHttpOutcome::Retryable { .. }
                | RetryableHttpOutcome::Success
                | RetryableHttpOutcome::NonRetryable { .. } => {
                    PreDeltaAttemptOutcome::FatalError(OllamaError::HttpStatus {
                        status,
                        body_excerpt,
                        retryable: false,
                        retry_after: None,
                    })
                }
            };
        }

        let mut response = ResponseBody::new(stream_resp);
        let parse_ctx = ParseContext {
            turn_id,
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.next_projection_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            now_unix_ms: self.clock.now_unix_ms(),
            max_line_bytes: self.config.max_line_bytes,
        };

        let mut parser = OllamaNdjsonParser::new(
            &parse_ctx,
            &self.logical_call_ids,
            self.thinking_callback.as_ref(),
            event_tx,
            self.replay_store.as_deref(),
            ack_tracker,
        );

        loop {
            match response.next_chunk().await {
                Ok(Some(chunk)) => {
                    if let Err(error) = parser.push(&chunk).await {
                        return PreDeltaAttemptOutcome::FatalError(error);
                    }
                }
                Ok(None) => break,
                Err(sdk_err) => {
                    return classify_broker_error(sdk_err, parser.emitted_any_delta());
                }
            }
        }

        let commit = match parser.finish_outcome().await {
            Ok(commit) => commit,
            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
        };

        // Only a reply without any output has staged events. Another one was already sent.
        if !commit.staged_events.is_empty() && is_benign_empty_completion(&commit.result, false) {
            return PreDeltaAttemptOutcome::EmptyCompletion {
                result: commit,
                emitted_any_delta: false,
            };
        }
        PreDeltaAttemptOutcome::Completed(commit)
    }
}

#[async_trait]
impl Provider for OllamaChatProvider {
    fn provider_id(&self) -> &str {
        PROVIDER_MODULE_ID
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(self.compute_projection_constraints(plan))
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_typed(plan, event_tx)
            .await
            .map_err(SdkError::from)
    }

    async fn stream_turn_with_options(
        &self,
        envelope: ProviderRequestEnvelope,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_with_options_typed(envelope.plan, envelope.options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}

fn classify_broker_error(
    sdk_err: SdkError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<PendingTurnCommit, OllamaError> {
    if is_retryable_sdk_error(&sdk_err) {
        let retry_after = match &sdk_err {
            SdkError::ProviderRejected { retry_after, .. } => *retry_after,
            _ => None,
        };
        PreDeltaAttemptOutcome::RetryableError {
            error: OllamaError::Broker(sdk_err),
            emitted_any_delta,
            retry_after,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(OllamaError::Broker(sdk_err))
    }
}

fn parse_http_error_excerpt(body: &[u8]) -> String {
    parse_error_json(body)
        .and_then(|payload| payload.get("error")?.as_str().map(scrub_error_message))
        .unwrap_or_else(|| scrub_raw_body_excerpt(body))
}

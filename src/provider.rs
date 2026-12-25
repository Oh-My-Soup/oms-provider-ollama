//! [`OllamaChatProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! over brokered [`oms_sdk::HttpCredentialBroker`] transport with optional Bearer auth
//! and strict [`oms_contracts::RedirectPolicy::DenyAll`] (RFC-0001 v5 §4.3, §4.4 Slot 1, R19, B5).

use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions, ProjectionConstraints,
    ProviderEvent, ProviderRequestEnvelope, ProviderRequestPlan, ProviderTurnResult, TurnId,
};
use oms_provider_support::{
    ImagePayloadResolver, PreDeltaAttemptOutcome, PreDeltaRetryError, ProjectionOutline,
    ReplayPayloadStore, ResponseBody, RetryPolicy, RetryableHttpOutcome, TurnAckTracker,
    classify_http_response, estimate_plan_tokens, execute_pre_delta_with_retry,
    is_benign_empty_completion, is_retryable_sdk_error, parse_error_json, scrub_error_message,
    scrub_raw_body_excerpt, sleep_or_receiver_closed,
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    config::{
        Clock, EpochProvider, LogicalCallIdAllocator, OllamaChatConfig, PROVIDER_MODULE_ID,
        StaticEpochProvider, SystemClock, ThinkingCallback,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedOllamaRequest,
        encode_ollama_chat_request_with_options,
    },
    error::OllamaError,
    parse::{OllamaNdjsonParser, ParseContext, ParsedTurnOutcome},
};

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
    /// Text-only Ollama models (such as `qwen3:32b`) return HTTP 400 when `images` is sent;
    /// callers should either attach a resolver only for vision-capable models or set
    /// [`OllamaChatConfig::with_supports_vision`]`(false)` so `ImageRef` blocks stay as
    /// `[image_ref: ...]` placeholder text.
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
        let mut headers = BTreeMap::new();
        for (name, val) in &self.config.custom_headers {
            let lower = name.trim().to_ascii_lowercase();
            if lower.is_empty()
                || lower == "host"
                || lower == "content-type"
                || lower == "accept"
                || lower == "content-length"
                || (self.config.secret_handle.is_some()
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
        headers.insert(
            "accept".to_owned(),
            "application/x-ndjson, application/json".to_owned(),
        );

        let epochs = self.epoch_provider.current_epochs();
        let (secret_handle, credential_header, credential_prefix) = match &self.config.secret_handle
        {
            Some(handle) => (
                Some(handle.clone()),
                Some("authorization".to_owned()),
                Some("Bearer ".to_owned()),
            ),
            None => (None, None, None),
        };
        let credential_scope = secret_handle.is_some().then(|| CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: self.config.account_affinity.clone(),
        });

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: self.config.endpoint_url.clone(),
            headers,
            body: encoded.body_bytes.clone(),
            secret_handle,
            credential_header,
            credential_prefix,
            credential_scope,
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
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

        let mut encode_opts = EncodeOptions::new().with_request_options(&options);
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }
        if self.config.supports_vision != Some(false) {
            if let Some(ref resolver) = self.image_resolver {
                encode_opts = encode_opts.with_image_resolver(resolver.as_ref());
            }
        }

        let encoded = encode_ollama_chat_request_with_options(&self.config, &plan, &encode_opts)?;
        let retry_policy = self.config.retry_policy;
        let cancel = CancelSignal::never();
        let turn_id = plan.turn_id;
        let ack_tracker = TurnAckTracker::new();

        let outcome = execute_pre_delta_with_retry(
            &retry_policy,
            &cancel,
            self.clock.as_ref(),
            |delay| sleep_or_receiver_closed(delay, event_tx.clone()),
            |_attempt| {
                let encoded = &encoded;
                let event_tx = &event_tx;
                let ack_tracker = ack_tracker.clone();
                async move {
                    self.execute_single_attempt(turn_id, encoded, event_tx, ack_tracker)
                        .await
                }
            },
        )
        .await
        .map_err(|retry_error| match retry_error {
            PreDeltaRetryError::Cancelled => {
                OllamaError::Broker(SdkError::Cancelled("provider turn cancelled".to_owned()))
            }
            PreDeltaRetryError::Attempt(error) => error,
        })?;

        outcome
            .commit(self.clock.now_unix_ms(), &event_tx, &ack_tracker)
            .await
    }

    async fn execute_single_attempt(
        &self,
        turn_id: TurnId,
        encoded: &EncodedOllamaRequest,
        event_tx: &mpsc::Sender<ProviderEvent>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<ParsedTurnOutcome, OllamaError> {
        if event_tx.is_closed() {
            return PreDeltaAttemptOutcome::FatalError(OllamaError::StreamReceiverClosed);
        }

        let http_req = match self.build_http_request(encoded) {
            Ok(req) => req,
            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
        };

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
            return match outcome {
                RetryableHttpOutcome::Retryable { retry_after, .. } => {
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
                RetryableHttpOutcome::Success | RetryableHttpOutcome::NonRetryable { .. } => {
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

        let parsed = match parser.finish_outcome().await {
            Ok(parsed) => parsed,
            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
        };

        match parsed {
            ParsedTurnOutcome::Delivered(result) => {
                PreDeltaAttemptOutcome::Completed(ParsedTurnOutcome::Delivered(result))
            }
            ParsedTurnOutcome::Empty(result) => {
                if is_benign_empty_completion(&result, false) {
                    PreDeltaAttemptOutcome::EmptyCompletion {
                        emitted_any_delta: false,
                        result: ParsedTurnOutcome::Empty(result),
                    }
                } else {
                    PreDeltaAttemptOutcome::Completed(ParsedTurnOutcome::Empty(result))
                }
            }
        }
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
) -> PreDeltaAttemptOutcome<ParsedTurnOutcome, OllamaError> {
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

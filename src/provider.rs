//! [`OllamaChatProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! over brokered [`oms_sdk::HttpCredentialBroker`] transport with optional Bearer auth
//! and strict [`oms_contracts::RedirectPolicy::DenyAll`] (RFC-0001 v5 §4.3, §4.4 Slot 1, R19, B5).

use std::{
    collections::BTreeMap,
    future::{Future, poll_fn},
    pin::pin,
    sync::Arc,
    task::Poll,
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    ContentBlock, CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions,
    ProjectionConstraints, ProviderEvent, ProviderRequestPlan, ProviderTurnResult, TurnId,
};
use oms_provider_support::{
    ImagePayloadResolver, PreDeltaAttemptOutcome, PreDeltaRetryError, ProjectionOutline,
    ReplayPayloadStore, ResponseBody, RetryPolicy, RetryableHttpOutcome, classify_http_response,
    evaluate_empty_completion_retry, execute_pre_delta_with_retry, parse_error_json,
    scrub_error_message, scrub_raw_body_excerpt,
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
            estimate_input_tokens(plan),
        )
    }

    /// Execute a streaming Ollama `/api/chat` turn returning strongly typed [`OllamaError`].
    ///
    /// Events are sent line by line as the response arrives. Transient pre-delta HTTP errors
    /// (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`) and benign empty completions retry
    /// strictly before any assistant delta is emitted (`R9`, `R13`).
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
    /// `num_predict`, `stop_sequences` -> `stop`) are mapped into Ollama's `"options"` object
    /// and `CacheRetention` maps to top-level `"keep_alive"`. `ServiceTier` is validated and
    /// omitted on the wire because Ollama `/api/chat` exposes no serving tier field.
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
        if let Some(ref resolver) = self.image_resolver {
            encode_opts = encode_opts.with_image_resolver(resolver.as_ref());
        }

        let encoded = encode_ollama_chat_request_with_options(&self.config, &plan, &encode_opts)?;
        let retry_policy = self.config.retry_policy;
        let cancel = CancelSignal::never();
        let turn_id = plan.turn_id;

        let outcome = execute_pre_delta_with_retry(
            &retry_policy,
            &cancel,
            self.clock.as_ref(),
            |delay| sleep_until_retry(delay, &event_tx),
            |_attempt| {
                let encoded = &encoded;
                let event_tx = &event_tx;
                async move {
                    self.execute_single_attempt(turn_id, encoded, &retry_policy, event_tx)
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

        outcome.commit(self.clock.now_unix_ms(), &event_tx).await
    }

    async fn execute_single_attempt(
        &self,
        turn_id: TurnId,
        encoded: &EncodedOllamaRequest,
        retry_policy: &RetryPolicy,
        event_tx: &mpsc::Sender<ProviderEvent>,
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
            let outcome = classify_http_response(
                status,
                &stream_resp.headers,
                self.clock.now_unix_ms(),
                retry_policy,
            );
            let body_excerpt =
                parse_http_error_excerpt(&ResponseBody::new(stream_resp).read_error_body().await);
            let error = OllamaError::HttpStatus {
                status,
                body_excerpt,
            };
            return match outcome {
                RetryableHttpOutcome::Retryable { retry_after, .. } => {
                    PreDeltaAttemptOutcome::RetryableError {
                        error,
                        emitted_any_delta: false,
                        retry_after,
                    }
                }
                RetryableHttpOutcome::Success | RetryableHttpOutcome::NonRetryable { .. } => {
                    PreDeltaAttemptOutcome::FatalError(error)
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

        if !parsed.committed
            && evaluate_empty_completion_retry(
                &parsed.result,
                parsed.emitted_any_delta,
                0,
                Duration::ZERO,
                retry_policy,
                0.0,
            )
            .should_retry()
        {
            return PreDeltaAttemptOutcome::EmptyCompletion {
                emitted_any_delta: parsed.emitted_any_delta,
                result: parsed,
            };
        }

        PreDeltaAttemptOutcome::Completed(parsed)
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
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_with_options_typed(plan, options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}

fn classify_broker_error(
    sdk_err: SdkError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<ParsedTurnOutcome, OllamaError> {
    match sdk_err {
        SdkError::TimedOut(_) | SdkError::ConnectionLost(_) => {
            PreDeltaAttemptOutcome::RetryableError {
                error: OllamaError::Broker(sdk_err),
                emitted_any_delta,
                retry_after: None,
            }
        }
        other => PreDeltaAttemptOutcome::FatalError(OllamaError::Broker(other)),
    }
}

async fn sleep_until_retry(delay: Duration, event_tx: &mpsc::Sender<ProviderEvent>) {
    let mut timer = pin!(tokio::time::sleep(delay));
    let mut closed = pin!(event_tx.closed());
    poll_fn(|cx| {
        if closed.as_mut().poll(cx).is_ready() || timer.as_mut().poll(cx).is_ready() {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
}

fn estimate_input_tokens(plan: &ProviderRequestPlan) -> u64 {
    let mut chars = 0usize;
    for msg in &plan.messages {
        for block in &msg.content {
            match block {
                ContentBlock::Text { text } | ContentBlock::Reasoning { text, .. } => {
                    chars = chars.saturating_add(text.len());
                }
                ContentBlock::ToolCall(spec) => {
                    chars = chars
                        .saturating_add(spec.tool_name.len())
                        .saturating_add(spec.arguments_json.to_string().len());
                }
                ContentBlock::ToolResult(res) => {
                    chars = chars.saturating_add(res.tool_name.len() + 32);
                }
                ContentBlock::ImageRef { .. } => {
                    chars = chars.saturating_add(1_024);
                }
                _ => {}
            }
        }
    }
    ((chars / 4) as u64).max(1)
}

fn parse_http_error_excerpt(body: &[u8]) -> String {
    parse_error_json(body)
        .and_then(|payload| payload.get("error")?.as_str().map(scrub_error_message))
        .unwrap_or_else(|| scrub_raw_body_excerpt(body))
}

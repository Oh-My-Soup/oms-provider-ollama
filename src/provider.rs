//! [`OllamaChatProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! over brokered [`oms_sdk::HttpCredentialBroker`] transport with optional Bearer auth
//! and strict [`oms_contracts::RedirectPolicy::DenyAll`] (RFC-0001 v5 §4.3, §4.4 Slot 1, R19, B5).

use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    ContentBlock, CredentialScope, HttpBrokerRequest, LogicalCallId, ProjectionConstraints,
    ProviderEvent, ProviderRequestPlan, ProviderTurnResult,
};
use oms_provider_support::{
    ProjectionOutline, ReplayPayloadStore, ResponseBody, parse_error_json, scrub_error_message,
    scrub_raw_body_excerpt,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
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
    parse::{OllamaNdjsonParser, ParseContext},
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
    /// Events are sent line by line as the response arrives.
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OllamaError> {
        let mut encode_opts = EncodeOptions::new();
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }

        let encoded = encode_ollama_chat_request_with_options(&self.config, &plan, &encode_opts)?;
        let http_req = self.build_http_request(&encoded)?;

        let mut response = ResponseBody::new(self.http_broker.execute_http_stream(http_req).await?);

        let status = response.status();
        if !(200..300).contains(&status) {
            return Err(OllamaError::HttpStatus {
                status,
                body_excerpt: parse_http_error_excerpt(&response.read_error_body().await),
            });
        }

        let parse_ctx = ParseContext {
            turn_id: plan.turn_id,
            covered_entries: encoded.covered_entries,
            base_projection_digest: encoded.next_projection_digest,
            compatibility_key: encoded.compatibility_key,
            now_unix_ms: self.clock.now_unix_ms(),
            max_line_bytes: self.config.max_line_bytes,
        };

        let mut parser = OllamaNdjsonParser::new(
            &parse_ctx,
            &self.logical_call_ids,
            self.thinking_callback.as_ref(),
            &event_tx,
            self.replay_store.as_deref(),
        );
        while let Some(chunk) = response.next_chunk().await? {
            parser.push(&chunk).await?;
        }
        parser.finish().await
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
